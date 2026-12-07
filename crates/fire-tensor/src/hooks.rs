//! Thread-safe per-tensor backward gradient hooks (`Tensor::register_hook`,
//! `Tensor::register_post_accumulate_grad_hook`, `HookHandle`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use fire_types::{FireError, FireResult};

use crate::autograd::GradNode;
use crate::tensor::Tensor;

/// Unique identifier for a tensor node in the autograd graph (matches [`Tensor::id`]).
pub type TensorId = u64;

/// Gradient hook callback invoked during backward when a tensor's gradient is ready.
///
/// Returning `Ok(None)` leaves the gradient unchanged; returning `Ok(Some(new_grad))` replaces
/// the gradient after validating matching shape, dtype, and device.
pub type TensorHookFn = Arc<dyn Fn(&Tensor) -> FireResult<Option<Tensor>> + Send + Sync>;

/// Post-accumulate gradient hook callback invoked on a leaf tensor immediately after its `.grad`
/// has been accumulated during `backward*()` (matching PyTorch
/// `Tensor.register_post_accumulate_grad_hook`).
pub type PostAccumulateGradHookFn = Arc<dyn Fn(&Tensor) -> FireResult<()> + Send + Sync>;

#[allow(dead_code)]
enum DroppedHook {
    Grad(TensorHookFn),
    PostAccumulate(PostAccumulateGradHookFn),
}

/// Removable handle returned by [`Tensor::register_hook`].
///
/// Dropping a `HookHandle` leaves the hook registered (matching PyTorch `RemovableHandle`);
/// call [`Self::remove`] to unregister it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HookHandle {
    id: u64,
    tensor_id: TensorId,
}

impl HookHandle {
    /// Returns the unique hook registration identifier.
    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Returns the [`TensorId`] this hook was registered on.
    #[inline]
    pub fn tensor_id(&self) -> TensorId {
        self.tensor_id
    }

    /// Unregisters this hook from the global [`TensorHookRegistry`].
    ///
    /// Safe and idempotent to call multiple times, including from inside a running hook.
    pub fn remove(&self) {
        let removed = if let Some(lock) = HOOK_REGISTRY.get() {
            let mut reg = lock.lock().unwrap_or_else(|e| e.into_inner());
            reg.remove_for_tensor_take(self.tensor_id, self.id).1
        } else {
            Vec::new()
        };
        drop(removed);
    }
}

struct TensorHookEntry {
    grad_fn_weak: Option<Weak<dyn GradNode>>,
    hooks: Vec<(u64, TensorHookFn)>,
    post_accumulate_hooks: Vec<(u64, PostAccumulateGradHookFn)>,
}

/// Thread-safe registry mapping [`TensorId`]s to ordered lists of backward gradient hooks.
///
/// Non-leaf tensor entries store a weak reference to their [`GradNode`] so entries belonging
/// to dropped autograd subgraphs are automatically reclaimed during periodic garbage collection.
pub struct TensorHookRegistry {
    entries: HashMap<TensorId, TensorHookEntry>,
    hook_to_tensor: HashMap<u64, TensorId>,
    gc_threshold: usize,
}

impl TensorHookRegistry {
    /// Creates an empty hook registry.
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
            hook_to_tensor: HashMap::new(),
            gc_threshold: 4096,
        }
    }

    /// Registers `hook` on `tensor` and returns its [`HookHandle`].
    pub fn register(&mut self, tensor: &Tensor, hook: TensorHookFn) -> FireResult<HookHandle> {
        let (handle, dead) = self.register_take(tensor, hook)?;
        drop(dead);
        Ok(handle)
    }

    /// Registers a post-accumulate grad `hook` on leaf `tensor` and returns its [`HookHandle`].
    pub fn register_post_accumulate(
        &mut self,
        tensor: &Tensor,
        hook: PostAccumulateGradHookFn,
    ) -> FireResult<HookHandle> {
        let (handle, dead) = self.register_post_accumulate_take(tensor, hook)?;
        drop(dead);
        Ok(handle)
    }

    fn register_take(
        &mut self,
        tensor: &Tensor,
        hook: TensorHookFn,
    ) -> FireResult<(HookHandle, Vec<DroppedHook>)> {
        if !tensor.requires_grad() {
            return Err(FireError::InvalidArgument(
                "cannot register a hook on a tensor that doesn't require gradient".into(),
            ));
        }

        let tensor_id = tensor.id();
        let hook_id = NEXT_HOOK_ID.fetch_add(1, Ordering::Relaxed);
        let grad_fn_weak = tensor.grad_fn().map(|gf| Arc::downgrade(&gf));
        tensor.mark_has_hooks();

        let entry = self
            .entries
            .entry(tensor_id)
            .or_insert_with(|| TensorHookEntry {
                grad_fn_weak,
                hooks: Vec::new(),
                post_accumulate_hooks: Vec::new(),
            });
        entry.hooks.push((hook_id, hook));
        self.hook_to_tensor.insert(hook_id, tensor_id);

        let dead = if self.entries.len() >= self.gc_threshold {
            let pruned = self.gc_dead_take();
            self.gc_threshold = self.entries.len().saturating_mul(2).max(4096);
            pruned
        } else {
            Vec::new()
        };

        Ok((
            HookHandle {
                id: hook_id,
                tensor_id,
            },
            dead,
        ))
    }

    fn register_post_accumulate_take(
        &mut self,
        tensor: &Tensor,
        hook: PostAccumulateGradHookFn,
    ) -> FireResult<(HookHandle, Vec<DroppedHook>)> {
        if !tensor.requires_grad() {
            return Err(FireError::InvalidArgument(
                "cannot register a hook on a tensor that doesn't require gradient".into(),
            ));
        }
        if !tensor.is_leaf() {
            return Err(FireError::InvalidArgument(
                "post accumulate grad hooks cannot be registered on non-leaf tensors".into(),
            ));
        }

        let tensor_id = tensor.id();
        let hook_id = NEXT_HOOK_ID.fetch_add(1, Ordering::Relaxed);
        tensor.mark_has_hooks();

        let entry = self
            .entries
            .entry(tensor_id)
            .or_insert_with(|| TensorHookEntry {
                grad_fn_weak: None,
                hooks: Vec::new(),
                post_accumulate_hooks: Vec::new(),
            });
        entry.post_accumulate_hooks.push((hook_id, hook));
        self.hook_to_tensor.insert(hook_id, tensor_id);

        let dead = if self.entries.len() >= self.gc_threshold {
            let pruned = self.gc_dead_take();
            self.gc_threshold = self.entries.len().saturating_mul(2).max(4096);
            pruned
        } else {
            Vec::new()
        };

        Ok((
            HookHandle {
                id: hook_id,
                tensor_id,
            },
            dead,
        ))
    }

    /// Removes a specific hook belonging to `tensor_id`. Returns `true` if it was present.
    pub fn remove_for_tensor(&mut self, tensor_id: TensorId, hook_id: u64) -> bool {
        let (removed, dropped) = self.remove_for_tensor_take(tensor_id, hook_id);
        drop(dropped);
        removed
    }

    fn remove_for_tensor_take(
        &mut self,
        tensor_id: TensorId,
        hook_id: u64,
    ) -> (bool, Vec<DroppedHook>) {
        let removed_from_index = self.hook_to_tensor.remove(&hook_id).is_some();
        let Some(entry) = self.entries.get_mut(&tensor_id) else {
            return (removed_from_index, Vec::new());
        };
        let mut dropped = Vec::new();
        let before = entry.hooks.len() + entry.post_accumulate_hooks.len();
        let mut i = 0;
        while i < entry.hooks.len() {
            if entry.hooks[i].0 == hook_id {
                let (_, f) = entry.hooks.remove(i);
                dropped.push(DroppedHook::Grad(f));
            } else {
                i += 1;
            }
        }
        let mut j = 0;
        while j < entry.post_accumulate_hooks.len() {
            if entry.post_accumulate_hooks[j].0 == hook_id {
                let (_, f) = entry.post_accumulate_hooks.remove(j);
                dropped.push(DroppedHook::PostAccumulate(f));
            } else {
                j += 1;
            }
        }
        let removed = (entry.hooks.len() + entry.post_accumulate_hooks.len()) != before;
        if entry.hooks.is_empty() && entry.post_accumulate_hooks.is_empty() {
            self.entries.remove(&tensor_id);
        }
        (removed || removed_from_index, dropped)
    }

    /// Removes a hook by its global `hook_id` alone. Returns `true` if it was present.
    pub fn remove_by_id(&mut self, hook_id: u64) -> bool {
        let (removed, dropped) = self.remove_by_id_take(hook_id);
        drop(dropped);
        removed
    }

    fn remove_by_id_take(&mut self, hook_id: u64) -> (bool, Vec<DroppedHook>) {
        let Some(tensor_id) = self.hook_to_tensor.remove(&hook_id) else {
            return (false, Vec::new());
        };
        let mut dropped = Vec::new();
        if let Some(entry) = self.entries.get_mut(&tensor_id) {
            let mut i = 0;
            while i < entry.hooks.len() {
                if entry.hooks[i].0 == hook_id {
                    let (_, f) = entry.hooks.remove(i);
                    dropped.push(DroppedHook::Grad(f));
                } else {
                    i += 1;
                }
            }
            let mut j = 0;
            while j < entry.post_accumulate_hooks.len() {
                if entry.post_accumulate_hooks[j].0 == hook_id {
                    let (_, f) = entry.post_accumulate_hooks.remove(j);
                    dropped.push(DroppedHook::PostAccumulate(f));
                } else {
                    j += 1;
                }
            }
            if entry.hooks.is_empty() && entry.post_accumulate_hooks.is_empty() {
                self.entries.remove(&tensor_id);
            }
        }
        (true, dropped)
    }

    /// Removes all hooks registered for `tensor_id`.
    pub fn unregister(&mut self, tensor_id: TensorId) {
        let dropped = self.unregister_take(tensor_id);
        drop(dropped);
    }

    fn unregister_take(&mut self, tensor_id: TensorId) -> Vec<DroppedHook> {
        let mut dropped = Vec::new();
        if let Some(entry) = self.entries.remove(&tensor_id) {
            for (hook_id, hook_fn) in entry.hooks {
                self.hook_to_tensor.remove(&hook_id);
                dropped.push(DroppedHook::Grad(hook_fn));
            }
            for (hook_id, hook_fn) in entry.post_accumulate_hooks {
                self.hook_to_tensor.remove(&hook_id);
                dropped.push(DroppedHook::PostAccumulate(hook_fn));
            }
        }
        dropped
    }

    /// Returns the number of active hooks (regular and post-accumulate) registered on `tensor_id`.
    pub fn count(&self, tensor_id: TensorId) -> usize {
        self.entries.get(&tensor_id).map_or(0, |entry| {
            entry.hooks.len() + entry.post_accumulate_hooks.len()
        })
    }

    /// Prunes entries for non-leaf tensors whose `GradNode` has been dropped.
    pub fn gc_dead(&mut self) {
        let dropped = self.gc_dead_take();
        drop(dropped);
    }

    fn gc_dead_take(&mut self) -> Vec<DroppedHook> {
        let dead_ids: Vec<TensorId> = self
            .entries
            .iter()
            .filter_map(|(&tid, entry)| {
                entry
                    .grad_fn_weak
                    .as_ref()
                    .is_some_and(|w| w.strong_count() == 0)
                    .then_some(tid)
            })
            .collect();
        let mut dropped = Vec::new();
        for tid in dead_ids {
            dropped.extend(self.unregister_take(tid));
        }
        dropped
    }
}

impl Default for TensorHookRegistry {
    fn default() -> Self {
        Self::new()
    }
}

static NEXT_HOOK_ID: AtomicU64 = AtomicU64::new(1);
static HOOK_REGISTRY: OnceLock<Mutex<TensorHookRegistry>> = OnceLock::new();

fn global_registry() -> &'static Mutex<TensorHookRegistry> {
    HOOK_REGISTRY.get_or_init(|| Mutex::new(TensorHookRegistry::new()))
}

/// Registers an `Arc`-wrapped [`TensorHookFn`] on `tensor`, validating `tensor.requires_grad()`.
pub fn register_tensor_hook(tensor: &Tensor, hook: TensorHookFn) -> FireResult<HookHandle> {
    let (res, dead) = {
        let mut reg = global_registry().lock().unwrap_or_else(|e| e.into_inner());
        match reg.register_take(tensor, hook) {
            Ok((handle, dead)) => (Ok(handle), dead),
            Err(e) => (Err(e), Vec::new()),
        }
    };
    drop(dead);
    res
}

/// Registers an `Arc`-wrapped [`PostAccumulateGradHookFn`] on leaf `tensor`, validating
/// `tensor.requires_grad()` and `tensor.is_leaf()`.
pub fn register_post_accumulate_grad_hook(
    tensor: &Tensor,
    hook: PostAccumulateGradHookFn,
) -> FireResult<HookHandle> {
    let (res, dead) = {
        let mut reg = global_registry().lock().unwrap_or_else(|e| e.into_inner());
        match reg.register_post_accumulate_take(tensor, hook) {
            Ok((handle, dead)) => (Ok(handle), dead),
            Err(e) => (Err(e), Vec::new()),
        }
    };
    drop(dead);
    res
}

/// Removes a registered tensor hook by its global `hook_id`. Returns `true` if removed.
pub fn remove_hook(hook_id: u64) -> bool {
    let (removed, dropped) = {
        let Some(lock) = HOOK_REGISTRY.get() else {
            return false;
        };
        let mut reg = lock.lock().unwrap_or_else(|e| e.into_inner());
        reg.remove_by_id_take(hook_id)
    };
    drop(dropped);
    removed
}

/// Removes all hooks registered for `tensor_id`.
pub fn unregister_tensor_hooks(tensor_id: TensorId) {
    let dropped = {
        let Some(lock) = HOOK_REGISTRY.get() else {
            return;
        };
        let mut reg = lock.lock().unwrap_or_else(|e| e.into_inner());
        reg.unregister_take(tensor_id)
    };
    drop(dropped);
}

/// Returns the number of active hooks registered for `tensor_id`.
pub fn tensor_hook_count(tensor_id: TensorId) -> usize {
    let Some(lock) = HOOK_REGISTRY.get() else {
        return 0;
    };
    let reg = lock.lock().unwrap_or_else(|e| e.into_inner());
    reg.count(tensor_id)
}

/// Runs all active hooks registered for `tensor_id` in registration order without holding the
/// registry lock during user callback execution (preventing deadlocks on re-entrant `remove()`
/// or nested autograd calls).
pub(crate) fn run_tensor_hooks(tensor_id: TensorId, mut grad: Tensor) -> FireResult<Tensor> {
    let hooks: Vec<(u64, TensorHookFn)> = {
        let Some(lock) = HOOK_REGISTRY.get() else {
            return Ok(grad);
        };
        let reg = lock.lock().unwrap_or_else(|e| e.into_inner());
        match reg.entries.get(&tensor_id) {
            Some(entry) if !entry.hooks.is_empty() => entry.hooks.clone(),
            _ => return Ok(grad),
        }
    };

    for (idx, (hook_id, hook)) in hooks.into_iter().enumerate() {
        if idx > 0 {
            let still_active = HOOK_REGISTRY.get().is_some_and(|lock| {
                let reg = lock.lock().unwrap_or_else(|e| e.into_inner());
                reg.hook_to_tensor.contains_key(&hook_id)
            });
            if !still_active {
                continue;
            }
        }
        if let Some(new_grad) = hook(&grad)? {
            if new_grad.shape() != grad.shape() {
                return Err(FireError::ShapeMismatch(format!(
                    "Tensor hook returned gradient with shape {}, expected {}",
                    new_grad.shape(),
                    grad.shape()
                )));
            }
            if new_grad.dtype() != grad.dtype() {
                return Err(FireError::DTypeMismatch(format!(
                    "Tensor hook returned gradient with dtype {}, expected {}",
                    new_grad.dtype(),
                    grad.dtype()
                )));
            }
            if new_grad.device() != grad.device() {
                return Err(FireError::DeviceMismatch(format!(
                    "Tensor hook returned gradient on device {}, expected {}",
                    new_grad.device(),
                    grad.device()
                )));
            }
            grad = new_grad;
        }
    }

    Ok(grad)
}

/// Runs all active post-accumulate grad hooks registered on `leaf` in registration order without
/// holding the registry lock during callback execution (preventing deadlocks on re-entrant
/// `remove()`, `leaf.grad()` inspection/mutation, or nested autograd calls).
pub(crate) fn run_post_accumulate_grad_hooks(leaf: &Tensor) -> FireResult<()> {
    let tensor_id = leaf.id();
    let hooks: Vec<(u64, PostAccumulateGradHookFn)> = {
        let Some(lock) = HOOK_REGISTRY.get() else {
            return Ok(());
        };
        let reg = lock.lock().unwrap_or_else(|e| e.into_inner());
        match reg.entries.get(&tensor_id) {
            Some(entry) if !entry.post_accumulate_hooks.is_empty() => {
                entry.post_accumulate_hooks.clone()
            }
            _ => return Ok(()),
        }
    };

    for (idx, (hook_id, hook)) in hooks.into_iter().enumerate() {
        if idx > 0 {
            let still_active = HOOK_REGISTRY.get().is_some_and(|lock| {
                let reg = lock.lock().unwrap_or_else(|e| e.into_inner());
                reg.hook_to_tensor.contains_key(&hook_id)
            });
            if !still_active {
                continue;
            }
        }
        hook(leaf)?;
    }

    Ok(())
}

impl Tensor {
    /// Registers a backward gradient hook on this tensor (matching PyTorch `Tensor.register_hook`).
    ///
    /// Returns `FireError::InvalidArgument` if `!self.requires_grad()`. Hooks execute in
    /// registration order when this tensor's complete gradient is ready during `backward()` or
    /// `autograd::grad_ext()`.
    pub fn register_hook<F>(&self, hook: F) -> FireResult<HookHandle>
    where
        F: Fn(&Tensor) -> FireResult<Option<Tensor>> + Send + Sync + 'static,
    {
        register_tensor_hook(self, Arc::new(hook))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use fire_types::{DType, Device, FireError, FireResult};

    use super::*;
    use crate::autograd::grad_ext;

    #[test]
    fn register_hook_rejects_non_grad_tensor() -> FireResult<()> {
        let x = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?;
        let err = x
            .register_hook(|g| Ok(Some(g.clone())))
            .expect_err("expected InvalidArgument for requires_grad=false");
        assert!(matches!(err, FireError::InvalidArgument(_)));
        Ok(())
    }

    #[test]
    fn leaf_hook_order_removal_and_multi_use_runs_once() -> FireResult<()> {
        // Matches PyTorch baseline `hp_autograd_tensor_hook` (seed=454, scale=1.5, hook_scale=0.25).
        let x =
            Tensor::deterministic_sin(&[2, 3], 454.0, 1.0, Device::Cpu)?.with_requires_grad(true);
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_ref = Arc::clone(&calls);

        // Dropping handle leaves hook registered (matching PyTorch RemovableHandle).
        let _h1 = x.register_hook(move |g| {
            calls_ref.fetch_add(1, Ordering::SeqCst);
            let s = Tensor::full(&[1], 0.25, g.device())?;
            Ok(Some(g.mul(&s)?))
        })?;
        let h2 = x.register_hook(|g| {
            let add = Tensor::full(&[1], 10.0, g.device())?;
            Ok(Some(g.add(&add)?))
        })?;
        // Inspect-only hook returning None leaves gradient intact.
        let _h3 = x.register_hook(|_g| Ok(None))?;

        h2.remove();
        h2.remove(); // idempotent

        let scale = Tensor::full(&[1], 1.5, Device::Cpu)?;
        let loss = x.mul(&x)?.mul(&scale)?.sum_dims(&[], false)?;
        loss.backward()?;

        // `x` appears twice in `x * x`, yet hook must run exactly once on the summed gradient!
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        let gx = x.grad().expect("missing grad").to_f32_vec()?;
        let expected = [-0.725f32, -0.745, -0.665, -0.495, -0.258, 0.014];
        for (got, exp) in gx.iter().zip(&expected) {
            assert!(
                (got - exp).abs() < 2e-3,
                "tensor_hook mismatch: got {got}, expected {exp} (all={gx:?})"
            );
        }

        unregister_tensor_hooks(x.id());
        assert_eq!(tensor_hook_count(x.id()), 0);
        Ok(())
    }

    #[test]
    fn multiple_hooks_execute_in_registration_order_and_reentrant_remove_is_safe() -> FireResult<()>
    {
        let x = Tensor::from_f32(&[3.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let log = Arc::new(Mutex::new(Vec::<usize>::new()));

        let log1 = Arc::clone(&log);
        let h1 = x.register_hook(move |g| {
            log1.lock().unwrap().push(1);
            let two = Tensor::full(&[1], 2.0, g.device())?;
            Ok(Some(g.mul(&two)?))
        })?;

        let log2 = Arc::clone(&log);
        let h2 = x.register_hook(move |g| {
            log2.lock().unwrap().push(2);
            let five = Tensor::full(&[1], 5.0, g.device())?;
            Ok(Some(g.add(&five)?))
        })?;

        // y = x^2 => raw grad = 2*x = 6.0 -> hook1: 12.0 -> hook2: 17.0
        let y = x.mul(&x)?.sum_dims(&[], false)?;
        y.backward()?;
        assert_eq!(*log.lock().unwrap(), vec![1, 2]);
        let g = x.grad().expect("grad").to_f32_vec()?;
        assert!((g[0] - 17.0).abs() < 1e-6, "got {g:?}");

        h1.remove();
        h2.remove();

        // Re-entrant removal: hook A removes hook B while backward is running.
        let x2 = Tensor::from_f32(&[4.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let h_b_slot: Arc<Mutex<Option<HookHandle>>> = Arc::new(Mutex::new(None));
        let h_b_ref = Arc::clone(&h_b_slot);
        let _h_a = x2.register_hook(move |g| {
            if let Some(hb) = *h_b_ref.lock().unwrap() {
                hb.remove();
            }
            let three = Tensor::full(&[1], 3.0, g.device())?;
            Ok(Some(g.mul(&three)?))
        })?;
        let h_b = x2.register_hook(|g| {
            let hundred = Tensor::full(&[1], 100.0, g.device())?;
            Ok(Some(g.add(&hundred)?))
        })?;
        *h_b_slot.lock().unwrap() = Some(h_b);

        let y2 = x2.sum_dims(&[], false)?;
        y2.backward()?;
        // Hook B was removed by Hook A before running, so grad is 1.0 * 3.0 = 3.0 (not 103.0).
        let g2 = x2.grad().expect("grad").to_f32_vec()?;
        assert!((g2[0] - 3.0).abs() < 1e-6, "got {g2:?}");

        unregister_tensor_hooks(x2.id());
        Ok(())
    }

    #[test]
    fn intermediate_tensor_hook_modifies_upstream_gradient_and_validates_meta() -> FireResult<()> {
        let x = Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let mid = x.mul(&x)?; // d(mid)/dx = 2x
        let mid_id = mid.id();
        let _hm = mid.register_hook(|g| {
            let ten = Tensor::full(&[1], 10.0, g.device())?;
            Ok(Some(g.mul(&ten)?))
        })?;
        let y = mid.sum_dims(&[], false)?;
        let grads = grad_ext(&[y], &[x], None, false, false, false)?;
        let gx = grads[0].as_ref().expect("gx").to_f32_vec()?;
        // Expected: 10 * 2 * x = [40.0, -60.0]
        assert!((gx[0] - 40.0).abs() < 1e-5);
        assert!((gx[1] - (-60.0)).abs() < 1e-5);

        // Dropping `mid` allows weak GC to prune its hook entry cleanly.
        drop(mid);
        {
            let mut reg = global_registry().lock().unwrap_or_else(|e| e.into_inner());
            reg.gc_dead();
            assert_eq!(reg.count(mid_id), 0);
        }

        // Shape mismatch validation
        let xs = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let _hs = xs.register_hook(|_| Tensor::ones(&[3], DType::F32, Device::Cpu).map(Some))?;
        let err = xs
            .sum_dims(&[], false)?
            .backward()
            .expect_err("expected ShapeMismatch");
        assert!(matches!(err, FireError::ShapeMismatch(_)));
        unregister_tensor_hooks(xs.id());

        // Dtype mismatch validation
        let xd = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let _hd = xd.register_hook(|_| Tensor::ones(&[2], DType::F64, Device::Cpu).map(Some))?;
        let err = xd
            .sum_dims(&[], false)?
            .backward()
            .expect_err("expected DTypeMismatch");
        assert!(matches!(err, FireError::DTypeMismatch(_)));
        unregister_tensor_hooks(xd.id());
        Ok(())
    }

    #[test]
    fn leaf_and_non_leaf_hooks_auto_cleanup_on_drop_without_deadlock() -> FireResult<()> {
        // 1. Leaf tensor hook is deterministically reclaimed immediately on drop.
        let leaf_id;
        {
            let leaf = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
            leaf_id = leaf.id();
            let _h = leaf.register_hook(|g| Ok(Some(g.clone())))?;
            assert_eq!(tensor_hook_count(leaf_id), 1);
        }
        assert_eq!(
            tensor_hook_count(leaf_id),
            0,
            "leaf hook entry leaked after leaf tensor dropped"
        );

        // 2. Non-leaf tensor hook is deterministically reclaimed immediately on drop (no GC needed).
        let mid_id;
        {
            let x = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
            let mid = x.mul(&x)?;
            mid_id = mid.id();
            let _h = mid.register_hook(|g| Ok(Some(g.clone())))?;
            assert_eq!(tensor_hook_count(mid_id), 1);
        }
        assert_eq!(
            tensor_hook_count(mid_id),
            0,
            "non-leaf hook entry leaked after tensor dropped"
        );

        // 3. Re-entrant drop: hook on `t1` owns hooked `t2`; dropping `t1` drops `t2` outside the lock.
        let t1_id;
        let t2_id;
        {
            let t2 = Tensor::from_f32(&[3.0], &[1], Device::Cpu)?.with_requires_grad(true);
            t2_id = t2.id();
            let _h2 = t2.register_hook(|g| Ok(Some(g.clone())))?;
            let t1 = Tensor::from_f32(&[4.0], &[1], Device::Cpu)?.with_requires_grad(true);
            t1_id = t1.id();
            let _h1 = t1.register_hook(move |g| {
                let _captured = &t2;
                Ok(Some(g.clone()))
            })?;
            assert_eq!(tensor_hook_count(t1_id), 1);
            assert_eq!(tensor_hook_count(t2_id), 1);
        }
        assert_eq!(tensor_hook_count(t1_id), 0);
        assert_eq!(tensor_hook_count(t2_id), 0);
        Ok(())
    }

    #[test]
    fn post_accumulate_grad_hook_validation_order_removal_and_drop() -> FireResult<()> {
        // 1. Rejects non-grad and non-leaf tensors with InvalidArgument.
        let no_req = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?;
        let err_no_req = no_req
            .register_post_accumulate_grad_hook(Arc::new(|_| Ok(())))
            .expect_err("requires_grad=false must fail");
        assert!(matches!(err_no_req, FireError::InvalidArgument(_)));

        let leaf = Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let non_leaf = leaf.mul(&leaf)?;
        let err_non_leaf = non_leaf
            .register_post_accumulate_grad_hook(Arc::new(|_| Ok(())))
            .expect_err("non-leaf must fail");
        assert!(matches!(err_non_leaf, FireError::InvalidArgument(_)));

        // 2. Runs after .grad is populated in registration order, sees hook-modified grad,
        //    supports re-entrant removal, and does NOT fire during autograd::grad.
        type HookLog = Arc<Mutex<Vec<(usize, Vec<f32>)>>>;
        let log: HookLog = Arc::new(Mutex::new(Vec::new()));
        let handle_b_slot: Arc<Mutex<Option<HookHandle>>> = Arc::new(Mutex::new(None));

        let _h_grad = leaf.register_hook(|g| {
            let two = Tensor::full(&[1], 2.0, g.device())?;
            Ok(Some(g.mul(&two)?))
        })?;

        let log1 = Arc::clone(&log);
        let hb_ref = Arc::clone(&handle_b_slot);
        let h_a = leaf.register_post_accumulate_grad_hook(Arc::new(move |p| {
            let gv = p.grad().expect("grad must be set").to_f32_vec()?;
            log1.lock().unwrap().push((1, gv));
            if let Some(hb) = *hb_ref.lock().unwrap() {
                hb.remove();
            }
            Ok(())
        }))?;
        let log2 = Arc::clone(&log);
        let h_b = leaf.register_post_accumulate_grad_hook(Arc::new(move |p| {
            let gv = p.grad().expect("grad must be set").to_f32_vec()?;
            log2.lock().unwrap().push((2, gv));
            Ok(())
        }))?;
        *handle_b_slot.lock().unwrap() = Some(h_b);

        let y = leaf.mul(&leaf)?.sum_dims(&[], false)?;
        // autograd::grad does NOT invoke post-accumulate hooks.
        let _ = grad_ext(
            std::slice::from_ref(&y),
            std::slice::from_ref(&leaf),
            None,
            true,
            false,
            false,
        )?;
        assert!(log.lock().unwrap().is_empty());

        // backward() runs regular hook (2 * 2*x = 4*x = [8, -12]), sets .grad, then runs h_a (which removes h_b).
        y.backward()?;
        let events = log.lock().unwrap().clone();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].0, 1);
        assert!((events[0].1[0] - 8.0).abs() < 1e-5);
        assert!((events[0].1[1] - (-12.0)).abs() < 1e-5);

        h_a.remove();
        unregister_tensor_hooks(leaf.id());
        assert_eq!(tensor_hook_count(leaf.id()), 0);

        // 3. Auto-cleanup on leaf drop (including captured hooked tensor without deadlock).
        let outer_id;
        let inner_id;
        {
            let inner = Tensor::from_f32(&[1.0], &[1], Device::Cpu)?.with_requires_grad(true);
            inner_id = inner.id();
            let _hi = inner.register_post_accumulate_grad_hook(Arc::new(|_| Ok(())))?;
            let outer = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
            outer_id = outer.id();
            let _ho = outer.register_post_accumulate_grad_hook(Arc::new(move |_| {
                let _cap = &inner;
                Ok(())
            }))?;
            assert_eq!(tensor_hook_count(outer_id), 1);
            assert_eq!(tensor_hook_count(inner_id), 1);
        }
        assert_eq!(tensor_hook_count(outer_id), 0);
        assert_eq!(tensor_hook_count(inner_id), 0);
        Ok(())
    }
}
