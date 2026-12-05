//! Reverse-mode automatic differentiation engine, version-checked saved tensors, and grad-mode guards.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};

use fire_types::{FireError, FireResult, Shape};

use crate::tensor::Tensor;

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Returns `true` if autograd graph recording is enabled on the current thread.
#[inline]
pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(Cell::get)
}

/// RAII guard that temporarily disables autograd recording and restores the prior state on drop.
pub struct NoGradGuard {
    prev: bool,
}

impl NoGradGuard {
    /// Disables gradient tracking until this guard is dropped.
    pub fn new() -> Self {
        let prev = GRAD_ENABLED.with(|flag| {
            let old = flag.get();
            flag.set(false);
            old
        });
        Self { prev }
    }
}

impl Default for NoGradGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for NoGradGuard {
    fn drop(&mut self) {
        GRAD_ENABLED.with(|flag| flag.set(self.prev));
    }
}

/// Runs `f` with autograd recording disabled on the current thread.
pub fn no_grad<F, R>(f: F) -> R
where
    F: FnOnce() -> R,
{
    let _guard = NoGradGuard::new();
    f()
}

/// Internal RAII guard that sets grad mode to an explicit value (used by checkpoint recomputation).
struct GradModeGuard {
    prev: bool,
}

impl GradModeGuard {
    fn set(enabled: bool) -> Self {
        let prev = GRAD_ENABLED.with(|flag| {
            let old = flag.get();
            flag.set(enabled);
            old
        });
        Self { prev }
    }
}

impl Drop for GradModeGuard {
    fn drop(&mut self) {
        GRAD_ENABLED.with(|flag| flag.set(self.prev));
    }
}

/// Runs `f` with gradient tracking explicitly set to `enabled` on the current thread.
pub(crate) fn with_grad_enabled<F, R>(enabled: bool, f: F) -> R
where
    F: FnOnce() -> R,
{
    let _guard = GradModeGuard::set(enabled);
    f()
}

/// Tensor snapshot captured during the forward pass with its storage version counter.
///
/// Checking before backward detects any in-place mutation on the tensor or any aliased view.
#[derive(Clone)]
pub struct SavedTensor {
    tensor: Tensor,
    saved_version: usize,
}

impl SavedTensor {
    /// Captures a detached handle to `tensor` along with its current `storage_version()`.
    pub fn save(tensor: &Tensor) -> Self {
        Self {
            tensor: tensor.detach(),
            saved_version: tensor.storage_version(),
        }
    }

    /// Validates that the underlying storage has not been mutated in place since saving.
    pub fn check_and_get(&self) -> FireResult<&Tensor> {
        let current = self.tensor.storage_version();
        if current != self.saved_version {
            return Err(FireError::VersionMismatch(format!(
                "Tensor saved for backward was modified in place (saved version {}, current version {})",
                self.saved_version, current
            )));
        }
        Ok(&self.tensor)
    }
}

/// Node in the dynamic reverse-mode autograd graph representing one differentiable operation.
pub trait GradNode: Send + Sync {
    /// Returns the upstream input tensors connected to this operation.
    fn inputs(&self) -> Vec<Tensor>;

    /// Computes vector-Jacobian products for each input returned by [`Self::inputs`].
    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>>;
}

/// Reduces a broadcasted gradient tensor back to `target_shape` by summing extra leading
/// dimensions and size-1 broadcasted dimensions.
pub fn reduce_grad_to_shape(grad: &Tensor, target_shape: &Shape) -> FireResult<Tensor> {
    if grad.shape() == target_shape {
        return Ok(grad.clone());
    }
    let target_dims = target_shape.dims();
    if grad.rank() < target_dims.len() {
        return Err(FireError::ShapeMismatch(format!(
            "Cannot reduce gradient shape {} to higher-rank target {}",
            grad.shape(),
            target_shape
        )));
    }

    let mut cur = grad.clone();
    while cur.rank() > target_dims.len() {
        cur = cur.sum_dim(0, false)?;
    }

    for (dim, &target_size) in target_dims.iter().enumerate() {
        let cur_size = cur.dims()[dim];
        if target_size == 1 && cur_size != 1 {
            cur = cur.sum_dim(dim as isize, true)?;
        } else if target_size != cur_size {
            return Err(FireError::ShapeMismatch(format!(
                "Cannot reduce gradient shape {} to target {}",
                grad.shape(),
                target_shape
            )));
        }
    }

    Ok(cur)
}

/// Builds a post-order topological sort of all `requires_grad` ancestors reachable from `root`.
fn build_topo_order(root: &Tensor) -> Vec<Tensor> {
    let mut visited: HashSet<u64> = HashSet::new();
    let mut order: Vec<Tensor> = Vec::new();
    let mut stack: Vec<(Tensor, bool)> = vec![(root.clone(), false)];

    while let Some((node, expanded)) = stack.pop() {
        if expanded {
            order.push(node);
            continue;
        }
        if !visited.insert(node.id()) {
            continue;
        }
        stack.push((node.clone(), true));
        if let Some(grad_fn) = node.grad_fn() {
            for inp in grad_fn.inputs() {
                if inp.requires_grad() && !visited.contains(&inp.id()) {
                    stack.push((inp, false));
                }
            }
        }
    }

    order
}

/// Accumulates a gradient into a leaf tensor's `.grad` slot.
fn accumulate_leaf_grad(leaf: &Tensor, grad: Tensor) -> FireResult<()> {
    let next = match leaf.grad() {
        Some(prev) => prev.add(&grad)?,
        None => grad,
    };
    leaf.set_grad(Some(next));
    Ok(())
}

impl Tensor {
    /// Runs reverse-mode automatic differentiation from a scalar (`numel() == 1`) float tensor.
    pub fn backward(&self) -> FireResult<()> {
        if self.numel() != 1 {
            return Err(FireError::InvalidArgument(format!(
                "backward() requires a scalar (1-element) tensor, got shape {}",
                self.shape()
            )));
        }
        if !self.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "backward() requires a floating-point tensor, got {}",
                self.dtype()
            )));
        }
        let seed = Tensor::ones(self.dims(), self.dtype(), self.device())?;
        self.backward_with_grad(seed)
    }

    /// Runs reverse-mode automatic differentiation seeded with an explicit `grad_out` tensor.
    ///
    /// Intermediate gradient buffers are popped and dropped immediately after each node's
    /// backward pass finishes to minimize peak memory footprint.
    pub(crate) fn backward_with_grad(&self, grad_out: Tensor) -> FireResult<()> {
        if !self.requires_grad() {
            return Err(FireError::InvalidArgument(
                "Cannot call backward() on a tensor that does not require grad".into(),
            ));
        }
        if grad_out.shape() != self.shape() {
            return Err(FireError::ShapeMismatch(format!(
                "Seed gradient shape {} does not match tensor shape {}",
                grad_out.shape(),
                self.shape()
            )));
        }

        let topo = build_topo_order(self);
        let mut grads: HashMap<u64, Tensor> = HashMap::new();
        grads.insert(self.id(), grad_out);

        no_grad(|| -> FireResult<()> {
            for tensor in topo.into_iter().rev() {
                let Some(grad_output) = grads.remove(&tensor.id()) else {
                    continue;
                };

                if let Some(grad_fn) = tensor.grad_fn() {
                    let inputs = grad_fn.inputs();
                    let input_grads = grad_fn.backward(&grad_output)?;
                    // Eagerly release this node's incoming gradient buffer.
                    drop(grad_output);

                    if inputs.len() != input_grads.len() {
                        return Err(FireError::BackendError(format!(
                            "GradNode returned {} gradients for {} inputs",
                            input_grads.len(),
                            inputs.len()
                        )));
                    }

                    for (inp, maybe_g) in inputs.into_iter().zip(input_grads) {
                        let Some(g) = maybe_g else {
                            continue;
                        };
                        if !inp.requires_grad() {
                            continue;
                        }
                        if inp.is_leaf() {
                            accumulate_leaf_grad(&inp, g)?;
                        } else {
                            let inp_id = inp.id();
                            let next = match grads.remove(&inp_id) {
                                Some(existing) => existing.add(&g)?,
                                None => g,
                            };
                            grads.insert(inp_id, next);
                        }
                    }
                } else if tensor.requires_grad() {
                    accumulate_leaf_grad(&tensor, grad_output)?;
                }
            }
            Ok(())
        })
    }
}
