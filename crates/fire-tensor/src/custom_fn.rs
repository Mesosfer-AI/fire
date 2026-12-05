//! Custom differentiable autograd function backend (`CustomFunctionCtx`,
//! `ExternalCustomGradNode`, `apply_custom_function`, `apply_custom_function_multi`,
//! `apply_custom_function_multi_output`).

use std::sync::{Arc, Weak};

use fire_types::{FireError, FireResult};

use crate::autograd::{
    is_grad_enabled, next_multi_output_group_id, GradNode, SavedSlot, SavedTensor, StripGradOwner,
};
use crate::tensor::Tensor;

/// Callback invoked during backward of a single-output custom autograd function.
///
/// Receives `(saved_tensors, grad_output)` and returns one optional gradient tensor per forward
/// input (in input order). Any opaque closure state captured inside the callback is dropped
/// automatically when `ExternalCustomGradNode` releases variables or is dropped.
pub type CustomBackwardCallback =
    Arc<dyn Fn(&[Tensor], &Tensor) -> FireResult<Vec<Option<Tensor>>> + Send + Sync>;

/// Callback invoked once during backward of a multi-output custom autograd function.
///
/// Receives `(saved_tensors, grad_outputs)` where `grad_outputs` has one `Option<Tensor>` per
/// forward output (`None` for unused or non-differentiable outputs — never fabricated zeros),
/// and returns one optional gradient tensor per forward input (in input order).
pub type CustomMultiOutputBackwardCallback =
    Arc<dyn Fn(&[Tensor], &[Option<Tensor>]) -> FireResult<Vec<Option<Tensor>>> + Send + Sync>;

impl StripGradOwner for CustomFunctionCtx {
    #[inline]
    fn strip_grad_owner(self) -> Self {
        self
    }
}

impl StripGradOwner for CustomBackwardCallback {
    #[inline]
    fn strip_grad_owner(self) -> Self {
        self
    }
}

impl StripGradOwner for CustomMultiOutputBackwardCallback {
    #[inline]
    fn strip_grad_owner(self) -> Self {
        self
    }
}

/// Forward/backward context for custom autograd functions, storing version-checked
/// [`SavedTensor`] snapshots (matching PyTorch `FunctionCtx`).
#[derive(Clone, Default)]
pub struct CustomFunctionCtx {
    saved: Vec<SavedTensor>,
}

impl CustomFunctionCtx {
    /// Creates an empty custom function context.
    pub fn new() -> Self {
        Self { saved: Vec::new() }
    }

    /// Saves `tensors` for backward with storage-version tracking (replacing any previously saved
    /// tensors, matching PyTorch `ctx.save_for_backward`).
    ///
    /// Rejects inference tensors via [`SavedTensor::save`].
    pub fn save_for_backward(&mut self, tensors: &[Tensor]) -> FireResult<()> {
        let mut snapshots = Vec::with_capacity(tensors.len());
        for t in tensors {
            snapshots.push(SavedTensor::save(t)?);
        }
        self.saved = snapshots;
        Ok(())
    }

    /// Validates storage versions of all saved tensors and returns them.
    ///
    /// When gradient tracking is enabled (`create_graph = true`), returned tensors preserve their
    /// autograd graph so higher-order derivatives flow through saved activations.
    pub fn saved_tensors(&self) -> FireResult<Vec<Tensor>> {
        let mut out = Vec::with_capacity(self.saved.len());
        for s in &self.saved {
            out.push(s.unpack()?);
        }
        Ok(out)
    }

    /// Returns the number of tensors currently saved in this context.
    #[inline]
    pub fn len(&self) -> usize {
        self.saved.len()
    }

    /// Returns `true` if no tensors have been saved in this context.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.saved.is_empty()
    }

    /// Clears saved tensors to release underlying storage references early.
    pub fn clear(&mut self) {
        self.saved.clear();
    }
}

/// [`GradNode`] backing pure-Rust and FFI/Python custom autograd functions (`fire.autograd.Function`).
///
/// Holds forward inputs, a version-checked [`CustomFunctionCtx`], and a [`CustomBackwardCallback`]
/// inside releasable [`SavedSlot`]s so both saved activations and any opaque callback state are
/// freed immediately on `release_variables()` (`retain_graph = false`) or on [`Drop`] even if
/// `backward()` is never invoked.
pub struct ExternalCustomGradNode {
    state: SavedSlot<(Vec<Tensor>, CustomFunctionCtx)>,
    backward_cb: SavedSlot<CustomBackwardCallback>,
}

impl ExternalCustomGradNode {
    /// Constructs a new custom autograd graph node.
    pub fn new(
        inputs: Vec<Tensor>,
        ctx: CustomFunctionCtx,
        backward: CustomBackwardCallback,
    ) -> Self {
        Self {
            state: SavedSlot::new((inputs, ctx)),
            backward_cb: SavedSlot::new(backward),
        }
    }
}

impl Drop for ExternalCustomGradNode {
    fn drop(&mut self) {
        self.state.release();
        self.backward_cb.release();
    }
}

fn validate_custom_grads(inputs: &[Tensor], grads: &[Option<Tensor>]) -> FireResult<()> {
    if grads.len() != inputs.len() {
        return Err(FireError::InvalidArgument(format!(
            "Custom autograd function backward returned {} gradients for {} inputs",
            grads.len(),
            inputs.len()
        )));
    }

    for (i, (inp, maybe_g)) in inputs.iter().zip(grads.iter()).enumerate() {
        if !inp.requires_grad() {
            continue;
        }
        if let Some(g) = maybe_g {
            if g.shape() != inp.shape() {
                return Err(FireError::ShapeMismatch(format!(
                    "Custom autograd function backward grad[{i}] shape {} does not match input shape {}",
                    g.shape(),
                    inp.shape()
                )));
            }
            if g.dtype() != inp.dtype() {
                return Err(FireError::DTypeMismatch(format!(
                    "Custom autograd function backward grad[{i}] dtype {} does not match input dtype {}",
                    g.dtype(),
                    inp.dtype()
                )));
            }
            if g.device() != inp.device() {
                return Err(FireError::DeviceMismatch(format!(
                    "Custom autograd function backward grad[{i}] device {} does not match input device {}",
                    g.device(),
                    inp.device()
                )));
            }
        }
    }

    Ok(())
}

impl GradNode for ExternalCustomGradNode {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inputs, _)| inputs.clone())
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (inputs, ctx) = self.state.get()?;
        let cb = self.backward_cb.get()?;
        let saved = ctx.saved_tensors()?;
        let grads = cb(&saved, grad_output)?;
        validate_custom_grads(&inputs, &grads)?;
        Ok(grads)
    }

    fn release_variables(&self) {
        self.state.release();
        self.backward_cb.release();
    }
}

struct MultiOutputCustomState {
    state: SavedSlot<(Vec<Tensor>, CustomFunctionCtx)>,
    backward_cb: SavedSlot<CustomMultiOutputBackwardCallback>,
    liveness: Arc<()>,
}

impl MultiOutputCustomState {
    fn release_variables(&self) {
        self.state.release();
        self.backward_cb.release();
    }
}

impl Drop for MultiOutputCustomState {
    fn drop(&mut self) {
        self.release_variables();
    }
}

struct MultiOutputProxyNode {
    shared: Arc<MultiOutputCustomState>,
    group_id: u64,
    out_idx: usize,
    total_outs: usize,
}

impl GradNode for MultiOutputProxyNode {
    fn inputs(&self) -> Vec<Tensor> {
        self.shared
            .state
            .with_ref(|(inputs, _)| inputs.clone())
            .unwrap_or_default()
    }

    fn multi_output_info(&self) -> Option<(u64, usize, usize)> {
        Some((self.group_id, self.out_idx, self.total_outs))
    }

    fn multi_output_liveness(&self) -> Option<Weak<()>> {
        Some(Arc::downgrade(&self.shared.liveness))
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let mut slots = vec![None; self.total_outs];
        slots[self.out_idx] = Some(grad_output.clone());
        self.backward_multi(&slots)
    }

    fn backward_multi(&self, grad_outputs: &[Option<Tensor>]) -> FireResult<Vec<Option<Tensor>>> {
        let (inputs, ctx) = self.shared.state.get()?;
        let cb = self.shared.backward_cb.get()?;
        let saved = ctx.saved_tensors()?;
        let grads = cb(&saved, grad_outputs)?;
        validate_custom_grads(&inputs, &grads)?;
        Ok(grads)
    }

    fn release_variables(&self) {
        self.shared.release_variables();
    }
}

/// Attaches a multi-input custom autograd backward callback (`Arc`-erased, ideal for `fire-ffi`
/// and Python `fire.autograd.Function`) to `output_raw`.
///
/// If gradient tracking is disabled, no input requires gradients, or `output_raw` is not
/// floating-point, returns `output_raw` unchanged and immediately drops `backward` (releasing any
/// captured opaque state with zero leaks). Rejects inference `output_raw` tensors when attaching
/// a `GradNode`.
pub fn apply_custom_function_multi(
    inputs: &[Tensor],
    output_raw: Tensor,
    saved: &[Tensor],
    backward: CustomBackwardCallback,
) -> FireResult<Tensor> {
    if !is_grad_enabled()
        || !inputs.iter().any(Tensor::requires_grad)
        || !output_raw.dtype().is_floating_point()
    {
        drop(backward);
        return Ok(output_raw);
    }
    if output_raw.is_inference() {
        drop(backward);
        return Err(FireError::InvalidArgument(
            "Cannot attach a custom autograd function to an inference tensor; call clone_tensor() outside inference_mode first".into(),
        ));
    }

    let mut ctx = CustomFunctionCtx::new();
    ctx.save_for_backward(saved)?;
    let node = ExternalCustomGradNode::new(inputs.to_vec(), ctx, backward);
    Ok(output_raw.attach_grad_fn(Arc::new(node)))
}

/// Attaches a true multi-output custom autograd backward callback to `outputs_raw`.
///
/// Creates one shared [`MultiOutputCustomState`] with a unique `group_id` and attaches a
/// lightweight proxy `GradNode` to each floating-point output so `backward` executes **at most
/// once** per backward pass with real `Option<Tensor>` gradients (`None` for unused or
/// non-differentiable outputs, never fabricated zeros). Rejects inference floating-point outputs
/// when attaching a `GradNode`.
pub fn apply_custom_function_multi_output(
    inputs: &[Tensor],
    outputs_raw: &[Tensor],
    saved: &[Tensor],
    backward: CustomMultiOutputBackwardCallback,
) -> FireResult<Vec<Tensor>> {
    let has_float_output = outputs_raw.iter().any(|o| o.dtype().is_floating_point());
    if !is_grad_enabled() || !inputs.iter().any(Tensor::requires_grad) || !has_float_output {
        drop(backward);
        return Ok(outputs_raw.to_vec());
    }
    for (i, out) in outputs_raw.iter().enumerate() {
        if out.dtype().is_floating_point() && out.is_inference() {
            drop(backward);
            return Err(FireError::InvalidArgument(format!(
                "Cannot attach a custom autograd function to inference output[{i}]; call clone_tensor() outside inference_mode first"
            )));
        }
    }

    let mut ctx = CustomFunctionCtx::new();
    ctx.save_for_backward(saved)?;
    let shared = Arc::new(MultiOutputCustomState {
        state: SavedSlot::new((inputs.to_vec(), ctx)),
        backward_cb: SavedSlot::new(backward),
        liveness: Arc::new(()),
    });
    let group_id = next_multi_output_group_id();
    let total_outs = outputs_raw.len();

    let mut tracked = Vec::with_capacity(total_outs);
    for (out_idx, out) in outputs_raw.iter().enumerate() {
        if out.dtype().is_floating_point() {
            let node = MultiOutputProxyNode {
                shared: Arc::clone(&shared),
                group_id,
                out_idx,
                total_outs,
            };
            tracked.push(out.attach_grad_fn(Arc::new(node)));
        } else {
            tracked.push(out.clone());
        }
    }
    Ok(tracked)
}

/// Attaches a custom Rust backward closure to `output_raw` for one or more `inputs` and `saved`
/// tensors.
///
/// Convenience wrapper around [`apply_custom_function_multi`] for pure-Rust callers and tests.
pub fn apply_custom_function<F>(
    inputs: &[Tensor],
    output_raw: Tensor,
    saved: &[Tensor],
    backward: F,
) -> FireResult<Tensor>
where
    F: Fn(&[Tensor], &Tensor) -> FireResult<Vec<Option<Tensor>>> + Send + Sync + 'static,
{
    apply_custom_function_multi(inputs, output_raw, saved, Arc::new(backward))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    use fire_types::{DType, Device, FireError, FireResult};

    use super::*;
    use crate::autograd::{grad_ext, no_grad};

    struct DropFlag(Arc<AtomicBool>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    fn deterministic_weight(shape: &[usize], dtype: DType, device: Device) -> FireResult<Tensor> {
        let numel: usize = shape.iter().product();
        let vals: Vec<f32> = (0..numel)
            .map(|i| (((i + 1) as f64) * 0.37 + 77.0 * 1.13).sin() as f32)
            .collect();
        Tensor::from_f32(&vals, shape, device)?.to_dtype(dtype)
    }

    #[test]
    fn custom_function_matches_pytorch_baseline() -> FireResult<()> {
        // Matches `hp_autograd_custom_function` (seed=455, scale=1.5, bias=0.25).
        let x =
            Tensor::deterministic_sin(&[2, 3], 455.0, 1.0, Device::Cpu)?.with_requires_grad(true);
        let scale = 1.5f32;
        let bias = 0.25f32;

        let out_raw = no_grad(|| {
            let s = Tensor::full(&[1], scale, Device::Cpu)?;
            let b = Tensor::full(&[1], bias, Device::Cpu)?;
            x.mul(&x)?.mul(&s)?.add(&b)
        })?;

        let out = apply_custom_function(
            std::slice::from_ref(&x),
            out_raw,
            std::slice::from_ref(&x),
            move |saved, grad_out| {
                let two_scale = Tensor::full(&[1], 2.0 * scale, grad_out.device())?;
                let dx = grad_out.mul(&two_scale)?.mul(&saved[0])?;
                Ok(vec![Some(dx)])
            },
        )?;

        let w = deterministic_weight(out.dims(), out.dtype(), out.device())?;
        out.mul(&w)?.sum_dims(&[], false)?.backward()?;

        let vals = out.to_f32_vec()?;
        let gx = x.grad().expect("missing grad_x").to_f32_vec()?;
        let exp_vals = [0.874f32, 0.409, 0.252, 0.487, 0.99, 1.498];
        let exp_gx = [1.068f32, 0.208, 0.018, 0.598, 1.645, 2.61];
        for (got, exp) in vals.iter().zip(&exp_vals) {
            assert!((got - exp).abs() < 2e-3, "val mismatch: {got} vs {exp}");
        }
        for (got, exp) in gx.iter().zip(&exp_gx) {
            assert!((got - exp).abs() < 2e-3, "grad_x mismatch: {got} vs {exp}");
        }
        Ok(())
    }

    #[test]
    fn custom_function_multi_input_and_higher_order_create_graph() -> FireResult<()> {
        let a = Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let b = Tensor::from_f32(&[4.0, 5.0], &[2], Device::Cpu)?.with_requires_grad(true);

        // Custom op: f(a, b) = a^2 * b => df/da = 2*a*b, df/db = a^2
        let raw = no_grad(|| a.mul(&a)?.mul(&b))?;
        let cb: CustomBackwardCallback = Arc::new(|saved, g| {
            let two = Tensor::full(&[1], 2.0, g.device())?;
            let da = g.mul(&two)?.mul(&saved[0])?.mul(&saved[1])?;
            let db = g.mul(&saved[0])?.mul(&saved[0])?;
            Ok(vec![Some(da), Some(db)])
        });
        let y =
            apply_custom_function_multi(&[a.clone(), b.clone()], raw, &[a.clone(), b.clone()], cb)?;
        let loss = y.sum_dims(&[], false)?;

        let g1 = grad_ext(&[loss], &[a.clone(), b.clone()], None, false, true, false)?;
        let da = g1[0].as_ref().expect("da");
        let db = g1[1].as_ref().expect("db");
        assert!(da.requires_grad());
        assert!(db.requires_grad());
        assert_eq!(da.to_f32_vec()?, vec![16.0, -30.0]); // 2*a*b
        assert_eq!(db.to_f32_vec()?, vec![4.0, 9.0]); // a^2

        // Second-order: d/da(sum(da)) = 2*b = [8, 10], d/db(sum(da)) = 2*a = [4, -6]
        let g2 = grad_ext(
            &[da.sum_dims(&[], false)?],
            &[a, b],
            None,
            false,
            false,
            false,
        )?;
        assert_eq!(g2[0].as_ref().expect("d2a").to_f32_vec()?, vec![8.0, 10.0]);
        assert_eq!(g2[1].as_ref().expect("d2b").to_f32_vec()?, vec![4.0, -6.0]);
        Ok(())
    }

    #[test]
    fn custom_function_version_mismatch_and_drop_leaks_zero() -> FireResult<()> {
        // 1. Storage version mismatch detection via SavedTensor
        let x = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let raw = no_grad(|| x.mul(&x))?;
        let y = apply_custom_function(
            std::slice::from_ref(&x),
            raw,
            std::slice::from_ref(&x),
            |saved, g| Ok(vec![Some(g.mul(&saved[0])?)]),
        )?;
        let one = Tensor::ones(&[2], DType::F32, Device::Cpu)?;
        x.add_scaled_(&one, 1.0)?;
        let err = y
            .sum_dims(&[], false)?
            .backward()
            .expect_err("expected VersionMismatch");
        assert!(matches!(err, FireError::VersionMismatch(_)));

        // 2. Callback opaque state drops when backward is NEVER called.
        let dropped_never_bwd = Arc::new(AtomicBool::new(false));
        {
            let x2 = Tensor::from_f32(&[1.0], &[1], Device::Cpu)?.with_requires_grad(true);
            let raw2 = no_grad(|| x2.clone_tensor())?;
            let flag = DropFlag(Arc::clone(&dropped_never_bwd));
            let _out =
                apply_custom_function(std::slice::from_ref(&x2), raw2, &[], move |_saved, g| {
                    let _keep = &flag;
                    Ok(vec![Some(g.clone())])
                })?;
            assert!(!dropped_never_bwd.load(Ordering::SeqCst));
        }
        assert!(
            dropped_never_bwd.load(Ordering::SeqCst),
            "opaque callback state leaked when backward was never called"
        );

        // 3. Callback opaque state drops immediately on retain_graph=false even while `out` lives.
        let dropped_after_bwd = Arc::new(AtomicBool::new(false));
        let x3 = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let raw3 = no_grad(|| x3.clone_tensor())?;
        let flag3 = DropFlag(Arc::clone(&dropped_after_bwd));
        let out3 =
            apply_custom_function(std::slice::from_ref(&x3), raw3, &[], move |_saved, g| {
                let _keep = &flag3;
                Ok(vec![Some(g.clone())])
            })?;
        assert!(!dropped_after_bwd.load(Ordering::SeqCst));
        out3.backward()?;
        assert!(
            dropped_after_bwd.load(Ordering::SeqCst),
            "opaque callback state was not released on retain_graph=false backward"
        );
        // Second backward must error (consumed graph)
        assert!(out3.backward().is_err());

        // 4. Callback opaque state drops immediately when grad is disabled.
        let dropped_no_grad = Arc::new(AtomicBool::new(false));
        let x4 = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let flag4 = DropFlag(Arc::clone(&dropped_no_grad));
        let _out4 = no_grad(|| {
            let raw4 = x4.clone_tensor()?;
            apply_custom_function(std::slice::from_ref(&x4), raw4, &[], move |_saved, g| {
                let _keep = &flag4;
                Ok(vec![Some(g.clone())])
            })
        })?;
        assert!(dropped_no_grad.load(Ordering::SeqCst));
        Ok(())
    }

    #[test]
    fn custom_function_validates_returned_grad_count_and_shape() -> FireResult<()> {
        let x = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let raw = no_grad(|| x.clone_tensor())?;
        let bad_count =
            apply_custom_function(std::slice::from_ref(&x), raw, &[], |_saved, _g| Ok(vec![]))?;
        assert!(matches!(
            bad_count.sum_dims(&[], false)?.backward(),
            Err(FireError::InvalidArgument(_))
        ));

        let raw2 = no_grad(|| x.clone_tensor())?;
        let bad_shape =
            apply_custom_function(std::slice::from_ref(&x), raw2, &[], |_saved, _g| {
                Ok(vec![Some(Tensor::ones(&[3], DType::F32, Device::Cpu)?)])
            })?;
        assert!(matches!(
            bad_shape.sum_dims(&[], false)?.backward(),
            Err(FireError::ShapeMismatch(_))
        ));
        Ok(())
    }

    #[test]
    fn custom_function_rejects_inference_output_raw() -> FireResult<()> {
        use crate::autograd::inference_mode;

        let x = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let inf_out = inference_mode(|| Tensor::ones(&[2], DType::F32, Device::Cpu))?;
        assert!(inf_out.is_inference());

        let dropped_single = Arc::new(AtomicBool::new(false));
        let flag1 = DropFlag(Arc::clone(&dropped_single));
        let err = apply_custom_function(
            std::slice::from_ref(&x),
            inf_out.clone(),
            &[],
            move |_saved, g| {
                let _keep = &flag1;
                Ok(vec![Some(g.clone())])
            },
        )
        .expect_err("expected InvalidArgument for inference output_raw");
        assert!(matches!(err, FireError::InvalidArgument(_)));
        assert!(dropped_single.load(Ordering::SeqCst));

        let dropped_multi = Arc::new(AtomicBool::new(false));
        let flag2 = DropFlag(Arc::clone(&dropped_multi));
        let cb: CustomMultiOutputBackwardCallback = Arc::new(move |_saved, gs| {
            let _keep = &flag2;
            Ok(vec![gs[0].clone()])
        });
        let err_multi =
            apply_custom_function_multi_output(std::slice::from_ref(&x), &[inf_out], &[], cb)
                .expect_err("expected InvalidArgument for inference multi-output");
        assert!(matches!(err_multi, FireError::InvalidArgument(_)));
        assert!(dropped_multi.load(Ordering::SeqCst));
        Ok(())
    }

    #[test]
    fn custom_function_multi_output_runs_once_passes_real_nones_and_supports_create_graph(
    ) -> FireResult<()> {
        use std::sync::atomic::AtomicUsize;

        // 1. Both outputs used: backward runs EXACTLY ONCE with [Some(g0), Some(g1)].
        let x = Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let y0_raw = no_grad(|| x.mul(&x))?; // x^2
        let y1_raw = no_grad(|| {
            let three = Tensor::full(&[1], 3.0, Device::Cpu)?;
            x.mul(&three)
        })?; // 3*x

        let calls = Arc::new(AtomicUsize::new(0));
        let calls_ref = Arc::clone(&calls);
        let dropped = Arc::new(AtomicBool::new(false));
        let flag = DropFlag(Arc::clone(&dropped));

        let cb: CustomMultiOutputBackwardCallback = Arc::new(move |saved, grad_outs| {
            let _keep = &flag;
            calls_ref.fetch_add(1, Ordering::SeqCst);
            assert_eq!(grad_outs.len(), 2);
            let g0 = grad_outs[0].as_ref().expect("expected Some(g0)");
            let g1 = grad_outs[1].as_ref().expect("expected Some(g1)");
            let two = Tensor::full(&[1], 2.0, g0.device())?;
            let three = Tensor::full(&[1], 3.0, g1.device())?;
            let dx = g0.mul(&two)?.mul(&saved[0])?.add(&g1.mul(&three)?)?;
            Ok(vec![Some(dx)])
        });
        let outs = apply_custom_function_multi_output(
            std::slice::from_ref(&x),
            &[y0_raw, y1_raw],
            std::slice::from_ref(&x),
            cb,
        )?;
        assert_eq!(outs.len(), 2);
        // loss = sum(2*y0 + 5*y1) => dloss/dx = 2*(2x) + 5*3 = 4x + 15 = [23, 3]
        let two = Tensor::full(&[1], 2.0, Device::Cpu)?;
        let five = Tensor::full(&[1], 5.0, Device::Cpu)?;
        let loss = outs[0]
            .mul(&two)?
            .add(&outs[1].mul(&five)?)?
            .sum_dims(&[], false)?;
        loss.backward()?;
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "multi-output backward must execute exactly once"
        );
        assert!(
            dropped.load(Ordering::SeqCst),
            "opaque callback state must release on retain_graph=false"
        );
        let gx = x.grad().expect("gx").to_f32_vec()?;
        assert!((gx[0] - 23.0).abs() < 1e-5, "got {gx:?}");
        assert!((gx[1] - 3.0).abs() < 1e-5, "got {gx:?}");

        // 2. Only first output used (plus an I32 non-differentiable 3rd output):
        //    unused/non-diff outputs receive real `None` (never fabricated zeros).
        let x2 = Tensor::from_f32(&[4.0, -5.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let r0 = no_grad(|| x2.mul(&x2))?;
        let r1 = no_grad(|| x2.clone_tensor())?;
        let r2_int = Tensor::from_i32(&[1, 2], &[2], Device::Cpu)?;
        let calls2 = Arc::new(AtomicUsize::new(0));
        let calls2_ref = Arc::clone(&calls2);
        let cb2: CustomMultiOutputBackwardCallback = Arc::new(move |saved, grad_outs| {
            calls2_ref.fetch_add(1, Ordering::SeqCst);
            assert_eq!(grad_outs.len(), 3);
            assert!(grad_outs[0].is_some());
            assert!(grad_outs[1].is_none(), "unused output must receive None");
            assert!(grad_outs[2].is_none(), "non-float output must receive None");
            let g0 = grad_outs[0].as_ref().expect("g0");
            let two = Tensor::full(&[1], 2.0, g0.device())?;
            Ok(vec![Some(g0.mul(&two)?.mul(&saved[0])?)])
        });
        let outs2 = apply_custom_function_multi_output(
            std::slice::from_ref(&x2),
            &[r0, r1, r2_int],
            std::slice::from_ref(&x2),
            cb2,
        )?;
        assert!(!outs2[2].requires_grad());
        outs2[0].sum_dims(&[], false)?.backward()?;
        assert_eq!(calls2.load(Ordering::SeqCst), 1);
        assert_eq!(x2.grad().expect("gx2").to_f32_vec()?, vec![8.0, -10.0]);

        // 3. Higher-order `create_graph = true` via `grad_ext`
        let x3 = Tensor::from_f32(&[2.0, 3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let r3a = no_grad(|| x3.mul(&x3)?.mul(&x3))?; // x^3
        let r3b = no_grad(|| x3.mul(&x3))?; // x^2
        let cb3: CustomMultiOutputBackwardCallback = Arc::new(|saved, grad_outs| {
            let g0 = grad_outs[0].as_ref().expect("g0");
            let g1 = grad_outs[1].as_ref().expect("g1");
            let three = Tensor::full(&[1], 3.0, g0.device())?;
            let two = Tensor::full(&[1], 2.0, g1.device())?;
            let dx = g0
                .mul(&three)?
                .mul(&saved[0])?
                .mul(&saved[0])?
                .add(&g1.mul(&two)?.mul(&saved[0])?)?;
            Ok(vec![Some(dx)])
        });
        let outs3 = apply_custom_function_multi_output(
            std::slice::from_ref(&x3),
            &[r3a, r3b],
            std::slice::from_ref(&x3),
            cb3,
        )?;
        let l3 = outs3[0].add(&outs3[1])?.sum_dims(&[], false)?; // sum(x^3 + x^2)
                                                                 // g1 = 3x^2 + 2x = [16, 33], d(sum(g1))/dx = 6x + 2 = [14, 20]
        let g1 = grad_ext(&[l3], std::slice::from_ref(&x3), None, false, true, false)?[0]
            .clone()
            .expect("g1");
        assert_eq!(g1.to_f32_vec()?, vec![16.0, 33.0]);
        let g2 = grad_ext(
            &[g1.sum_dims(&[], false)?],
            &[x3],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("g2");
        assert_eq!(g2.to_f32_vec()?, vec![14.0, 20.0]);
        Ok(())
    }

    #[test]
    fn custom_function_multi_output_partial_consumption_tracks_group_and_gcs_cleanly(
    ) -> FireResult<()> {
        use crate::autograd::{
            debug_consumed_tracker_has_group, debug_force_consumed_gc_and_len, grad,
        };

        let x = Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let unrelated = Tensor::from_f32(&[5.0, 6.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let y0_raw = no_grad(|| x.mul(&x))?;
        let y1_raw = no_grad(|| {
            let three = Tensor::full(&[1], 3.0, Device::Cpu)?;
            x.mul(&three)
        })?;
        let cb: CustomMultiOutputBackwardCallback = Arc::new(|saved, grad_outs| {
            let mut dx = Tensor::zeros_like(&saved[0])?;
            if let Some(g0) = &grad_outs[0] {
                let two = Tensor::full(&[1], 2.0, g0.device())?;
                dx = dx.add(&g0.mul(&two)?.mul(&saved[0])?)?;
            }
            if let Some(g1) = &grad_outs[1] {
                let three = Tensor::full(&[1], 3.0, g1.device())?;
                dx = dx.add(&g1.mul(&three)?)?;
            }
            Ok(vec![Some(dx)])
        });

        let mut outs = apply_custom_function_multi_output(
            std::slice::from_ref(&x),
            &[y0_raw, y1_raw],
            std::slice::from_ref(&x),
            cb,
        )?;
        let y1 = outs.pop().expect("y1");
        let y0 = outs.pop().expect("y0");
        let gid = y0
            .grad_fn()
            .and_then(|g| g.multi_output_info())
            .map(|(gid, _, _)| gid)
            .expect("missing multi-output group id");

        // Consuming only y0 frees the shared multi-output state and marks the whole group consumed.
        y0.sum_dims(&[], false)?.backward()?;
        assert!(debug_consumed_tracker_has_group(gid));

        // Dropping y0 while y1 remains alive must keep the group tracked across GC.
        drop(y0);
        let _ = debug_force_consumed_gc_and_len();
        assert!(
            debug_consumed_tracker_has_group(gid),
            "consumed multi-output group was prematurely GC'd while sibling y1 was alive"
        );

        // Using sibling y1 alongside x in grad() must error instead of silently dropping y1.
        let loss = y1.sum_dims(&[], false)?.add(&x.sum_dims(&[], false)?)?;
        let err = grad(&[&loss], &[&x], None, false, false)
            .expect_err("expected second-time backward error for partially consumed multi-output");
        assert!(
            matches!(err, FireError::InvalidArgument(ref msg) if msg.contains("second time")),
            "expected InvalidArgument containing 'second time', got {err:?}"
        );

        // Even with allow_unused=true, differentiating sibling y1 wrt x must error (not return None).
        let err_unused = grad_ext(
            &[y1.sum_dims(&[], false)?],
            std::slice::from_ref(&x),
            None,
            false,
            false,
            true,
        )
        .expect_err("expected second-time backward error even with allow_unused=true");
        assert!(
            matches!(err_unused, FireError::InvalidArgument(ref msg) if msg.contains("second time")),
            "expected InvalidArgument containing 'second time', got {err_unused:?}"
        );

        // Direct backward on y1 must also report the consumed graph error.
        let err_bwd = y1
            .sum_dims(&[], false)?
            .backward()
            .expect_err("expected second-time backward error on sibling y1.backward()");
        assert!(
            matches!(err_bwd, FireError::InvalidArgument(ref msg) if msg.contains("second time")),
            "expected InvalidArgument containing 'second time', got {err_bwd:?}"
        );

        // Unrelated input with allow_unused=true still returns [None] (not a false positive).
        let unrelated_grad = grad_ext(
            &[y1.sum_dims(&[], false)?],
            &[unrelated],
            None,
            false,
            false,
            true,
        )?;
        assert!(unrelated_grad[0].is_none());

        // Dropping the last live sibling (and downstream `loss`) lets GC reclaim the group entry.
        drop(loss);
        drop(y1);
        let _ = debug_force_consumed_gc_and_len();
        assert!(
            !debug_consumed_tracker_has_group(gid),
            "consumed multi-output group leaked after all sibling outputs dropped"
        );
        Ok(())
    }
}
