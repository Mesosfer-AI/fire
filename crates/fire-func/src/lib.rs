#![forbid(unsafe_code)]
//! Composable functional transformations (`jvp`, `vjp`, `grad`, `grad_and_value`, `vmap`,
//! `jacrev`, `jacfwd`, `hessian`, `functional_call`, `stack_module_state`) matching `torch.func`.

pub mod dual_jvp;
pub mod jac_hessian;
pub mod module_func;
pub mod vmap;

pub use dual_jvp::{jvp, jvp_multi, DualTensor};
pub use jac_hessian::{
    grad, grad_and_value, grad_and_value_with_graph, hessian, hessian_rev, jacfwd, jacrev,
    jacrev_with_graph, vjp, vjp_multi, VjpFn,
};
pub use module_func::{
    functional_call, functional_call_module, functional_call_stateless,
    functional_call_with_buffers, stack_module_state, vmap_functional_call, FunctionalModule,
    FunctionalSequential, ParamMap,
};
pub use vmap::{
    vmap, vmap_batched, vmap_grad, vmap_grad_and_value, vmap_tensor, BatchedTensor, InDim,
};

#[cfg(test)]
mod tests {
    use fire_nn::{
        BatchNorm2d, Conv1d, Conv2d, Embedding, LayerNorm, Linear, MlpActivation, Module, RMSNorm,
        Sequential, MLP,
    };
    use fire_tensor::Tensor;
    use fire_types::{DType, Device, FireError, FireResult};

    use super::*;

    fn assert_close_f32(label: &str, got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(
            got.len(),
            expected.len(),
            "{label}: length mismatch ({} vs {})",
            got.len(),
            expected.len()
        );
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    fn assert_close_f64(label: &str, got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(
            got.len(),
            expected.len(),
            "{label}: length mismatch ({} vs {})",
            got.len(),
            expected.len()
        );
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    /// Central finite difference check in `F64` for any unary `f(x)` with direction `v`.
    fn fd_jvp_f64(
        f: impl Fn(&Tensor) -> FireResult<Tensor>,
        x: &Tensor,
        v: &Tensor,
        eps: f64,
    ) -> FireResult<Vec<f64>> {
        let e = Tensor::full_with_dtype(&[], eps, DType::F64, Device::Cpu)?;
        let xp = x.add(&v.mul(&e)?)?;
        let xm = x.sub(&v.mul(&e)?)?;
        let fp = f(&xp)?.to_f64_vec()?;
        let fm = f(&xm)?.to_f64_vec()?;
        Ok(fp
            .iter()
            .zip(&fm)
            .map(|(&a, &b)| (a - b) / (2.0 * eps))
            .collect())
    }

    #[test]
    fn jvp_poly_sin_and_mlp_silu_exact_analytical() -> FireResult<()> {
        // 1. poly_sin: f(x) = sin(x) + 0.5 * x^3 - 0.25 * x
        //    f'(x) = cos(x) + 1.5 * x^2 - 0.25
        let x_vals = [-1.2f64, -0.3, 0.0, 0.7, 1.5];
        let v_vals = [0.4f64, -0.8, 1.1, 0.25, -0.6];
        let x = Tensor::from_f64(&x_vals, &[5], Device::Cpu)?;
        let v = Tensor::from_f64(&v_vals, &[5], Device::Cpu)?;

        let (primal, tangent) = jvp(
            |args| {
                let t = &args[0];
                let t3 = t.mul(t)?.mul(t)?;
                t.sin()?
                    .add(&t3.mul_scalar(0.5)?)?
                    .sub(&t.mul_scalar(0.25)?)
            },
            std::slice::from_ref(&x),
            std::slice::from_ref(&v),
        )?;

        let exp_p: Vec<f64> = x_vals
            .iter()
            .map(|&a| a.sin() + 0.5 * a * a * a - 0.25 * a)
            .collect();
        let exp_t: Vec<f64> = x_vals
            .iter()
            .zip(&v_vals)
            .map(|(&a, &dv)| (a.cos() + 1.5 * a * a - 0.25) * dv)
            .collect();
        assert_close_f64("poly_sin.primal", &primal.to_f64_vec()?, &exp_p, 1e-12);
        assert_close_f64("poly_sin.tangent", &tangent.to_f64_vec()?, &exp_t, 1e-12);

        // 2. mlp_silu: f(x) = silu(x @ w^T + b) — compare JVP against F64 central FD and VJP identity.
        let xm = Tensor::from_f64(&[0.5, -0.4, 1.1, -0.9, 0.2, 0.8], &[2, 3], Device::Cpu)?;
        let vm = Tensor::from_f64(&[0.3, -0.2, 0.7, -0.5, 0.4, 0.1], &[2, 3], Device::Cpu)?;
        let wm = Tensor::from_f64(
            &[
                0.2, -0.6, 0.4, 0.8, 0.1, -0.3, -0.5, 0.7, 0.2, 0.3, -0.4, 0.9,
            ],
            &[4, 3],
            Device::Cpu,
        )?;
        let bm = Tensor::from_f64(&[0.1, -0.2, 0.3, -0.1], &[4], Device::Cpu)?;

        let w_c = DualTensor::constant(wm.clone())?;
        let b_c = DualTensor::constant(bm.clone())?;
        let (p_mlp, t_mlp) = jvp(
            |args| args[0].linear(&w_c, Some(&b_c))?.silu(),
            std::slice::from_ref(&xm),
            std::slice::from_ref(&vm),
        )?;
        let fd = fd_jvp_f64(|t| t.matmul(&wm.t()?)?.add(&bm)?.silu(), &xm, &vm, 1e-6)?;
        assert_close_f64("mlp_silu.tangent_vs_fd", &t_mlp.to_f64_vec()?, &fd, 1e-8);

        // JVP-VJP adjointness check: <u, J v> == <J^T u, v>
        let u = Tensor::from_f64(
            &[0.2, -0.5, 0.7, 0.3, -0.4, 0.9, -0.1, 0.6],
            &[2, 4],
            Device::Cpu,
        )?;
        let (p_vjp, vjp_fn) = vjp(
            |args| args[0].matmul(&wm.t()?)?.add(&bm)?.silu(),
            std::slice::from_ref(&xm),
        )?;
        let gx = &vjp_fn.apply(&u)?[0];
        assert_close_f64(
            "mlp_silu.primal",
            &p_mlp.to_f64_vec()?,
            &p_vjp.to_f64_vec()?,
            1e-12,
        );
        let lhs = u.mul(&t_mlp)?.sum_dims(&[], false)?.to_f64_vec()?[0];
        let rhs = gx.mul(&vm)?.sum_dims(&[], false)?.to_f64_vec()?[0];
        assert!(
            (lhs - rhs).abs() < 1e-11,
            "adjoint mismatch: {lhs} vs {rhs}"
        );
        Ok(())
    }

    #[test]
    fn dual_tensor_all_ops_match_f64_finite_differences() -> FireResult<()> {
        let x = Tensor::from_f64(&[0.6, 1.3, 2.1, 0.4, 1.7, 0.9], &[2, 3], Device::Cpu)?;
        let v = Tensor::from_f64(&[0.3, -0.5, 0.2, 0.7, -0.4, 0.6], &[2, 3], Device::Cpu)?;
        let y = Tensor::from_f64(&[1.2, 0.8, 1.5], &[3], Device::Cpu)?;
        let w = Tensor::from_f64(&[0.9, 1.1, 0.7], &[3], Device::Cpu)?;
        let dw = Tensor::from_f64(&[0.1, -0.2, 0.3], &[3], Device::Cpu)?;
        let b = Tensor::from_f64(&[-0.2, 0.3, 0.1], &[3], Device::Cpu)?;
        let db = Tensor::from_f64(&[0.4, 0.1, -0.2], &[3], Device::Cpu)?;

        // Complex composite covering unary, activations, broadcast binary, reductions, norms, shapes.
        let run_tensor = |tx: &Tensor, tw: &Tensor, tb: &Tensor| -> FireResult<Tensor> {
            let a = tx
                .sin()?
                .add(&tx.cos()?)?
                .add(&tx.exp()?.mul(&Tensor::full_with_dtype(
                    &[1],
                    0.1,
                    DType::F64,
                    Device::Cpu,
                )?)?)?
                .add(&tx.log()?)?
                .add(&tx.sqrt()?)?
                .add(&tx.rsqrt()?)?
                .add(&tx.abs()?)?
                .add(&tx.square()?)?
                .add(&tx.tanh()?)?
                .add(&tx.sigmoid()?)?
                .add(&tx.relu()?)?
                .add(&tx.silu()?)?
                .add(&tx.gelu()?)?
                .add(&tx.erf()?)?
                .add(&tx.reciprocal()?)?
                .add(&tx.pow_scalar(2.5)?)?;
            let b_div = a.div(&y)?;
            let sm = b_div.softmax(-1)?;
            let lsm = b_div.log_softmax(-1)?;
            let rn = tx.rms_norm(tw, 1e-5)?;
            let ln = tx.layer_norm(tw, tb, 1e-5)?;
            let combined = sm.add(&lsm)?.add(&rn)?.add(&ln)?;
            let sliced = combined.narrow(1, 0, 2)?.transpose(0, 1)?;
            let flat = sliced.flatten(0, 1)?;
            let cat = Tensor::cat(&[&flat, &combined.select(0, 1)?], 0)?;
            let s1 = cat.sum_dim(0, true)?;
            let m1 = combined.mean_dim(1, false)?;
            s1.add(&m1.sum_dims(&[], false)?)
        };

        let (_, tangent) = jvp(
            |args| {
                let tx = &args[0];
                let tw = &args[1];
                let tb = &args[2];
                let y_c = DualTensor::constant(y.clone())?;
                let a = tx
                    .sin()?
                    .add(&tx.cos()?)?
                    .add(&tx.exp()?.mul_scalar(0.1)?)?
                    .add(&tx.log()?)?
                    .add(&tx.sqrt()?)?
                    .add(&tx.rsqrt()?)?
                    .add(&tx.abs()?)?
                    .add(&tx.square()?)?
                    .add(&tx.tanh()?)?
                    .add(&tx.sigmoid()?)?
                    .add(&tx.relu()?)?
                    .add(&tx.silu()?)?
                    .add(&tx.gelu()?)?
                    .add(&tx.erf()?)?
                    .add(&tx.reciprocal()?)?
                    .add(&tx.pow_scalar(2.5)?)?;
                let b_div = a.div(&y_c)?;
                let sm = b_div.softmax(-1)?;
                let lsm = b_div.log_softmax(-1)?;
                let rn = tx.rms_norm(tw, 1e-5)?;
                let ln = tx.layer_norm(tw, tb, 1e-5)?;
                let combined = sm.add(&lsm)?.add(&rn)?.add(&ln)?;
                let sliced = combined.narrow(1, 0, 2)?.transpose(0, 1)?;
                let flat = sliced.flatten(0, 1)?;
                let cat = DualTensor::cat(&[&flat, &combined.select(0, 1)?], 0)?;
                let s1 = cat.sum_dim(0, true)?;
                let m1 = combined.mean_dim(1, false)?;
                s1.add(&m1.sum_all()?)
            },
            &[x.clone(), w.clone(), b.clone()],
            &[v.clone(), dw.clone(), db.clone()],
        )?;

        let eps = 1e-6f64;
        let e = Tensor::full_with_dtype(&[], eps, DType::F64, Device::Cpu)?;
        let fp = run_tensor(
            &x.add(&v.mul(&e)?)?,
            &w.add(&dw.mul(&e)?)?,
            &b.add(&db.mul(&e)?)?,
        )?
        .to_f64_vec()?;
        let fm = run_tensor(
            &x.sub(&v.mul(&e)?)?,
            &w.sub(&dw.mul(&e)?)?,
            &b.sub(&db.mul(&e)?)?,
        )?
        .to_f64_vec()?;
        let fd: Vec<f64> = fp
            .iter()
            .zip(&fm)
            .map(|(&p, &m)| (p - m) / (2.0 * eps))
            .collect();
        assert_close_f64("all_dual_ops_vs_fd", &tangent.to_f64_vec()?, &fd, 1e-6);

        // Also test jvp_multi and shape validation errors.
        let (ps, ts) = jvp_multi(
            |args| Ok(vec![args[0].sin()?, args[0].cos()?]),
            std::slice::from_ref(&x),
            std::slice::from_ref(&v),
        )?;
        assert_eq!(ps.len(), 2);
        assert_eq!(ts.len(), 2);

        let bad_v = Tensor::zeros(&[3, 2], DType::F64, Device::Cpu)?;
        assert!(matches!(
            jvp(|a| Ok(a[0].clone()), std::slice::from_ref(&x), &[bad_v]),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            jvp(|a| Ok(a[0].clone()), std::slice::from_ref(&x), &[]),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn vjp_reusable_and_unused_input_returns_zeros_without_mutating_grad() -> FireResult<()> {
        let x = Tensor::from_f32(&[0.5, -0.3, 1.2, 0.7, -0.8, 0.4], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let w = Tensor::from_f32(
            &[
                0.2, -0.4, 0.6, -0.3, 0.5, 0.1, 0.4, 0.2, -0.5, -0.1, 0.3, 0.7,
            ],
            &[4, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let b = Tensor::from_f32(&[0.1, -0.2, 0.05, 0.3], &[4], Device::Cpu)?;
        let unused = Tensor::from_f32(&[9.0, 8.0], &[2], Device::Cpu)?;

        let (primal, vjp_fn) = vjp(
            |args| args[0].matmul(&args[1].t()?)?.add(&b)?.tanh(),
            &[x.clone(), w.clone(), unused.clone()],
        )?;
        assert_eq!(primal.dims(), &[2, 4]);

        let ct1 = Tensor::from_f32(
            &[1.0, -0.5, 0.25, 0.75, -0.2, 0.4, 0.6, -0.3],
            &[2, 4],
            Device::Cpu,
        )?;
        let ct2 = Tensor::ones(&[2, 4], DType::F32, Device::Cpu)?;

        // Calling apply twice works because VjpFn retains the graph.
        let gs1 = vjp_fn.apply(&ct1)?;
        let gs2 = vjp_fn.apply(&ct2)?;
        assert_eq!(gs1.len(), 3);
        assert_eq!(gs2.len(), 3);
        assert_close_f32("unused_grad", &gs1[2].to_f32_vec()?, &[0.0, 0.0], 0.0);

        // Caller `.grad()` slots must remain completely untouched.
        assert!(x.grad().is_none());
        assert!(w.grad().is_none());

        // Compare against direct backward pass.
        let xr = x.detach().with_requires_grad(true);
        let wr = w.detach().with_requires_grad(true);
        let yr = xr.matmul(&wr.t()?)?.add(&b)?.tanh()?;
        yr.backward_with_grad(ct1)?;
        assert_close_f32(
            "vjp_x",
            &gs1[0].to_f32_vec()?,
            &xr.grad().unwrap().to_f32_vec()?,
            1e-5,
        );
        assert_close_f32(
            "vjp_w",
            &gs1[1].to_f32_vec()?,
            &wr.grad().unwrap().to_f32_vec()?,
            1e-5,
        );
        Ok(())
    }

    #[test]
    fn grad_and_value_scalar_and_non_scalar_error() -> FireResult<()> {
        let x = Tensor::from_f32(&[0.5, -0.4, 0.9, -0.2, 0.6, 0.3], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let w = Tensor::from_f32(&[0.3, -0.2, 0.5, -0.4, 0.1, 0.7], &[2, 3], Device::Cpu)?;

        let (grads, val) = grad_and_value(
            |args| {
                let h = args[0].matmul(&args[1].t()?)?.silu()?;
                h.mul(&h)?.sum_dims(&[], false)
            },
            &[0],
            &[x.clone(), w.clone()],
        )?;
        assert_eq!(val.rank(), 0);
        assert!(x.grad().is_none(), "caller .grad() must not be mutated");

        // Verify against standard autograd.
        let xr = x.detach().with_requires_grad(true);
        let hr = xr.matmul(&w.t()?)?.silu()?;
        let loss = hr.mul(&hr)?.sum_dims(&[], false)?;
        loss.backward()?;
        assert!((val.item_f32()? - loss.item_f32()?).abs() < 1e-6);
        assert_close_f32(
            "grad_x",
            &grads[0].to_f32_vec()?,
            &xr.grad().unwrap().to_f32_vec()?,
            1e-5,
        );

        // Non-scalar [3] and 1-D [1] outputs must both return InvalidArgument!
        let v3 = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
        let err3 = grad(
            |a| a[0].mul(&Tensor::full(&[1], 2.0, Device::Cpu)?),
            &[0],
            &[v3],
        )
        .expect_err("non-scalar [3] must fail");
        assert!(matches!(err3, FireError::InvalidArgument(_)));

        let v1 = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?;
        let err1 = grad(
            |a| a[0].mul(&Tensor::full(&[1], 2.0, Device::Cpu)?),
            &[0],
            &[v1],
        )
        .expect_err("1-D [1] must fail matching torch.func.grad");
        assert!(matches!(err1, FireError::InvalidArgument(_)));

        // Duplicate / out-of-bounds argnums must fail.
        assert!(matches!(
            grad(
                |a| a[0].sum_dims(&[], false),
                &[0, 0],
                std::slice::from_ref(&x)
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            grad(|a| a[0].sum_dims(&[], false), &[2], &[x]),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn jacrev_jacfwd_hessian_and_hessian_rev_parity() -> FireResult<()> {
        // Exact contract expressions from `adv_func_transforms_ops`:
        // vec_fn(x) = tanh(W @ x) + 0.5 * x[:M]^2
        // scalar_fn(x) = sum(sin(x) * x^2)
        let x_vals = [0.4f64, -0.7, 1.1, -0.3];
        let w_vals = [
            0.2f64, -0.5, 0.8, 0.3, -0.6, 0.4, -0.2, 0.9, 0.5, 0.1, -0.7, 0.6,
        ];
        let x = Tensor::from_f64(&x_vals, &[4], Device::Cpu)?;
        let w = Tensor::from_f64(&w_vals, &[3, 4], Device::Cpu)?;
        let m = 3usize;

        let jr = jacrev(
            |args| {
                let t = &args[0];
                let wt = &args[1];
                let half = Tensor::full_with_dtype(&[1], 0.5, DType::F64, Device::Cpu)?;
                wt.matmul(t)?
                    .tanh()?
                    .add(&t.narrow(0, 0, m)?.square()?.mul(&half)?)
            },
            0,
            &[x.clone(), w.clone()],
        )?;
        let jf = jacfwd(
            |args| {
                let t = &args[0];
                let wt = &args[1];
                wt.matmul(t)?
                    .tanh()?
                    .add(&t.narrow(0, 0, m)?.square()?.mul_scalar(0.5)?)
            },
            0,
            &[x.clone(), w.clone()],
        )?;
        assert_eq!(jr.dims(), &[3, 4]);
        assert_eq!(jf.dims(), &[3, 4]);
        assert_close_f64(
            "jacrev_vs_jacfwd",
            &jr.to_f64_vec()?,
            &jf.to_f64_vec()?,
            1e-12,
        );

        // Hessian of scalar_fn(x) = sum(sin(x) * x^2)
        // Analytical diagonal: d^2/dx^2 (sin(x) * x^2) = (2 - x^2) * sin(x) + 4 * x * cos(x)
        let h_fwd_rev = hessian(
            |args| {
                let t = &args[0];
                t.sin()?.mul(&t.mul(t)?)?.sum_all()
            },
            0,
            std::slice::from_ref(&x),
        )?;
        let h_rev_rev = hessian_rev(
            |args| {
                let t = &args[0];
                t.sin()?.mul(&t.mul(t)?)?.sum_dims(&[], false)
            },
            0,
            std::slice::from_ref(&x),
        )?;
        assert_eq!(h_fwd_rev.dims(), &[4, 4]);
        assert_eq!(h_rev_rev.dims(), &[4, 4]);

        let mut expected_h = vec![0.0f64; 16];
        for (i, &xi) in x_vals.iter().enumerate() {
            expected_h[i * 4 + i] = (2.0 - xi * xi) * xi.sin() + 4.0 * xi * xi.cos();
        }
        assert_close_f64(
            "hessian_fwd_rev",
            &h_fwd_rev.to_f64_vec()?,
            &expected_h,
            1e-11,
        );
        assert_close_f64(
            "hessian_rev_rev",
            &h_rev_rev.to_f64_vec()?,
            &expected_h,
            1e-11,
        );

        // Non-diagonal coupled Hessian: f(x) = sum((W @ x)^3)
        // H = 6 * W^T diag(W @ x) W
        let h_coupled_fr = hessian(
            |args| {
                let y = args[1].matmul(&args[0])?;
                y.mul(&y)?.mul(&y)?.sum_all()
            },
            0,
            &[x.clone(), w.clone()],
        )?;
        let h_coupled_rr = hessian_rev(
            |args| {
                let y = args[1].matmul(&args[0])?;
                y.mul(&y)?.mul(&y)?.sum_dims(&[], false)
            },
            0,
            &[x, w],
        )?;
        assert_close_f64(
            "coupled_hessian_fr_vs_rr",
            &h_coupled_fr.to_f64_vec()?,
            &h_coupled_rr.to_f64_vec()?,
            1e-11,
        );
        Ok(())
    }

    #[test]
    fn vmap_vectorized_nested_and_per_sample_grad() -> FireResult<()> {
        // 1. Single-level vectorized BatchedTensor vmap with non-zero in_dim & out_dim.
        //    xs: [3, 4] mapped on dim 1 (batch B=4, logical [3]) -> weight [2, 3], bias [2]
        let xs = Tensor::deterministic_sin(&[3, 4], 10.0, 1.0, Device::Cpu)?;
        let w = Tensor::deterministic_sin(&[2, 3], 20.0, 0.7, Device::Cpu)?;
        let b = Tensor::deterministic_sin(&[2], 30.0, 0.3, Device::Cpu)?;

        let out_v = vmap(
            |args| args[0].linear(&args[1], Some(&args[2]))?.silu(),
            &[Some(1), None, None],
            -1, // batch dim placed at last dim -> [2, 4]
            &[xs.clone(), w.clone(), b.clone()],
        )?;
        assert_eq!(out_v.dims(), &[2, 4]);

        let out_ref = vmap_tensor(
            |args| args[0].matmul(&args[1].t()?)?.add(&args[2])?.silu(),
            &[Some(1), None, None],
            -1,
            &[xs, w.clone(), b.clone()],
        )?;
        assert_close_f32(
            "vmap_vs_vmap_tensor",
            &out_v.to_f32_vec()?,
            &out_ref.to_f32_vec()?,
            1e-5,
        );

        // 2. Nested vectorized vmap (outer B1=2, inner B2=3, feature D=4).
        let a = Tensor::deterministic_sin(&[2, 3, 4], 40.0, 1.0, Device::Cpu)?;
        let c = Tensor::deterministic_sin(&[3, 4], 50.0, 0.5, Device::Cpu)?;
        let nested = vmap(
            |outer| {
                vmap_batched(
                    |inner| inner[0].mul(&inner[1])?.sum_all(),
                    &[Some(0), Some(0)],
                    0,
                    outer,
                )
            },
            &[Some(0), None],
            0,
            &[a.clone(), c.clone()],
        )?;
        assert_eq!(nested.dims(), &[2, 3]);
        // Direct reference: sum(a * c.unsqueeze(0), dim=-1)
        let nested_ref = a.mul(&c.unsqueeze(0)?)?.sum_dim(-1, false)?;
        assert_close_f32(
            "nested_vmap",
            &nested.to_f32_vec()?,
            &nested_ref.to_f32_vec()?,
            1e-5,
        );

        // 3. vmap_grad: exact per-sample gradients matching `adv_func_transforms_ops`.
        let xs_b = Tensor::deterministic_sin(&[5, 3], 60.0, 1.0, Device::Cpu)?;
        let ys_b = Tensor::deterministic_sin(&[5, 2], 70.0, 0.8, Device::Cpu)?;
        let per_sample = vmap_grad(
            |args| {
                let pred = args[2].matmul(&args[0].t()?)?.add(&args[1])?;
                pred.sub(&args[3])?.square()?.mean_dims(&[], false)
            },
            &[0, 1],
            &[None, None, Some(0), Some(0)],
            0,
            &[w.clone(), b.clone(), xs_b.clone(), ys_b.clone()],
        )?;
        assert_eq!(per_sample.len(), 2);
        assert_eq!(per_sample[0].dims(), &[5, 2, 3]);
        assert_eq!(per_sample[1].dims(), &[5, 2]);

        // Mean of per-sample gradients must equal full-batch MSE gradient!
        let w_full = w.detach().with_requires_grad(true);
        let b_full = b.detach().with_requires_grad(true);
        let pred_full = xs_b.matmul(&w_full.t()?)?.add(&b_full)?;
        let loss_full = pred_full.sub(&ys_b)?.square()?.mean_dims(&[], false)?;
        loss_full.backward()?;
        assert_close_f32(
            "per_sample_grad_w_mean",
            &per_sample[0].mean_dim(0, false)?.to_f32_vec()?,
            &w_full.grad().unwrap().to_f32_vec()?,
            1e-5,
        );
        assert_close_f32(
            "per_sample_grad_b_mean",
            &per_sample[1].mean_dim(0, false)?.to_f32_vec()?,
            &b_full.grad().unwrap().to_f32_vec()?,
            1e-5,
        );

        // Error checks: batch size mismatch and all-None in_dims.
        let bad_y = Tensor::zeros(&[4, 2], DType::F32, Device::Cpu)?;
        assert!(matches!(
            vmap(
                |a| a[0].add(&a[1]),
                &[Some(0), Some(0)],
                0,
                &[xs_b.clone(), bad_y]
            ),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            vmap(|a| Ok(a[0].clone()), &[None], 0, &[xs_b]),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn stack_module_state_and_functional_call_ensemble_and_autograd() -> FireResult<()> {
        // 1. K-model Linear ensemble via stack_module_state + vmap_functional_call.
        let k = 3usize;
        let models: Vec<Linear> = (0..k)
            .map(|i| Linear::new(4, 2, true, 100 + i as u64, Device::Cpu))
            .collect::<FireResult<_>>()?;
        let base_w_before = models[0].weight().to_f32_vec()?;
        let base_v_before = models[0].weight().storage_version();

        let model_refs: Vec<&Linear> = models.iter().collect();
        let (stacked_params, stacked_buffers) = stack_module_state(&model_refs)?;
        assert_eq!(stacked_params["weight"].dims(), &[3, 2, 4]);
        assert_eq!(stacked_params["bias"].dims(), &[3, 2]);
        assert!(stacked_buffers.is_empty());

        let xs = Tensor::deterministic_sin(&[5, 4], 200.0, 1.0, Device::Cpu)?;
        let ens_out =
            vmap_functional_call(&models[0], &stacked_params, &stacked_buffers, &xs, None, 0)?;
        assert_eq!(ens_out.dims(), &[3, 5, 2]);

        // Verify exact match against individual model forwards AND base model untouched bit-for-bit!
        for (idx, m) in models.iter().enumerate() {
            let expected = m.forward(&xs)?;
            let slice = ens_out.select(0, idx as isize)?;
            assert_close_f32(
                "ensemble_member",
                &slice.to_f32_vec()?,
                &expected.to_f32_vec()?,
                1e-5,
            );
        }
        assert_eq!(models[0].weight().to_f32_vec()?, base_w_before);
        assert_eq!(models[0].weight().storage_version(), base_v_before);

        // 2. Stateless autograd wrt overridden params in `functional_call` (Linear, MLP, LayerNorm,
        //    RMSNorm, Conv1d, Conv2d, BatchNorm2d, Embedding, FunctionalSequential).
        let w_override =
            Tensor::deterministic_sin(&[2, 4], 300.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let b_override =
            Tensor::deterministic_sin(&[2], 301.0, 0.2, Device::Cpu)?.with_requires_grad(true);
        let mut pmap = ParamMap::new();
        pmap.insert("weight".to_string(), w_override.clone());
        pmap.insert("bias".to_string(), b_override.clone());

        let out_fc = functional_call(&models[0], &pmap, &xs)?;
        out_fc.square()?.sum_dims(&[], false)?.backward()?;
        assert!(
            w_override.grad().is_some(),
            "autograd must flow to override weight"
        );
        assert!(
            b_override.grad().is_some(),
            "autograd must flow to override bias"
        );
        assert!(
            models[0].weight().grad().is_none(),
            "base module grad must remain untouched"
        );
        assert_eq!(models[0].weight().to_f32_vec()?, base_w_before);

        // 3. FunctionalSequential (100% stateless autograd wrt BOTH params AND input, leaving
        //    base storage versions and grads completely untouched).
        let mut fseq = FunctionalSequential::new();
        fseq.push(Linear::new(4, 3, true, 400, Device::Cpu)?);
        fseq.push(LayerNorm::new(3, 1e-5, Device::Cpu)?);
        fseq.push(Linear::new(3, 2, false, 401, Device::Cpu)?);
        let fseq_base_versions: Vec<usize> = fseq
            .named_parameters()
            .iter()
            .map(|(_, p)| p.storage_version())
            .collect();
        let mut fseq_params = ParamMap::new();
        for (name, p) in fseq.named_parameters() {
            fseq_params.insert(name, p.detach().clone_tensor()?.with_requires_grad(true));
        }
        let xs_req = xs.detach().clone_tensor()?.with_requires_grad(true);
        let fseq_out = functional_call(&fseq, &fseq_params, &xs_req)?;
        fseq_out.sum_dims(&[], false)?.backward()?;
        assert!(
            xs_req.grad().is_some(),
            "missing input grad for FunctionalSequential functional_call"
        );
        for (name, p) in &fseq_params {
            assert!(
                p.grad().is_some(),
                "missing param grad for FunctionalSequential functional_call param {name}"
            );
        }

        // Also test `functional_call_stateless` directly on `FunctionalSequential`.
        let mut fseq_params_sl = ParamMap::new();
        for (name, p) in fseq.named_parameters() {
            fseq_params_sl.insert(name, p.detach().clone_tensor()?.with_requires_grad(true));
        }
        let xs_req_sl = xs.detach().clone_tensor()?.with_requires_grad(true);
        let fseq_sl_out =
            functional_call_stateless(&fseq, &fseq_params_sl, &ParamMap::new(), &xs_req_sl)?;
        fseq_sl_out.sum_dims(&[], false)?.backward()?;
        assert!(
            xs_req_sl.grad().is_some(),
            "missing input grad for FunctionalSequential functional_call_stateless"
        );
        for (name, p) in &fseq_params_sl {
            assert!(
                p.grad().is_some(),
                "missing param grad for FunctionalSequential functional_call_stateless param {name}"
            );
        }
        for ((name, p), &ver_before) in fseq.named_parameters().iter().zip(&fseq_base_versions) {
            assert_eq!(
                p.storage_version(),
                ver_before,
                "FunctionalSequential base param {name} storage version must stay unchanged"
            );
            assert!(
                p.grad().is_none(),
                "FunctionalSequential base param {name} grad must stay untouched"
            );
        }

        // 4. MLP, RMSNorm, Conv1d, Conv2d, BatchNorm2d, Embedding stateless functional_call.
        let mlp = MLP::new(4, 6, MlpActivation::SwiGLU, false, 500, Device::Cpu)?;
        let mlp_w = mlp
            .up_proj()
            .weight()
            .detach()
            .clone_tensor()?
            .with_requires_grad(true);
        let mut mlp_p = ParamMap::new();
        mlp_p.insert("up_proj.weight".into(), mlp_w.clone());
        functional_call(&mlp, &mlp_p, &xs)?
            .sum_dims(&[], false)?
            .backward()?;
        assert!(mlp_w.grad().is_some());

        let rms = RMSNorm::new(4, 1e-5, Device::Cpu)?;
        let rms_w = Tensor::ones(&[4], DType::F32, Device::Cpu)?.with_requires_grad(true);
        let mut rms_p = ParamMap::new();
        rms_p.insert("weight".into(), rms_w.clone());
        functional_call(&rms, &rms_p, &xs)?
            .sum_dims(&[], false)?
            .backward()?;
        assert!(rms_w.grad().is_some());

        let conv1 = Conv1d::new(2, 3, 2, 1, 0, 1, 1, true, 600, Device::Cpu)?;
        let x_c1 = Tensor::deterministic_sin(&[2, 2, 5], 601.0, 1.0, Device::Cpu)?;
        let c1_w = conv1
            .weight
            .detach()
            .clone_tensor()?
            .with_requires_grad(true);
        let mut c1_p = ParamMap::new();
        c1_p.insert("weight".into(), c1_w.clone());
        functional_call(&conv1, &c1_p, &x_c1)?
            .sum_dims(&[], false)?
            .backward()?;
        assert!(c1_w.grad().is_some());

        let conv2 = Conv2d::new(
            2,
            3,
            [2, 2],
            [1, 1],
            [0, 0],
            [1, 1],
            1,
            true,
            610,
            Device::Cpu,
        )?;
        let x_c2 = Tensor::deterministic_sin(&[2, 2, 4, 4], 611.0, 1.0, Device::Cpu)?;
        let c2_w = conv2
            .weight
            .detach()
            .clone_tensor()?
            .with_requires_grad(true);
        let mut c2_p = ParamMap::new();
        c2_p.insert("weight".into(), c2_w.clone());
        functional_call(&conv2, &c2_p, &x_c2)?
            .sum_dims(&[], false)?
            .backward()?;
        assert!(c2_w.grad().is_some());

        let bn = BatchNorm2d::new(2, 1e-5, 0.1, Device::Cpu)?;
        let rm_before = bn.running_mean.to_f32_vec()?;
        let bn_w = Tensor::ones(&[2], DType::F32, Device::Cpu)?.with_requires_grad(true);
        let mut bn_p = ParamMap::new();
        bn_p.insert("weight".into(), bn_w.clone());
        functional_call(&bn, &bn_p, &x_c2)?
            .sum_dims(&[], false)?
            .backward()?;
        assert!(bn_w.grad().is_some());
        assert_eq!(
            bn.running_mean.to_f32_vec()?,
            rm_before,
            "BatchNorm2d running_mean must stay untouched"
        );

        let emb = Embedding::new(8, 4, 620, Device::Cpu)?;
        let emb_w = emb
            .weight()
            .detach()
            .clone_tensor()?
            .with_requires_grad(true);
        let mut emb_p = ParamMap::new();
        emb_p.insert("weight".into(), emb_w.clone());
        let idx = Tensor::from_i32(&[0, 3, 5], &[3], Device::Cpu)?;
        functional_call(&emb, &emb_p, &idx)?
            .sum_dims(&[], false)?
            .backward()?;
        assert!(emb_w.grad().is_some());

        // 5. Generic Sequential via `functional_call_module` and `functional_call` fallback:
        //    verifies RAII restore on normal return, forward error, and pre-validation errors
        //    (dtype mismatch & Device::Meta mismatch) before mutating any storage in place.
        let mut seq = Sequential::new();
        let l0 = Linear::new(4, 2, true, 700, Device::Cpu)?;
        let l0_w_before = l0.weight().to_f32_vec()?;
        seq.push(l0);
        let mut seq_p = ParamMap::new();
        seq_p.insert("0.weight".into(), Tensor::full(&[2, 4], 3.0, Device::Cpu)?);
        seq_p.insert(
            "0.bias".into(),
            Tensor::zeros(&[2], DType::F32, Device::Cpu)?,
        );
        let seq_out = functional_call_module(&seq, &seq_p, &xs)?;
        assert_eq!(seq_out.dims(), &[5, 2]);
        assert_eq!(
            seq.named_parameters()[0].1.to_f32_vec()?,
            l0_w_before,
            "Sequential base params must be restored bit-for-bit"
        );

        let seq_fc_out = functional_call(&seq, &seq_p, &xs)?;
        assert_close_f32(
            "sequential_fc_vs_module",
            &seq_fc_out.to_f32_vec()?,
            &seq_out.to_f32_vec()?,
            0.0,
        );
        assert_eq!(seq.named_parameters()[0].1.to_f32_vec()?, l0_w_before);

        // Trigger forward error (wrong input feature dim 9 != 4) and verify RAII restore still ran!
        let bad_x = Tensor::zeros(&[2, 9], DType::F32, Device::Cpu)?;
        assert!(functional_call_module(&seq, &seq_p, &bad_x).is_err());
        assert_eq!(
            seq.named_parameters()[0].1.to_f32_vec()?,
            l0_w_before,
            "Sequential base params must be restored even after forward Err"
        );

        // Pre-validation must reject dtype mismatch BEFORE mutating any parameter storage.
        let ver_w_before = seq.named_parameters()[0].1.storage_version();
        let ver_b_before = seq.named_parameters()[1].1.storage_version();
        let mut bad_dtype_p = ParamMap::new();
        bad_dtype_p.insert("0.weight".into(), Tensor::full(&[2, 4], 1.0, Device::Cpu)?);
        bad_dtype_p.insert(
            "0.bias".into(),
            Tensor::zeros(&[2], DType::F64, Device::Cpu)?,
        );
        assert!(matches!(
            functional_call_module(&seq, &bad_dtype_p, &xs),
            Err(FireError::DTypeMismatch(_))
        ));
        assert_eq!(seq.named_parameters()[0].1.storage_version(), ver_w_before);
        assert_eq!(seq.named_parameters()[1].1.storage_version(), ver_b_before);

        // Pre-validation must reject Meta-vs-materialized device mismatch in BOTH directions.
        let mut meta_override = ParamMap::new();
        meta_override.insert(
            "0.weight".into(),
            Tensor::zeros(&[2, 4], DType::F32, Device::Meta)?,
        );
        assert!(matches!(
            functional_call_module(&seq, &meta_override, &xs),
            Err(FireError::DeviceMismatch(_))
        ));
        assert_eq!(seq.named_parameters()[0].1.storage_version(), ver_w_before);

        let mut meta_seq = Sequential::new();
        meta_seq.push(Linear::new(4, 2, true, 701, Device::Meta)?);
        let meta_ver_before = meta_seq.named_parameters()[0].1.storage_version();
        let meta_x = Tensor::zeros(&[5, 4], DType::F32, Device::Meta)?;
        assert!(matches!(
            functional_call_module(&meta_seq, &seq_p, &meta_x),
            Err(FireError::DeviceMismatch(_))
        ));
        assert_eq!(
            meta_seq.named_parameters()[0].1.storage_version(),
            meta_ver_before
        );
        Ok(())
    }

    #[test]
    fn batched_tensor_matmul_norms_and_constant_output() -> FireResult<()> {
        // 1. Batched matmul covering 1D@1D, 1D@2D, 2D@1D, 2D@2D across all (Some/None) combos.
        let v1 = Tensor::deterministic_sin(&[3, 4], 1.0, 1.0, Device::Cpu)?;
        let v2 = Tensor::deterministic_sin(&[3, 4], 2.0, 1.0, Device::Cpu)?;
        let dot_batched = vmap(
            |a| a[0].matmul(&a[1]),
            &[Some(0), Some(0)],
            0,
            &[v1.clone(), v2.clone()],
        )?;
        let dot_ref = v1.mul(&v2)?.sum_dim(1, false)?;
        assert_eq!(dot_batched.dims(), &[3]);
        assert_close_f32(
            "dot_1d_1d",
            &dot_batched.to_f32_vec()?,
            &dot_ref.to_f32_vec()?,
            1e-5,
        );

        let mat = Tensor::deterministic_sin(&[4, 2], 3.0, 1.0, Device::Cpu)?;
        let mv = vmap(
            |a| a[0].matmul(&a[1]),
            &[Some(0), None],
            0,
            &[v1.clone(), mat.clone()],
        )?;
        assert_close_f32(
            "matvec_1d_2d",
            &mv.to_f32_vec()?,
            &v1.matmul(&mat)?.to_f32_vec()?,
            1e-5,
        );

        let mat_b = Tensor::deterministic_sin(&[3, 2, 4], 4.0, 1.0, Device::Cpu)?;
        let v_unb = Tensor::deterministic_sin(&[4], 5.0, 1.0, Device::Cpu)?;
        let bm_v = vmap(
            |a| a[0].matmul(&a[1]),
            &[Some(0), None],
            0,
            &[mat_b.clone(), v_unb.clone()],
        )?;
        let bm_v_ref = vmap_tensor(|a| a[0].matmul(&a[1]), &[Some(0), None], 0, &[mat_b, v_unb])?;
        assert_close_f32(
            "bm_2d_1d",
            &bm_v.to_f32_vec()?,
            &bm_v_ref.to_f32_vec()?,
            1e-5,
        );

        // 2. Vectorized RMSNorm, LayerNorm, softmax, reshape, transpose with batched weights.
        let x = Tensor::deterministic_sin(&[3, 2, 4], 6.0, 1.0, Device::Cpu)?;
        let w = Tensor::deterministic_sin(&[3, 4], 7.0, 0.5, Device::Cpu)?;
        let b = Tensor::deterministic_sin(&[3, 4], 8.0, 0.2, Device::Cpu)?;

        let rn = vmap(
            |a| {
                a[0].rms_norm(&a[1], 1e-5)?
                    .softmax(-1)?
                    .transpose(0, 1)?
                    .reshape(&[8])
            },
            &[Some(0), Some(0)],
            0,
            &[x.clone(), w.clone()],
        )?;
        let rn_ref = vmap_tensor(
            |a| {
                a[0].rms_norm(&a[1], 1e-5)?
                    .softmax(-1)?
                    .transpose(0, 1)?
                    .reshape(&[8])
            },
            &[Some(0), Some(0)],
            0,
            &[x.clone(), w.clone()],
        )?;
        assert_close_f32(
            "vmap_rmsnorm_pipeline",
            &rn.to_f32_vec()?,
            &rn_ref.to_f32_vec()?,
            1e-5,
        );

        let ln = vmap(
            |a| a[0].layer_norm(&a[1], &a[2], 1e-5),
            &[Some(0), Some(0), Some(0)],
            0,
            &[x.clone(), w.clone(), b.clone()],
        )?;
        let ln_ref = vmap_tensor(
            |a| a[0].layer_norm(&a[1], &a[2], 1e-5),
            &[Some(0), Some(0), Some(0)],
            0,
            &[x.clone(), w, b],
        )?;
        assert_close_f32(
            "vmap_layernorm_batched_wb",
            &ln.to_f32_vec()?,
            &ln_ref.to_f32_vec()?,
            1e-5,
        );

        // 3. Constant output in vmap (output does not depend on batched arg -> expanded along out_dim).
        let c = Tensor::from_f32(&[7.0, 8.0], &[2], Device::Cpu)?;
        let const_out = vmap(|a| Ok(a[1].clone()), &[Some(0), None], -1, &[x, c])?;
        assert_eq!(const_out.dims(), &[2, 3]);
        assert_close_f32(
            "vmap_const_out",
            &const_out.to_f32_vec()?,
            &[7.0, 7.0, 7.0, 8.0, 8.0, 8.0],
            0.0,
        );
        Ok(())
    }

    #[test]
    fn custom_module_raii_guard_batchnorm_ensemble_and_higher_dim_hessian() -> FireResult<()> {
        // 1. Custom Module (not built-in FunctionalModule) tested with RAII restore guard.
        struct ScaleModule {
            scale: Tensor,
        }
        impl Module for ScaleModule {
            fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
                if x.dims().last().copied().unwrap_or(0) != self.scale.dims()[0] {
                    return Err(FireError::ShapeMismatch("bad feature dim".into()));
                }
                x.mul(&self.scale)
            }
            fn parameters(&self) -> Vec<Tensor> {
                vec![self.scale.clone()]
            }
            fn named_parameters(&self) -> Vec<(String, Tensor)> {
                vec![("scale".into(), self.scale.clone())]
            }
        }

        let custom = ScaleModule {
            scale: Tensor::from_f32(&[2.0, 3.0], &[2], Device::Cpu)?,
        };
        let x = Tensor::from_f32(&[4.0, 5.0], &[1, 2], Device::Cpu)?;
        let mut pmap = ParamMap::new();
        pmap.insert(
            "scale".into(),
            Tensor::from_f32(&[10.0, 20.0], &[2], Device::Cpu)?,
        );
        let y = functional_call(&custom, &pmap, &x)?;
        assert_close_f32("custom_module_fc", &y.to_f32_vec()?, &[40.0, 100.0], 1e-5);
        assert_close_f32(
            "custom_module_restored",
            &custom.scale.to_f32_vec()?,
            &[2.0, 3.0],
            0.0,
        );

        // Error during forward still restores original parameter via RAII Drop.
        let bad = Tensor::from_f32(&[1.0, 2.0, 3.0], &[1, 3], Device::Cpu)?;
        assert!(functional_call(&custom, &pmap, &bad).is_err());
        assert_close_f32(
            "custom_module_restored_after_err",
            &custom.scale.to_f32_vec()?,
            &[2.0, 3.0],
            0.0,
        );

        // 2. BatchNorm2d ensemble stacking BOTH params and buffers.
        let mut bn0 = BatchNorm2d::new(2, 1e-5, 0.1, Device::Cpu)?;
        let mut bn1 = BatchNorm2d::new(2, 1e-5, 0.1, Device::Cpu)?;
        bn0.eval();
        bn1.eval();
        bn1.running_mean
            .copy_(&Tensor::from_f32(&[0.5, -0.5], &[2], Device::Cpu)?)?;
        let (sp, sb) = stack_module_state(&[&bn0, &bn1])?;
        assert_eq!(sp["weight"].dims(), &[2, 2]);
        assert_eq!(sb["running_mean"].dims(), &[2, 2]);
        let x4d = Tensor::deterministic_sin(&[2, 2, 3, 3], 90.0, 1.0, Device::Cpu)?;
        let bn_ens = vmap_functional_call(&bn0, &sp, &sb, &x4d, None, 0)?;
        assert_eq!(bn_ens.dims(), &[2, 2, 2, 3, 3]);
        assert_close_f32(
            "bn_ens_0",
            &bn_ens.select(0, 0)?.to_f32_vec()?,
            &bn0.forward(&x4d)?.to_f32_vec()?,
            1e-5,
        );
        assert_close_f32(
            "bn_ens_1",
            &bn_ens.select(0, 1)?.to_f32_vec()?,
            &bn1.forward(&x4d)?.to_f32_vec()?,
            1e-5,
        );

        // stack_module_state validation errors.
        let empty: [&Linear; 0] = [];
        assert!(matches!(
            stack_module_state(&empty),
            Err(FireError::InvalidArgument(_))
        ));
        let l_a = Linear::new(3, 2, true, 1, Device::Cpu)?;
        let l_b = Linear::new(4, 2, true, 2, Device::Cpu)?;
        assert!(matches!(
            stack_module_state(&[&l_a, &l_b]),
            Err(FireError::ShapeMismatch(_))
        ));

        // 3. 2-D input Hessian -> [2, 2, 2, 2] and constant-function zero gradients/Hessians.
        let m2 = Tensor::from_f64(&[1.0, -2.0, 3.0, 0.5], &[2, 2], Device::Cpu)?;
        let h2_fr = hessian(|a| a[0].square()?.sum_all(), 0, std::slice::from_ref(&m2))?;
        let h2_rr = hessian_rev(
            |a| a[0].square()?.sum_dims(&[], false),
            0,
            std::slice::from_ref(&m2),
        )?;
        assert_eq!(h2_fr.dims(), &[2, 2, 2, 2]);
        assert_eq!(h2_rr.dims(), &[2, 2, 2, 2]);
        let mut exp_2i = vec![0.0f64; 16];
        for i in 0..4 {
            exp_2i[i * 4 + i] = 2.0;
        }
        assert_close_f64("hess2d_fr", &h2_fr.to_f64_vec()?, &exp_2i, 1e-12);
        assert_close_f64("hess2d_rr", &h2_rr.to_f64_vec()?, &exp_2i, 1e-12);

        // Constant function -> zero grad and zero Hessian.
        let c0 = Tensor::full_with_dtype(&[], 5.0, DType::F64, Device::Cpu)?;
        let g_const = grad(|_| Ok(c0.clone()), &[0], std::slice::from_ref(&m2))?;
        assert_close_f64("const_grad", &g_const[0].to_f64_vec()?, &[0.0; 4], 0.0);
        let h_const = hessian_rev(|_| Ok(c0.clone()), 0, &[m2])?;
        assert_close_f64("const_hess", &h_const.to_f64_vec()?, &[0.0; 16], 0.0);
        Ok(())
    }

    #[test]
    fn hessian_rev_multi_element_vector_and_matrix_matches_hessian() -> FireResult<()> {
        let x = Tensor::from_f64(&[0.4, -0.6, 0.9], &[3], Device::Cpu)?;
        let w2 = Tensor::from_f64(&[0.5, -0.3, 0.7, -0.4, 0.8, 0.2], &[2, 3], Device::Cpu)?;

        // 1. Vector [2] output -> Hessian [2, 3, 3].
        let h_vec_fr = hessian(
            |args| {
                let y = args[1].matmul(&args[0])?;
                y.mul(&y)?.mul(&y)?.add(&y.sin()?)
            },
            0,
            &[x.clone(), w2.clone()],
        )?;
        let h_vec_rr = hessian_rev(
            |args| {
                let y = args[1].matmul(&args[0])?;
                y.mul(&y)?.mul(&y)?.add(&y.sin()?)
            },
            0,
            &[x.clone(), w2],
        )?;
        assert_eq!(h_vec_fr.dims(), &[2, 3, 3]);
        assert_eq!(h_vec_rr.dims(), &[2, 3, 3]);
        assert_close_f64(
            "hessian_rev_vec_output",
            &h_vec_rr.to_f64_vec()?,
            &h_vec_fr.to_f64_vec()?,
            1e-11,
        );

        // 2. Matrix [2, 2] output -> Hessian [2, 2, 3, 3].
        let w4 = Tensor::from_f64(
            &[
                0.3, -0.5, 0.6, -0.2, 0.7, -0.4, 0.8, 0.1, -0.3, -0.6, 0.4, 0.5,
            ],
            &[4, 3],
            Device::Cpu,
        )?;
        let h_mat_fr = hessian(
            |args| {
                let y = args[1].matmul(&args[0])?;
                y.mul(&y)?.mul(&y)?.add(&y.cos()?)?.reshape(&[2, 2])
            },
            0,
            &[x.clone(), w4.clone()],
        )?;
        let h_mat_rr = hessian_rev(
            |args| {
                let y = args[1].matmul(&args[0])?;
                y.mul(&y)?.mul(&y)?.add(&y.cos()?)?.reshape(&[2, 2])
            },
            0,
            &[x, w4],
        )?;
        assert_eq!(h_mat_fr.dims(), &[2, 2, 3, 3]);
        assert_eq!(h_mat_rr.dims(), &[2, 2, 3, 3]);
        assert_close_f64(
            "hessian_rev_mat_output",
            &h_mat_rr.to_f64_vec()?,
            &h_mat_fr.to_f64_vec()?,
            1e-11,
        );
        Ok(())
    }

    #[test]
    fn vmap_grad_non_zero_out_dim_and_values() -> FireResult<()> {
        let w = Tensor::deterministic_sin(&[2, 3], 11.0, 0.7, Device::Cpu)?;
        let xs_b = Tensor::deterministic_sin(&[5, 3], 22.0, 1.0, Device::Cpu)?;
        let ys_b = Tensor::deterministic_sin(&[5, 2], 33.0, 0.8, Device::Cpu)?;

        let loss_fn = |args: &[Tensor]| -> FireResult<Tensor> {
            let pred = args[1].matmul(&args[0].t()?)?;
            pred.sub(&args[2])?.square()?.mean_dims(&[], false)
        };

        let (g_dim0, vals_ref) = vmap_grad_and_value(
            loss_fn,
            &[0],
            &[None, Some(0), Some(0)],
            0,
            &[w.clone(), xs_b.clone(), ys_b.clone()],
        )?;
        assert_eq!(g_dim0[0].dims(), &[5, 2, 3]);
        assert_eq!(vals_ref.dims(), &[5]);
        let expected_dim1 = g_dim0[0].transpose(0, 1)?.to_f32_vec()?;

        // out_dim = 1 -> [D_out=2, B=5, D_in=3]
        let g_dim1 = vmap_grad(
            loss_fn,
            &[0],
            &[None, Some(0), Some(0)],
            1,
            &[w.clone(), xs_b.clone(), ys_b.clone()],
        )?;
        assert_eq!(g_dim1[0].dims(), &[2, 5, 3]);
        assert_close_f32(
            "vmap_grad_out_dim_1",
            &g_dim1[0].to_f32_vec()?,
            &expected_dim1,
            1e-6,
        );

        // out_dim = -2 -> [D_out=2, B=5, D_in=3]
        let g_neg2 = vmap_grad(
            loss_fn,
            &[0],
            &[None, Some(0), Some(0)],
            -2,
            &[w.clone(), xs_b.clone(), ys_b.clone()],
        )?;
        assert_eq!(g_neg2[0].dims(), &[2, 5, 3]);
        assert_close_f32(
            "vmap_grad_out_dim_neg2",
            &g_neg2[0].to_f32_vec()?,
            &expected_dim1,
            1e-6,
        );

        // vmap_grad_and_value stacks grads along out_dim and scalar values along dim 0.
        let (gv_grads, gv_vals) = vmap_grad_and_value(
            loss_fn,
            &[0],
            &[None, Some(0), Some(0)],
            -2,
            &[w, xs_b, ys_b],
        )?;
        assert_eq!(gv_grads[0].dims(), &[2, 5, 3]);
        assert_eq!(gv_vals.dims(), &[5]);
        assert_close_f32(
            "vmap_grad_and_value_out_dim_neg2",
            &gv_grads[0].to_f32_vec()?,
            &expected_dim1,
            1e-6,
        );
        assert_close_f32(
            "vmap_grad_and_value_vals",
            &gv_vals.to_f32_vec()?,
            &vals_ref.to_f32_vec()?,
            1e-6,
        );
        Ok(())
    }

    #[test]
    fn dual_relu_nan_propagation_and_norm_f16_bf16_upcast() -> FireResult<()> {
        // 1. DualTensor::relu must propagate NaN just like DualTensor::abs.
        let x = Tensor::from_f32(&[-2.0, 0.0, 3.0, f32::NAN, f32::NAN], &[5], Device::Cpu)?;
        let dx = Tensor::from_f32(&[1.5, 2.5, 3.5, 4.5, 0.0], &[5], Device::Cpu)?;
        let (p, t) = jvp(|a| a[0].relu(), &[x], &[dx])?;
        let p_vec = p.to_f32_vec()?;
        let t_vec = t.to_f32_vec()?;
        assert_eq!(p_vec[0], 0.0);
        assert_eq!(p_vec[1], 0.0);
        assert_eq!(p_vec[2], 3.0);
        assert!(p_vec[3].is_nan());
        assert!(p_vec[4].is_nan());
        assert_eq!(t_vec[0], 0.0);
        assert_eq!(t_vec[1], 0.0);
        assert_eq!(t_vec[2], 3.5);
        assert!(t_vec[3].is_nan(), "relu tangent must propagate NaN primal");
        assert!(
            t_vec[4].is_nan(),
            "relu tangent must propagate NaN primal even with 0 tangent"
        );

        // 2. DualTensor::rms_norm_opt and layer_norm upcast F16/BF16 to F32 so large values
        //    (300.0^2 = 90000 > F16 max 65504) do not overflow to inf/NaN, and cast back!
        let x_f32 = Tensor::from_f32(&[300.0, -250.0, 120.0, -80.0], &[1, 4], Device::Cpu)?;
        let dx_f32 = Tensor::from_f32(&[1.0, -0.5, 0.25, 0.75], &[1, 4], Device::Cpu)?;
        let w_f32 = Tensor::from_f32(&[1.2, 0.8, 1.5, 0.9], &[4], Device::Cpu)?;
        let dw_f32 = Tensor::from_f32(&[0.1, -0.2, 0.3, -0.1], &[4], Device::Cpu)?;
        let b_f32 = Tensor::from_f32(&[0.1, -0.1, 0.2, -0.2], &[4], Device::Cpu)?;
        let db_f32 = Tensor::from_f32(&[0.2, 0.1, -0.3, 0.4], &[4], Device::Cpu)?;

        let (_, ref_rms_t) = jvp(
            |a| a[0].rms_norm(&a[1], 1e-5),
            &[x_f32.clone(), w_f32.clone()],
            &[dx_f32.clone(), dw_f32.clone()],
        )?;
        let (_, ref_ln_t) = jvp(
            |a| a[0].layer_norm(&a[1], &a[2], 1e-5),
            &[x_f32.clone(), w_f32.clone(), b_f32.clone()],
            &[dx_f32.clone(), dw_f32.clone(), db_f32.clone()],
        )?;

        for dt in [DType::F16, DType::BF16] {
            let tol = if dt == DType::F16 { 5e-3 } else { 3e-2 };
            let x_low = x_f32.to_dtype(dt)?;
            let dx_low = dx_f32.to_dtype(dt)?;
            let w_low = w_f32.to_dtype(dt)?;
            let dw_low = dw_f32.to_dtype(dt)?;
            let b_low = b_f32.to_dtype(dt)?;
            let db_low = db_f32.to_dtype(dt)?;

            let (p_rms, t_rms) = jvp(
                |a| a[0].rms_norm(&a[1], 1e-5),
                &[x_low.clone(), w_low.clone()],
                &[dx_low.clone(), dw_low.clone()],
            )?;
            assert_eq!(p_rms.dtype(), dt);
            assert_eq!(t_rms.dtype(), dt);
            let t_rms_f32 = t_rms.to_dtype(DType::F32)?.to_f32_vec()?;
            assert!(
                t_rms_f32.iter().all(|v| v.is_finite()),
                "rms_norm {dt} tangent must not overflow"
            );
            assert_close_f32("rms_norm_upcast", &t_rms_f32, &ref_rms_t.to_f32_vec()?, tol);

            let (p_ln, t_ln) = jvp(
                |a| a[0].layer_norm(&a[1], &a[2], 1e-5),
                &[x_low, w_low, b_low],
                &[dx_low, dw_low, db_low],
            )?;
            assert_eq!(p_ln.dtype(), dt);
            assert_eq!(t_ln.dtype(), dt);
            let t_ln_f32 = t_ln.to_dtype(DType::F32)?.to_f32_vec()?;
            assert!(
                t_ln_f32.iter().all(|v| v.is_finite()),
                "layer_norm {dt} tangent must not overflow"
            );
            assert_close_f32("layer_norm_upcast", &t_ln_f32, &ref_ln_t.to_f32_vec()?, tol);
        }
        Ok(())
    }

    #[test]
    fn jacfwd_rejects_non_float_output_and_stack_rejects_duplicate_keys() -> FireResult<()> {
        // 1. jacfwd rejects integer outputs (both non-empty and empty inputs).
        let x = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?;
        let int_out = DualTensor::constant(Tensor::from_i32(&[1, 2], &[2], Device::Cpu)?)?;
        assert!(matches!(
            jacfwd(|_| Ok(int_out.clone()), 0, &[x]),
            Err(FireError::DTypeMismatch(_))
        ));
        let x_empty = Tensor::zeros(&[0], DType::F32, Device::Cpu)?;
        assert!(matches!(
            jacfwd(|_| Ok(int_out.clone()), 0, &[x_empty]),
            Err(FireError::DTypeMismatch(_))
        ));

        // 2. stack_module_state rejects duplicate parameter or buffer keys on any model.
        struct DupKeyModule {
            params: Vec<(String, Tensor)>,
            buffers: Vec<(String, Tensor)>,
        }
        impl Module for DupKeyModule {
            fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
                Ok(x.clone())
            }
            fn parameters(&self) -> Vec<Tensor> {
                self.params.iter().map(|(_, t)| t.clone()).collect()
            }
            fn named_parameters(&self) -> Vec<(String, Tensor)> {
                self.params.clone()
            }
            fn named_buffers(&self) -> Vec<(String, Tensor)> {
                self.buffers.clone()
            }
        }

        let t0 = Tensor::ones(&[2], DType::F32, Device::Cpu)?;
        let dup0 = DupKeyModule {
            params: vec![("w".into(), t0.clone()), ("w".into(), t0.clone())],
            buffers: vec![],
        };
        assert!(matches!(
            stack_module_state(&[&dup0]),
            Err(FireError::InvalidArgument(_))
        ));

        let good = DupKeyModule {
            params: vec![("a".into(), t0.clone()), ("b".into(), t0.clone())],
            buffers: vec![],
        };
        let dup1 = DupKeyModule {
            params: vec![("a".into(), t0.clone()), ("a".into(), t0.clone())],
            buffers: vec![],
        };
        assert!(matches!(
            stack_module_state(&[&good, &dup1]),
            Err(FireError::InvalidArgument(_))
        ));

        let good_buf = DupKeyModule {
            params: vec![],
            buffers: vec![("b0".into(), t0.clone()), ("b1".into(), t0.clone())],
        };
        let dup_buf = DupKeyModule {
            params: vec![],
            buffers: vec![("b0".into(), t0.clone()), ("b0".into(), t0)],
        };
        assert!(matches!(
            stack_module_state(&[&good_buf, &dup_buf]),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }
}
