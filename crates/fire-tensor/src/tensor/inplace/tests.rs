use fire_types::{DType, Device, FireResult};

use super::optim_cuda_step::{collect_adamw_multi_locks, collect_muon_locks};
use crate::autograd::no_grad;
use crate::tensor::Tensor;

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

        let (exp_p, exp_m, exp_v) = ref_adamw_step(&p_vals, &g_vals, &m_vals, &v_vals, dtypes, c7);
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
