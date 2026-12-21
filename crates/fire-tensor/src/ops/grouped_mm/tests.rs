use fire_types::{DType, Device, FireResult, Shape};

use super::scaled_fp8_grouped::{
    align_scale_a_to_output, align_scale_b_to_output, classify_scale_a, classify_scale_b, ScaleKind,
};
use super::{grouped_mm, scaled_grouped_mm, GroupedMmMode};
use crate::autograd::grad_ext;
use crate::tensor::Tensor;

#[test]
fn classify_scale_ragged2d2d_prefers_per_axis_over_per_group_when_equal() -> FireResult<()> {
    let s3 = Tensor::ones(&[3], DType::F32, Device::Cpu)?;
    let s4 = Tensor::ones(&[4], DType::F32, Device::Cpu)?;
    let s3_1 = Tensor::ones(&[3, 1], DType::F32, Device::Cpu)?;
    let s3_3 = Tensor::ones(&[3, 3], DType::F32, Device::Cpu)?;

    // Ragged2d2d: scale_b 1D [N] checks N before G.
    let m_gn_eq = GroupedMmMode::Ragged2d2d {
        m: 2,
        total_k: 4,
        g: 3,
        n: 3,
    };
    assert_eq!(classify_scale_b(&s3, m_gn_eq, "test")?, ScaleKind::PerAxis);
    let out_shape = Shape::try_new(&[3, 2, 3])?;
    assert_eq!(
        align_scale_b_to_output(&s3, m_gn_eq, None, &out_shape, "test")?.dims(),
        &[1, 1, 3]
    );

    let m_gn_diff = GroupedMmMode::Ragged2d2d {
        m: 2,
        total_k: 4,
        g: 3,
        n: 4,
    };
    assert_eq!(
        classify_scale_b(&s4, m_gn_diff, "test")?,
        ScaleKind::PerAxis
    );
    assert_eq!(
        classify_scale_b(&s3, m_gn_diff, "test")?,
        ScaleKind::PerGroup
    );

    // Batched3d3d and Ragged2d3d keep G before N for 1D scale_b.
    let m_batched = GroupedMmMode::Batched3d3d {
        g: 3,
        m: 2,
        k: 4,
        n: 3,
    };
    assert_eq!(
        classify_scale_b(&s3, m_batched, "test")?,
        ScaleKind::PerGroup
    );
    let m_2d3d = GroupedMmMode::Ragged2d3d {
        total_m: 5,
        g: 3,
        k: 4,
        n: 3,
    };
    assert_eq!(classify_scale_b(&s3, m_2d3d, "test")?, ScaleKind::PerGroup);

    // Ragged2d2d: scale_a 2D [M, 1] resolves cleanly as PerAxis even when G == M.
    let m_gm_eq = GroupedMmMode::Ragged2d2d {
        m: 3,
        total_k: 4,
        g: 3,
        n: 2,
    };
    assert_eq!(
        classify_scale_a(&s3_1, m_gm_eq, "test")?,
        ScaleKind::PerAxis
    );
    let out_gm_eq = Shape::try_new(&[3, 3, 2])?;
    assert_eq!(
        align_scale_a_to_output(&s3_1, m_gm_eq, None, &out_gm_eq, "test")?.dims(),
        &[1, 3, 1]
    );
    assert_eq!(
        classify_scale_a(&s3_3, m_gm_eq, "test")?,
        ScaleKind::PerGroupAxis
    );
    // When G != M, [G, 1] still classifies as PerGroupAxis (scales along group dim).
    let m_gm_diff = GroupedMmMode::Ragged2d2d {
        m: 4,
        total_k: 4,
        g: 3,
        n: 2,
    };
    assert_eq!(
        classify_scale_a(&s3_1, m_gm_diff, "test")?,
        ScaleKind::PerGroupAxis
    );

    // End-to-end Ragged2d2d forward + backward with G == M == N == 2, scale_a [2, 1], scale_b [2].
    let a = Tensor::from_f64(
        &[1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, -0.5],
        &[2, 4],
        Device::Cpu,
    )?;
    let b = Tensor::from_f64(
        &[0.5, -1.0, 1.5, 0.25, 2.0, 0.5, -0.5, 1.0],
        &[4, 2],
        Device::Cpu,
    )?;
    let offs = Tensor::from_i32(&[2, 4], &[2], Device::Cpu)?;
    let sa = Tensor::from_f64(&[2.0, 3.0], &[2, 1], Device::Cpu)?.with_requires_grad(true);
    let sb = Tensor::from_f64(&[5.0, 7.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let y = scaled_grouped_mm(&a, &b, &sa, &sb, Some(&offs), None, None)?;
    let unscaled = grouped_mm(&a, &b, Some(&offs), None, None)?;
    let expected = unscaled
        .mul(&sa.reshape(&[1, 2, 1])?)?
        .mul(&sb.reshape(&[1, 1, 2])?)?;
    let y_v = y.to_f64_vec()?;
    let e_v = expected.to_f64_vec()?;
    for (i, (&yv, &ev)) in y_v.iter().zip(e_v.iter()).enumerate() {
        assert!(
            (yv - ev).abs() < 1e-12,
            "scaled_grouped_mm[{i}]: {yv} vs {ev}"
        );
    }
    let grads = grad_ext(
        &[y.sum_dims(&[], false)?],
        &[sa.clone(), sb.clone()],
        None,
        false,
        false,
        false,
    )?;
    let exp_dsa = unscaled
        .mul(&sb.reshape(&[1, 1, 2])?)?
        .sum_dims(&[0, 2], false)?
        .reshape(&[2, 1])?;
    let exp_dsb = unscaled
        .mul(&sa.reshape(&[1, 2, 1])?)?
        .sum_dims(&[0, 1], false)?;
    assert_eq!(grads[0].as_ref().expect("dsa").dims(), &[2, 1]);
    assert_eq!(grads[1].as_ref().expect("dsb").dims(), &[2]);
    for (got, exp) in grads[0]
        .as_ref()
        .expect("dsa")
        .to_f64_vec()?
        .iter()
        .zip(exp_dsa.to_f64_vec()?.iter())
    {
        assert!((got - exp).abs() < 1e-12, "dsa {got} vs {exp}");
    }
    for (got, exp) in grads[1]
        .as_ref()
        .expect("dsb")
        .to_f64_vec()?
        .iter()
        .zip(exp_dsb.to_f64_vec()?.iter())
    {
        assert!((got - exp).abs() < 1e-12, "dsb {got} vs {exp}");
    }
    Ok(())
}

#[test]
fn ragged3d2d_2d_bias_backward_first_and_second_order() -> FireResult<()> {
    // 1. G = 2, M = 2, K = 2, total_n = 4, offs = [2, 3] (col 3 is inactive trailing padding).
    let a = Tensor::from_f64(
        &[1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, -0.5],
        &[2, 2, 2],
        Device::Cpu,
    )?;
    let b = Tensor::from_f64(
        &[0.5, -1.0, 1.5, 9.0, 2.0, 0.25, -0.5, 9.0],
        &[2, 4],
        Device::Cpu,
    )?;
    let offs = Tensor::from_i32(&[2, 3], &[2], Device::Cpu)?;
    let weights = Tensor::from_f64(
        &[1.0, 2.0, 3.0, 10.0, 4.0, 5.0, 6.0, 20.0],
        &[2, 4],
        Device::Cpu,
    )?;

    // [1, total_n] bias: expected dbias = [[1+4, 2+5, 3+6, 0]] = [[5, 7, 9, 0]]
    for create_graph in [false, true] {
        let bias =
            Tensor::from_f64(&[0.1, 0.2, 0.3, 0.4], &[1, 4], Device::Cpu)?.with_requires_grad(true);
        let y = grouped_mm(&a, &b, Some(&offs), Some(&bias), None)?;
        let loss = y.mul(&weights)?.sum_dims(&[], false)?;
        let grads = grad_ext(
            &[loss],
            std::slice::from_ref(&bias),
            None,
            false,
            create_graph,
            false,
        )?;
        let db = grads[0].as_ref().expect("dbias [1, 4]");
        assert_eq!(db.dims(), &[1, 4]);
        assert_eq!(db.to_f64_vec()?, vec![5.0, 7.0, 9.0, 0.0]);
    }

    // [1, 1] bias with G = 2: expected dbias = [[5 + 7 + 9]] = [[21]]
    for create_graph in [false, true] {
        let bias = Tensor::from_f64(&[0.5], &[1, 1], Device::Cpu)?.with_requires_grad(true);
        let y = grouped_mm(&a, &b, Some(&offs), Some(&bias), None)?;
        let loss = y.mul(&weights)?.sum_dims(&[], false)?;
        let grads = grad_ext(
            &[loss],
            std::slice::from_ref(&bias),
            None,
            false,
            create_graph,
            false,
        )?;
        let db = grads[0].as_ref().expect("dbias [1, 1]");
        assert_eq!(db.dims(), &[1, 1]);
        assert_eq!(db.to_f64_vec()?, vec![21.0]);
    }

    // [g, 1] bias with G = 2: group 0 cols [0,1] -> 5+7=12, group 1 col [2] -> 9
    for create_graph in [false, true] {
        let bias = Tensor::from_f64(&[0.5, -0.5], &[2, 1], Device::Cpu)?.with_requires_grad(true);
        let y = grouped_mm(&a, &b, Some(&offs), Some(&bias), None)?;
        let loss = y.mul(&weights)?.sum_dims(&[], false)?;
        let grads = grad_ext(
            &[loss],
            std::slice::from_ref(&bias),
            None,
            false,
            create_graph,
            false,
        )?;
        let db = grads[0].as_ref().expect("dbias [2, 1]");
        assert_eq!(db.dims(), &[2, 1]);
        assert_eq!(db.to_f64_vec()?, vec![12.0, 9.0]);
    }

    // 2. Edge case: G = 1, total_n = 1, bias [1, 1]
    let a1 = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2], Device::Cpu)?;
    let b1 = Tensor::from_f64(&[0.5, -1.0], &[2, 1], Device::Cpu)?;
    let offs1 = Tensor::from_i32(&[1], &[1], Device::Cpu)?;
    let w1 = Tensor::from_f64(&[2.5, 3.5], &[2, 1], Device::Cpu)?;
    for create_graph in [false, true] {
        let bias = Tensor::from_f64(&[0.25], &[1, 1], Device::Cpu)?.with_requires_grad(true);
        let y = grouped_mm(&a1, &b1, Some(&offs1), Some(&bias), None)?;
        let loss = y.mul(&w1)?.sum_dims(&[], false)?;
        let grads = grad_ext(
            &[loss],
            std::slice::from_ref(&bias),
            None,
            false,
            create_graph,
            false,
        )?;
        let db = grads[0].as_ref().expect("dbias [1, 1] g=1");
        assert_eq!(db.dims(), &[1, 1]);
        assert_eq!(db.to_f64_vec()?, vec![6.0]);
    }

    // 3. Edge case: G = 0, bias [0, 1]
    let a0 = Tensor::zeros(&[0, 2, 2], DType::F64, Device::Cpu)?;
    let b0 = Tensor::zeros(&[2, 2], DType::F64, Device::Cpu)?;
    let offs0 = Tensor::from_i32(&[], &[0], Device::Cpu)?;
    for create_graph in [false, true] {
        let bias = Tensor::zeros(&[0, 1], DType::F64, Device::Cpu)?.with_requires_grad(true);
        let y = grouped_mm(&a0, &b0, Some(&offs0), Some(&bias), None)?;
        let loss = y.sum_dims(&[], false)?;
        let grads = grad_ext(
            &[loss],
            std::slice::from_ref(&bias),
            None,
            false,
            create_graph,
            false,
        )?;
        let db = grads[0].as_ref().expect("dbias [0, 1] g=0");
        assert_eq!(db.dims(), &[0, 1]);
        assert_eq!(db.numel(), 0);
    }

    Ok(())
}
