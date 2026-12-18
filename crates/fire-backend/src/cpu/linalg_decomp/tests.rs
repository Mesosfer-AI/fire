use super::kernels::norm2;
use super::*;

fn f64_buf(vals: &[f64]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::from_bytes(Device::Cpu, &bytes)
}

fn decode_f64(buf: &StorageBuffer) -> FireResult<Vec<f64>> {
    let bytes = buf.copy_to_host_bytes()?;
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect())
}

#[test]
fn tiny_scale_matrix_solve_inv_and_triangular_succeed() -> FireResult<()> {
    let scale = 1e-35f64;
    let a_s = Shape::new(&[2, 2]);
    let a_st = Strides::contiguous(&a_s);
    let b_s = Shape::new(&[2, 1]);
    let b_st = Strides::contiguous(&b_s);

    let a_b = f64_buf(&[scale, 0.0, 0.0, scale])?;
    let b_b = f64_buf(&[2.0 * scale, -3.0 * scale])?;
    let va = TensorView {
        buf: &a_b,
        shape: &a_s,
        strides: &a_st,
        offset: 0,
        dtype: DType::F64,
    };
    let vb = TensorView {
        buf: &b_b,
        shape: &b_s,
        strides: &b_st,
        offset: 0,
        dtype: DType::F64,
    };

    let solved = decode_f64(&run_solve(va, vb)?.solution.1)?;
    assert!((solved[0] - 2.0).abs() < 1e-12);
    assert!((solved[1] + 3.0).abs() < 1e-12);

    let inv = decode_f64(&run_inv(va)?.1)?;
    assert!(((inv[0] - 1e35) / 1e35).abs() < 1e-12);
    assert!(((inv[3] - 1e35) / 1e35).abs() < 1e-12);

    let (_, inv_ex_b, _, info_b) = run_inv_ex(va)?;
    assert_eq!(info_b.copy_to_host_i32()?, vec![0]);
    let inv_ex = decode_f64(&inv_ex_b)?;
    assert!(((inv_ex[0] - 1e35) / 1e35).abs() < 1e-12);

    let tri = decode_f64(&run_solve_triangular(va, vb, true, true, false)?.1)?;
    assert!((tri[0] - 2.0).abs() < 1e-12);
    assert!((tri[1] + 3.0).abs() < 1e-12);
    Ok(())
}

#[test]
fn norm2_handles_multi_inf_and_nan() {
    assert_eq!(norm2(&[f64::INFINITY, f64::INFINITY]), f64::INFINITY);
    assert_eq!(norm2(&[f64::INFINITY, f64::NEG_INFINITY]), f64::INFINITY);
    assert_eq!(norm2(&[f64::NEG_INFINITY, 1.0]), f64::INFINITY);
    assert!(norm2(&[f64::INFINITY, f64::NAN]).is_nan());
    assert!(norm2(&[1.0, f64::NAN]).is_nan());
}

#[test]
fn subnormal_svd_and_eigh_avoid_overflow() -> FireResult<()> {
    let sub = 1e-315f64;
    let a_s = Shape::new(&[2, 2]);
    let a_st = Strides::contiguous(&a_s);
    let a_b = f64_buf(&[sub, 0.0, 0.0, sub])?;
    let va = TensorView {
        buf: &a_b,
        shape: &a_s,
        strides: &a_st,
        offset: 0,
        dtype: DType::F64,
    };

    let svd = run_svd(va, true, true)?;
    let s_vals = decode_f64(&svd.s.1)?;
    assert!(s_vals.iter().all(|v| v.is_finite() && *v > 0.0));
    assert!(((s_vals[0] - sub) / sub).abs() < 1e-6);

    let (_, w_b, _, _) = run_eigh(va, 'L', true)?;
    let w_vals = decode_f64(&w_b)?;
    assert!(w_vals.iter().all(|v| v.is_finite() && *v > 0.0));
    assert!(((w_vals[0] - sub) / sub).abs() < 1e-6);
    Ok(())
}
