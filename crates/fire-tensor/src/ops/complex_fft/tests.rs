use std::f64::consts::PI;

use fire_types::{DType, Device, FireError, FireResult};

use super::*;
use crate::autograd::{grad, no_grad};
use crate::ops::gradcheck::{gradcheck, GradcheckConfig};
use crate::tensor::Tensor;

fn assert_f64_close(label: &str, got: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        let diff = (a - b).abs();
        assert!(
            diff <= tol,
            "{label}[{i}]: got {a:.12}, expected {b:.12} (diff={diff:.3e}, tol={tol:.3e})"
        );
    }
}

fn assert_c128_close(label: &str, got: &[(f64, f64)], expected: &[(f64, f64)], tol: f64) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&(ar, ai), &(br, bi))) in got.iter().zip(expected).enumerate() {
        let dr = (ar - br).abs();
        let di = (ai - bi).abs();
        assert!(
            dr <= tol && di <= tol,
            "{label}[{i}]: got ({ar:.12}, {ai:.12}), expected ({br:.12}, {bi:.12}) (diff=({dr:.3e}, {di:.3e}), tol={tol:.3e})"
        );
    }
}

/// Naive reference O(N^2) DFT in f64 for exact oracle verification of arbitrary lengths.
fn reference_dft_1d(input: &[(f64, f64)], inverse: bool, norm: FftNorm) -> Vec<(f64, f64)> {
    let n = input.len();
    let sign = if inverse { 1.0 } else { -1.0 };
    let scale = norm.scale(n, inverse);
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let mut sum_r = 0.0;
        let mut sum_i = 0.0;
        for (j, &(xr, xi)) in input.iter().enumerate() {
            let angle = sign * 2.0 * PI * ((j * k) as f64) / (n as f64);
            let (s, c) = angle.sin_cos();
            sum_r += xr * c - xi * s;
            sum_i += xr * s + xi * c;
        }
        out.push((sum_r * scale, sum_i * scale));
    }
    out
}

#[test]
fn complex_primitives_forward_and_wirtinger_gradcheck() -> FireResult<()> {
    let cfg = GradcheckConfig {
        eps: 1e-6,
        atol: 1e-5,
        rtol: 1e-3,
    };

    let re_a =
        Tensor::from_f64(&[1.2, -0.7, 0.5, 2.1], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let im_a =
        Tensor::from_f64(&[-0.4, 1.3, -1.1, 0.8], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let re_b = Tensor::from_f64(&[0.9, -1.5], &[1, 2], Device::Cpu)?.with_requires_grad(true);
    let im_b = Tensor::from_f64(&[0.6, 0.7], &[1, 2], Device::Cpu)?.with_requires_grad(true);

    // 1. complex, view_as_real, view_as_complex, conj, real, imag (each verified by gradcheck)
    gradcheck(
        |xs| {
            let z = complex(&xs[0], &xs[1])?;
            let c = conj(&z)?;
            let vr = view_as_real(&c)?;
            let vc = view_as_complex(&vr)?;
            real(&vc)
        },
        &[&re_a, &im_a],
        cfg,
    )?;
    gradcheck(
        |xs| {
            let z = complex(&xs[0], &xs[1])?;
            let c = conj(&z)?;
            let vr = view_as_real(&c)?;
            let vc = view_as_complex(&vr)?;
            imag(&vc)
        },
        &[&re_a, &im_a],
        cfg,
    )?;

    // 2. polar(abs, angle)
    let abs_t =
        Tensor::from_f64(&[1.5, 2.3, 0.8, 3.1], &[4], Device::Cpu)?.with_requires_grad(true);
    let ang_t =
        Tensor::from_f64(&[0.3, -1.1, 2.2, -0.5], &[4], Device::Cpu)?.with_requires_grad(true);
    gradcheck(
        |xs| view_as_real(&polar(&xs[0], &xs[1])?),
        &[&abs_t, &ang_t],
        cfg,
    )?;

    // 3. complex_abs & angle (nonzero inputs + exact 0 gradient at origin)
    gradcheck(
        |xs| complex_abs(&complex(&xs[0], &xs[1])?),
        &[&re_a, &im_a],
        cfg,
    )?;
    gradcheck(|xs| angle(&complex(&xs[0], &xs[1])?), &[&re_a, &im_a], cfg)?;
    let z0 =
        Tensor::from_c128(&[(0.0, 0.0), (3.0, 4.0)], &[2], Device::Cpu)?.with_requires_grad(true);
    let a0 = complex_abs(&z0)?;
    assert_f64_close("abs_origin", &a0.to_f64_vec()?, &[0.0, 5.0], 1e-12);
    let g_abs0 = grad(&[&a0.sum_dims(&[], false)?], &[&z0], None, false, false)?[0]
        .clone()
        .expect("g_abs0");
    assert_c128_close(
        "abs_origin_grad",
        &g_abs0.to_c128_vec()?,
        &[(0.0, 0.0), (0.6, 0.8)],
        1e-12,
    );

    let z1 =
        Tensor::from_c128(&[(0.0, 0.0), (3.0, 4.0)], &[2], Device::Cpu)?.with_requires_grad(true);
    let ang1 = angle(&z1)?;
    let g_ang1 = grad(&[&ang1.sum_dims(&[], false)?], &[&z1], None, false, false)?[0]
        .clone()
        .expect("g_ang1");
    assert_c128_close(
        "angle_origin_grad",
        &g_ang1.to_c128_vec()?,
        &[(0.0, 0.0), (-4.0 / 25.0, 3.0 / 25.0)],
        1e-12,
    );

    // 4. complex_add, complex_sub, complex_mul, complex_div with broadcasting
    gradcheck(
        |xs| {
            let za = complex(&xs[0], &xs[1])?;
            let zb = complex(&xs[2], &xs[3])?;
            view_as_real(&complex_add(&za, &zb)?)
        },
        &[&re_a, &im_a, &re_b, &im_b],
        cfg,
    )?;
    gradcheck(
        |xs| {
            let za = complex(&xs[0], &xs[1])?;
            let zb = complex(&xs[2], &xs[3])?;
            view_as_real(&complex_sub(&za, &zb)?)
        },
        &[&re_a, &im_a, &re_b, &im_b],
        cfg,
    )?;
    gradcheck(
        |xs| {
            let za = complex(&xs[0], &xs[1])?;
            let zb = complex(&xs[2], &xs[3])?;
            view_as_real(&complex_mul(&za, &zb)?)
        },
        &[&re_a, &im_a, &re_b, &im_b],
        cfg,
    )?;
    gradcheck(
        |xs| {
            let za = complex(&xs[0], &xs[1])?;
            let zb = complex(&xs[2], &xs[3])?;
            view_as_real(&complex_div(&za, &zb)?)
        },
        &[&re_a, &im_a, &re_b, &im_b],
        cfg,
    )?;

    // 5. Real inputs for real() and imag()
    let x_real = Tensor::from_f64(&[2.0, -3.5], &[2], Device::Cpu)?;
    assert_f64_close(
        "real(real)",
        &x_real.real()?.to_f64_vec()?,
        &[2.0, -3.5],
        1e-12,
    );
    assert_f64_close(
        "imag(real)",
        &x_real.imag()?.to_f64_vec()?,
        &[0.0, 0.0],
        1e-12,
    );

    // 6. view_as_complex rejects last dim != 2 with InvalidArgument
    let bad_shape = Tensor::zeros(&[2, 3], DType::F32, Device::Cpu)?;
    assert!(matches!(
        view_as_complex(&bad_shape),
        Err(FireError::InvalidArgument(_))
    ));
    let scalar_real = Tensor::from_f32(&[1.0], &[], Device::Cpu)?;
    assert!(matches!(
        view_as_complex(&scalar_real),
        Err(FireError::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn fft_ifft_rfft_irfft_pow2_and_prime_lengths_exact_oracle() -> FireResult<()> {
    for &n in &[1usize, 2, 4, 5, 6, 7, 8, 13, 15, 16] {
        let signal_c: Vec<(f64, f64)> = (0..n)
            .map(|k| {
                let kf = k as f64;
                ((kf * 0.73 + 0.2).sin(), (kf * 1.19 - 0.5).cos())
            })
            .collect();
        let signal_r: Vec<f64> = (0..n).map(|k| ((k as f64) * 0.61 + 0.3).sin()).collect();

        let x_c = Tensor::from_c128(&signal_c, &[n], Device::Cpu)?;
        let x_r = Tensor::from_f64(&signal_r, &[n], Device::Cpu)?;

        for &norm in &[FftNorm::Backward, FftNorm::Ortho, FftNorm::Forward] {
            let y = fft(&x_c, None, -1, norm)?;
            let expected_y = reference_dft_1d(&signal_c, false, norm);
            assert_c128_close(
                &format!("fft n={n} {norm:?}"),
                &y.to_c128_vec()?,
                &expected_y,
                1e-11,
            );

            let x_rec = ifft(&y, None, -1, norm)?;
            assert_c128_close(
                &format!("ifft roundtrip n={n} {norm:?}"),
                &x_rec.to_c128_vec()?,
                &signal_c,
                1e-11,
            );

            let yr = rfft(&x_r, None, -1, norm)?;
            assert_eq!(yr.dims(), &[n / 2 + 1]);
            let signal_r_as_c: Vec<(f64, f64)> = signal_r.iter().map(|&v| (v, 0.0)).collect();
            let expected_yr = &reference_dft_1d(&signal_r_as_c, false, norm)[..n / 2 + 1];
            assert_c128_close(
                &format!("rfft n={n} {norm:?}"),
                &yr.to_c128_vec()?,
                expected_yr,
                1e-11,
            );

            let xr_rec = irfft(&yr, Some(n), -1, norm)?;
            assert_f64_close(
                &format!("irfft roundtrip n={n} {norm:?}"),
                &xr_rec.to_f64_vec()?,
                &signal_r,
                1e-11,
            );

            // hfft / ihfft roundtrip
            let h_spec = ihfft(&x_r, Some(n), -1, norm)?;
            let h_rec = hfft(&h_spec, Some(n), -1, norm)?;
            assert_f64_close(
                &format!("hfft/ihfft n={n} {norm:?}"),
                &h_rec.to_f64_vec()?,
                &signal_r,
                1e-11,
            );
        }
    }
    Ok(())
}

#[test]
fn rfft_backward_exact_pytorch_vector_and_full_fft_gradchecks() -> FireResult<()> {
    // Exact PyTorch reference vector:
    // x = [1, 2, 3, 4], gy = [1 + 0.5j, 2 - 1j, 3 + 0.25j] => grad_x == [6.0, -1.0, 2.0, -3.0].
    let x = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?.with_requires_grad(true);
    let y = rfft(&x, None, -1, FftNorm::Backward)?;
    let gy = Tensor::from_c128(&[(1.0, 0.5), (2.0, -1.0), (3.0, 0.25)], &[3], Device::Cpu)?;
    let gx = grad(&[&y], &[&x], Some(&[gy]), false, false)?[0]
        .clone()
        .expect("grad_x");
    assert_f64_close(
        "rfft exact PyTorch backward",
        &gx.to_f64_vec()?,
        &[6.0, -1.0, 2.0, -3.0],
        1e-12,
    );

    let cfg = GradcheckConfig {
        eps: 1e-6,
        atol: 1e-5,
        rtol: 1e-3,
    };

    // Finite-difference gradcheck for fft, ifft, rfft, irfft, hfft, ihfft on prime & pow2 lengths
    // including zero-padding (n > L), truncation (n < L), and dim=0 across all 3 norms!
    for &(in_len, opt_n) in &[
        (4, None),
        (5, None),
        (6, None),
        (7, None),
        (5, Some(8)),
        (7, Some(4)),
    ] {
        let re_vals: Vec<f64> = (0..2 * in_len)
            .map(|i| ((i as f64) * 0.43 + 0.1).sin())
            .collect();
        let im_vals: Vec<f64> = (0..2 * in_len)
            .map(|i| ((i as f64) * 0.71 - 0.3).cos())
            .collect();
        let re = Tensor::from_f64(&re_vals, &[2, in_len], Device::Cpu)?.with_requires_grad(true);
        let im = Tensor::from_f64(&im_vals, &[2, in_len], Device::Cpu)?.with_requires_grad(true);

        for &norm in &[FftNorm::Backward, FftNorm::Ortho, FftNorm::Forward] {
            gradcheck(
                |xs| view_as_real(&fft(&complex(&xs[0], &xs[1])?, opt_n, -1, norm)?),
                &[&re, &im],
                cfg,
            )?;
            gradcheck(
                |xs| view_as_real(&ifft(&complex(&xs[0], &xs[1])?, opt_n, -1, norm)?),
                &[&re, &im],
                cfg,
            )?;
            gradcheck(
                |xs| view_as_real(&rfft(&xs[0], opt_n, -1, norm)?),
                &[&re],
                cfg,
            )?;
            gradcheck(
                |xs| irfft(&complex(&xs[0], &xs[1])?, opt_n, -1, norm),
                &[&re, &im],
                cfg,
            )?;
            gradcheck(
                |xs| hfft(&complex(&xs[0], &xs[1])?, opt_n, -1, norm),
                &[&re, &im],
                cfg,
            )?;
            gradcheck(
                |xs| view_as_real(&ihfft(&xs[0], opt_n, -1, norm)?),
                &[&re],
                cfg,
            )?;
        }
    }

    // Non-last dimension (dim = 0) and 3D fftn / ifftn / rfftn / irfftn gradchecks
    let re_dim0 = Tensor::from_f64(
        &(0..15)
            .map(|i| ((i as f64) * 0.29 + 0.1).sin())
            .collect::<Vec<_>>(),
        &[5, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    gradcheck(
        |xs| view_as_real(&rfft(&xs[0], None, 0, FftNorm::Ortho)?),
        &[&re_dim0],
        cfg,
    )?;
    let re3 = Tensor::from_f64(
        &(0..24)
            .map(|i| ((i as f64) * 0.19 - 0.4).cos())
            .collect::<Vec<_>>(),
        &[2, 3, 4],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    gradcheck(
        |xs| {
            let r3 = rfftn(&xs[0], None, None, FftNorm::Ortho)?;
            irfftn(&r3, Some(&[2, 3, 4]), None, FftNorm::Ortho)
        },
        &[&re3],
        cfg,
    )?;

    // 2D & N-D FFT + shift gradchecks
    let re2 = Tensor::from_f64(
        &(0..15)
            .map(|i| ((i as f64) * 0.37).sin())
            .collect::<Vec<_>>(),
        &[3, 5],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let im2 = Tensor::from_f64(
        &(0..15)
            .map(|i| ((i as f64) * 0.59).cos())
            .collect::<Vec<_>>(),
        &[3, 5],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    gradcheck(
        |xs| {
            let z = complex(&xs[0], &xs[1])?;
            let f = fft2(&z, None, None, FftNorm::Ortho)?;
            let shifted = fftshift(&f, None)?;
            let unshifted = ifftshift(&shifted, None)?;
            view_as_real(&ifft2(&unshifted, None, None, FftNorm::Ortho)?)
        },
        &[&re2, &im2],
        cfg,
    )?;
    gradcheck(
        |xs| {
            let r2 = rfft2(&xs[0], Some([4, 7]), None, FftNorm::Backward)?;
            irfft2(&r2, Some([4, 7]), None, FftNorm::Backward)
        },
        &[&re2],
        cfg,
    )?;
    Ok(())
}

#[test]
fn windows_fftfreq_and_fftshift_exact_pytorch_parity() -> FireResult<()> {
    // Periodic vs symmetric windows
    assert_f64_close(
        "hann periodic=true n=4",
        &hann_window(4, true, DType::F64, Device::Cpu)?.to_f64_vec()?,
        &[0.0, 0.5, 1.0, 0.5],
        1e-12,
    );
    assert_f64_close(
        "hann periodic=false n=4",
        &hann_window(4, false, DType::F64, Device::Cpu)?.to_f64_vec()?,
        &[0.0, 0.75, 0.75, 0.0],
        1e-12,
    );
    assert_f64_close(
        "hann n=1",
        &hann_window(1, true, DType::F64, Device::Cpu)?.to_f64_vec()?,
        &[1.0],
        1e-12,
    );
    assert_eq!(hann_window(0, true, DType::F64, Device::Cpu)?.numel(), 0);

    assert_f64_close(
        "hamming periodic=true n=4",
        &hamming_window(4, true, 0.54, 0.46, DType::F64, Device::Cpu)?.to_f64_vec()?,
        &[0.08, 0.54, 1.0, 0.54],
        1e-12,
    );
    assert_f64_close(
        "blackman periodic=false n=5",
        &blackman_window(5, false, DType::F64, Device::Cpu)?.to_f64_vec()?,
        &[0.0, 0.34, 1.0, 0.34, 0.0],
        1e-12,
    );
    assert_f64_close(
        "bartlett periodic=false n=4",
        &bartlett_window(4, false, DType::F64, Device::Cpu)?.to_f64_vec()?,
        &[0.0, 2.0 / 3.0, 2.0 / 3.0, 0.0],
        1e-12,
    );
    assert_f64_close(
        "bartlett periodic=true n=4",
        &bartlett_window(4, true, DType::F64, Device::Cpu)?.to_f64_vec()?,
        &[0.0, 0.5, 1.0, 0.5],
        1e-12,
    );

    // fftfreq & rfftfreq
    assert_f64_close(
        "fftfreq n=4",
        &fftfreq(4, 1.0, DType::F64, Device::Cpu)?.to_f64_vec()?,
        &[0.0, 0.25, -0.5, -0.25],
        1e-12,
    );
    assert_f64_close(
        "fftfreq n=5",
        &fftfreq(5, 0.5, DType::F64, Device::Cpu)?.to_f64_vec()?,
        &[0.0, 0.4, 0.8, -0.8, -0.4],
        1e-12,
    );
    assert_f64_close(
        "rfftfreq n=5",
        &rfftfreq(5, 1.0, DType::F64, Device::Cpu)?.to_f64_vec()?,
        &[0.0, 0.2, 0.4],
        1e-12,
    );
    assert!(matches!(
        fftfreq(0, 1.0, DType::F32, Device::Cpu),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        rfftfreq(0, 1.0, DType::F32, Device::Cpu),
        Err(FireError::InvalidArgument(_))
    ));

    // fftshift / ifftshift on odd & even lengths
    let odd = Tensor::from_f64(&[0.0, 1.0, 2.0, -2.0, -1.0], &[5], Device::Cpu)?;
    let sh = fftshift(&odd, None)?;
    assert_f64_close(
        "fftshift odd",
        &sh.to_f64_vec()?,
        &[-2.0, -1.0, 0.0, 1.0, 2.0],
        1e-12,
    );
    assert_f64_close(
        "ifftshift odd",
        &ifftshift(&sh, None)?.to_f64_vec()?,
        &[0.0, 1.0, 2.0, -2.0, -1.0],
        1e-12,
    );
    Ok(())
}

#[test]
fn stft_istft_roundtrip_and_differentiable_gradcheck() -> FireResult<()> {
    let len = 32usize;
    let sig_1d: Vec<f64> = (0..len)
        .map(|i| ((i as f64) * 0.27).sin() + 0.5 * ((i as f64) * 0.83).cos())
        .collect();
    let x1 = Tensor::from_f64(&sig_1d, &[len], Device::Cpu)?.with_requires_grad(true);
    let win = hann_window(8, true, DType::F64, Device::Cpu)?;

    // 1D centered STFT -> ISTFT exact reconstruction
    let spec = stft(
        &x1,
        8,
        Some(2),
        Some(8),
        Some(&win),
        true,
        StftPadMode::Reflect,
        false,
        Some(true),
        true,
    )?;
    assert_eq!(spec.dims(), &[5, 17]);
    assert_eq!(spec.dtype(), DType::Complex128);

    let rec = istft(
        &spec,
        8,
        Some(2),
        Some(8),
        Some(&win),
        true,
        false,
        Some(true),
        Some(len),
    )?;
    assert_eq!(rec.dims(), &[len]);
    assert_f64_close("1D stft->istft", &rec.to_f64_vec()?, &sig_1d, 1e-11);

    // 2D batched [B, L] with return_complex = false and non-power-of-2 n_fft = 6
    let sig_2d: Vec<f64> = (0..2 * 18)
        .map(|i| ((i as f64) * 0.41 - 0.2).sin())
        .collect();
    let x2 = Tensor::from_f64(&sig_2d, &[2, 18], Device::Cpu)?.with_requires_grad(true);
    let win6 = hann_window(6, true, DType::F64, Device::Cpu)?;
    let spec2 = stft(
        &x2,
        6,
        Some(2),
        Some(6),
        Some(&win6),
        true,
        StftPadMode::Reflect,
        true,
        Some(true),
        false,
    )?;
    assert_eq!(spec2.dims(), &[2, 4, 10, 2]);
    assert_eq!(spec2.dtype(), DType::F64);
    let rec2 = istft(
        &spec2,
        6,
        Some(2),
        Some(6),
        Some(&win6),
        true,
        true,
        Some(true),
        Some(18),
    )?;
    assert_f64_close(
        "2D stft->istft prime n_fft=6",
        &rec2.to_f64_vec()?,
        &sig_2d,
        1e-11,
    );

    // Finite-difference gradcheck through STFT (reflect pad + framing + window + rfft) and ISTFT
    let cfg = GradcheckConfig {
        eps: 1e-6,
        atol: 1e-5,
        rtol: 1e-3,
    };
    let x_gc = Tensor::from_f64(&sig_1d[..14], &[14], Device::Cpu)?.with_requires_grad(true);
    gradcheck(
        |xs| {
            stft(
                &xs[0],
                6,
                Some(2),
                Some(6),
                Some(&win6),
                true,
                StftPadMode::Reflect,
                true,
                Some(true),
                false,
            )
        },
        &[&x_gc],
        cfg,
    )?;
    let spec_gc = no_grad(|| {
        stft(
            &x_gc,
            6,
            Some(2),
            Some(6),
            Some(&win6),
            true,
            StftPadMode::Reflect,
            true,
            Some(true),
            false,
        )
    })?
    .with_requires_grad(true);
    gradcheck(
        |xs| {
            istft(
                &xs[0],
                6,
                Some(2),
                Some(6),
                Some(&win6),
                true,
                true,
                Some(true),
                Some(14),
            )
        },
        &[&spec_gc],
        cfg,
    )?;
    Ok(())
}

#[test]
fn meta_device_and_saved_slot_release_semantics() -> FireResult<()> {
    let dev = Device::Meta;
    let r_m = Tensor::zeros(&[2, 5], DType::F32, dev)?;
    let i_m = Tensor::zeros(&[2, 5], DType::F32, dev)?;
    let z_m = complex(&r_m, &i_m)?;
    assert_eq!(z_m.dtype(), DType::Complex64);
    assert_eq!(z_m.dims(), &[2, 5]);
    assert_eq!(view_as_real(&z_m)?.dims(), &[2, 5, 2]);
    assert_eq!(fft(&z_m, Some(7), -1, FftNorm::Ortho)?.dims(), &[2, 7]);
    assert_eq!(rfft(&r_m, Some(6), -1, FftNorm::Backward)?.dims(), &[2, 4]);
    assert_eq!(
        irfft(
            &rfft(&r_m, Some(6), -1, FftNorm::Backward)?,
            Some(6),
            -1,
            FftNorm::Backward
        )?
        .dims(),
        &[2, 6]
    );
    let win_m = hann_window(4, true, DType::F32, dev)?;
    let sig_m = Tensor::zeros(&[2, 12], DType::F32, dev)?;
    let stft_m = stft(
        &sig_m,
        4,
        Some(2),
        Some(4),
        Some(&win_m),
        true,
        StftPadMode::Reflect,
        false,
        Some(true),
        true,
    )?;
    assert_eq!(stft_m.dims(), &[2, 3, 7]);
    let rec_m = istft(
        &stft_m,
        4,
        Some(2),
        Some(4),
        Some(&win_m),
        true,
        false,
        Some(true),
        Some(12),
    )?;
    assert_eq!(rec_m.dims(), &[2, 12]);

    // Verify SavedSlot releases variables when retain_graph=false (second backward errors).
    let x = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?.with_requires_grad(true);
    let y = complex_abs(&rfft(&x, None, -1, FftNorm::Ortho)?)?.sum_dims(&[], false)?;
    y.backward()?;
    assert!(y.backward().is_err());
    Ok(())
}

#[test]
fn igpu_complex64_pointwise_and_fft_zero_cpu_fallback() -> FireResult<()> {
    if !fire_backend::igpu_is_available() {
        return Ok(());
    }
    let dev = Device::Igpu;

    let re_a_cpu = Tensor::from_f32(&[1.5, -2.0, 0.5, 3.0, -1.0, 2.5, 0.25], &[7], Device::Cpu)?;
    let im_a_cpu = Tensor::from_f32(
        &[-0.5, 1.0, 2.0, -1.5, 0.75, -0.25, 1.25],
        &[7],
        Device::Cpu,
    )?;
    let re_b_cpu = Tensor::from_f32(&[0.5, 1.5, -1.0, 2.0, 0.5, -1.25, 0.75], &[7], Device::Cpu)?;
    let im_b_cpu = Tensor::from_f32(&[1.0, -0.5, 0.25, 0.5, -1.5, 0.5, -0.5], &[7], Device::Cpu)?;

    let re_a = re_a_cpu.to_device(dev)?.with_requires_grad(true);
    let im_a = im_a_cpu.to_device(dev)?.with_requires_grad(true);
    let re_b = re_b_cpu.to_device(dev)?.with_requires_grad(true);
    let im_b = im_b_cpu.to_device(dev)?.with_requires_grad(true);

    let before = fire_backend::execution_stats();

    // Pointwise Complex64 ops + Wirtinger backward on iGPU
    let prod = complex_mul(&complex(&re_a, &im_a)?, &complex(&re_b, &im_b)?)?;
    let sum_ab = complex_add(&prod, &complex(&re_b, &im_b)?)?;
    let diff_ab = complex_sub(&sum_ab, &complex(&re_a, &im_a)?)?;
    let quot = complex_div(&diff_ab, &complex(&re_b, &im_b)?)?;
    let c_conj = conj(&quot)?;
    let mag = complex_abs(&c_conj)?;
    let ang = angle(&complex(&re_a, &im_a)?)?;
    let pol = polar(&mag, &ang)?;
    let loss_pt = view_as_real(&pol)?.sum_dims(&[], false)?;
    let _grads_pt = grad(
        &[&loss_pt],
        &[&re_a, &im_a, &re_b, &im_b],
        None,
        false,
        false,
    )?;

    // Power-of-2 (N=8) & Prime-length (N=3, 5, 6, 7) fft/ifft/rfft/irfft + dim=0 on iGPU
    let x_pow2_cpu = Tensor::from_f32(
        &[1.0, -2.0, 3.0, 0.5, -1.5, 2.0, -0.5, 4.0],
        &[8],
        Device::Cpu,
    )?;
    let x_pow2 = x_pow2_cpu.to_device(dev)?.with_requires_grad(true);
    let y_r8 = rfft(&x_pow2, None, -1, FftNorm::Ortho)?;
    let x_r8 = irfft(&y_r8, Some(8), -1, FftNorm::Ortho)?;
    let _g_r8 = grad(
        &[&x_r8.sum_dims(&[], false)?],
        &[&x_pow2],
        None,
        false,
        false,
    )?;

    let y_f7 = fft(&complex(&re_a, &im_a)?, None, -1, FftNorm::Backward)?;
    let y_i7 = ifft(&y_f7, None, -1, FftNorm::Backward)?;
    let y_f3 = fft(&complex(&re_a, &im_a)?, Some(3), -1, FftNorm::Ortho)?; // odd log2(m=8)=3 Bluestein path
    let y_f5 = fft(&complex(&re_a, &im_a)?, Some(5), -1, FftNorm::Forward)?;
    let y_r7 = rfft(&re_a, None, -1, FftNorm::Backward)?;
    let x_ir7 = irfft(&y_r7, Some(7), -1, FftNorm::Backward)?;
    let _g_f7 = grad(
        &[&real(&y_i7)?.sum_dims(&[], false)?],
        &[&re_a, &im_a],
        None,
        false,
        false,
    )?;
    let _g_f5 = grad(
        &[&complex_abs(&y_f5)?.sum_dims(&[], false)?],
        &[&re_a, &im_a],
        None,
        false,
        false,
    )?;
    let _g_r7 = grad(
        &[&x_ir7.sum_dims(&[], false)?],
        &[&re_a],
        None,
        false,
        false,
    )?;

    // 2D non-last-dim (dim = 0) FFT on iGPU
    let mat_cpu = Tensor::from_f32(
        &(0..15)
            .map(|i| ((i as f32) * 0.4).sin())
            .collect::<Vec<_>>(),
        &[5, 3],
        Device::Cpu,
    )?;
    let mat_gpu = mat_cpu.to_device(dev)?;
    let mat_f0_gpu = rfft(&mat_gpu, None, 0, FftNorm::Ortho)?;

    // STFT / ISTFT on iGPU
    let win = hann_window(8, true, DType::F32, dev)?;
    let sig_gpu = Tensor::from_f32(
        &(0..24)
            .map(|i| ((i as f32) * 0.3).sin())
            .collect::<Vec<_>>(),
        &[24],
        dev,
    )?
    .with_requires_grad(true);
    let stft_gpu = stft(
        &sig_gpu,
        8,
        Some(2),
        Some(8),
        Some(&win),
        true,
        StftPadMode::Reflect,
        false,
        Some(true),
        true,
    )?;
    let rec_gpu = istft(
        &stft_gpu,
        8,
        Some(2),
        Some(8),
        Some(&win),
        true,
        false,
        Some(true),
        Some(24),
    )?;

    let after = fire_backend::execution_stats();
    assert_eq!(
        after.cpu_fallback_ops - before.cpu_fallback_ops,
        0,
        "Expected zero CPU fallbacks on Device::Igpu for Complex64 ops, FFT, and STFT/ISTFT"
    );
    assert!(
        after.igpu_ops > before.igpu_ops,
        "Expected native OpenCL iGPU kernel launches"
    );

    // Verify numerical parity between CPU and iGPU across pow2, prime (N=3, 5, 7), dim=0, and STFT!
    let z_cpu = complex(&re_a_cpu, &im_a_cpu)?;
    let y_f7_cpu = fft(&z_cpu, None, -1, FftNorm::Backward)?;
    let y_f3_cpu = fft(&z_cpu, Some(3), -1, FftNorm::Ortho)?;
    let mat_f0_cpu = rfft(&mat_cpu, None, 0, FftNorm::Ortho)?;
    assert_c128_close(
        "iGPU vs CPU fft N=7",
        &y_f7.to_c128_vec()?,
        &y_f7_cpu.to_c128_vec()?,
        1e-4,
    );
    assert_c128_close(
        "iGPU vs CPU fft N=3",
        &y_f3.to_c128_vec()?,
        &y_f3_cpu.to_c128_vec()?,
        1e-4,
    );
    assert_c128_close(
        "iGPU vs CPU rfft dim=0 N=5",
        &mat_f0_gpu.to_c128_vec()?,
        &mat_f0_cpu.to_c128_vec()?,
        1e-4,
    );
    assert_c128_close(
        "iGPU ifft(fft) N=7 roundtrip",
        &y_i7.to_c128_vec()?,
        &z_cpu.to_c128_vec()?,
        1e-4,
    );
    assert_f64_close(
        "iGPU irfft(rfft) N=7 roundtrip",
        &x_ir7.to_f64_vec()?,
        &re_a_cpu.to_f64_vec()?,
        1e-4,
    );
    assert_f64_close(
        "iGPU irfft(rfft) N=8 roundtrip",
        &x_r8.to_f64_vec()?,
        &x_pow2_cpu.to_f64_vec()?,
        1e-4,
    );
    assert_f64_close(
        "iGPU stft->istft roundtrip",
        &rec_gpu.to_f64_vec()?,
        &(0..24)
            .map(|i| f64::from(((i as f32) * 0.3).sin()))
            .collect::<Vec<_>>(),
        1e-4,
    );
    Ok(())
}

#[test]
fn istft_window_gradcheck_f64() -> FireResult<()> {
    let n_fft = 8usize;
    let hop = 2usize;
    let n_frames = 5usize;
    let freq = n_fft / 2 + 1;
    let spec_re = Tensor::from_f64(
        &(0..(2 * freq * n_frames))
            .map(|i| ((i as f64) * 0.37 + 0.1).sin())
            .collect::<Vec<_>>(),
        &[2, freq, n_frames],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let spec_im = Tensor::from_f64(
        &(0..(2 * freq * n_frames))
            .map(|i| ((i as f64) * 0.29 - 0.2).cos())
            .collect::<Vec<_>>(),
        &[2, freq, n_frames],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    // Non-uniform positive window so both numerator (`frames * win`) and denominator (`env_trim`)
    // contribute non-zero gradients wrt `window` while satisfying NOLA under finite perturbations.
    let win = Tensor::from_f64(
        &[0.35, 0.55, 0.85, 1.05, 1.15, 0.95, 0.65, 0.45],
        &[n_fft],
        Device::Cpu,
    )?
    .with_requires_grad(true);

    let cfg = GradcheckConfig::default();
    for center in [true, false] {
        gradcheck(
            |xs| {
                let spec = complex(&xs[0], &xs[1])?;
                istft(
                    &spec,
                    n_fft,
                    Some(hop),
                    Some(n_fft),
                    Some(&xs[2]),
                    center,
                    false,
                    Some(true),
                    None,
                )
            },
            &[&spec_re, &spec_im, &win],
            cfg,
        )?;
    }
    Ok(())
}
