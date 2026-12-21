use fire_types::{DType, Device, FireResult, Shape, Strides};

use super::super::*;
use super::{assert_close, make_bf16, make_f32, make_i32, make_i64, read_bf16, test_devices, view};
use crate::igpu::kernels_comp_tensor::{is_igpu_native_histc, is_igpu_native_histogram_range};
use crate::{execution_stats, StorageBuffer};

#[test]
fn test_cdist_forward_and_backward_all_p_and_broadcast() -> FireResult<()> {
    for dev in test_devices() {
        let fb_before = execution_stats().cpu_fallback_ops;

        // 1. 2D cdist with identical point pair to verify zero-grad guard (no NaN)
        let x1_data = vec![0.0f32, 0.0, 1.0, 4.0, -2.0, 3.0]; // [3, 2]
        let x2_data = vec![0.0f32, 0.0, 4.0, 0.0]; // [2, 2]
        let s1 = Shape::new(&[3, 2]);
        let st1 = Strides::contiguous(&s1);
        let s2 = Shape::new(&[2, 2]);
        let st2 = Strides::contiguous(&s2);
        let b1 = make_f32(dev, &x1_data)?;
        let b2 = make_f32(dev, &x2_data)?;
        let v1 = view(&b1, &s1, &st1, DType::F32);
        let v2 = view(&b2, &s2, &st2, DType::F32);

        for &p in &[0.0f64, 1.0, 2.0, 3.0, 0.5, f64::INFINITY] {
            let (os, dist_buf) = run_cdist(v1, v2, p)?;
            assert_eq!(os.dims(), &[3, 2]);
            let d_host = dist_buf.copy_to_host_f32()?;
            assert_eq!(d_host[0], 0.0, "identical point dist must be 0 for p={p}");

            if p == 2.0 {
                // (0,0)-(4,0)=4; (1,4)-(0,0)=sqrt(17); (1,4)-(4,0)=5; (-2,3)-(0,0)=sqrt(13); (-2,3)-(4,0)=sqrt(45)
                assert_close(
                    &d_host,
                    &[
                        0.0,
                        4.0,
                        17.0f32.sqrt(),
                        5.0,
                        13.0f32.sqrt(),
                        45.0f32.sqrt(),
                    ],
                    1e-5,
                    "cdist L2",
                );
            } else if p == 1.0 {
                assert_close(&d_host, &[0.0, 4.0, 5.0, 7.0, 5.0, 9.0], 1e-5, "cdist L1");
            } else if p == 0.0 {
                assert_close(&d_host, &[0.0, 1.0, 2.0, 2.0, 2.0, 2.0], 1e-5, "cdist L0");
            } else if p.is_infinite() {
                assert_close(&d_host, &[0.0, 4.0, 4.0, 4.0, 3.0, 6.0], 1e-5, "cdist Linf");
            }

            // Backward with non-uniform grad_out
            let g_data = vec![1.5f32, -0.5, 2.0, 0.75, -1.25, 0.5];
            let gb = make_f32(dev, &g_data)?;
            let ost = Strides::contiguous(&os);
            let (gx1, gx2) = run_cdist_backward(
                view(&gb, &os, &ost, DType::F32),
                v1,
                v2,
                view(&dist_buf, &os, &ost, DType::F32),
                p,
            )?;
            let gx1_h = gx1.copy_to_host_f32()?;
            let gx2_h = gx2.copy_to_host_f32()?;
            assert!(
                gx1_h.iter().all(|v| v.is_finite()) && gx2_h.iter().all(|v| v.is_finite()),
                "cdist backward produced non-finite grad for p={p}"
            );
            if p == 0.0 {
                assert_eq!(gx1_h, vec![0.0; 6]);
                assert_eq!(gx2_h, vec![0.0; 4]);
            }
        }

        // 2. Finite-difference gradient check on smooth non-identical points for p=1, 2, 3, inf
        let p1 = vec![0.3f32, -1.2, 2.4, 0.7, -0.8, 1.5]; // [2, 3]
        let p2 = vec![-0.9f32, 0.5, -0.4, 1.8, -2.1, 0.1]; // [2, 3]
        let gs = vec![0.6f32, -1.1, 0.8, 1.3]; // [2, 2]
        let sp = Shape::new(&[2, 3]);
        let stp = Strides::contiguous(&sp);
        let sgo = Shape::new(&[2, 2]);
        let stgo = Strides::contiguous(&sgo);
        let bp1 = make_f32(dev, &p1)?;
        let bp2 = make_f32(dev, &p2)?;
        let bg = make_f32(dev, &gs)?;

        for &p in &[1.0f64, 2.0, 3.0, f64::INFINITY] {
            let (_, db) = run_cdist(
                view(&bp1, &sp, &stp, DType::F32),
                view(&bp2, &sp, &stp, DType::F32),
                p,
            )?;
            let (gx1, gx2) = run_cdist_backward(
                view(&bg, &sgo, &stgo, DType::F32),
                view(&bp1, &sp, &stp, DType::F32),
                view(&bp2, &sp, &stp, DType::F32),
                view(&db, &sgo, &stgo, DType::F32),
                p,
            )?;
            let gx1_h = gx1.copy_to_host_f32()?;
            let gx2_h = gx2.copy_to_host_f32()?;

            let eps = 1e-3f32;
            let loss_at = |a: &[f32], b: &[f32]| -> FireResult<f32> {
                let ba = make_f32(Device::Cpu, a)?;
                let bb = make_f32(Device::Cpu, b)?;
                let (_, out) = run_cdist(
                    view(&ba, &sp, &stp, DType::F32),
                    view(&bb, &sp, &stp, DType::F32),
                    p,
                )?;
                let dv = out.copy_to_host_f32()?;
                Ok(dv.iter().zip(gs.iter()).map(|(d, g)| d * g).sum())
            };
            for idx in 0..p1.len() {
                let mut ap = p1.clone();
                let mut am = p1.clone();
                ap[idx] += eps;
                am[idx] -= eps;
                let num = (loss_at(&ap, &p2)? - loss_at(&am, &p2)?) / (2.0 * eps);
                assert!(
                    (gx1_h[idx] - num).abs() < 2e-3,
                    "cdist bwd x1 p={p} [{idx}]: got {}, num={num}",
                    gx1_h[idx]
                );

                let mut bp = p2.clone();
                let mut bm = p2.clone();
                bp[idx] += eps;
                bm[idx] -= eps;
                let num2 = (loss_at(&p1, &bp)? - loss_at(&p1, &bm)?) / (2.0 * eps);
                assert!(
                    (gx2_h[idx] - num2).abs() < 2e-3,
                    "cdist bwd x2 p={p} [{idx}]: got {}, num={num2}",
                    gx2_h[idx]
                );
            }
        }

        // 3. Batched broadcast [2, 1, 2, 2] x [1, 3, 2, 2] -> [2, 3, 2, 2] + backward reduction
        let bx1_s = Shape::new(&[2, 1, 2, 2]);
        let bx1_st = Strides::contiguous(&bx1_s);
        let bx2_s = Shape::new(&[1, 3, 2, 2]);
        let bx2_st = Strides::contiguous(&bx2_s);
        let bx1_data: Vec<f32> = (0..8).map(|i| (i as f32) * 0.5 - 1.0).collect();
        let bx2_data: Vec<f32> = (0..12).map(|i| (i as f32) * 0.25 + 0.3).collect();
        let bb1 = make_f32(dev, &bx1_data)?;
        let bb2 = make_f32(dev, &bx2_data)?;
        let (bos, bdist) = run_cdist(
            view(&bb1, &bx1_s, &bx1_st, DType::F32),
            view(&bb2, &bx2_s, &bx2_st, DType::F32),
            2.0,
        )?;
        assert_eq!(bos.dims(), &[2, 3, 2, 2]);
        let bost = Strides::contiguous(&bos);
        let bgo = make_f32(dev, &vec![1.0f32; bos.numel()])?;
        let (bgx1, bgx2) = run_cdist_backward(
            view(&bgo, &bos, &bost, DType::F32),
            view(&bb1, &bx1_s, &bx1_st, DType::F32),
            view(&bb2, &bx2_s, &bx2_st, DType::F32),
            view(&bdist, &bos, &bost, DType::F32),
            2.0,
        )?;
        assert_eq!(bgx1.byte_len(), 8 * 4);
        assert_eq!(bgx2.byte_len(), 12 * 4);

        // Compare iGPU broadcasted backward against CPU reference
        if dev == Device::Igpu {
            let c1 = make_f32(Device::Cpu, &bx1_data)?;
            let c2 = make_f32(Device::Cpu, &bx2_data)?;
            let (_, cdist) = run_cdist(
                view(&c1, &bx1_s, &bx1_st, DType::F32),
                view(&c2, &bx2_s, &bx2_st, DType::F32),
                2.0,
            )?;
            let cgo = make_f32(Device::Cpu, &vec![1.0f32; bos.numel()])?;
            let (cgx1, cgx2) = run_cdist_backward(
                view(&cgo, &bos, &bost, DType::F32),
                view(&c1, &bx1_s, &bx1_st, DType::F32),
                view(&c2, &bx2_s, &bx2_st, DType::F32),
                view(&cdist, &bos, &bost, DType::F32),
                2.0,
            )?;
            assert_close(
                &bgx1.copy_to_host_f32()?,
                &cgx1.copy_to_host_f32()?,
                1e-4,
                "cdist bcast bwd gx1",
            );
            assert_close(
                &bgx2.copy_to_host_f32()?,
                &cgx2.copy_to_host_f32()?,
                1e-4,
                "cdist bcast bwd gx2",
            );
        }

        // 4. Empty M == 0 -> all zeros without touching empty buffer raw_mem
        let e_buf = StorageBuffer::alloc_zeroed(dev, 0)?;
        let em1 = Shape::new(&[2, 0]);
        let em1_st = Strides::contiguous(&em1);
        let em2 = Shape::new(&[3, 0]);
        let em2_st = Strides::contiguous(&em2);
        let (ems, emo) = run_cdist(
            view(&e_buf, &em1, &em1_st, DType::F32),
            view(&e_buf, &em2, &em2_st, DType::F32),
            2.0,
        )?;
        assert_eq!(ems.dims(), &[2, 3]);
        assert_eq!(emo.copy_to_host_f32()?, vec![0.0f32; 6]);

        // 5. F16/BF16 native check
        let bf1 = make_bf16(dev, &[1.0, 2.0, 4.0, 6.0])?;
        let bf2 = make_bf16(dev, &[1.0, 2.0])?;
        let sf1 = Shape::new(&[2, 2]);
        let stf1 = Strides::contiguous(&sf1);
        let sf2 = Shape::new(&[1, 2]);
        let stf2 = Strides::contiguous(&sf2);
        let (_, bf_out) = run_cdist(
            view(&bf1, &sf1, &stf1, DType::BF16),
            view(&bf2, &sf2, &stf2, DType::BF16),
            2.0,
        )?;
        assert_close(&read_bf16(&bf_out)?, &[0.0, 5.0], 0.05, "cdist bf16");

        // Validation errors
        assert!(run_cdist(v1, v2, -1.0).is_err());
        assert!(run_cdist(v1, v2, f64::NAN).is_err());

        if dev == Device::Igpu {
            assert_eq!(
                execution_stats().cpu_fallback_ops,
                fb_before,
                "cdist on iGPU must have zero CPU fallback"
            );
        }
    }
    Ok(())
}

#[test]
fn test_searchsorted_1d_nd_dtypes_and_nan() -> FireResult<()> {
    for dev in test_devices() {
        let fb_before = execution_stats().cpu_fallback_ops;

        // 1D float boundaries with 2D values including duplicates and NaN
        let b_s = Shape::new(&[4]);
        let b_st = Strides::contiguous(&b_s);
        let v_s = Shape::new(&[2, 3]);
        let v_st = Strides::contiguous(&v_s);
        let bb = make_f32(dev, &[1.0, 3.0, 3.0, 7.0])?;
        let vb = make_f32(dev, &[0.0, 3.0, 5.0, 7.0, 9.0, f32::NAN])?;

        let left_i64 = run_searchsorted(
            view(&bb, &b_s, &b_st, DType::F32),
            view(&vb, &v_s, &v_st, DType::F32),
            false,
            false,
        )?;
        assert_eq!(left_i64.copy_to_host_i64()?, vec![0, 1, 3, 3, 4, 4]);

        let right_i32 = run_searchsorted(
            view(&bb, &b_s, &b_st, DType::F32),
            view(&vb, &v_s, &v_st, DType::F32),
            true,
            true,
        )?;
        assert_eq!(right_i32.copy_to_host_i32()?, vec![0, 3, 3, 4, 4, 4]);

        // N-D boundaries [2, 3] with N-D values [2, 2]
        let nb_s = Shape::new(&[2, 3]);
        let nb_st = Strides::contiguous(&nb_s);
        let nv_s = Shape::new(&[2, 2]);
        let nv_st = Strides::contiguous(&nv_s);
        let nbb = make_i64(dev, &[10, 20, 30, -5, 0, 5])?;
        let nvb = make_i64(dev, &[20, 35, -10, 0])?;
        let nd_left = run_searchsorted(
            view(&nbb, &nb_s, &nb_st, DType::I64),
            view(&nvb, &nv_s, &nv_st, DType::I64),
            false,
            false,
        )?;
        assert_eq!(nd_left.copy_to_host_i64()?, vec![1, 3, 0, 1]);
        let nd_right = run_searchsorted(
            view(&nbb, &nb_s, &nb_st, DType::I64),
            view(&nvb, &nv_s, &nv_st, DType::I64),
            true,
            true,
        )?;
        assert_eq!(nd_right.copy_to_host_i32()?, vec![2, 3, 0, 2]);

        // Empty boundaries [0] with non-empty values [3]
        let eb_s = Shape::new(&[0]);
        let eb_st = Strides::contiguous(&eb_s);
        let ev_s = Shape::new(&[3]);
        let ev_st = Strides::contiguous(&ev_s);
        let eb = StorageBuffer::alloc_zeroed(dev, 0)?;
        let ev = make_i32(dev, &[1, 2, 3])?;
        let e_out = run_searchsorted(
            view(&eb, &eb_s, &eb_st, DType::I32),
            view(&ev, &ev_s, &ev_st, DType::I32),
            false,
            true,
        )?;
        assert_eq!(e_out.copy_to_host_i32()?, vec![0, 0, 0]);

        // 0-D scalar value against 1-D boundaries
        let sc_s = Shape::scalar();
        let sc_st = Strides::contiguous(&sc_s);
        let sc_b = make_f32(dev, &[3.0])?;
        let sc_out = run_searchsorted(
            view(&bb, &b_s, &b_st, DType::F32),
            view(&sc_b, &sc_s, &sc_st, DType::F32),
            true,
            false,
        )?;
        assert_eq!(sc_out.copy_to_host_i64()?, vec![3]);

        if dev == Device::Igpu {
            assert_eq!(
                execution_stats().cpu_fallback_ops,
                fb_before,
                "searchsorted on iGPU must have zero CPU fallback"
            );
        }
    }
    Ok(())
}

#[test]
fn test_histc_and_histogram_edge_cases() -> FireResult<()> {
    for dev in test_devices() {
        let fb_before = execution_stats().cpu_fallback_ops;

        // histc: closed right endpoint x == max lands in bins - 1; out-of-range & NaN ignored
        let s = Shape::new(&[7]);
        let st = Strides::contiguous(&s);
        let xb = make_f32(dev, &[-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, f32::NAN])?;
        let h = run_histc(view(&xb, &s, &st, DType::F32), 3, 0.0, 3.0)?;
        assert_close(
            &h.copy_to_host_f32()?,
            &[1.0, 1.0, 2.0],
            1e-6,
            "histc closed max",
        );

        // histc auto-range (min == 0.0 && max == 0.0)
        let s2 = Shape::new(&[4]);
        let st2 = Strides::contiguous(&s2);
        let xb2 = make_f32(dev, &[1.0, 2.0, 1.0, 4.0])?;
        let h_auto = run_histc(view(&xb2, &s2, &st2, DType::F32), 3, 0.0, 0.0)?;
        assert_close(
            &h_auto.copy_to_host_f32()?,
            &[2.0, 1.0, 1.0],
            1e-6,
            "histc auto-range",
        );

        // histc constant input (min == max -> expanded ±1.0)
        let xb_const = make_f32(dev, &[5.0, 5.0, 5.0, 5.0])?;
        let h_const = run_histc(view(&xb_const, &s2, &st2, DType::F32), 4, 0.0, 0.0)?;
        assert_close(
            &h_const.copy_to_host_f32()?,
            &[0.0, 0.0, 4.0, 0.0],
            1e-6,
            "histc constant",
        );

        // histc empty input -> all zeros
        let e_s = Shape::new(&[0]);
        let e_st = Strides::contiguous(&e_s);
        let eb = StorageBuffer::alloc_zeroed(dev, 0)?;
        let h_empty = run_histc(view(&eb, &e_s, &e_st, DType::F32), 3, 0.0, 0.0)?;
        assert_eq!(h_empty.copy_to_host_f32()?, vec![0.0, 0.0, 0.0]);

        // histogram with explicit bin_edges, weight, and density=true
        let xh = make_f32(dev, &[0.5, 1.5, 2.5, 5.0])?;
        let wh = make_f32(dev, &[1.0, 2.0, 3.0, 4.0])?;
        let es = Shape::new(&[3]);
        let est = Strides::contiguous(&es);
        let edges_in = make_f32(dev, &[0.0, 2.0, 5.0])?; // widths: 2.0 and 3.0
        let (hist_w, edges_out) = run_histogram(
            view(&xh, &s2, &st2, DType::F32),
            Some(view(&edges_in, &es, &est, DType::F32)),
            0,
            None,
            Some(view(&wh, &s2, &st2, DType::F32)),
            false,
        )?;
        // bin 0 [0,2): 0.5 (w=1) + 1.5 (w=2) = 3.0
        // bin 1 [2,5]: 2.5 (w=3) + 5.0 (w=4) = 7.0
        assert_close(
            &hist_w.copy_to_host_f32()?,
            &[3.0, 7.0],
            1e-5,
            "histogram weighted",
        );
        assert_close(
            &edges_out.copy_to_host_f32()?,
            &[0.0, 2.0, 5.0],
            1e-5,
            "histogram edges",
        );

        let (hist_d, _) = run_histogram(
            view(&xh, &s2, &st2, DType::F32),
            Some(view(&edges_in, &es, &est, DType::F32)),
            0,
            None,
            Some(view(&wh, &s2, &st2, DType::F32)),
            true,
        )?;
        // total=10.0; bin 0: 3/(10*2)=0.15; bin 1: 7/(10*3)=7/30
        assert_close(
            &hist_d.copy_to_host_f32()?,
            &[0.15, 7.0 / 30.0],
            1e-5,
            "histogram density",
        );

        // histogram empty input auto-range spans [0.0, 1.0] (PyTorch Histogram.cpp:179-180)
        let (he_h, he_e) = run_histogram(
            view(&eb, &e_s, &e_st, DType::F32),
            None,
            2,
            None,
            None,
            false,
        )?;
        assert_close(
            &he_h.copy_to_host_f32()?,
            &[0.0, 0.0],
            1e-6,
            "histogram empty",
        );
        assert_close(
            &he_e.copy_to_host_f32()?,
            &[0.0, 0.5, 1.0],
            1e-6,
            "histogram empty edges",
        );

        // Validation errors
        assert!(run_histc(view(&xb, &s, &st, DType::F32), 0, 0.0, 1.0).is_err());
        let bad_edges = make_f32(dev, &[0.0, 3.0, 2.0])?;
        assert!(run_histogram(
            view(&xh, &s2, &st2, DType::F32),
            Some(view(&bad_edges, &es, &est, DType::F32)),
            0,
            None,
            None,
            false,
        )
        .is_err());

        if dev == Device::Igpu {
            assert_eq!(
                execution_stats().cpu_fallback_ops,
                fb_before,
                "histc/histogram on iGPU must have zero CPU fallback"
            );
        }
    }
    Ok(())
}

#[test]
fn test_isin_float_int_bool_and_empty() -> FireResult<()> {
    for dev in test_devices() {
        let fb_before = execution_stats().cpu_fallback_ops;

        // Float with -0.0 == +0.0 and NaN != NaN
        let es = Shape::new(&[5]);
        let est = Strides::contiguous(&es);
        let ts = Shape::new(&[3]);
        let tst = Strides::contiguous(&ts);
        let eb = make_f32(dev, &[-0.0, 1.0, 2.0, f32::NAN, 4.0])?;
        let tb = make_f32(dev, &[0.0, f32::NAN, 4.0])?;
        let res = run_isin(
            view(&eb, &es, &est, DType::F32),
            view(&tb, &ts, &tst, DType::F32),
            false,
        )?;
        assert_eq!(
            res.copy_to_host_bool()?,
            vec![true, false, false, false, true]
        );
        let inv = run_isin(
            view(&eb, &es, &est, DType::F32),
            view(&tb, &ts, &tst, DType::F32),
            true,
        )?;
        assert_eq!(
            inv.copy_to_host_bool()?,
            vec![false, true, true, true, false]
        );

        // I64 exact 64-bit comparison (values > 2^53 that would collide in f32/f64!)
        let i_s = Shape::new(&[3]);
        let i_st = Strides::contiguous(&i_s);
        let i_t = Shape::new(&[2]);
        let i_tst = Strides::contiguous(&i_t);
        let big = (1i64 << 60) + 1;
        let big2 = (1i64 << 60) + 2;
        let ieb = make_i64(dev, &[big, big2, -42])?;
        let itb = make_i64(dev, &[big, 7])?;
        let ires = run_isin(
            view(&ieb, &i_s, &i_st, DType::I64),
            view(&itb, &i_t, &i_tst, DType::I64),
            false,
        )?;
        assert_eq!(ires.copy_to_host_bool()?, vec![true, false, false]);

        // Empty test_elements with invert=false and invert=true
        let empty_s = Shape::new(&[0]);
        let empty_st = Strides::contiguous(&empty_s);
        let empty_b = StorageBuffer::alloc_zeroed(dev, 0)?;
        let r_f = run_isin(
            view(&ieb, &i_s, &i_st, DType::I64),
            view(&empty_b, &empty_s, &empty_st, DType::I64),
            false,
        )?;
        assert_eq!(r_f.copy_to_host_bool()?, vec![false, false, false]);
        let r_t = run_isin(
            view(&ieb, &i_s, &i_st, DType::I64),
            view(&empty_b, &empty_s, &empty_st, DType::I64),
            true,
        )?;
        assert_eq!(r_t.copy_to_host_bool()?, vec![true, true, true]);

        if dev == Device::Igpu {
            assert_eq!(
                execution_stats().cpu_fallback_ops,
                fb_before,
                "isin on iGPU must have zero CPU fallback"
            );
        }
    }
    Ok(())
}

#[test]
fn test_ar10_m4_exact_int_float_compare_and_int_histc() -> FireResult<()> {
    for dev in test_devices() {
        let fb_before = execution_stats().cpu_fallback_ops;

        // 1. Mixed (I32/I64, F32) searchsorted & isin above 2^24 (no f32 truncation!)
        let b32_s = Shape::new(&[4]);
        let b32_st = Strides::contiguous(&b32_s);
        let b32 = make_i32(dev, &[16_777_215, 16_777_216, 16_777_217, 16_777_218])?;
        let vf_s = Shape::new(&[3]);
        let vf_st = Strides::contiguous(&vf_s);
        let vf = make_f32(dev, &[16_777_216.0, 16_777_218.0, f32::NAN])?;

        let ss_l = run_searchsorted(
            view(&b32, &b32_s, &b32_st, DType::I32),
            view(&vf, &vf_s, &vf_st, DType::F32),
            false,
            false,
        )?;
        assert_eq!(ss_l.copy_to_host_i64()?, vec![1, 3, 4]);
        let ss_r = run_searchsorted(
            view(&b32, &b32_s, &b32_st, DType::I32),
            view(&vf, &vf_s, &vf_st, DType::F32),
            true,
            false,
        )?;
        assert_eq!(ss_r.copy_to_host_i64()?, vec![2, 4, 4]);

        // Reverse direction: F32 boundaries vs I64 values above 2^53 and at i64::MIN/MAX
        let bf_s = Shape::new(&[3]);
        let bf_st = Strides::contiguous(&bf_s);
        let two_60 = 1i64 << 60;
        let bf = make_f32(
            dev,
            &[
                -(9_223_372_036_854_775_808.0f32),
                two_60 as f32,
                f32::INFINITY,
            ],
        )?;
        let vi64_s = Shape::new(&[5]);
        let vi64_st = Strides::contiguous(&vi64_s);
        let vi64 = make_i64(dev, &[i64::MIN, two_60 - 1, two_60, two_60 + 1, i64::MAX])?;
        let ss_rev = run_searchsorted(
            view(&bf, &bf_s, &bf_st, DType::F32),
            view(&vi64, &vi64_s, &vi64_st, DType::I64),
            false,
            false,
        )?;
        assert_eq!(ss_rev.copy_to_host_i64()?, vec![0, 1, 1, 2, 2]);
        let ss_rev_r = run_searchsorted(
            view(&bf, &bf_s, &bf_st, DType::F32),
            view(&vi64, &vi64_s, &vi64_st, DType::I64),
            true,
            false,
        )?;
        assert_eq!(ss_rev_r.copy_to_host_i64()?, vec![1, 1, 2, 2, 2]);

        // isin mixed (I64, F32) and (F32, I32) without 24-bit truncation
        let in1 = run_isin(
            view(&vi64, &vi64_s, &vi64_st, DType::I64),
            view(&bf, &bf_s, &bf_st, DType::F32),
            false,
        )?;
        assert_eq!(
            in1.copy_to_host_bool()?,
            vec![true, false, true, false, false]
        );
        let in2 = run_isin(
            view(&b32, &b32_s, &b32_st, DType::I32),
            view(&vf, &vf_s, &vf_st, DType::F32),
            false,
        )?;
        assert_eq!(in2.copy_to_host_bool()?, vec![false, true, false, true]);

        // 2. Native integer histc on I32 & I64 above 2^24 (no f32 truncation!)
        let hi32_s = Shape::new(&[5]);
        let hi32_st = Strides::contiguous(&hi32_s);
        let hi32_x = make_i32(
            dev,
            &[16_777_216, 16_777_217, 16_777_218, 16_777_219, 16_777_220],
        )?;
        let hi32 = run_histc(
            view(&hi32_x, &hi32_s, &hi32_st, DType::I32),
            4,
            16_777_216.0,
            16_777_220.0,
        )?;
        assert_eq!(hi32.copy_to_host_i32()?, vec![1, 1, 1, 2]);

        // I64 auto-range with full 64-bit dynamic range [i64::MIN, i64::MAX] (128-bit mul_hi path)
        let hi64_s = Shape::new(&[4]);
        let hi64_st = Strides::contiguous(&hi64_s);
        let hi64_x = make_i64(dev, &[i64::MIN, -1, 0, i64::MAX])?;
        let hi64 = run_histc(view(&hi64_x, &hi64_s, &hi64_st, DType::I64), 2, 0.0, 0.0)?;
        assert_eq!(hi64.copy_to_host_i64()?, vec![2, 2]);

        // I64 auto-range near 2^60 where f32/f64 would lose low bits
        let hi64_hi = make_i64(dev, &[two_60, two_60 + 1, two_60 + 2, two_60 + 3])?;
        let hi64_r = run_histc(view(&hi64_hi, &hi64_s, &hi64_st, DType::I64), 3, 5.0, 5.0)?;
        assert_eq!(hi64_r.copy_to_host_i64()?, vec![1, 1, 2]);

        // I64 constant i64::MAX auto-range (must not overflow i64)
        let hi64_max = make_i64(dev, &[i64::MAX, i64::MAX, i64::MAX, i64::MAX])?;
        let hi64_c = run_histc(view(&hi64_max, &hi64_s, &hi64_st, DType::I64), 4, 0.0, 0.0)?;
        assert_eq!(hi64_c.copy_to_host_i64()?, vec![0, 0, 4, 0]);

        if dev == Device::Igpu {
            assert_eq!(
                execution_stats().cpu_fallback_ops,
                fb_before,
                "M4 exact mixed compare and exact integer histc must stay native iGPU zero-fallback"
            );
        }

        // Explicit fractional bounds on I32 exceed exact f32 integer precision, so iGPU
        // cleanly routes them to the exact f64 CPU path (tested on CPU here to avoid
        // mutating the process-global `CPU_FALLBACK_OPS` counter during parallel tests).
        assert!(
            !is_igpu_native_histc(DType::I32, 16_777_215.5, 16_777_218.5),
            "fractional bounds on I32 must route to exact CPU f64 path on iGPU"
        );
        if dev == Device::Cpu {
            let frac_x = make_i32(Device::Cpu, &[16_777_216, 16_777_217, 16_777_218])?;
            let fs = Shape::new(&[3]);
            let fst = Strides::contiguous(&fs);
            let frac_h = run_histc(
                view(&frac_x, &fs, &fst, DType::I32),
                2,
                16_777_215.5,
                16_777_218.5,
            )?;
            assert_eq!(frac_h.copy_to_host_i32()?, vec![1, 2]);
        }
    }
    Ok(())
}

#[test]
fn test_ar10_m5_and_minor7_hist_autorange_and_f32_overflow() -> FireResult<()> {
    for dev in test_devices() {
        let fb_before = execution_stats().cpu_fallback_ops;

        // 1. histc triggers auto-range for ANY min == max (not just 0.0 == 0.0)
        let s4 = Shape::new(&[4]);
        let st4 = Strides::contiguous(&s4);
        let x = make_f32(dev, &[1.0, 2.0, 1.0, 4.0])?;
        let h_eq = run_histc(view(&x, &s4, &st4, DType::F32), 3, 5.0, 5.0)?;
        assert_close(
            &h_eq.copy_to_host_f32()?,
            &[2.0, 1.0, 1.0],
            1e-6,
            "histc min==max!=0 auto-range",
        );

        // 2. histc constant 2^23 (8_388_608.0f32) expands by ±1.0 (NOT ±0.5!), placing all
        // values at exact midpoint bin 2 instead of bin 3 (ULP above 2^23 is 1.0 in f32).
        let c23 = make_f32(dev, &[8_388_608.0, 8_388_608.0, 8_388_608.0, 8_388_608.0])?;
        let h_c23 = run_histc(view(&c23, &s4, &st4, DType::F32), 4, 0.0, 0.0)?;
        assert_close(
            &h_c23.copy_to_host_f32()?,
            &[0.0, 0.0, 4.0, 0.0],
            1e-6,
            "histc constant ±1.0 pad",
        );

        // 3. histogram constant non-empty range still expands by ±0.5
        let s2 = Shape::new(&[2]);
        let st2 = Strides::contiguous(&s2);
        let xc = make_f32(dev, &[5.0, 5.0])?;
        let (hc, ec) = run_histogram(view(&xc, &s2, &st2, DType::F32), None, 2, None, None, false)?;
        assert_close(
            &hc.copy_to_host_f32()?,
            &[0.0, 2.0],
            1e-6,
            "histogram const hist",
        );
        assert_close(
            &ec.copy_to_host_f32()?,
            &[4.5, 5.0, 5.5],
            1e-6,
            "histogram const edges ±0.5",
        );

        // 4. Non-empty all-NaN input with auto-range returns Err(InvalidArgument) for both
        let nan_b = make_f32(dev, &[f32::NAN, f32::NAN])?;
        assert!(run_histc(view(&nan_b, &s2, &st2, DType::F32), 4, 0.0, 0.0).is_err());
        assert!(run_histc(view(&nan_b, &s2, &st2, DType::F32), 4, 3.0, 3.0).is_err());
        assert!(run_histogram(
            view(&nan_b, &s2, &st2, DType::F32),
            None,
            4,
            None,
            None,
            false,
        )
        .is_err());

        if dev == Device::Igpu {
            assert_eq!(
                execution_stats().cpu_fallback_ops,
                fb_before,
                "M5 histc/histogram auto-range cases must have zero CPU fallback on iGPU"
            );
        }

        // 5. Minor #7: finite f64 bounds overflowing f32 route cleanly to the exact CPU f64
        // path (verify guard on all devices and exact computation on CPU to avoid racing
        // process-global `CPU_FALLBACK_OPS` across concurrent zero-fallback unit tests).
        assert!(
            !is_igpu_native_histc(DType::F32, -1e300, 1e300),
            "histc f64 bounds overflowing f32::MAX must route to CPU f64 path"
        );
        assert!(
            !is_igpu_native_histogram_range(Some((-1e300, 1e300))),
            "histogram f64 range overflowing f32::MAX must route to CPU f64 path"
        );
        if dev == Device::Cpu {
            let h_ovf = run_histc(view(&x, &s4, &st4, DType::F32), 2, -1e300, 1e300)?;
            assert_close(
                &h_ovf.copy_to_host_f32()?,
                &[0.0, 4.0],
                1e-6,
                "histc f64 range > f32::MAX",
            );
            let (hg_ovf, _eg_ovf) = run_histogram(
                view(&x, &s4, &st4, DType::F32),
                None,
                2,
                Some((-1e300, 1e300)),
                None,
                false,
            )?;
            assert_close(
                &hg_ovf.copy_to_host_f32()?,
                &[0.0, 4.0],
                1e-6,
                "histogram f64 range > f32::MAX",
            );
        }
    }
    Ok(())
}
