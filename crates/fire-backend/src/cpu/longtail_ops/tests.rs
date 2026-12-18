use std::sync::Arc;

use fire_alloc::CpuSlabPool;
use fire_types::Shape;

use super::*;
use crate::cpu::bytes_to_f64_vec;
use crate::StorageBuffer;
use fire_types::Strides;

fn make_f64_buf(pool: &Arc<CpuSlabPool>, vals: &[f64]) -> StorageBuffer {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::Cpu(pool.alloc_from_bytes(&bytes).expect("alloc f64"))
}

fn make_i32_buf(pool: &Arc<CpuSlabPool>, vals: &[i32]) -> StorageBuffer {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::Cpu(pool.alloc_from_bytes(&bytes).expect("alloc i32"))
}

fn view<'a>(
    buf: &'a StorageBuffer,
    shape: &'a Shape,
    strides: &'a Strides,
    dtype: DType,
) -> TensorView<'a> {
    TensorView {
        buf,
        shape,
        strides,
        offset: 0,
        dtype,
    }
}

#[test]
fn grouped_mm_all_four_modes_and_gradcheck() {
    let pool = CpuSlabPool::new();

    // 1. Ragged2d3d with an empty middle group: A [5, 2], B [3, 2, 2], offs [2, 2, 4]
    let a_vals = vec![1.0, -0.5, 0.25, 2.0, 9.0, 9.0, -1.0, 0.5, 7.0, 7.0];
    let b_vals = vec![
        0.5, -1.0, 1.5, 0.25, // group 0
        3.0, 4.0, 5.0, 6.0, // group 1 (empty)
        -0.75, 2.0, 0.5, -0.5, // group 2
    ];
    let bias_vals = vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.6];
    let offs_vals = vec![2i32, 2, 4];

    let sa = Shape::new(&[5, 2]);
    let sb = Shape::new(&[3, 2, 2]);
    let sbias = Shape::new(&[3, 2]);
    let soffs = Shape::new(&[3]);
    let sta = Strides::contiguous(&sa);
    let stb = Strides::contiguous(&sb);
    let stbias = Strides::contiguous(&sbias);
    let stoffs = Strides::contiguous(&soffs);

    let ba = make_f64_buf(&pool, &a_vals);
    let bb = make_f64_buf(&pool, &b_vals);
    let bbias = make_f64_buf(&pool, &bias_vals);
    let boffs = make_i32_buf(&pool, &offs_vals);

    let (out_shape, out_buf) = run_grouped_mm(
        &pool,
        view(&ba, &sa, &sta, DType::F64),
        view(&bb, &sb, &stb, DType::F64),
        Some(view(&boffs, &soffs, &stoffs, DType::I32)),
        Some(view(&bbias, &sbias, &stbias, DType::F64)),
        None,
    )
    .expect("grouped_mm 2d3d");
    assert_eq!(out_shape.dims(), &[5, 2]);
    let out = bytes_to_f64_vec(out_buf.as_slice()).expect("f64");
    // Trailing row 4 (beyond offs[2]=4) must stay zero.
    assert_eq!(out[8], 0.0);
    assert_eq!(out[9], 0.0);

    // Numerical finite-difference gradcheck for da, db, dbias.
    let g_vals = vec![0.3, -0.7, 1.1, 0.2, -0.4, 0.8, 0.5, -0.9, 1.2, -1.3];
    let sg = Shape::new(&[5, 2]);
    let stg = Strides::contiguous(&sg);
    let bg = make_f64_buf(&pool, &g_vals);
    let (da_opt, db_opt, dbias_opt) = run_grouped_mm_backward(
        &pool,
        view(&bg, &sg, &stg, DType::F64),
        view(&ba, &sa, &sta, DType::F64),
        view(&bb, &sb, &stb, DType::F64),
        Some(view(&boffs, &soffs, &stoffs, DType::I32)),
        true,
        true,
        true,
    )
    .expect("grouped_mm_bwd 2d3d");
    let da = bytes_to_f64_vec(da_opt.expect("da").as_slice()).expect("da f64");
    let db = bytes_to_f64_vec(db_opt.expect("db").as_slice()).expect("db f64");
    let dbias = bytes_to_f64_vec(dbias_opt.expect("dbias").as_slice()).expect("dbias f64");

    let eps = 1e-6;
    let eval_loss = |av: &[f64], bv: &[f64], biv: &[f64]| -> f64 {
        let ta = make_f64_buf(&pool, av);
        let tb = make_f64_buf(&pool, bv);
        let tbi = make_f64_buf(&pool, biv);
        let (_, ob) = run_grouped_mm(
            &pool,
            view(&ta, &sa, &sta, DType::F64),
            view(&tb, &sb, &stb, DType::F64),
            Some(view(&boffs, &soffs, &stoffs, DType::I32)),
            Some(view(&tbi, &sbias, &stbias, DType::F64)),
            None,
        )
        .expect("loss eval");
        bytes_to_f64_vec(ob.as_slice())
            .expect("f64")
            .iter()
            .zip(g_vals.iter())
            .map(|(y, g)| y * g)
            .sum()
    };

    for idx in 0..a_vals.len() {
        let mut ap = a_vals.clone();
        let mut am = a_vals.clone();
        ap[idx] += eps;
        am[idx] -= eps;
        let num = (eval_loss(&ap, &b_vals, &bias_vals) - eval_loss(&am, &b_vals, &bias_vals))
            / (2.0 * eps);
        assert!((da[idx] - num).abs() < 1e-7, "da[{idx}] mismatch");
    }
    for idx in 0..b_vals.len() {
        let mut bp = b_vals.clone();
        let mut bm = b_vals.clone();
        bp[idx] += eps;
        bm[idx] -= eps;
        let num = (eval_loss(&a_vals, &bp, &bias_vals) - eval_loss(&a_vals, &bm, &bias_vals))
            / (2.0 * eps);
        assert!((db[idx] - num).abs() < 1e-7, "db[{idx}] mismatch");
    }
    for idx in 0..bias_vals.len() {
        let mut bip = bias_vals.clone();
        let mut bim = bias_vals.clone();
        bip[idx] += eps;
        bim[idx] -= eps;
        let num =
            (eval_loss(&a_vals, &b_vals, &bip) - eval_loss(&a_vals, &b_vals, &bim)) / (2.0 * eps);
        assert!((dbias[idx] - num).abs() < 1e-7, "dbias[{idx}] mismatch");
    }
}

#[test]
fn renorm_and_backward_gradcheck_p1_p2_p3() {
    let pool = CpuSlabPool::new();
    let x_vals = vec![3.0, -4.0, 0.2, 0.3, -2.5, 1.5];
    let g_vals = vec![0.4, -0.7, 0.9, -0.1, 0.6, 0.2];
    let shape = Shape::new(&[3, 2]);
    let strides = Strides::contiguous(&shape);
    let bx = make_f64_buf(&pool, &x_vals);
    let bg = make_f64_buf(&pool, &g_vals);

    for &p in &[1.0f64, 2.0, 3.0] {
        let maxnorm = 1.5;
        let dx_buf = run_renorm_backward(
            &pool,
            view(&bg, &shape, &strides, DType::F64),
            view(&bx, &shape, &strides, DType::F64),
            p,
            0,
            maxnorm,
        )
        .expect("renorm_bwd");
        let dx = bytes_to_f64_vec(dx_buf.as_slice()).expect("dx");

        let eps = 1e-6;
        for idx in 0..x_vals.len() {
            let mut xp = x_vals.clone();
            let mut xm = x_vals.clone();
            xp[idx] += eps;
            xm[idx] -= eps;
            let bp = make_f64_buf(&pool, &xp);
            let bm = make_f64_buf(&pool, &xm);
            let yp = bytes_to_f64_vec(
                run_renorm(
                    &pool,
                    view(&bp, &shape, &strides, DType::F64),
                    p,
                    0,
                    maxnorm,
                )
                .expect("yp")
                .as_slice(),
            )
            .expect("yp f64");
            let ym = bytes_to_f64_vec(
                run_renorm(
                    &pool,
                    view(&bm, &shape, &strides, DType::F64),
                    p,
                    0,
                    maxnorm,
                )
                .expect("ym")
                .as_slice(),
            )
            .expect("ym f64");
            let lp: f64 = yp.iter().zip(g_vals.iter()).map(|(y, g)| y * g).sum();
            let lm: f64 = ym.iter().zip(g_vals.iter()).map(|(y, g)| y * g).sum();
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (dx[idx] - num).abs() < 1e-6,
                "renorm_backward mismatch at p={p}, idx={idx}: analytical={} vs num={num}",
                dx[idx]
            );
        }
    }
}

#[test]
fn kron_hardshrink_and_unfold1d_backward_smoke() {
    let pool = CpuSlabPool::new();
    // kron 2x2 x 2x2
    let a_vals = vec![1.0, 2.0, 3.0, 4.0];
    let b_vals = vec![0.0, 5.0, 6.0, 7.0];
    let s2 = Shape::new(&[2, 2]);
    let st2 = Strides::contiguous(&s2);
    let ba = make_f64_buf(&pool, &a_vals);
    let bb = make_f64_buf(&pool, &b_vals);
    let (ks, kb) = run_kron(
        &pool,
        view(&ba, &s2, &st2, DType::F64),
        view(&bb, &s2, &st2, DType::F64),
        DType::F64,
    )
    .expect("kron");
    assert_eq!(ks.dims(), &[4, 4]);
    let kv = bytes_to_f64_vec(kb.as_slice()).expect("kron f64");
    assert_eq!(
        kv,
        vec![
            0.0, 5.0, 0.0, 10.0, 6.0, 7.0, 12.0, 14.0, 0.0, 15.0, 0.0, 20.0, 18.0, 21.0, 24.0, 28.0
        ]
    );

    // hardshrink + backward
    let hx_vals = vec![-1.0, -0.5, 0.0, 0.5, 1.5];
    let hg_vals = vec![2.0, 3.0, 4.0, 5.0, 6.0];
    let s5 = Shape::new(&[5]);
    let st5 = Strides::contiguous(&s5);
    let bhx = make_f64_buf(&pool, &hx_vals);
    let bhg = make_f64_buf(&pool, &hg_vals);
    let hy = bytes_to_f64_vec(
        run_hardshrink(&pool, view(&bhx, &s5, &st5, DType::F64), 0.5)
            .expect("hardshrink")
            .as_slice(),
    )
    .expect("hy");
    assert_eq!(hy, vec![-1.0, 0.0, 0.0, 0.0, 1.5]);
    let hdx = bytes_to_f64_vec(
        run_hardshrink_backward(
            &pool,
            view(&bhg, &s5, &st5, DType::F64),
            view(&bhx, &s5, &st5, DType::F64),
            0.5,
        )
        .expect("hardshrink_bwd")
        .as_slice(),
    )
    .expect("hdx");
    assert_eq!(hdx, vec![2.0, 0.0, 0.0, 0.0, 6.0]);

    // unfold1d_view_backward: in_shape [5], dim=0, size=3, step=1 -> grad_out [3, 3]
    let ug_vals = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let sug = Shape::new(&[3, 3]);
    let stug = Strides::contiguous(&sug);
    let bug = make_f64_buf(&pool, &ug_vals);
    let udx = bytes_to_f64_vec(
        run_unfold1d_view_backward(&pool, view(&bug, &sug, &stug, DType::F64), &s5, 0, 3, 1)
            .expect("unfold_bwd")
            .as_slice(),
    )
    .expect("udx");
    // dx[0]=1, dx[1]=2+4=6, dx[2]=3+5+7=15, dx[3]=6+8=14, dx[4]=9
    assert_eq!(udx, vec![1.0, 6.0, 15.0, 14.0, 9.0]);
}
