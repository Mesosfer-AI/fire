use fire_types::{DType, FireError, Shape, Strides};

use crate::rocm::ops_dispatch::{mock_rocm_launch_count, new_mock_rocm_context};
use crate::rocm::pool::RocmBuffer;
use crate::{StorageBuffer, TensorView};

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i32_bytes(vals: &[i32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32s(buf: &RocmBuffer) -> Vec<f32> {
    let bytes = buf.read_to_host_bytes().expect("d2h");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn read_i64s(buf: &RocmBuffer) -> Vec<i64> {
    let bytes = buf.read_to_host_bytes().expect("d2h");
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| i64::from_le_bytes(c))
        .collect()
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
fn wave12_rocm_21_dispatch_methods_execute_and_verify_math_on_mock_context() {
    let ctx = new_mock_rocm_context(792).expect("mock rocm context");
    let before = mock_rocm_launch_count();

    // 1 & 2. logsumexp fwd + bwd
    let s23 = Shape::new(&[2, 3]);
    let st23 = Strides::contiguous(&s23);
    let s2 = Shape::new(&[2]);
    let st2 = Strides::contiguous(&s2);
    let x_buf = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, -1.0, 0.0, 1.0]))
            .expect("x"),
    );
    let xv = view(&x_buf, &s23, &st23, DType::F32);
    let lse_rb = ctx.run_wave12_logsumexp_fwd(xv, 1, false).expect("lse fwd");
    let lse_vals = read_f32s(&lse_rb);
    let exp0 = 3.0f32 + ((-2.0f32).exp() + (-1.0f32).exp() + 1.0).ln();
    assert!((lse_vals[0] - exp0).abs() < 1e-5);
    let go_buf = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0])).expect("go"));
    let lse_sb = StorageBuffer::Rocm(lse_rb);
    let lse_bwd = ctx
        .run_wave12_logsumexp_bwd(
            view(&go_buf, &s2, &st2, DType::F32),
            xv,
            view(&lse_sb, &s2, &st2, DType::F32),
            1,
        )
        .expect("lse bwd");
    let lse_g = read_f32s(&lse_bwd);
    assert!((lse_g[0] + lse_g[1] + lse_g[2] - 1.0).abs() < 1e-5);
    assert!((lse_g[3] + lse_g[4] + lse_g[5] - 2.0).abs() < 1e-5);

    // 3 & 4. amax/amin fwd + bwd (with tie splitting)
    let tie_buf = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[5.0, 5.0, 1.0, 2.0, 4.0, 4.0]))
            .expect("tie"),
    );
    let tie_v = view(&tie_buf, &s23, &st23, DType::F32);
    let amax_rb = ctx
        .run_wave12_amax_amin_fwd(tie_v, 1, false, true)
        .expect("amax fwd");
    assert_eq!(read_f32s(&amax_rb), vec![5.0, 4.0]);
    let amax_sb = StorageBuffer::Rocm(amax_rb);
    let amax_bwd = ctx
        .run_wave12_amax_amin_bwd(
            view(&go_buf, &s2, &st2, DType::F32),
            tie_v,
            view(&amax_sb, &s2, &st2, DType::F32),
            1,
        )
        .expect("amax bwd");
    assert_eq!(read_f32s(&amax_bwd), vec![0.5, 0.5, 0.0, 0.0, 1.0, 1.0]);

    // 5. nan_reduce
    let nan_buf = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, f32::NAN, 3.0, f32::NAN, 4.0, 6.0]))
            .expect("nan"),
    );
    let nan_mean = ctx
        .run_wave12_nan_reduce(view(&nan_buf, &s23, &st23, DType::F32), 1, true)
        .expect("nanmean");
    assert_eq!(read_f32s(&nan_mean), vec![2.0, 5.0]);

    // 6 & 7. prod fwd + zero-safe bwd
    let prod_buf = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[2.0, 3.0, 4.0, 0.0, 5.0, 6.0]))
            .expect("prod"),
    );
    let prod_v = view(&prod_buf, &s23, &st23, DType::F32);
    let prod_rb = ctx.run_wave12_prod_fwd(prod_v, 1, false).expect("prod fwd");
    assert_eq!(read_f32s(&prod_rb), vec![24.0, 0.0]);
    let prod_bwd = ctx
        .run_wave12_prod_bwd(view(&go_buf, &s2, &st2, DType::F32), prod_v, 1)
        .expect("prod bwd");
    assert_eq!(read_f32s(&prod_bwd), vec![12.0, 8.0, 6.0, 60.0, 0.0, 0.0]);

    // 8. addcmul / addcdiv (with broadcasting)
    let s21 = Shape::new(&[2, 1]);
    let st21 = Strides::contiguous(&s21);
    let s13 = Shape::new(&[1, 3]);
    let st13 = Strides::contiguous(&s13);
    let t1_buf = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[2.0, 3.0])).expect("t1"));
    let t2_buf = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 4.0]))
            .expect("t2"),
    );
    let acm = ctx
        .run_wave12_addcmul_addcdiv(
            xv,
            view(&t1_buf, &s21, &st21, DType::F32),
            view(&t2_buf, &s13, &st13, DType::F32),
            0.5,
            false,
        )
        .expect("addcmul");
    assert_eq!(read_f32s(&acm), vec![2.0, 4.0, 7.0, 0.5, 3.0, 7.0]);

    // 9. predicates + nan_to_num (0=isnan, 1=isinf, 2=isfinite, 3=isposinf, 4=isneginf, 5=nan_to_num, 6=isclose, 7=signbit)
    let s4 = Shape::new(&[4]);
    let st4 = Strides::contiguous(&s4);
    let p_buf = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[
            1.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ]))
        .expect("p"),
    );
    let pv = view(&p_buf, &s4, &st4, DType::F32);
    let isn = ctx
        .run_wave12_predicates(pv, 0, 0.0, 0.0, 0.0)
        .expect("isnan");
    assert_eq!(isn.read_to_host_bytes().expect("d2h"), vec![0, 1, 0, 0]);
    let isf = ctx
        .run_wave12_predicates(pv, 2, 0.0, 0.0, 0.0)
        .expect("isfinite");
    assert_eq!(isf.read_to_host_bytes().expect("d2h"), vec![1, 0, 0, 0]);
    let n2n = ctx
        .run_wave12_predicates(pv, 5, 0.0, 10.0, -10.0)
        .expect("nan_to_num");
    assert_eq!(read_f32s(&n2n), vec![1.0, 0.0, 10.0, -10.0]);
    let sb = ctx
        .run_wave12_predicates(pv, 7, 0.0, 0.0, 0.0)
        .expect("signbit");
    assert_eq!(sb.read_to_host_bytes().expect("d2h"), vec![0, 0, 0, 1]);

    // 10 & 11. scatter_reduce fwd + bwd
    let dst_buf = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[10.0, 20.0, 30.0, 40.0]))
            .expect("dst"),
    );
    let idx_buf = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&i32_bytes(&[0, 1, 1, 3]))
            .expect("idx"),
    );
    let src_buf = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
            .expect("src"),
    );
    let dst_v = view(&dst_buf, &s4, &st4, DType::F32);
    let idx_v = view(&idx_buf, &s4, &st4, DType::I32);
    let src_v = view(&src_buf, &s4, &st4, DType::F32);
    let sc_out = ctx
        .run_wave12_scatter_reduce_fwd(dst_v, 0, idx_v, src_v, 0, true)
        .expect("scatter fwd");
    assert_eq!(read_f32s(&sc_out), vec![11.0, 25.0, 30.0, 44.0]);
    let sc_go = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
            .expect("sc_go"),
    );
    let sc_out_sb = StorageBuffer::Rocm(sc_out);
    let (gd, gs) = ctx
        .run_wave12_scatter_reduce_bwd(
            view(&sc_go, &s4, &st4, DType::F32),
            view(&sc_out_sb, &s4, &st4, DType::F32),
            dst_v,
            0,
            idx_v,
            src_v,
            0,
            true,
        )
        .expect("scatter bwd");
    assert_eq!(read_f32s(&gd), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(read_f32s(&gs), vec![1.0, 2.0, 2.0, 4.0]);

    // 12 & 13. segment_reduce fwd + bwd (0=sum, 1=mean, 2=max, 3=min, 4=prod)
    let len_buf = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[2, 2])).expect("len"));
    let len_v = view(&len_buf, &s2, &st2, DType::I32);
    let seg_out = ctx
        .run_wave12_segment_reduce_fwd(src_v, len_v, 1, None)
        .expect("seg mean fwd");
    assert_eq!(read_f32s(&seg_out), vec![1.5, 3.5]);
    let seg_out_sb = StorageBuffer::Rocm(seg_out);
    let seg_bwd = ctx
        .run_wave12_segment_reduce_bwd(
            view(&go_buf, &s2, &st2, DType::F32),
            view(&seg_out_sb, &s2, &st2, DType::F32),
            src_v,
            len_v,
            1,
        )
        .expect("seg mean bwd");
    assert_eq!(read_f32s(&seg_bwd), vec![0.5, 0.5, 1.0, 1.0]);

    // 14. order_stats (0=median, 1=quantile, 2=kthvalue, 3=mode)
    let (med_v, med_i) = ctx.run_wave12_order_stats(xv, 1, 0, 0.0).expect("median");
    assert_eq!(read_f32s(&med_v), vec![2.0, 0.0]);
    assert_eq!(read_i64s(&med_i), vec![1, 1]);
    let (q_v, _q_i) = ctx
        .run_wave12_order_stats(xv, 1, 1, 0.75)
        .expect("quantile");
    assert_eq!(read_f32s(&q_v), vec![2.5, 0.5]);
    // Non-contiguous transposed view check (shape [3, 2], strides [1, 3])
    let s32 = Shape::new(&[3, 2]);
    let st_t = Strides::new(&[1, 3]);
    let xt_prod = ctx
        .run_wave12_prod_fwd(view(&x_buf, &s32, &st_t, DType::F32), 1, false)
        .expect("non-contiguous prod");
    assert_eq!(read_f32s(&xt_prod), vec![-1.0, 0.0, 3.0]);

    // 15. conv3d_fwd
    let s_c3_in = Shape::new(&[1, 1, 2, 2, 2]);
    let st_c3_in = Strides::contiguous(&s_c3_in);
    let s_c3_w = Shape::new(&[1, 1, 2, 2, 2]);
    let st_c3_w = Strides::contiguous(&s_c3_w);
    let c3_in = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 8])).expect("c3i"));
    let c3_w = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[2.0; 8])).expect("c3w"));
    let c3_out = ctx
        .run_wave12_conv3d_fwd(
            view(&c3_in, &s_c3_in, &st_c3_in, DType::F32),
            view(&c3_w, &s_c3_w, &st_c3_w, DType::F32),
            None,
            [1, 1, 1],
            [0, 0, 0],
            [1, 1, 1],
            1,
        )
        .expect("conv3d");
    assert_eq!(read_f32s(&c3_out), vec![16.0]);

    // 16. conv_transpose2d_fwd
    let s_ct_in = Shape::new(&[1, 1, 1, 1]);
    let st_ct_in = Strides::contiguous(&s_ct_in);
    let s_ct_w = Shape::new(&[1, 1, 2, 2]);
    let st_ct_w = Strides::contiguous(&s_ct_w);
    let ct_in = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[3.0])).expect("cti"));
    let ct_w = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
            .expect("ctw"),
    );
    let ct_out = ctx
        .run_wave12_conv_transpose2d_fwd(
            view(&ct_in, &s_ct_in, &st_ct_in, DType::F32),
            view(&ct_w, &s_ct_w, &st_ct_w, DType::F32),
            None,
            [1, 1],
            [0, 0],
            [0, 0],
            [1, 1],
            1,
        )
        .expect("conv_transpose2d");
    assert_eq!(read_f32s(&ct_out), vec![3.0, 6.0, 9.0, 12.0]);

    // 17, 18, 19. affine_grid + grid_sample fwd + bwd
    let s_th = Shape::new(&[1, 2, 3]);
    let st_th = Strides::contiguous(&s_th);
    let th_buf = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))
            .expect("theta"),
    );
    let grid_rb = ctx
        .run_wave12_affine_grid(
            view(&th_buf, &s_th, &st_th, DType::F32),
            &[1, 1, 2, 2],
            true,
        )
        .expect("affine_grid");
    let s_img = Shape::new(&[1, 1, 2, 2]);
    let st_img = Strides::contiguous(&s_img);
    let s_grid = Shape::new(&[1, 2, 2, 2]);
    let st_grid = Strides::contiguous(&s_grid);
    let grid_sb = StorageBuffer::Rocm(grid_rb);
    let gs_out = ctx
        .run_wave12_grid_sample_fwd(
            view(&ct_w, &s_img, &st_img, DType::F32),
            view(&grid_sb, &s_grid, &st_grid, DType::F32),
            0,
            0,
            true,
        )
        .expect("grid_sample fwd");
    assert_eq!(read_f32s(&gs_out), vec![1.0, 2.0, 3.0, 4.0]);
    let gs_go = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 4])).expect("gsgo"));
    let (gs_gi, gs_gg) = ctx
        .run_wave12_grid_sample_bwd(
            view(&gs_go, &s_img, &st_img, DType::F32),
            view(&ct_w, &s_img, &st_img, DType::F32),
            view(&grid_sb, &s_grid, &st_grid, DType::F32),
            0,
            0,
            true,
        )
        .expect("grid_sample bwd");
    assert_eq!(read_f32s(&gs_gi), vec![1.0, 1.0, 1.0, 1.0]);
    assert_eq!(read_f32s(&gs_gg).len(), 8);

    // 20. fft1d
    let fft_out = ctx
        .run_wave12_fft1d(view(&src_buf, &s4, &st4, DType::F32), 0, false, 1.0)
        .expect("fft1d");
    let fft_vals = read_f32s(&fft_out);
    assert!((fft_vals[0] - 10.0).abs() < 1e-4);
    assert!(fft_vals[1].abs() < 1e-4);

    // 21. csr_spmm
    let s3 = Shape::new(&[3]);
    let st3 = Strides::contiguous(&s3);
    let s22 = Shape::new(&[2, 2]);
    let st22 = Strides::contiguous(&s22);
    let crow = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0, 1, 2])).expect("crow"));
    let col = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0, 1])).expect("col"));
    let vals = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[2.0, 3.0])).expect("val"));
    let rhs = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 4.0, 5.0, 6.0]))
            .expect("rhs"),
    );
    let spmm_out = ctx
        .run_wave12_csr_spmm(
            view(&crow, &s3, &st3, DType::I32),
            view(&col, &s2, &st2, DType::I32),
            view(&vals, &s2, &st2, DType::F32),
            view(&rhs, &s22, &st22, DType::F32),
            2,
            2,
            2,
        )
        .expect("csr_spmm");
    assert_eq!(read_f32s(&spmm_out), vec![2.0, 8.0, 15.0, 18.0]);

    assert!(mock_rocm_launch_count() >= before + 21);
}

#[test]
fn wave12_rocm_remediation_edge_cases_and_parity() {
    let ctx = new_mock_rocm_context(793).expect("mock rocm context");
    let empty_buf = StorageBuffer::Rocm(ctx.alloc_zeroed(0).expect("empty"));

    // 1. segment_reduce_{fwd,bwd}: validate lengths even on total==0 / inner==0 / bad sum
    let s4 = Shape::new(&[4]);
    let st4 = Strides::contiguous(&s4);
    let s2 = Shape::new(&[2]);
    let st2 = Strides::contiguous(&s2);
    let s0 = Shape::new(&[0]);
    let st0 = Strides::contiguous(&s0);
    let s40 = Shape::new(&[4, 0]);
    let st40 = Strides::contiguous(&s40);
    let s20 = Shape::new(&[2, 0]);
    let st20 = Strides::contiguous(&s20);
    let data4 = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
            .expect("data4"),
    );
    let bad_len = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[2, 1])).expect("len"));
    let good_len = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[2, 2])).expect("len"));
    let go2 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0, 1.0])).expect("go2"));
    assert!(matches!(
        ctx.run_wave12_segment_reduce_fwd(
            view(&data4, &s4, &st4, DType::F32),
            view(&bad_len, &s2, &st2, DType::I32),
            0,
            None,
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ctx.run_wave12_segment_reduce_fwd(
            view(&data4, &s4, &st4, DType::F32),
            view(&empty_buf, &s0, &st0, DType::I32),
            0,
            None,
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ctx.run_wave12_segment_reduce_fwd(
            view(&empty_buf, &s40, &st40, DType::F32),
            view(&bad_len, &s2, &st2, DType::I32),
            0,
            None,
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert_eq!(
        ctx.run_wave12_segment_reduce_fwd(
            view(&empty_buf, &s40, &st40, DType::F32),
            view(&good_len, &s2, &st2, DType::I32),
            0,
            None,
        )
        .expect("inner=0 valid lengths")
        .len(),
        0
    );
    assert!(matches!(
        ctx.run_wave12_segment_reduce_bwd(
            view(&go2, &s2, &st2, DType::F32),
            view(&go2, &s2, &st2, DType::F32),
            view(&data4, &s4, &st4, DType::F32),
            view(&bad_len, &s2, &st2, DType::I32),
            0,
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ctx.run_wave12_segment_reduce_bwd(
            view(&empty_buf, &s20, &st20, DType::F32),
            view(&empty_buf, &s20, &st20, DType::F32),
            view(&empty_buf, &s40, &st40, DType::F32),
            view(&bad_len, &s2, &st2, DType::I32),
            0,
        ),
        Err(FireError::InvalidArgument(_))
    ));

    // 2. logsumexp axis==0 -> -inf in fwd, 0-byte in bwd; all--inf bwd -> 0.0 (not NaN)
    let lse_empty = ctx
        .run_wave12_logsumexp_fwd(view(&empty_buf, &s20, &st20, DType::F32), 1, false)
        .expect("lse axis=0 fwd");
    assert_eq!(read_f32s(&lse_empty), vec![f32::NEG_INFINITY; 2]);
    let lse_empty_bwd = ctx
        .run_wave12_logsumexp_bwd(
            view(&go2, &s2, &st2, DType::F32),
            view(&empty_buf, &s20, &st20, DType::F32),
            view(&go2, &s2, &st2, DType::F32),
            1,
        )
        .expect("lse axis=0 bwd");
    assert_eq!(lse_empty_bwd.len(), 0);
    let s12 = Shape::new(&[1, 2]);
    let st12 = Strides::contiguous(&s12);
    let s1 = Shape::new(&[1]);
    let st1 = Strides::contiguous(&s1);
    let ninf2 = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[f32::NEG_INFINITY, f32::NEG_INFINITY]))
            .expect("ninf2"),
    );
    let ninf1 = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[f32::NEG_INFINITY]))
            .expect("ninf1"),
    );
    let one1 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0])).expect("one1"));
    let lse_ninf_bwd = ctx
        .run_wave12_logsumexp_bwd(
            view(&one1, &s1, &st1, DType::F32),
            view(&ninf2, &s12, &st12, DType::F32),
            view(&ninf1, &s1, &st1, DType::F32),
            1,
        )
        .expect("lse all--inf bwd");
    assert_eq!(read_f32s(&lse_ninf_bwd), vec![0.0, 0.0]);

    // 3. amax_amin_bwd PyTorch 2.14.1 alignment (NaN y / ties==0 -> all NaN; 0.0 * inf -> NaN)
    let x12 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[2.0, 1.0])).expect("x12"));
    let y_nan = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[f32::NAN])).expect("ynan"));
    let y_miss = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[5.0])).expect("ymiss"));
    let y_hit = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[2.0])).expect("yhit"));
    let g_inf = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[f32::INFINITY]))
            .expect("ginf"),
    );
    let bwd_nan = ctx
        .run_wave12_amax_amin_bwd(
            view(&one1, &s1, &st1, DType::F32),
            view(&x12, &s12, &st12, DType::F32),
            view(&y_nan, &s1, &st1, DType::F32),
            1,
        )
        .expect("amax bwd y=NaN");
    assert!(read_f32s(&bwd_nan).iter().all(|v| v.is_nan()));
    let bwd_miss = ctx
        .run_wave12_amax_amin_bwd(
            view(&one1, &s1, &st1, DType::F32),
            view(&x12, &s12, &st12, DType::F32),
            view(&y_miss, &s1, &st1, DType::F32),
            1,
        )
        .expect("amax bwd ties==0");
    assert!(read_f32s(&bwd_miss).iter().all(|v| v.is_nan()));
    let bwd_inf = ctx
        .run_wave12_amax_amin_bwd(
            view(&g_inf, &s1, &st1, DType::F32),
            view(&x12, &s12, &st12, DType::F32),
            view(&y_hit, &s1, &st1, DType::F32),
            1,
        )
        .expect("amax bwd g=inf");
    let bwd_inf_v = read_f32s(&bwd_inf);
    assert!(bwd_inf_v[0].is_infinite() && bwd_inf_v[0] > 0.0);
    assert!(bwd_inf_v[1].is_nan());

    // 4. prod_bwd underflow (nzp == 0.0 -> recompute fallback)
    let s13 = Shape::new(&[1, 3]);
    let st13 = Strides::contiguous(&s13);
    let x_uf = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1e-25, 1e-25, 1e25]))
            .expect("x_uf"),
    );
    let pb_uf = ctx
        .run_wave12_prod_bwd(
            view(&one1, &s1, &st1, DType::F32),
            view(&x_uf, &s13, &st13, DType::F32),
            1,
        )
        .expect("prod_bwd underflow");
    let pb_v = read_f32s(&pb_uf);
    assert!((pb_v[0] - 1.0).abs() < 1e-5);
    assert!((pb_v[1] - 1.0).abs() < 1e-5);
    assert_eq!(pb_v[2], 0.0);

    // 5. scatter_reduce_{fwd,bwd} empty index & Amax/Amin untouched NaN slot
    let s22 = Shape::new(&[2, 2]);
    let st22 = Strides::contiguous(&s22);
    let s05 = Shape::new(&[0, 5]);
    let st05 = Strides::contiguous(&s05);
    let s02 = Shape::new(&[0, 2]);
    let st02 = Strides::contiguous(&s02);
    let dst_nan = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, f32::NAN, 3.0, 4.0]))
            .expect("dst_nan"),
    );
    let go_22 = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[10.0, 20.0, 30.0, 40.0]))
            .expect("go_22"),
    );
    let sc_empty_fwd = ctx
        .run_wave12_scatter_reduce_fwd(
            view(&dst_nan, &s22, &st22, DType::F32),
            1,
            view(&empty_buf, &s05, &st05, DType::I32),
            view(&empty_buf, &s02, &st02, DType::F32),
            3,
            true,
        )
        .expect("scatter empty idx fwd");
    let sc_fwd_v = read_f32s(&sc_empty_fwd);
    assert_eq!(sc_fwd_v[0], 1.0);
    assert!(sc_fwd_v[1].is_nan());
    assert_eq!(sc_fwd_v[2], 3.0);
    assert_eq!(sc_fwd_v[3], 4.0);
    let (gd_empty, gs_empty) = ctx
        .run_wave12_scatter_reduce_bwd(
            view(&go_22, &s22, &st22, DType::F32),
            view(&dst_nan, &s22, &st22, DType::F32),
            view(&dst_nan, &s22, &st22, DType::F32),
            1,
            view(&empty_buf, &s05, &st05, DType::I32),
            view(&empty_buf, &s02, &st02, DType::F32),
            3,
            true,
        )
        .expect("scatter empty idx bwd");
    let gd_v = read_f32s(&gd_empty);
    assert_eq!(gd_v[0], 10.0);
    assert!(gd_v[1].is_nan());
    assert_eq!(gd_v[2], 30.0);
    assert_eq!(gd_v[3], 40.0);
    assert_eq!(gs_empty.len(), 0);

    // 6. csr_spmm m > 0, n == 0 validation and error variant decoding
    let s3 = Shape::new(&[3]);
    let st3 = Strides::contiguous(&s3);
    let s30 = Shape::new(&[3, 0]);
    let st30 = Strides::contiguous(&s30);
    let crow_ok = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0, 1, 1])).expect("crow"));
    let crow_bad = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&i32_bytes(&[0, 2, 1]))
            .expect("crow_bad"),
    );
    let crow_short = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&i32_bytes(&[0, 0, 0]))
            .expect("crow_short"),
    );
    let col_ok = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[2])).expect("col_ok"));
    let col_oob = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[3])).expect("col_oob"));
    let val1 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0])).expect("val1"));
    assert_eq!(
        ctx.run_wave12_csr_spmm(
            view(&crow_ok, &s3, &st3, DType::I32),
            view(&col_ok, &s1, &st1, DType::I32),
            view(&val1, &s1, &st1, DType::F32),
            view(&empty_buf, &s30, &st30, DType::F32),
            2,
            3,
            0,
        )
        .expect("csr n=0 ok")
        .len(),
        0
    );
    assert!(matches!(
        ctx.run_wave12_csr_spmm(
            view(&crow_bad, &s3, &st3, DType::I32),
            view(&col_ok, &s1, &st1, DType::I32),
            view(&val1, &s1, &st1, DType::F32),
            view(&empty_buf, &s30, &st30, DType::F32),
            2,
            3,
            0,
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ctx.run_wave12_csr_spmm(
            view(&crow_short, &s3, &st3, DType::I32),
            view(&col_ok, &s1, &st1, DType::I32),
            view(&val1, &s1, &st1, DType::F32),
            view(&empty_buf, &s30, &st30, DType::F32),
            2,
            3,
            0,
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ctx.run_wave12_csr_spmm(
            view(&crow_ok, &s3, &st3, DType::I32),
            view(&col_oob, &s1, &st1, DType::I32),
            view(&val1, &s1, &st1, DType::F32),
            view(&empty_buf, &s30, &st30, DType::F32),
            2,
            3,
            0,
        ),
        Err(FireError::OutOfBounds(_))
    ));

    // 7. amax_amin_fwd & order_stats validate axis==0 / q / k before slices==0 early return
    let s00 = Shape::new(&[0, 0]);
    let st00 = Strides::contiguous(&s00);
    let s03 = Shape::new(&[0, 3]);
    let st03 = Strides::contiguous(&s03);
    assert!(matches!(
        ctx.run_wave12_amax_amin_fwd(view(&empty_buf, &s00, &st00, DType::F32), 1, false, true),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ctx.run_wave12_order_stats(view(&empty_buf, &s00, &st00, DType::F32), 1, 0, 0.0),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ctx.run_wave12_order_stats(view(&empty_buf, &s03, &st03, DType::F32), 1, 1, 1.5),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ctx.run_wave12_order_stats(view(&empty_buf, &s03, &st03, DType::F32), 1, 2, 4.0),
        Err(FireError::InvalidArgument(_))
    ));

    // 8. quantile infinity / wide-range interpolation stability
    let q_inf = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, f32::INFINITY]))
            .expect("q_inf"),
    );
    let (qv0, _) = ctx
        .run_wave12_order_stats(view(&q_inf, &s12, &st12, DType::F32), 1, 1, 0.0)
        .expect("q=0 with +inf");
    assert_eq!(read_f32s(&qv0), vec![1.0]);
    let q_wide = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[-3e38, 3e38]))
            .expect("q_wide"),
    );
    let (qvw, _) = ctx
        .run_wave12_order_stats(view(&q_wide, &s12, &st12, DType::F32), 1, 1, 0.5)
        .expect("q=0.5 wide range");
    assert!(read_f32s(&qvw)[0].is_finite());

    // 9. conv3d_fwd & conv_transpose2d_fwd with c_in==0 preserve bias
    let bias1 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[7.5])).expect("bias1"));
    let sc3_x = Shape::new(&[1, 0, 1, 1, 1]);
    let stc3_x = Strides::contiguous(&sc3_x);
    let sc3_w = Shape::new(&[1, 0, 1, 1, 1]);
    let stc3_w = Strides::contiguous(&sc3_w);
    let c3_zero_in = ctx
        .run_wave12_conv3d_fwd(
            view(&empty_buf, &sc3_x, &stc3_x, DType::F32),
            view(&empty_buf, &sc3_w, &stc3_w, DType::F32),
            Some(view(&bias1, &s1, &st1, DType::F32)),
            [1, 1, 1],
            [0, 0, 0],
            [1, 1, 1],
            1,
        )
        .expect("conv3d c_in=0");
    assert_eq!(read_f32s(&c3_zero_in), vec![7.5]);

    let sct_x = Shape::new(&[1, 0, 1, 1]);
    let stct_x = Strides::contiguous(&sct_x);
    let sct_w = Shape::new(&[0, 1, 1, 1]);
    let stct_w = Strides::contiguous(&sct_w);
    let ct_zero_in = ctx
        .run_wave12_conv_transpose2d_fwd(
            view(&empty_buf, &sct_x, &stct_x, DType::F32),
            view(&empty_buf, &sct_w, &stct_w, DType::F32),
            Some(view(&bias1, &s1, &st1, DType::F32)),
            [1, 1],
            [0, 0],
            [0, 0],
            [1, 1],
            1,
        )
        .expect("conv_transpose2d c_in=0");
    assert_eq!(read_f32s(&ct_zero_in), vec![7.5]);
}

#[test]
fn r13_03_scatter_and_segment_reduce_u64_and_ext_int_regression() {
    let ctx = new_mock_rocm_context(927).expect("mock ctx");

    let u64_bytes =
        |vals: &[u64]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let read_u64s = |buf: &RocmBuffer| -> Vec<u64> {
        buf.read_to_host_bytes()
            .expect("d2h u64")
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect()
    };
    let i16_bytes =
        |vals: &[i16]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let read_i16s = |buf: &RocmBuffer| -> Vec<i16> {
        buf.read_to_host_bytes()
            .expect("d2h i16")
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect()
    };
    let u16_bytes =
        |vals: &[u16]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let read_u16s = |buf: &RocmBuffer| -> Vec<u16> {
        buf.read_to_host_bytes()
            .expect("d2h u16")
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect()
    };
    let u32_bytes =
        |vals: &[u32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let read_u32s = |buf: &RocmBuffer| -> Vec<u32> {
        buf.read_to_host_bytes()
            .expect("d2h u32")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    };

    // 1. CRITICAL-1: U64 scatter_reduce_fwd mean (mode=2), amax (mode=3), amin (mode=4)
    let s2 = Shape::new(&[2]);
    let st2 = Strides::contiguous(&s2);
    let hi = (1u64 << 63) + 10;
    let dst_u64 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&u64_bytes(&[hi, 20])).expect("dst"));
    let src_u64 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&u64_bytes(&[10, hi])).expect("src"));
    let idx_i32 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0, 1])).expect("idx"));

    // mean (mode=2, include_self=true): slot 0 = (hi + 10) / 2 = (1<<62) + 10, slot 1 = (20 + hi) / 2 = (1<<62) + 15
    let mean_out = ctx
        .run_wave12_scatter_reduce_fwd(
            view(&dst_u64, &s2, &st2, DType::U64),
            0,
            view(&idx_i32, &s2, &st2, DType::I32),
            view(&src_u64, &s2, &st2, DType::U64),
            2,
            true,
        )
        .expect("u64 scatter mean");
    assert_eq!(
        read_u64s(&mean_out),
        vec![(1u64 << 62) + 10, (1u64 << 62) + 15]
    );

    // amax (mode=3) & amin (mode=4) must compare unsignedly (hi > 20 > 10)
    let amax_out = ctx
        .run_wave12_scatter_reduce_fwd(
            view(&dst_u64, &s2, &st2, DType::U64),
            0,
            view(&idx_i32, &s2, &st2, DType::I32),
            view(&src_u64, &s2, &st2, DType::U64),
            3,
            true,
        )
        .expect("u64 scatter amax");
    assert_eq!(read_u64s(&amax_out), vec![hi, hi]);

    let amin_out = ctx
        .run_wave12_scatter_reduce_fwd(
            view(&dst_u64, &s2, &st2, DType::U64),
            0,
            view(&idx_i32, &s2, &st2, DType::I32),
            view(&src_u64, &s2, &st2, DType::U64),
            4,
            true,
        )
        .expect("u64 scatter amin");
    assert_eq!(read_u64s(&amin_out), vec![10, 20]);

    // 2. MAJOR-2: segment_reduce_fwd empty-segment identities for I16, U16, U32 & U64 high initial
    let lens_buf = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0, 2])).expect("lens"));

    let d_i16 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i16_bytes(&[-500, 42])).expect("i16"));
    let max_i16 = ctx
        .run_wave12_segment_reduce_fwd(
            view(&d_i16, &s2, &st2, DType::I16),
            view(&lens_buf, &s2, &st2, DType::I32),
            2,
            None,
        )
        .expect("i16 seg max");
    assert_eq!(read_i16s(&max_i16), vec![i16::MIN, 42]);
    let min_i16 = ctx
        .run_wave12_segment_reduce_fwd(
            view(&d_i16, &s2, &st2, DType::I16),
            view(&lens_buf, &s2, &st2, DType::I32),
            3,
            None,
        )
        .expect("i16 seg min");
    assert_eq!(read_i16s(&min_i16), vec![i16::MAX, -500]);

    let d_u16 = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&u16_bytes(&[100, 50000]))
            .expect("u16"),
    );
    let max_u16 = ctx
        .run_wave12_segment_reduce_fwd(
            view(&d_u16, &s2, &st2, DType::U16),
            view(&lens_buf, &s2, &st2, DType::I32),
            2,
            None,
        )
        .expect("u16 seg max");
    assert_eq!(read_u16s(&max_u16), vec![0, 50000]);
    let min_u16 = ctx
        .run_wave12_segment_reduce_fwd(
            view(&d_u16, &s2, &st2, DType::U16),
            view(&lens_buf, &s2, &st2, DType::I32),
            3,
            None,
        )
        .expect("u16 seg min");
    assert_eq!(read_u16s(&min_u16), vec![u16::MAX, 100]);

    let d_u32 = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&u32_bytes(&[7, 3_000_000_000]))
            .expect("u32"),
    );
    let max_u32 = ctx
        .run_wave12_segment_reduce_fwd(
            view(&d_u32, &s2, &st2, DType::U32),
            view(&lens_buf, &s2, &st2, DType::I32),
            2,
            None,
        )
        .expect("u32 seg max");
    assert_eq!(read_u32s(&max_u32), vec![0, 3_000_000_000]);
    let min_u32 = ctx
        .run_wave12_segment_reduce_fwd(
            view(&d_u32, &s2, &st2, DType::U32),
            view(&lens_buf, &s2, &st2, DType::I32),
            3,
            None,
        )
        .expect("u32 seg min");
    assert_eq!(read_u32s(&min_u32), vec![u32::MAX, 7]);

    // U64 segment max with high initial (> 2^63) avoids f64 round-trip corruption
    let init_val = (1u64 << 63) + (1u64 << 54);
    let d_u64 = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&u64_bytes(&[100, init_val + 4096]))
            .expect("u64"),
    );
    let max_u64 = ctx
        .run_wave12_segment_reduce_fwd(
            view(&d_u64, &s2, &st2, DType::U64),
            view(&lens_buf, &s2, &st2, DType::I32),
            2,
            Some(init_val as f64),
        )
        .expect("u64 seg max high init");
    assert_eq!(read_u64s(&max_u64), vec![init_val, init_val + 4096]);
}
