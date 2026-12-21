//! Unit tests for CUDA spatial backward, MoE grouped GEMM, and long-tail kernel dispatch.

use fire_types::{DType, Shape, Strides};

use super::grouped_gemm::{encode_scale_a_layout_for_kernel, encode_scale_b_layout_for_kernel};
use crate::cpu::longtail_ops::GroupedMmMode;
use crate::cpu::spatial_ext::{Conv3dParams, ConvTranspose2dParams};
use crate::cuda::ops_dispatch::{mock_cuda_launch_count, new_mock_cuda_context};
use crate::cuda::pool::CudaBuffer;
use crate::{StorageBuffer, TensorView};

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn i32_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn i16_bytes(vals: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn read_f32s(buf: &CudaBuffer) -> Vec<f32> {
    let bytes = buf.read_to_host_bytes().expect("d2h");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn read_i16s(buf: &CudaBuffer) -> Vec<i16> {
    let bytes = buf.read_to_host_bytes().expect("d2h");
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes(*c))
        .collect()
}

fn view_of<'a>(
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
fn wave13_cuda_spatial_and_longtail_kernels_execute_on_mock_context() {
    let ctx = new_mock_cuda_context(0).expect("mock cuda ctx");
    let launches_before = mock_cuda_launch_count();

    // conv3d_backward
    let x_sh = Shape::new(&[1, 1, 2, 2, 2]);
    let x_st = Strides::contiguous(&x_sh);
    let w_sh = Shape::new(&[1, 1, 2, 2, 2]);
    let w_st = Strides::contiguous(&w_sh);
    let go_sh = Shape::new(&[1, 1, 1, 1, 1]);
    let go_st = Strides::contiguous(&go_sh);
    let xb = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]))
            .expect("x"),
    );
    let wb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 8])).expect("w"));
    let gob = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[2.0])).expect("go"));
    let (gx, gw, gb) = ctx
        .run_conv3d_backward(
            view_of(&gob, &go_sh, &go_st, DType::F32),
            view_of(&xb, &x_sh, &x_st, DType::F32),
            view_of(&wb, &w_sh, &w_st, DType::F32),
            true,
            Conv3dParams::default(),
        )
        .expect("conv3d_bwd");
    assert_eq!(read_f32s(&gx), vec![2.0; 8]);
    assert_eq!(
        read_f32s(&gw),
        vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
    );
    assert_eq!(read_f32s(&gb.expect("gb")), vec![2.0]);

    // conv_transpose2d_backward
    let tx_sh = Shape::new(&[1, 1, 2, 2]);
    let tx_st = Strides::contiguous(&tx_sh);
    let tw_sh = Shape::new(&[1, 1, 2, 2]);
    let tw_st = Strides::contiguous(&tw_sh);
    let tgo_sh = Shape::new(&[1, 1, 3, 3]);
    let tgo_st = Strides::contiguous(&tgo_sh);
    let txb = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
            .expect("tx"),
    );
    let twb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 4])).expect("tw"));
    let tgob = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 9])).expect("tgo"));
    let (tgx, tgw, tgb) = ctx
        .run_conv_transpose2d_backward(
            view_of(&tgob, &tgo_sh, &tgo_st, DType::F32),
            view_of(&txb, &tx_sh, &tx_st, DType::F32),
            view_of(&twb, &tw_sh, &tw_st, DType::F32),
            true,
            ConvTranspose2dParams::default(),
        )
        .expect("conv_transpose2d_bwd");
    assert_eq!(read_f32s(&tgx), vec![4.0; 4]);
    assert_eq!(read_f32s(&tgw), vec![10.0; 4]);
    assert_eq!(read_f32s(&tgb.expect("tgb")), vec![9.0]);

    // im2col_unfold2d + col2im_fold2d
    let img_sh = Shape::new(&[1, 1, 3, 3]);
    let img_st = Strides::contiguous(&img_sh);
    let img_b = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]))
            .expect("img"),
    );
    let (col_sh, col_buf) = ctx
        .run_im2col_unfold2d(
            view_of(&img_b, &img_sh, &img_st, DType::F32),
            [2, 2],
            [1, 1],
            [0, 0],
            [1, 1],
        )
        .expect("unfold2d");
    assert_eq!(col_sh.dims(), &[1, 4, 4]);
    let col_st = Strides::contiguous(&col_sh);
    let col_sb = StorageBuffer::Cuda(col_buf);
    let (fold_sh, fold_buf) = ctx
        .run_col2im_fold2d(
            view_of(&col_sb, &col_sh, &col_st, DType::F32),
            [3, 3],
            [2, 2],
            [1, 1],
            [0, 0],
            [1, 1],
        )
        .expect("fold2d");
    assert_eq!(fold_sh.dims(), &[1, 1, 3, 3]);
    // Center pixel appears in 4 windows: 5 * 4 = 20.
    assert_eq!(read_f32s(&fold_buf)[4], 20.0);

    // adaptive_avg_pool2d_backward + adaptive_max_pool2d_backward
    let pool_in = Shape::new(&[1, 1, 2, 2]);
    let pool_go_sh = Shape::new(&[1, 1, 1, 1]);
    let pool_go_st = Strides::contiguous(&pool_go_sh);
    let pool_go_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[8.0])).expect("pgo"));
    let avg_gi = ctx
        .run_adaptive_avg_pool2d_backward(
            view_of(&pool_go_b, &pool_go_sh, &pool_go_st, DType::F32),
            &pool_in,
        )
        .expect("adaptive_avg_bwd");
    assert_eq!(read_f32s(&avg_gi), vec![2.0, 2.0, 2.0, 2.0]);

    let idx_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&i32_bytes(&[3])).expect("pidx"));
    let max_gi = ctx
        .run_adaptive_max_pool2d_backward(
            view_of(&pool_go_b, &pool_go_sh, &pool_go_st, DType::F32),
            view_of(&idx_b, &pool_go_sh, &pool_go_st, DType::I32),
            &pool_in,
        )
        .expect("adaptive_max_bwd");
    assert_eq!(read_f32s(&max_gi), vec![0.0, 0.0, 0.0, 8.0]);

    // grouped_mm (2D x 3D ragged) + scaled_grouped_mm + grouped_mm_backward
    let a_sh = Shape::new(&[3, 2]);
    let a_st = Strides::contiguous(&a_sh);
    let b_sh = Shape::new(&[2, 2, 2]);
    let b_st = Strides::contiguous(&b_sh);
    let o_sh = Shape::new(&[2]);
    let o_st = Strides::contiguous(&o_sh);
    let ab = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
            .expect("a"),
    );
    let bb = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0]))
            .expect("b"),
    );
    let ob = StorageBuffer::Cuda(ctx.alloc_from_bytes(&i32_bytes(&[1, 3])).expect("offs"));
    let (gmm_sh, gmm_buf) = ctx
        .run_grouped_mm(
            view_of(&ab, &a_sh, &a_st, DType::F32),
            view_of(&bb, &b_sh, &b_st, DType::F32),
            Some(view_of(&ob, &o_sh, &o_st, DType::I32)),
            None,
            None,
        )
        .expect("grouped_mm");
    assert_eq!(gmm_sh.dims(), &[3, 2]);
    assert_eq!(read_f32s(&gmm_buf), vec![1.0, 2.0, 6.0, 8.0, 10.0, 12.0]);

    let sc_sh = Shape::new(&[1]);
    let sc_st = Strides::contiguous(&sc_sh);
    let sc_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[0.5])).expect("scale"));
    let (_, sgmm_buf) = ctx
        .run_scaled_grouped_mm(
            view_of(&ab, &a_sh, &a_st, DType::F32),
            view_of(&bb, &b_sh, &b_st, DType::F32),
            view_of(&sc_b, &sc_sh, &sc_st, DType::F32),
            view_of(&sc_b, &sc_sh, &sc_st, DType::F32),
            Some(view_of(&ob, &o_sh, &o_st, DType::I32)),
            None,
            Some(DType::F32),
        )
        .expect("scaled_grouped_mm");
    assert_eq!(read_f32s(&sgmm_buf), vec![0.25, 0.5, 1.5, 2.0, 2.5, 3.0]);

    let gmm_go_st = Strides::contiguous(&gmm_sh);
    let gmm_go_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 6])).expect("ggo"));
    let (da, db, dbias) = ctx
        .run_grouped_mm_backward(
            view_of(&gmm_go_b, &gmm_sh, &gmm_go_st, DType::F32),
            view_of(&ab, &a_sh, &a_st, DType::F32),
            view_of(&bb, &b_sh, &b_st, DType::F32),
            Some(view_of(&ob, &o_sh, &o_st, DType::I32)),
            true,
            true,
            true,
        )
        .expect("grouped_mm_bwd");
    assert_eq!(
        read_f32s(&da.expect("da")),
        vec![1.0, 1.0, 2.0, 2.0, 2.0, 2.0]
    );
    assert_eq!(read_f32s(&db.expect("db")).len(), 8);
    assert_eq!(read_f32s(&dbias.expect("dbias")), vec![1.0, 1.0, 2.0, 2.0]);

    // kron (including I16!)
    let k_sh = Shape::new(&[2]);
    let k_st = Strides::contiguous(&k_sh);
    let ka = StorageBuffer::Cuda(ctx.alloc_from_bytes(&i16_bytes(&[2, -3])).expect("ka"));
    let kb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&i16_bytes(&[4, 5])).expect("kb"));
    let (k_out_sh, k_out) = ctx
        .run_kron(
            view_of(&ka, &k_sh, &k_st, DType::I16),
            view_of(&kb, &k_sh, &k_st, DType::I16),
            DType::I16,
        )
        .expect("kron i16");
    assert_eq!(k_out_sh.dims(), &[4]);
    assert_eq!(read_i16s(&k_out), vec![8, 10, -12, -15]);

    // renorm fwd/bwd + hardshrink fwd/bwd + unfold1d_view_backward
    let r_sh = Shape::new(&[2, 2]);
    let r_st = Strides::contiguous(&r_sh);
    let rb = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[3.0, 4.0, 0.5, 0.0]))
            .expect("rb"),
    );
    let r_out = ctx
        .run_renorm(view_of(&rb, &r_sh, &r_st, DType::F32), 2.0, 0, 1.0)
        .expect("renorm");
    let r_vals = read_f32s(&r_out);
    assert!((r_vals[0] - 0.6).abs() < 1e-4);
    assert!((r_vals[1] - 0.8).abs() < 1e-4);
    assert!((r_vals[2] - 0.5).abs() < 1e-5);
    let r_go = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 4])).expect("rgo"));
    let r_gi = ctx
        .run_renorm_backward(
            view_of(&r_go, &r_sh, &r_st, DType::F32),
            view_of(&rb, &r_sh, &r_st, DType::F32),
            2.0,
            0,
            1.0,
        )
        .expect("renorm_bwd");
    assert_eq!(read_f32s(&r_gi).len(), 4);

    let hs_out = ctx
        .run_hardshrink(view_of(&rb, &r_sh, &r_st, DType::F32), 1.0)
        .expect("hardshrink");
    assert_eq!(read_f32s(&hs_out), vec![3.0, 4.0, 0.0, 0.0]);
    let hs_gi = ctx
        .run_hardshrink_backward(
            view_of(&r_go, &r_sh, &r_st, DType::F32),
            view_of(&rb, &r_sh, &r_st, DType::F32),
            1.0,
        )
        .expect("hardshrink_bwd");
    assert_eq!(read_f32s(&hs_gi), vec![1.0, 1.0, 0.0, 0.0]);

    let u_in_sh = Shape::new(&[4]);
    let u_go_sh = Shape::new(&[3, 2]);
    let u_go_st = Strides::contiguous(&u_go_sh);
    let u_go_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 6])).expect("ugo"));
    let u_gi = ctx
        .run_unfold1d_view_backward(
            view_of(&u_go_b, &u_go_sh, &u_go_st, DType::F32),
            &u_in_sh,
            0,
            2,
            1,
        )
        .expect("unfold1d_bwd");
    assert_eq!(read_f32s(&u_gi), vec![1.0, 2.0, 2.0, 1.0]);

    assert!(
        mock_cuda_launch_count() > launches_before,
        "every Wave 13 CUDA op must launch NVRTC kernels"
    );
}

#[test]
fn ragged2d2d_1d_scale_b_resolves_per_axis_before_per_group() {
    let ctx = new_mock_cuda_context(0).expect("mock ctx");
    let sh = Shape::new(&[3]);
    let st = Strides::contiguous(&sh);
    let buf = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0]))
            .expect("sb"),
    );
    let sb_view = view_of(&buf, &sh, &st, DType::F32);

    let r2d2d = GroupedMmMode::Ragged2d2d {
        m: 2,
        total_k: 4,
        g: 3,
        n: 3,
    };
    assert_eq!(
        encode_scale_b_layout_for_kernel(&sb_view, r2d2d, "test").expect("r2d2d scale_b"),
        (3, 0, 1),
        "Ragged2d2d 1D scale_b when g == n must resolve to PerAxis (mode 3) before PerGroup"
    );

    let batched = GroupedMmMode::Batched3d3d {
        g: 3,
        m: 2,
        k: 4,
        n: 3,
    };
    assert_eq!(
        encode_scale_b_layout_for_kernel(&sb_view, batched, "test").expect("batched scale_b"),
        (2, 1, 0),
        "Batched3d3d 1D scale_b when g == n continues to resolve to PerGroup (mode 2)"
    );
}

#[test]
fn ragged2d2d_2d_scale_a_resolves_per_axis_before_per_group() {
    let ctx = new_mock_cuda_context(0).expect("mock ctx");
    let sh = Shape::new(&[3, 1]);
    let st = Strides::contiguous(&sh);
    let buf = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0]))
            .expect("sa"),
    );
    let sa_view = view_of(&buf, &sh, &st, DType::F32);

    let r2d2d_eq = GroupedMmMode::Ragged2d2d {
        m: 3,
        total_k: 4,
        g: 3,
        n: 2,
    };
    assert_eq!(
        encode_scale_a_layout_for_kernel(&sa_view, r2d2d_eq, "test").expect("r2d2d scale_a"),
        (3, 0, 1),
        "Ragged2d2d 2D [m, 1] scale_a when m == g must resolve to PerAxis (mode 3) before PerGroupAxis"
    );

    let r2d2d_diff = GroupedMmMode::Ragged2d2d {
        m: 2,
        total_k: 4,
        g: 3,
        n: 2,
    };
    assert_eq!(
        encode_scale_a_layout_for_kernel(&sa_view, r2d2d_diff, "test")
            .expect("r2d2d [g, 1] scale_a"),
        (4, 1, 0),
        "Ragged2d2d 2D [g, 1] scale_a when g != m resolves to PerGroupAxis (mode 4)"
    );
}
