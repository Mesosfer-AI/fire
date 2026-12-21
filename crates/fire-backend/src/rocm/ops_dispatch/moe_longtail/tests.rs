use fire_types::{DType, Shape, Strides};

use super::grouped_gemm::{resolve_contig_scale_a_strides, resolve_contig_scale_b_strides};
use crate::cpu::longtail_ops::GroupedMmMode;
use crate::cpu::spatial_ext::{Conv3dParams, ConvTranspose2dParams};
use crate::execution_stats;
use crate::rocm::ops_dispatch::new_mock_rocm_context;
use crate::rocm::pool::RocmBuffer;
use crate::{StorageBuffer, TensorView};

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i32_bytes(vals: &[i32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i16_bytes(vals: &[i16]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32s(buf: &RocmBuffer) -> Vec<f32> {
    let bytes = buf.read_to_host_bytes().expect("read_to_host_bytes");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

fn read_i16s(buf: &RocmBuffer) -> Vec<i16> {
    let bytes = buf.read_to_host_bytes().expect("read_to_host_bytes");
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .collect()
}

fn make_view<'a>(
    storage: &'a StorageBuffer,
    shape: &'a Shape,
    strides: &'a Strides,
    dtype: DType,
) -> TensorView<'a> {
    TensorView {
        buf: storage,
        shape,
        strides,
        offset: 0,
        dtype,
    }
}

#[test]
fn mock_rocm_wave13_vision_pool_and_longtail_zero_fallback() {
    let ctx = new_mock_rocm_context(913).expect("mock rocm ctx");
    let before = execution_stats();

    // 1. Conv3d backward
    let sx = Shape::new(&[1, 1, 2, 2, 2]);
    let stx = Strides::contiguous(&sx);
    let sw = Shape::new(&[1, 1, 2, 2, 2]);
    let stw = Strides::contiguous(&sw);
    let sgo = Shape::new(&[1, 1, 1, 1, 1]);
    let stgo = Strides::contiguous(&sgo);
    let bx = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]))
            .expect("x"),
    );
    let bw = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 8])).expect("w"));
    let bgo = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[2.0])).expect("go"));
    let (gx, gw, gb) = ctx
        .run_conv3d_backward(
            make_view(&bgo, &sgo, &stgo, DType::F32),
            make_view(&bx, &sx, &stx, DType::F32),
            make_view(&bw, &sw, &stw, DType::F32),
            true,
            Conv3dParams {
                stride: [1, 1, 1],
                padding: [0, 0, 0],
                dilation: [1, 1, 1],
                groups: 1,
            },
        )
        .expect("conv3d_bwd");
    assert_eq!(read_f32s(&gx), vec![2.0; 8]);
    assert_eq!(
        read_f32s(&gw),
        vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
    );
    assert_eq!(read_f32s(&gb.expect("gb")), vec![2.0]);

    // 2. ConvTranspose2d backward
    let sct_x = Shape::new(&[1, 1, 1, 1]);
    let stct_x = Strides::contiguous(&sct_x);
    let sct_w = Shape::new(&[1, 1, 2, 2]);
    let stct_w = Strides::contiguous(&sct_w);
    let sct_go = Shape::new(&[1, 1, 2, 2]);
    let stct_go = Strides::contiguous(&sct_go);
    let bct_x = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[3.0])).expect("ctx"));
    let bct_w = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
            .expect("ctw"),
    );
    let bct_go = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 1.0, 1.0, 1.0]))
            .expect("ctgo"),
    );
    let (ct_gx, ct_gw, ct_gb) = ctx
        .run_conv_transpose2d_backward(
            make_view(&bct_go, &sct_go, &stct_go, DType::F32),
            make_view(&bct_x, &sct_x, &stct_x, DType::F32),
            make_view(&bct_w, &sct_w, &stct_w, DType::F32),
            true,
            ConvTranspose2dParams {
                stride: [1, 1],
                padding: [0, 0],
                output_padding: [0, 0],
                dilation: [1, 1],
                groups: 1,
            },
        )
        .expect("conv_transpose2d_bwd");
    assert_eq!(read_f32s(&ct_gx), vec![10.0]);
    assert_eq!(read_f32s(&ct_gw), vec![3.0; 4]);
    assert_eq!(read_f32s(&ct_gb.expect("ct_gb")), vec![4.0]);

    // 3 & 4. Im2Col Unfold2D + Col2Im Fold2D
    let simg = Shape::new(&[1, 1, 3, 3]);
    let stimg = Strides::contiguous(&simg);
    let bimg = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]))
            .expect("img"),
    );
    let (u_shape, u_buf) = ctx
        .run_im2col_unfold2d(
            make_view(&bimg, &simg, &stimg, DType::F32),
            [2, 2],
            [1, 1],
            [0, 0],
            [1, 1],
        )
        .expect("unfold2d");
    assert_eq!(u_shape, Shape::new(&[1, 4, 4]));
    let u_st = Strides::contiguous(&u_shape);
    let u_stor = StorageBuffer::Rocm(u_buf);
    let (f_shape, f_buf) = ctx
        .run_col2im_fold2d(
            make_view(&u_stor, &u_shape, &u_st, DType::F32),
            [3, 3],
            [2, 2],
            [1, 1],
            [0, 0],
            [1, 1],
        )
        .expect("fold2d");
    assert_eq!(f_shape, simg);
    // Center pixel appears in 4 windows (5*4=20), edges in 2, corners in 1.
    assert_eq!(
        read_f32s(&f_buf),
        vec![1.0, 4.0, 3.0, 8.0, 20.0, 12.0, 7.0, 16.0, 9.0]
    );

    // 5 & 6. Adaptive avg/max pool2d backward
    let sp_in = Shape::new(&[1, 1, 2, 2]);
    let sp_go = Shape::new(&[1, 1, 1, 1]);
    let stp_go = Strides::contiguous(&sp_go);
    let bp_go = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[4.0])).expect("pgo"));
    let bp_idx = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[3])).expect("pidx"));
    let avg_gx = ctx
        .run_adaptive_avg_pool2d_backward(make_view(&bp_go, &sp_go, &stp_go, DType::F32), &sp_in)
        .expect("avg_bwd");
    assert_eq!(read_f32s(&avg_gx), vec![1.0, 1.0, 1.0, 1.0]);
    let max_gx = ctx
        .run_adaptive_max_pool2d_backward(
            make_view(&bp_go, &sp_go, &stp_go, DType::F32),
            make_view(&bp_idx, &sp_go, &stp_go, DType::I32),
            &sp_in,
        )
        .expect("max_bwd");
    assert_eq!(read_f32s(&max_gx), vec![0.0, 0.0, 0.0, 4.0]);

    // 7–9. Grouped MM (ragged 2D x 3D) + backward
    let sa = Shape::new(&[3, 2]);
    let sta = Strides::contiguous(&sa);
    let sb = Shape::new(&[2, 2, 2]);
    let stb = Strides::contiguous(&sb);
    let soffs = Shape::new(&[2]);
    let stoffs = Strides::contiguous(&soffs);
    let sbias = Shape::new(&[2, 2]);
    let stbias = Strides::contiguous(&sbias);
    let ba = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
            .expect("a"),
    );
    let bb = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0]))
            .expect("b"),
    );
    let boffs = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[1, 3])).expect("offs"));
    let bbias = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[0.5, -0.5, 1.0, -1.0]))
            .expect("bias"),
    );
    let (gm_shape, gm_out) = ctx
        .run_grouped_mm(
            make_view(&ba, &sa, &sta, DType::F32),
            make_view(&bb, &sb, &stb, DType::F32),
            Some(make_view(&boffs, &soffs, &stoffs, DType::I32)),
            Some(make_view(&bbias, &sbias, &stbias, DType::F32)),
            None,
        )
        .expect("grouped_mm");
    assert_eq!(gm_shape, Shape::new(&[3, 2]));
    assert_eq!(read_f32s(&gm_out), vec![1.5, 1.5, 7.0, 7.0, 11.0, 11.0]);
    let bgo_gm = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 6])).expect("go_gm"));
    let stgm = Strides::contiguous(&gm_shape);
    let (da, db, dbias) = ctx
        .run_grouped_mm_backward(
            make_view(&bgo_gm, &gm_shape, &stgm, DType::F32),
            make_view(&ba, &sa, &sta, DType::F32),
            make_view(&bb, &sb, &stb, DType::F32),
            Some(make_view(&boffs, &soffs, &stoffs, DType::I32)),
            true,
            true,
            true,
        )
        .expect("grouped_mm_bwd");
    assert_eq!(
        read_f32s(&da.expect("da")),
        vec![1.0, 1.0, 2.0, 2.0, 2.0, 2.0]
    );
    assert_eq!(
        read_f32s(&db.expect("db")),
        vec![1.0, 1.0, 2.0, 2.0, 8.0, 8.0, 10.0, 10.0]
    );
    assert_eq!(read_f32s(&dbias.expect("dbias")), vec![1.0, 1.0, 2.0, 2.0]);

    // 10. Kron (I16)
    let sk = Shape::new(&[2]);
    let stk = Strides::contiguous(&sk);
    let bka = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i16_bytes(&[2, -3])).expect("ka"));
    let bkb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i16_bytes(&[4, 5])).expect("kb"));
    let (k_shape, k_out) = ctx
        .run_kron(
            make_view(&bka, &sk, &stk, DType::I16),
            make_view(&bkb, &sk, &stk, DType::I16),
            DType::I16,
        )
        .expect("kron");
    assert_eq!(k_shape, Shape::new(&[4]));
    assert_eq!(read_i16s(&k_out), vec![8, 10, -12, -15]);

    // 11–14. Renorm + Hardshrink (fwd + bwd)
    let sr = Shape::new(&[2, 2]);
    let str_ = Strides::contiguous(&sr);
    let br = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[3.0, 4.0, 0.25, -0.5]))
            .expect("r"),
    );
    let ren = ctx
        .run_renorm(make_view(&br, &sr, &str_, DType::F32), 2.0, 0, 2.5)
        .expect("renorm");
    let ren_v = read_f32s(&ren);
    assert!((ren_v[0] - 1.5).abs() < 1e-4);
    assert!((ren_v[1] - 2.0).abs() < 1e-4);
    assert!((ren_v[2] - 0.25).abs() < 1e-6);

    let hs = ctx
        .run_hardshrink(make_view(&br, &sr, &str_, DType::F32), 0.5)
        .expect("hardshrink");
    assert_eq!(read_f32s(&hs), vec![3.0, 4.0, 0.0, 0.0]);
    let hs_go = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
            .expect("hgo"),
    );
    let hs_gx = ctx
        .run_hardshrink_backward(
            make_view(&hs_go, &sr, &str_, DType::F32),
            make_view(&br, &sr, &str_, DType::F32),
            0.5,
        )
        .expect("hardshrink_bwd");
    assert_eq!(read_f32s(&hs_gx), vec![1.0, 2.0, 0.0, 0.0]);

    // 15. Unfold1d view backward
    let su_in = Shape::new(&[5]);
    let su_go = Shape::new(&[3, 3]);
    let stu_go = Strides::contiguous(&su_go);
    let bu_go = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 9])).expect("ugo"));
    let u1d_gx = ctx
        .run_unfold1d_view_backward(
            make_view(&bu_go, &su_go, &stu_go, DType::F32),
            &su_in,
            0,
            3,
            1,
        )
        .expect("unfold1d_bwd");
    assert_eq!(read_f32s(&u1d_gx), vec![1.0, 2.0, 3.0, 2.0, 1.0]);

    let after = execution_stats();
    assert_eq!(
        after.cpu_fallback_ops, before.cpu_fallback_ops,
        "Wave 13 ROCm native launchers must incur zero CPU fallbacks"
    );
}

#[test]
fn r13_03_scale_b_ragged2d2d_and_adaptive_max_pool_fp64_regression() {
    // 1. Lockstep A13-07/A13-02: Ragged2d2d 1D scale_b prefers PerAxis (n) before PerGroup (g)
    let mode_eq = GroupedMmMode::Ragged2d2d {
        m: 2,
        total_k: 4,
        g: 3,
        n: 3,
    };
    assert_eq!(
        resolve_contig_scale_b_strides(&Shape::new(&[3]), mode_eq).expect("g==n"),
        (0, 1),
        "Ragged2d2d 1D scale_b when n == g must select PerAxis (0, 1)"
    );
    let mode_diff = GroupedMmMode::Ragged2d2d {
        m: 2,
        total_k: 4,
        g: 2,
        n: 3,
    };
    assert_eq!(
        resolve_contig_scale_b_strides(&Shape::new(&[3]), mode_diff).expect("n"),
        (0, 1)
    );
    assert_eq!(
        resolve_contig_scale_b_strides(&Shape::new(&[2]), mode_diff).expect("g"),
        (1, 0)
    );

    // 2. MAJOR-7: adaptive_max_pool2d_backward preserves FP64 range (> f32::MAX) and precision
    let ctx = new_mock_rocm_context(929).expect("mock rocm ctx");
    let sp_in = Shape::new(&[1, 1, 1, 2]);
    let sp_go = Shape::new(&[1, 1, 1, 2]);
    let stp_go = Strides::contiguous(&sp_go);
    let vals_f64 = [1.0e200f64, 1.0e200f64];
    let go_bytes: Vec<u8> = vals_f64.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bp_go = StorageBuffer::Rocm(ctx.alloc_from_bytes(&go_bytes).expect("f64 go"));
    let bp_idx = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[1, 1])).expect("idx"));
    let max_gx = ctx
        .run_adaptive_max_pool2d_backward(
            make_view(&bp_go, &sp_go, &stp_go, DType::F64),
            make_view(&bp_idx, &sp_go, &stp_go, DType::I32),
            &sp_in,
        )
        .expect("f64 adaptive_max_pool2d_backward");
    let got: Vec<f64> = max_gx
        .read_to_host_bytes()
        .expect("d2h f64")
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    assert_eq!(got, vec![0.0, 2.0e200]);
}

#[test]
fn ragged2d2d_2d_scale_a_resolves_per_axis_before_per_group() {
    let mode_eq = GroupedMmMode::Ragged2d2d {
        m: 3,
        total_k: 4,
        g: 3,
        n: 2,
    };
    assert_eq!(
        resolve_contig_scale_a_strides(&Shape::new(&[3, 1]), mode_eq),
        Ok((0, 1)),
        "Ragged2d2d 2D [m, 1] scale_a when m == g must resolve to PerAxis (0, 1)"
    );

    let mode_diff = GroupedMmMode::Ragged2d2d {
        m: 2,
        total_k: 4,
        g: 3,
        n: 2,
    };
    assert_eq!(
        resolve_contig_scale_a_strides(&Shape::new(&[3, 1]), mode_diff),
        Ok((1, 0)),
        "Ragged2d2d 2D [g, 1] scale_a when g != m resolves to PerGroupAxis (1, 0)"
    );
}
