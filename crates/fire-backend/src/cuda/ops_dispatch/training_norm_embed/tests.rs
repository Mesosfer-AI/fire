//! Unit tests for fused residual RMSNorm and standalone training CUDA kernel sources.

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use super::{CUDA_SIGMOID_GATED_ADD_SRC, CUDA_WEIGHTED_RESIDUAL_BWD_SRC};
use crate::cuda::kernels_nanochat::{
    CUDA_MLP_RESIDUAL_SRC, CUDA_RESIDUAL_RMS768_SRC, CUDA_SCALED_RELU2_SRC,
};
use crate::cuda::ops_dispatch::{mock_cuda_launch_count, new_mock_cuda_context};
use crate::{StorageBuffer, TensorView};

#[test]
fn residual_rms_cuda_source_defines_both_standalone_kernels() {
    for (src, name, expected_params) in [
        (CUDA_RESIDUAL_RMS768_SRC, "fire_residual_rms768", 17usize),
        (CUDA_RESIDUAL_RMS768_SRC, "fire_residual_rms_norm", 18usize),
        (
            CUDA_WEIGHTED_RESIDUAL_BWD_SRC,
            "fire_weighted_residual_bwd",
            20usize,
        ),
        (
            CUDA_SIGMOID_GATED_ADD_SRC,
            "fire_sigmoid_gated_add_fwd",
            12usize,
        ),
        (
            CUDA_SIGMOID_GATED_ADD_SRC,
            "fire_sigmoid_gated_add_bwd",
            13usize,
        ),
        (CUDA_MLP_RESIDUAL_SRC, "fire_mlp_residual4", 9usize),
        (CUDA_SCALED_RELU2_SRC, "fire_scaled_relu2", 8usize),
    ] {
        assert!(
            !src.contains("#include"),
            "source for '{name}' must compile standalone without #include directives"
        );
        assert!(
            !name.contains("fused"),
            "kernel '{name}' must not contain 'fused' so fast_modules caching applies"
        );
        let sig = format!(r#"extern "C" __global__ void {name}("#);
        let pos = src
            .find(&sig)
            .unwrap_or_else(|| panic!("missing kernel signature '{sig}'"));
        let after = &src[pos + sig.len()..];
        let close = after
            .find(')')
            .unwrap_or_else(|| panic!("missing closing ')' for '{name}'"));
        let param_count = after[..close].split(',').count();
        assert_eq!(param_count, expected_params, "param count for '{name}'");
    }
}

#[test]
fn run_residual_rms_dispatches_general_and_d12_widths_on_mock_cuda() -> FireResult<()> {
    let ctx = new_mock_cuda_context(931)?;
    let scalar_shape = Shape::new(&[]);
    let scalar_strides = Strides::contiguous(&scalar_shape);
    let scale_bank: Vec<u8> = [0.25f32, 0.5, 0.75, 1.25]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let scale_buf = StorageBuffer::Cuda(ctx.alloc_from_bytes(&scale_bank)?);
    let vsx = TensorView {
        buf: &scale_buf,
        shape: &scalar_shape,
        strides: &scalar_strides,
        offset: 1,
        dtype: DType::F32,
    };
    let vsb = TensorView {
        buf: &scale_buf,
        shape: &scalar_shape,
        strides: &scalar_strides,
        offset: 3,
        dtype: DType::F32,
    };

    for dim in [64usize, 384, 768, 1024] {
        let rows = 2usize;
        let n = rows * dim;
        let shape = Shape::new(&[rows, dim]);
        let strides = Strides::contiguous(&shape);
        let x_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(n * 4)?);
        let b_f16_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(n * 2)?);
        let b_f32_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(n * 4)?);
        let x_bf16_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(n * 2)?);
        let b_bf16_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(n * 2)?);
        let vx = TensorView {
            buf: &x_buf,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::F32,
        };
        let vb_f16 = TensorView {
            buf: &b_f16_buf,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::F16,
        };
        let vb_f32 = TensorView {
            buf: &b_f32_buf,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::F32,
        };
        let vx_bf16 = TensorView {
            buf: &x_bf16_buf,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::BF16,
        };
        let vb_bf16 = TensorView {
            buf: &b_bf16_buf,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::BF16,
        };

        let before_unweighted = mock_cuda_launch_count();
        let (res, norm) = ctx.run_residual_rms768(vx, vb_f16, 1e-6, DType::F16, None)?;
        assert_eq!(res.len(), n * 4);
        assert_eq!(norm.len(), n * 2);
        assert!(mock_cuda_launch_count() > before_unweighted);

        let before_weighted = mock_cuda_launch_count();
        let (res_w, norm_w) =
            ctx.run_residual_rms768(vx, vb_f32, 1e-6, DType::F16, Some([vsx, vsb]))?;
        assert_eq!(res_w.len(), n * 4);
        assert_eq!(norm_w.len(), n * 2);
        assert!(mock_cuda_launch_count() > before_weighted);

        let before_bf16 = mock_cuda_launch_count();
        let (res_bf, norm_bf) =
            ctx.run_residual_rms768(vx_bf16, vb_bf16, 1e-6, DType::BF16, Some([vsx, vsb]))?;
        assert_eq!(res_bf.len(), n * 2);
        assert_eq!(norm_bf.len(), n * 2);
        assert!(mock_cuda_launch_count() > before_bf16);
    }

    // Reject 0D scalars.
    assert!(matches!(
        ctx.run_residual_rms768(vsx, vsb, 1e-6, DType::F16, None),
        Err(FireError::ShapeMismatch(_))
    ));

    // Reject dim == 0.
    let zero_shape = Shape::new(&[2, 0]);
    let zero_strides = Strides::contiguous(&zero_shape);
    let empty_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(0)?);
    let vz = TensorView {
        buf: &empty_buf,
        shape: &zero_shape,
        strides: &zero_strides,
        offset: 0,
        dtype: DType::F32,
    };
    assert!(matches!(
        ctx.run_residual_rms768(vz, vz, 1e-6, DType::F16, None),
        Err(FireError::ShapeMismatch(_))
    ));

    // Reject shape mismatch.
    let sh64 = Shape::new(&[2, 64]);
    let st64 = Strides::contiguous(&sh64);
    let sh128 = Shape::new(&[2, 128]);
    let st128 = Strides::contiguous(&sh128);
    let buf64 = StorageBuffer::Cuda(ctx.alloc_zeroed(2 * 64 * 4)?);
    let buf128 = StorageBuffer::Cuda(ctx.alloc_zeroed(2 * 128 * 2)?);
    let vx64 = TensorView {
        buf: &buf64,
        shape: &sh64,
        strides: &st64,
        offset: 0,
        dtype: DType::F32,
    };
    let vb128 = TensorView {
        buf: &buf128,
        shape: &sh128,
        strides: &st128,
        offset: 0,
        dtype: DType::F16,
    };
    assert!(matches!(
        ctx.run_residual_rms768(vx64, vb128, 1e-6, DType::F16, None),
        Err(FireError::ShapeMismatch(_))
    ));

    Ok(())
}
