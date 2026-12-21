//! Unit tests for zero-copy views, storage versioning, autograd, and activation checkpointing.

mod autograd_parity;
mod tensor_views_ops;

use fire_types::FireResult;

pub(super) struct MockCudaGuard {
    ordinal: usize,
}

impl MockCudaGuard {
    pub(super) fn install(ordinal: usize) -> FireResult<Self> {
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

pub(super) struct LinearRefOut {
    pub(super) y: Vec<f32>,
    pub(super) dx: Vec<f32>,
    pub(super) dw: Vec<f32>,
}

pub(super) fn linear_ref(
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    rows: usize,
    in_f: usize,
    out_f: usize,
) -> LinearRefOut {
    let mut y = vec![0.0f32; rows * out_f];
    let mut dx = vec![0.0f32; rows * in_f];
    let mut dw = vec![0.0f32; out_f * in_f];
    for r in 0..rows {
        for m in 0..out_f {
            let mut acc = 0.0f32;
            for k in 0..in_f {
                acc += x[r * in_f + k] * w[m * in_f + k];
            }
            y[r * out_f + m] = acc;
        }
    }
    for r in 0..rows {
        for k in 0..in_f {
            let mut acc = 0.0f32;
            for m in 0..out_f {
                acc += dy[r * out_f + m] * w[m * in_f + k];
            }
            dx[r * in_f + k] = acc;
        }
    }
    for m in 0..out_f {
        for k in 0..in_f {
            let mut acc = 0.0f32;
            for r in 0..rows {
                acc += dy[r * out_f + m] * x[r * in_f + k];
            }
            dw[m * in_f + k] = acc;
        }
    }
    LinearRefOut { y, dx, dw }
}

pub(super) fn assert_close_slice(got: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), expected.len(), "{label} length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert!(
            (g - e).abs() <= tol,
            "{label}[{i}] mismatch: got {g}, expected {e} (tol {tol})"
        );
    }
}
