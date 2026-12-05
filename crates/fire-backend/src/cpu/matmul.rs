//! Cache-tiled 2D and 3D batched CPU matrix multiplication with scoped thread parallelism.

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::{
    ensure_float_dtype, f32_slice_to_cpu_buf, read_f64_at, read_float_at, require_cpu_buf,
    write_f64_at,
};
use crate::TensorView;

const BM: usize = 32;
const BN: usize = 32;
const BK: usize = 64;
const PARALLEL_FLOP_THRESHOLD: usize = 262_144;

/// Strided descriptor for a 2D or 3D matrix multiplication operand.
#[derive(Clone, Copy)]
struct MatrixLayout {
    offset: usize,
    batch_stride: usize,
    row_stride: usize,
    col_stride: usize,
}

impl MatrixLayout {
    fn from_view(view: &TensorView<'_>) -> Self {
        let s = view.strides.as_slice();
        if view.shape.rank() == 2 {
            Self {
                offset: view.offset,
                batch_stride: 0,
                row_stride: s[0],
                col_stride: s[1],
            }
        } else {
            Self {
                offset: view.offset,
                batch_stride: s[0],
                row_stride: s[1],
                col_stride: s[2],
            }
        }
    }

    fn validate_bounds(
        &self,
        batch: usize,
        rows: usize,
        cols: usize,
        len: usize,
        name: &str,
    ) -> FireResult<()> {
        if batch == 0 || rows == 0 || cols == 0 {
            return Ok(());
        }
        let max_idx = self
            .offset
            .checked_add((batch - 1).saturating_mul(self.batch_stride))
            .and_then(|v| v.checked_add((rows - 1).saturating_mul(self.row_stride)))
            .and_then(|v| v.checked_add((cols - 1).saturating_mul(self.col_stride)))
            .ok_or_else(|| FireError::OutOfBounds(format!("Matmul {name} index overflow")))?;
        if max_idx >= len {
            return Err(FireError::OutOfBounds(format!(
                "Matmul {name} max index {max_idx} out of bounds for length {len}"
            )));
        }
        Ok(())
    }
}

/// Executes cache-tiled 2D (`[M, K] @ [K, N]`) or 3D batched (`[B, M, K] @ [B, K, N]`) matmul.
pub(crate) fn run_matmul(
    pool: &Arc<CpuSlabPool>,
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "Matmul dtype mismatch: {} vs {}",
            a.dtype, b.dtype
        )));
    }
    ensure_float_dtype(a.dtype, "matmul")?;
    let out_shape = Shape::matmul_output(a.shape, b.shape)?;
    let a_buf = require_cpu_buf(&a)?;
    let b_buf = require_cpu_buf(&b)?;

    let (batch, m, k, n) = if a.shape.rank() == 2 {
        (1, a.shape.dims()[0], a.shape.dims()[1], b.shape.dims()[1])
    } else {
        (
            a.shape.dims()[0],
            a.shape.dims()[1],
            a.shape.dims()[2],
            b.shape.dims()[2],
        )
    };

    let out_numel = out_shape.numel();
    if batch == 0 || m == 0 || n == 0 || k == 0 {
        let out = pool.alloc_zeroed(out_numel * a.dtype.byte_size())?;
        return Ok((out_shape, out));
    }

    let la = MatrixLayout::from_view(&a);
    let lb = MatrixLayout::from_view(&b);

    if a.dtype == DType::F32 {
        let mut out = pool.alloc_zeroed(out_numel * DType::F32.byte_size())?;
        let a_s = a_buf.as_f32_slice();
        let b_s = b_buf.as_f32_slice();
        la.validate_bounds(batch, m, k, a_s.len(), "LHS")?;
        lb.validate_bounds(batch, k, n, b_s.len(), "RHS")?;
        gemm_dispatch(a_s, la, b_s, lb, out.as_f32_mut_slice(), batch, m, n, k);
        return Ok((out_shape, out));
    }

    if a.dtype == DType::F64 {
        let mut out = pool.alloc_zeroed(out_numel * DType::F64.byte_size())?;
        let a_bytes = a_buf.as_slice();
        let b_bytes = b_buf.as_slice();
        la.validate_bounds(batch, m, k, a_bytes.len() / 8, "LHS")?;
        lb.validate_bounds(batch, k, n, b_bytes.len() / 8, "RHS")?;
        let out_bytes = out.as_mut_slice();
        for bi in 0..batch {
            let a_batch = la.offset + bi * la.batch_stride;
            let b_batch = lb.offset + bi * lb.batch_stride;
            for r in 0..m {
                let a_row = a_batch + r * la.row_stride;
                let c_row = (bi * m + r) * n;
                for c in 0..n {
                    let b_col = b_batch + c * lb.col_stride;
                    let mut acc = 0.0f64;
                    for p in 0..k {
                        let av = read_f64_at(a_bytes, DType::F64, a_row + p * la.col_stride)?;
                        let bv = read_f64_at(b_bytes, DType::F64, b_col + p * lb.row_stride)?;
                        acc += av * bv;
                    }
                    write_f64_at(out_bytes, DType::F64, c_row + c, acc)?;
                }
            }
        }
        return Ok((out_shape, out));
    }

    // F16 / BF16 fallback: materialize to f32 slices, run tiled GEMM, convert back.
    let mut a_f32 = vec![0.0f32; batch * m * k];
    for bi in 0..batch {
        for r in 0..m {
            for c in 0..k {
                let pos = la.offset + bi * la.batch_stride + r * la.row_stride + c * la.col_stride;
                a_f32[(bi * m + r) * k + c] = read_float_at(a_buf.as_slice(), a.dtype, pos)?;
            }
        }
    }
    let mut b_f32 = vec![0.0f32; batch * k * n];
    for bi in 0..batch {
        for r in 0..k {
            for c in 0..n {
                let pos = lb.offset + bi * lb.batch_stride + r * lb.row_stride + c * lb.col_stride;
                b_f32[(bi * k + r) * n + c] = read_float_at(b_buf.as_slice(), b.dtype, pos)?;
            }
        }
    }
    let dense_la = MatrixLayout {
        offset: 0,
        batch_stride: m * k,
        row_stride: k,
        col_stride: 1,
    };
    let dense_lb = MatrixLayout {
        offset: 0,
        batch_stride: k * n,
        row_stride: n,
        col_stride: 1,
    };
    let mut out_f32 = vec![0.0f32; out_numel];
    gemm_dispatch(
        &a_f32,
        dense_la,
        &b_f32,
        dense_lb,
        &mut out_f32,
        batch,
        m,
        n,
        k,
    );
    let converted = f32_slice_to_cpu_buf(pool, a.dtype, &out_f32)?;
    Ok((out_shape, converted))
}

#[allow(clippy::too_many_arguments)]
fn gemm_dispatch(
    a: &[f32],
    la: MatrixLayout,
    b: &[f32],
    lb: MatrixLayout,
    c: &mut [f32],
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    let flops = batch.saturating_mul(m).saturating_mul(n).saturating_mul(k);
    let total_rows = batch * m;
    let threads = if flops >= PARALLEL_FLOP_THRESHOLD && total_rows > 1 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .clamp(1, 8)
            .min(total_rows)
    } else {
        1
    };

    if threads <= 1 {
        gemm_row_range(a, la, b, lb, c, 0, total_rows, m, n, k);
        return;
    }

    let rows_per_chunk = total_rows.div_ceil(threads);
    std::thread::scope(|s| {
        for (chunk_idx, c_chunk) in c.chunks_mut(rows_per_chunk * n).enumerate() {
            let start_row = chunk_idx * rows_per_chunk;
            let row_count = c_chunk.len() / n;
            s.spawn(move || {
                gemm_row_range(a, la, b, lb, c_chunk, start_row, row_count, m, n, k);
            });
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn gemm_row_range(
    a: &[f32],
    la: MatrixLayout,
    b: &[f32],
    lb: MatrixLayout,
    c_chunk: &mut [f32],
    start_global_row: usize,
    row_count: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    let mut processed = 0usize;
    while processed < row_count {
        let global_row = start_global_row + processed;
        let b_idx = global_row / m;
        let r_start = global_row % m;
        let max_in_batch = (m - r_start).min(row_count - processed);
        let tile_m = max_in_batch.min(BM);

        let a_batch_base = la.offset + b_idx * la.batch_stride;
        let b_batch_base = lb.offset + b_idx * lb.batch_stride;
        let c_tile = &mut c_chunk[processed * n..(processed + tile_m) * n];

        compute_tiled_block(
            a,
            a_batch_base,
            la.row_stride,
            la.col_stride,
            b,
            b_batch_base,
            lb.row_stride,
            lb.col_stride,
            c_tile,
            r_start,
            tile_m,
            n,
            k,
        );
        processed += tile_m;
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_tiled_block(
    a: &[f32],
    a_base: usize,
    sa_r: usize,
    sa_c: usize,
    b: &[f32],
    b_base: usize,
    sb_r: usize,
    sb_c: usize,
    c_tile: &mut [f32],
    r_start: usize,
    tile_m: usize,
    n: usize,
    k: usize,
) {
    if sa_c == 1 && sb_c == 1 {
        // Fast row-major tiled ikj loop (auto-vectorizes along j).
        for kk in (0..k).step_by(BK) {
            let k_end = (kk + BK).min(k);
            for jj in (0..n).step_by(BN) {
                let j_end = (jj + BN).min(n);
                for li in 0..tile_m {
                    let a_row_base = a_base + (r_start + li) * sa_r;
                    let c_row = &mut c_tile[li * n + jj..li * n + j_end];
                    for p in kk..k_end {
                        let av = a[a_row_base + p];
                        let b_row = &b[b_base + p * sb_r + jj..b_base + p * sb_r + j_end];
                        for (co, &bv) in c_row.iter_mut().zip(b_row) {
                            *co += av * bv;
                        }
                    }
                }
            }
        }
    } else if sa_c == 1 && sb_r == 1 {
        // Fast transposed-RHS path (`x @ weight.t()`): both operands are stride-1 along K.
        for jj in (0..n).step_by(BN) {
            let j_end = (jj + BN).min(n);
            for kk in (0..k).step_by(BK) {
                let k_end = (kk + BK).min(k);
                for li in 0..tile_m {
                    let a_seg = &a[a_base + (r_start + li) * sa_r + kk
                        ..a_base + (r_start + li) * sa_r + k_end];
                    let c_row = &mut c_tile[li * n..];
                    for j in jj..j_end {
                        let b_seg = &b[b_base + j * sb_c + kk..b_base + j * sb_c + k_end];
                        let mut acc = 0.0f32;
                        for (&av, &bv) in a_seg.iter().zip(b_seg) {
                            acc += av * bv;
                        }
                        c_row[j] += acc;
                    }
                }
            }
        }
    } else {
        // General strided tiled fallback.
        for kk in (0..k).step_by(BK) {
            let k_end = (kk + BK).min(k);
            for jj in (0..n).step_by(BN) {
                let j_end = (jj + BN).min(n);
                for li in 0..tile_m {
                    let a_row_base = a_base + (r_start + li) * sa_r;
                    let c_row = &mut c_tile[li * n..];
                    for p in kk..k_end {
                        let av = a[a_row_base + p * sa_c];
                        let b_row_base = b_base + p * sb_r;
                        for j in jj..j_end {
                            c_row[j] += av * b[b_row_base + j * sb_c];
                        }
                    }
                }
            }
        }
    }
}
