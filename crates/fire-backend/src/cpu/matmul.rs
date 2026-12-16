//! Cache-tiled 2D, 3D, and N-D broadcasting CPU matrix multiplication, `addmm`, and `outer`.
//!
//! Set `FIRE_NUM_THREADS` or `OMP_NUM_THREADS` before the first GEMM to cap CPU
//! parallelism. `FIRE_CPU_GEMM_WORKERS=persistent` enables bounded panel packing
//! and process-local worker reuse for the parallel FP32 kernel.

use std::sync::{Arc, OnceLock};

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::{
    ensure_float_dtype, f32_slice_to_cpu_buf, is_aligned_4, read_f64_at, read_float_at,
    require_cpu_buf, write_f64_at, write_float_at,
};
use crate::TensorView;

const BM: usize = 32;
const BN: usize = 32;
const BK: usize = 64;
const PARALLEL_FLOP_THRESHOLD: usize = 262_144;

mod workers;

struct GemmConfig {
    threads: usize,
    persistent: bool,
}

fn parse_threads(value: &str) -> Option<usize> {
    value.trim().parse().ok().filter(|&count| count > 0)
}

fn thread_limit(fire: Option<&str>, omp: Option<&str>, available: usize) -> usize {
    fire.and_then(parse_threads)
        .or_else(|| omp.and_then(|value| parse_threads(value.split(',').next().unwrap_or(""))))
        .unwrap_or(available.min(8))
        .min(available)
}

fn gemm_config() -> &'static GemmConfig {
    static CONFIG: OnceLock<GemmConfig> = OnceLock::new();
    CONFIG.get_or_init(|| {
        let available = std::thread::available_parallelism().map_or(1, |count| count.get());
        let fire = std::env::var("FIRE_NUM_THREADS").ok();
        let omp = std::env::var("OMP_NUM_THREADS").ok();
        GemmConfig {
            threads: thread_limit(fire.as_deref(), omp.as_deref(), available),
            persistent: std::env::var("FIRE_CPU_GEMM_WORKERS").as_deref() == Ok("persistent"),
        }
    })
}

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

#[derive(Clone, Copy)]
struct GemmOperand<'a> {
    values: &'a [f32],
    layout: MatrixLayout,
    batch: Option<(&'a Shape, &'a Strides)>,
}

impl<'a> GemmOperand<'a> {
    fn regular(values: &'a [f32], layout: MatrixLayout) -> Self {
        Self {
            values,
            layout,
            batch: None,
        }
    }

    fn batch_base(&self, batch: usize) -> usize {
        self.batch.map_or_else(
            || self.layout.offset + batch * self.layout.batch_stride,
            |(shape, strides)| strides.offset_for_flat(shape, self.layout.offset, batch),
        )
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

    if a.dtype == DType::F32 && is_aligned_4(a_buf) && is_aligned_4(b_buf) {
        let mut out = pool.alloc_zeroed(out_numel * DType::F32.byte_size())?;
        let a_s = a_buf.as_f32_slice();
        let b_s = b_buf.as_f32_slice();
        la.validate_bounds(batch, m, k, a_s.len(), "LHS")?;
        lb.validate_bounds(batch, k, n, b_s.len(), "RHS")?;
        gemm_dispatch(
            GemmOperand::regular(a_s, la),
            GemmOperand::regular(b_s, lb),
            out.as_f32_mut_slice(),
            batch,
            m,
            n,
            k,
        );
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
        GemmOperand::regular(&a_f32, dense_la),
        GemmOperand::regular(&b_f32, dense_lb),
        &mut out_f32,
        batch,
        m,
        n,
        k,
    );
    let converted = f32_slice_to_cpu_buf(pool, a.dtype, &out_f32)?;
    Ok((out_shape, converted))
}

fn gemm_dispatch(
    a: GemmOperand<'_>,
    b: GemmOperand<'_>,
    c: &mut [f32],
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    let flops = batch.saturating_mul(m).saturating_mul(n).saturating_mul(k);
    let total_rows = batch * m;
    let config = gemm_config();
    let threads = if flops >= PARALLEL_FLOP_THRESHOLD {
        config.threads.min(total_rows)
    } else {
        1
    };

    if threads <= 1 {
        gemm_row_range(a, b, c, 0, total_rows, m, n, k);
        return;
    }

    if config.persistent && workers::try_gemm(a, b, c, batch, m, n, k, threads) {
        return;
    }

    let rows_per_chunk = if a.batch.is_some() {
        batch.div_ceil(threads) * m
    } else {
        total_rows.div_ceil(threads)
    };
    if rows_per_chunk == total_rows {
        gemm_row_range(a, b, c, 0, total_rows, m, n, k);
        return;
    }
    std::thread::scope(|s| {
        for (chunk_idx, c_chunk) in c.chunks_mut(rows_per_chunk * n).enumerate() {
            let start_row = chunk_idx * rows_per_chunk;
            let row_count = c_chunk.len() / n;
            s.spawn(move || {
                gemm_row_range(a, b, c_chunk, start_row, row_count, m, n, k);
            });
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn gemm_row_range(
    a: GemmOperand<'_>,
    b: GemmOperand<'_>,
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

        let a_batch_base = a.batch_base(b_idx);
        let b_batch_base = b.batch_base(b_idx);
        let c_tile = &mut c_chunk[processed * n..(processed + tile_m) * n];

        compute_tiled_block(
            a.values,
            a_batch_base,
            a.layout.row_stride,
            a.layout.col_stride,
            b.values,
            b_batch_base,
            b.layout.row_stride,
            b.layout.col_stride,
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

struct NdMatmulPlan {
    out_shape: Shape,
    batch_shape: Shape,
    m: usize,
    k: usize,
    n: usize,
    a_was_1d: bool,
    b_was_1d: bool,
}

fn build_matmul_nd_plan(a: &Shape, b: &Shape) -> FireResult<NdMatmulPlan> {
    if a.rank() == 0 || b.rank() == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "matmul requires at least 1D tensors, got {a} and {b}"
        )));
    }
    let a_was_1d = a.rank() == 1;
    let b_was_1d = b.rank() == 1;

    let a_dims = a.dims();
    let b_dims = b.dims();

    let (a_batch, m, k_a) = if a_was_1d {
        (&[] as &[usize], 1usize, a_dims[0])
    } else {
        (
            &a_dims[..a.rank() - 2],
            a_dims[a.rank() - 2],
            a_dims[a.rank() - 1],
        )
    };
    let (b_batch, k_b, n) = if b_was_1d {
        (&[] as &[usize], b_dims[0], 1usize)
    } else {
        (
            &b_dims[..b.rank() - 2],
            b_dims[b.rank() - 2],
            b_dims[b.rank() - 1],
        )
    };

    if k_a != k_b {
        return Err(FireError::ShapeMismatch(format!(
            "matmul inner dimension mismatch: {a} vs {b} ({k_a} != {k_b})"
        )));
    }

    let batch_shape = Shape::broadcast(&Shape::new(a_batch), &Shape::new(b_batch))?;
    let mut out_dims = Vec::with_capacity(batch_shape.rank() + 2);
    out_dims.extend_from_slice(batch_shape.dims());
    if !a_was_1d {
        out_dims.push(m);
    }
    if !b_was_1d {
        out_dims.push(n);
    }
    let out_shape = Shape::try_new(&out_dims)?;

    Ok(NdMatmulPlan {
        out_shape,
        batch_shape,
        m,
        k: k_a,
        n,
        a_was_1d,
        b_was_1d,
    })
}

/// Validates and computes PyTorch `torch.matmul` output shape for 1D..N-D broadcasting inputs.
pub(crate) fn matmul_nd_output_shape(a: &Shape, b: &Shape) -> FireResult<Shape> {
    build_matmul_nd_plan(a, b).map(|p| p.out_shape)
}

#[allow(clippy::too_many_arguments)]
fn validate_nd_operand_bounds(
    offset: usize,
    batch_shape: &Shape,
    batch_strides: &Strides,
    rows: usize,
    row_stride: usize,
    cols: usize,
    col_stride: usize,
    len: usize,
    name: &str,
) -> FireResult<()> {
    if batch_shape.numel() == 0 || rows == 0 || cols == 0 {
        return Ok(());
    }
    let mut max_idx = offset;
    for (&sz, &st) in batch_shape
        .dims()
        .iter()
        .zip(batch_strides.as_slice().iter())
    {
        let contrib = (sz - 1)
            .checked_mul(st)
            .ok_or_else(|| FireError::OutOfBounds(format!("matmul_nd {name} batch overflow")))?;
        max_idx = max_idx
            .checked_add(contrib)
            .ok_or_else(|| FireError::OutOfBounds(format!("matmul_nd {name} index overflow")))?;
    }
    let r_contrib = (rows - 1)
        .checked_mul(row_stride)
        .ok_or_else(|| FireError::OutOfBounds(format!("matmul_nd {name} row overflow")))?;
    let c_contrib = (cols - 1)
        .checked_mul(col_stride)
        .ok_or_else(|| FireError::OutOfBounds(format!("matmul_nd {name} col overflow")))?;
    max_idx = max_idx
        .checked_add(r_contrib)
        .and_then(|v| v.checked_add(c_contrib))
        .ok_or_else(|| FireError::OutOfBounds(format!("matmul_nd {name} index overflow")))?;
    if max_idx >= len {
        return Err(FireError::OutOfBounds(format!(
            "matmul_nd {name} max index {max_idx} out of bounds for length {len}"
        )));
    }
    Ok(())
}

/// Executes general N-D broadcasting PyTorch `torch.matmul` (`1D`..`N-D`).
pub(crate) fn run_matmul_nd(
    pool: &Arc<CpuSlabPool>,
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "matmul_nd dtype mismatch: {} vs {}",
            a.dtype, b.dtype
        )));
    }
    ensure_float_dtype(a.dtype, "matmul_nd")?;

    // Fast delegate for 2D @ 2D and same-batch 3D @ 3D.
    if (a.shape.rank() == 2 && b.shape.rank() == 2)
        || (a.shape.rank() == 3 && b.shape.rank() == 3 && a.shape.dims()[0] == b.shape.dims()[0])
    {
        return run_matmul(pool, a, b);
    }

    let plan = build_matmul_nd_plan(a.shape, b.shape)?;
    let a_buf = require_cpu_buf(&a)?;
    let b_buf = require_cpu_buf(&b)?;

    let out_numel = plan.out_shape.numel();
    let batch_total = plan.batch_shape.numel();
    if batch_total == 0 || plan.m == 0 || plan.n == 0 || plan.k == 0 {
        let out = pool.alloc_zeroed(out_numel * a.dtype.byte_size())?;
        return Ok((plan.out_shape, out));
    }

    let a_s = a.strides.as_slice();
    let b_s = b.strides.as_slice();
    let (a_bshape, a_raw_bs, sa_r, sa_c) = if plan.a_was_1d {
        (Shape::scalar(), Strides::new(&[]), 0usize, a_s[0])
    } else {
        let r = a.shape.rank();
        (
            Shape::new(&a.shape.dims()[..r - 2]),
            Strides::new(&a_s[..r - 2]),
            a_s[r - 2],
            a_s[r - 1],
        )
    };
    let (b_bshape, b_raw_bs, sb_r, sb_c) = if plan.b_was_1d {
        (Shape::scalar(), Strides::new(&[]), b_s[0], 0usize)
    } else {
        let r = b.shape.rank();
        (
            Shape::new(&b.shape.dims()[..r - 2]),
            Strides::new(&b_s[..r - 2]),
            b_s[r - 2],
            b_s[r - 1],
        )
    };

    let a_bstrides = a_raw_bs.expand(&a_bshape, &plan.batch_shape)?;
    let b_bstrides = b_raw_bs.expand(&b_bshape, &plan.batch_shape)?;

    let m = plan.m;
    let k = plan.k;
    let n = plan.n;

    if a.dtype == DType::F32 && is_aligned_4(a_buf) && is_aligned_4(b_buf) {
        let a_slice = a_buf.as_f32_slice();
        let b_slice = b_buf.as_f32_slice();
        validate_nd_operand_bounds(
            a.offset,
            &plan.batch_shape,
            &a_bstrides,
            m,
            sa_r,
            k,
            sa_c,
            a_slice.len(),
            "LHS",
        )?;
        validate_nd_operand_bounds(
            b.offset,
            &plan.batch_shape,
            &b_bstrides,
            k,
            sb_r,
            n,
            sb_c,
            b_slice.len(),
            "RHS",
        )?;

        let a_operand = GemmOperand {
            values: a_slice,
            layout: MatrixLayout {
                offset: a.offset,
                batch_stride: 0,
                row_stride: sa_r,
                col_stride: sa_c,
            },
            batch: Some((&plan.batch_shape, &a_bstrides)),
        };
        let b_operand = GemmOperand {
            values: b_slice,
            layout: MatrixLayout {
                offset: b.offset,
                batch_stride: 0,
                row_stride: sb_r,
                col_stride: sb_c,
            },
            batch: Some((&plan.batch_shape, &b_bstrides)),
        };
        let mut out = pool.alloc_zeroed(out_numel * DType::F32.byte_size())?;
        gemm_dispatch(
            a_operand,
            b_operand,
            out.as_f32_mut_slice(),
            batch_total,
            m,
            n,
            k,
        );
        return Ok((plan.out_shape, out));
    }

    if a.dtype == DType::F64 {
        let a_bytes = a_buf.as_slice();
        let b_bytes = b_buf.as_slice();
        validate_nd_operand_bounds(
            a.offset,
            &plan.batch_shape,
            &a_bstrides,
            m,
            sa_r,
            k,
            sa_c,
            a_bytes.len() / 8,
            "LHS",
        )?;
        validate_nd_operand_bounds(
            b.offset,
            &plan.batch_shape,
            &b_bstrides,
            k,
            sb_r,
            n,
            sb_c,
            b_bytes.len() / 8,
            "RHS",
        )?;
        let mut out = pool.alloc_zeroed(out_numel * DType::F64.byte_size())?;
        let out_bytes = out.as_mut_slice();
        for bi in 0..batch_total {
            let a_base = a_bstrides.offset_for_flat(&plan.batch_shape, a.offset, bi);
            let b_base = b_bstrides.offset_for_flat(&plan.batch_shape, b.offset, bi);
            for r in 0..m {
                let a_row = a_base + r * sa_r;
                let c_row = (bi * m + r) * n;
                for c in 0..n {
                    let b_col = b_base + c * sb_c;
                    let mut acc = 0.0f64;
                    for p in 0..k {
                        let av = read_f64_at(a_bytes, DType::F64, a_row + p * sa_c)?;
                        let bv = read_f64_at(b_bytes, DType::F64, b_col + p * sb_r)?;
                        acc += av * bv;
                    }
                    write_f64_at(out_bytes, DType::F64, c_row + c, acc)?;
                }
            }
        }
        return Ok((plan.out_shape, out));
    }

    // F16 / BF16 path: convert per-batch to f32, run tiled GEMM, convert back.
    let mut out = pool.alloc_zeroed(out_numel * a.dtype.byte_size())?;
    let out_bytes = out.as_mut_slice();
    let mut a_tile = vec![0.0f32; m * k];
    let mut b_tile = vec![0.0f32; k * n];
    let mut c_tile = vec![0.0f32; m * n];
    for bi in 0..batch_total {
        let a_base = a_bstrides.offset_for_flat(&plan.batch_shape, a.offset, bi);
        let b_base = b_bstrides.offset_for_flat(&plan.batch_shape, b.offset, bi);
        for r in 0..m {
            for p in 0..k {
                let pos = a_base + r * sa_r + p * sa_c;
                a_tile[r * k + p] = read_float_at(a_buf.as_slice(), a.dtype, pos)?;
            }
        }
        for p in 0..k {
            for c in 0..n {
                let pos = b_base + p * sb_r + c * sb_c;
                b_tile[p * n + c] = read_float_at(b_buf.as_slice(), b.dtype, pos)?;
            }
        }
        c_tile.fill(0.0);
        for r_start in (0..m).step_by(BM) {
            let tile_m = (m - r_start).min(BM);
            compute_tiled_block(
                &a_tile,
                0,
                k,
                1,
                &b_tile,
                0,
                n,
                1,
                &mut c_tile[r_start * n..(r_start + tile_m) * n],
                r_start,
                tile_m,
                n,
                k,
            );
        }
        let out_base = bi * m * n;
        for (idx, &v) in c_tile.iter().enumerate() {
            write_float_at(out_bytes, a.dtype, out_base + idx, v)?;
        }
    }
    Ok((plan.out_shape, out))
}

/// Validates `addmm(bias, mat1, mat2)` shapes and returns `[M, N]`.
///
/// `mat1` must be `[M, K]`, `mat2` must be `[K, N]`, and `bias` must broadcast to `[M, N]`.
pub(crate) fn validate_addmm(bias: &Shape, mat1: &Shape, mat2: &Shape) -> FireResult<Shape> {
    if mat1.rank() != 2 || mat2.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "addmm requires 2D mat1 and mat2, got {mat1} and {mat2}"
        )));
    }
    let m = mat1.dims()[0];
    let k1 = mat1.dims()[1];
    let k2 = mat2.dims()[0];
    let n = mat2.dims()[1];
    if k1 != k2 {
        return Err(FireError::ShapeMismatch(format!(
            "addmm inner dimension mismatch: {mat1} @ {mat2}"
        )));
    }
    let out_shape = Shape::try_new(&[m, n])?;
    let _ = Strides::contiguous(bias).expand(bias, &out_shape)?;
    Ok(out_shape)
}

/// Executes fused `addmm(bias, mat1, mat2, beta, alpha) = beta * bias + alpha * (mat1 @ mat2)`.
///
/// Matches PyTorch `torch.addmm`: when `beta == 0.0`, `bias` values are not read (NaN/Inf in
/// `bias` do not propagate).
pub(crate) fn run_addmm(
    pool: &Arc<CpuSlabPool>,
    bias: TensorView<'_>,
    mat1: TensorView<'_>,
    mat2: TensorView<'_>,
    beta: f64,
    alpha: f64,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    if bias.dtype != mat1.dtype || mat1.dtype != mat2.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "addmm dtype mismatch: {}, {}, {}",
            bias.dtype, mat1.dtype, mat2.dtype
        )));
    }
    ensure_float_dtype(mat1.dtype, "addmm")?;
    let out_shape = validate_addmm(bias.shape, mat1.shape, mat2.shape)?;
    let bias_strides = bias.strides.expand(bias.shape, &out_shape)?;

    let bias_buf = require_cpu_buf(&bias)?;
    let m1_buf = require_cpu_buf(&mat1)?;
    let m2_buf = require_cpu_buf(&mat2)?;

    let m = mat1.shape.dims()[0];
    let k = mat1.shape.dims()[1];
    let n = mat2.shape.dims()[1];
    let out_numel = m * n;

    if out_numel == 0 {
        let out = pool.alloc_zeroed(0)?;
        return Ok((out_shape, out));
    }

    let dtype = mat1.dtype;

    // Short-circuit K == 0 or alpha == 0.0 matching PyTorch:
    // beta == 0 -> zeros; else beta * bias without reading mat1/mat2 or multiplying alpha * 0.0.
    if k == 0 || alpha == 0.0 {
        let mut out = pool.alloc_zeroed(out_numel * dtype.byte_size())?;
        if beta == 0.0 {
            return Ok((out_shape, out));
        }
        let b_bytes = bias_buf.as_slice();
        let out_bytes = out.as_mut_slice();
        for flat in 0..out_numel {
            let b_idx = bias_strides.offset_for_flat(&out_shape, bias.offset, flat);
            let bv = read_f64_at(b_bytes, dtype, b_idx)?;
            write_f64_at(out_bytes, dtype, flat, beta * bv)?;
        }
        return Ok((out_shape, out));
    }

    let la = MatrixLayout::from_view(&mat1);
    let lb = MatrixLayout::from_view(&mat2);

    if dtype == DType::F32
        && is_aligned_4(m1_buf)
        && is_aligned_4(m2_buf)
        && (beta == 0.0 || is_aligned_4(bias_buf))
    {
        let a_s = m1_buf.as_f32_slice();
        let b_s = m2_buf.as_f32_slice();
        la.validate_bounds(1, m, k, a_s.len(), "mat1")?;
        lb.validate_bounds(1, k, n, b_s.len(), "mat2")?;

        let mut out = pool.alloc_zeroed(out_numel * DType::F32.byte_size())?;
        let out_s = out.as_f32_mut_slice();
        gemm_dispatch(
            GemmOperand::regular(a_s, la),
            GemmOperand::regular(b_s, lb),
            out_s,
            1,
            m,
            n,
            k,
        );

        if beta == 0.0 {
            if alpha != 1.0 {
                for v in out_s.iter_mut() {
                    *v = (alpha * f64::from(*v)) as f32;
                }
            }
        } else {
            let bias_s = bias_buf.as_f32_slice();
            for (flat, v) in out_s.iter_mut().enumerate() {
                let bi = bias_strides.offset_for_flat(&out_shape, bias.offset, flat);
                let bv = *bias_s.get(bi).ok_or_else(|| {
                    FireError::OutOfBounds(format!(
                        "addmm bias index {bi} out of bounds for length {}",
                        bias_s.len()
                    ))
                })?;
                *v = (beta * f64::from(bv) + alpha * f64::from(*v)) as f32;
            }
        }
        return Ok((out_shape, out));
    }

    if dtype == DType::F64 {
        let a_bytes = m1_buf.as_slice();
        let b_bytes = m2_buf.as_slice();
        let bias_bytes = bias_buf.as_slice();
        la.validate_bounds(1, m, k, a_bytes.len() / 8, "mat1")?;
        lb.validate_bounds(1, k, n, b_bytes.len() / 8, "mat2")?;
        let mut out = pool.alloc_zeroed(out_numel * DType::F64.byte_size())?;
        let out_bytes = out.as_mut_slice();

        for r in 0..m {
            let a_row = la.offset + r * la.row_stride;
            for c in 0..n {
                let b_col = lb.offset + c * lb.col_stride;
                let mut acc = 0.0f64;
                for p in 0..k {
                    let av = read_f64_at(a_bytes, DType::F64, a_row + p * la.col_stride)?;
                    let bv = read_f64_at(b_bytes, DType::F64, b_col + p * lb.row_stride)?;
                    acc += av * bv;
                }
                let flat = r * n + c;
                let res = if beta == 0.0 {
                    alpha * acc
                } else {
                    let bi = bias_strides.offset_for_flat(&out_shape, bias.offset, flat);
                    let bias_v = read_f64_at(bias_bytes, DType::F64, bi)?;
                    beta * bias_v + alpha * acc
                };
                write_f64_at(out_bytes, DType::F64, flat, res)?;
            }
        }
        return Ok((out_shape, out));
    }

    // F16 / BF16 path: compute matmul in f32, combine beta * bias + alpha * mm in f64, write once.
    let mut a_f32 = vec![0.0f32; m * k];
    for r in 0..m {
        for p in 0..k {
            let pos = la.offset + r * la.row_stride + p * la.col_stride;
            a_f32[r * k + p] = read_float_at(m1_buf.as_slice(), dtype, pos)?;
        }
    }
    let mut b_f32 = vec![0.0f32; k * n];
    for p in 0..k {
        for c in 0..n {
            let pos = lb.offset + p * lb.row_stride + c * lb.col_stride;
            b_f32[p * n + c] = read_float_at(m2_buf.as_slice(), dtype, pos)?;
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
    let mut mm_f32 = vec![0.0f32; out_numel];
    gemm_dispatch(
        GemmOperand::regular(&a_f32, dense_la),
        GemmOperand::regular(&b_f32, dense_lb),
        &mut mm_f32,
        1,
        m,
        n,
        k,
    );

    let mut out = pool.alloc_zeroed(out_numel * dtype.byte_size())?;
    let out_bytes = out.as_mut_slice();
    let bias_bytes = bias_buf.as_slice();
    for (flat, &mm_val) in mm_f32.iter().enumerate() {
        let res = if beta == 0.0 {
            alpha * f64::from(mm_val)
        } else {
            let bi = bias_strides.offset_for_flat(&out_shape, bias.offset, flat);
            let bv = read_f64_at(bias_bytes, dtype, bi)?;
            beta * bv + alpha * f64::from(mm_val)
        };
        write_f64_at(out_bytes, dtype, flat, res)?;
    }
    Ok((out_shape, out))
}

/// Executes 1D outer product `outer(a [M], b [N]) -> [M, N]`.
pub(crate) fn run_outer(
    pool: &Arc<CpuSlabPool>,
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "outer dtype mismatch: {} vs {}",
            a.dtype, b.dtype
        )));
    }
    ensure_float_dtype(a.dtype, "outer")?;
    if a.shape.rank() != 1 || b.shape.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "outer requires two 1D tensors, got {} and {}",
            a.shape, b.shape
        )));
    }

    let m = a.shape.dims()[0];
    let n = b.shape.dims()[0];
    let out_shape = Shape::try_new(&[m, n])?;
    let a_buf = require_cpu_buf(&a)?;
    let b_buf = require_cpu_buf(&b)?;
    let out_numel = out_shape.numel();
    let mut out = pool.alloc_zeroed(out_numel * a.dtype.byte_size())?;
    if m == 0 || n == 0 {
        return Ok((out_shape, out));
    }

    let sa = a.strides.as_slice()[0];
    let sb = b.strides.as_slice()[0];

    if a.dtype == DType::F32 && is_aligned_4(a_buf) && is_aligned_4(b_buf) {
        let a_s = a_buf.as_f32_slice();
        let b_s = b_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        for i in 0..m {
            let av = *a_s.get(a.offset + i * sa).ok_or_else(|| {
                FireError::OutOfBounds(format!(
                    "outer LHS index {} out of bounds",
                    a.offset + i * sa
                ))
            })?;
            let row = &mut dst[i * n..(i + 1) * n];
            for (j, o) in row.iter_mut().enumerate() {
                let bv = *b_s.get(b.offset + j * sb).ok_or_else(|| {
                    FireError::OutOfBounds(format!(
                        "outer RHS index {} out of bounds",
                        b.offset + j * sb
                    ))
                })?;
                *o = av * bv;
            }
        }
        return Ok((out_shape, out));
    }

    if a.dtype == DType::F64 {
        let a_bytes = a_buf.as_slice();
        let b_bytes = b_buf.as_slice();
        let dst_bytes = out.as_mut_slice();
        for i in 0..m {
            let av = read_f64_at(a_bytes, DType::F64, a.offset + i * sa)?;
            for j in 0..n {
                let bv = read_f64_at(b_bytes, DType::F64, b.offset + j * sb)?;
                write_f64_at(dst_bytes, DType::F64, i * n + j, av * bv)?;
            }
        }
        return Ok((out_shape, out));
    }

    let a_bytes = a_buf.as_slice();
    let b_bytes = b_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    for i in 0..m {
        let av = read_float_at(a_bytes, a.dtype, a.offset + i * sa)?;
        for j in 0..n {
            let bv = read_float_at(b_bytes, b.dtype, b.offset + j * sb)?;
            write_float_at(dst_bytes, a.dtype, i * n + j, av * bv)?;
        }
    }
    Ok((out_shape, out))
}

#[cfg(test)]
mod tests {
    use super::thread_limit;

    #[test]
    fn gemm_thread_limit_precedence_and_default() {
        assert_eq!(thread_limit(None, None, 16), 8);
        assert_eq!(thread_limit(Some("1"), Some("4"), 16), 1);
        assert_eq!(thread_limit(Some("12"), Some("4"), 16), 12);
        assert_eq!(thread_limit(Some("0"), Some(" 3 , 4"), 16), 3);
        assert_eq!(thread_limit(Some("bad"), Some("9"), 4), 4);
        assert_eq!(thread_limit(None, Some("bad"), 2), 2);
    }
}
