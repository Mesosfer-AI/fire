use std::cmp::Ordering;
use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::{
    ensure_float_dtype, materialize_contiguous, read_f64_at, require_cpu_buf, write_f64_at,
};
use crate::TensorView;

use super::{
    checked_out_bytes, cmp_i128_f64, ensure_real_scalar_dtype, f64_to_exact_i128,
    is_int_or_bool_dtype, quantize_to_dtype_f64, read_i128_any, read_real_as_f64, view_elem_offset,
    write_i128_any,
};

// Pairwise p-Norm Distance: `cdist` and `cdist_backward`

/// Validated geometry for `cdist` (`[..., P, M] x [..., R, M] -> [..., P, R]`).
#[derive(Debug, Clone)]
pub(crate) struct CdistSpec {
    pub out_batch: Shape,
    pub b1_shape: Shape,
    pub b2_shape: Shape,
    pub b1_strides: Strides,
    pub b2_strides: Strides,
    pub out_shape: Shape,
    pub batch_numel: usize,
    pub p_rows: usize,
    pub r_rows: usize,
    pub m_cols: usize,
}

pub(crate) fn validate_cdist(
    x1: &TensorView<'_>,
    x2: &TensorView<'_>,
    p: f64,
    op: &str,
) -> FireResult<CdistSpec> {
    if p.is_nan() || p < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: p must be non-negative (got {p})"
        )));
    }
    if x1.dtype != x2.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: dtype mismatch between x1 ({}) and x2 ({})",
            x1.dtype, x2.dtype
        )));
    }
    ensure_float_dtype(x1.dtype, op)?;
    let r1 = x1.shape.rank();
    let r2 = x2.shape.rank();
    if r1 < 2 || r2 < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: inputs must have rank >= 2, got {} and {}",
            x1.shape, x2.shape
        )));
    }
    let d1 = x1.shape.dims();
    let d2 = x2.shape.dims();
    let p_rows = d1[r1 - 2];
    let m1 = d1[r1 - 1];
    let r_rows = d2[r2 - 2];
    let m2 = d2[r2 - 1];
    if m1 != m2 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: trailing feature dimensions must match, got {m1} and {m2} ({} vs {})",
            x1.shape, x2.shape
        )));
    }
    let b1_shape = Shape::new(&d1[..r1 - 2]);
    let b2_shape = Shape::new(&d2[..r2 - 2]);
    let out_batch = Shape::broadcast(&b1_shape, &b2_shape)?;
    let b1_strides = Strides::contiguous(&b1_shape).expand(&b1_shape, &out_batch)?;
    let b2_strides = Strides::contiguous(&b2_shape).expand(&b2_shape, &out_batch)?;

    let mut out_dims = Vec::with_capacity(out_batch.rank() + 2);
    out_dims.extend_from_slice(out_batch.dims());
    out_dims.push(p_rows);
    out_dims.push(r_rows);
    let out_shape = Shape::try_new(&out_dims)?;
    let batch_numel = out_batch.checked_numel()?;

    Ok(CdistSpec {
        out_batch,
        b1_shape,
        b2_shape,
        b1_strides,
        b2_strides,
        out_shape,
        batch_numel,
        p_rows,
        r_rows,
        m_cols: m1,
    })
}

pub(crate) fn validate_cdist_backward(
    grad_out: &TensorView<'_>,
    x1: &TensorView<'_>,
    x2: &TensorView<'_>,
    dist: &TensorView<'_>,
    p: f64,
) -> FireResult<CdistSpec> {
    let spec = validate_cdist(x1, x2, p, "cdist_backward")?;
    if grad_out.dtype != x1.dtype || dist.dtype != x1.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "cdist_backward: dtype mismatch (grad_out={}, dist={}, x1={})",
            grad_out.dtype, dist.dtype, x1.dtype
        )));
    }
    if grad_out.shape != &spec.out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "cdist_backward: grad_out shape {} does not match expected {}",
            grad_out.shape, spec.out_shape
        )));
    }
    if dist.shape != &spec.out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "cdist_backward: dist shape {} does not match expected {}",
            dist.shape, spec.out_shape
        )));
    }
    Ok(spec)
}

#[inline]
fn cdist_pair_distance(a: &[f64], b: &[f64], p: f64) -> f64 {
    if a.is_empty() {
        return 0.0;
    }
    if p == 0.0 {
        let mut count = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            let diff = av - bv;
            if diff.is_nan() {
                return f64::NAN;
            }
            if diff != 0.0 {
                count += 1.0;
            }
        }
        return count;
    }
    if p == 1.0 {
        let mut sum = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            sum += (av - bv).abs();
        }
        return sum;
    }
    if p.is_infinite() {
        let mut max_v = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            let d = (av - bv).abs();
            if d.is_nan() {
                return f64::NAN;
            }
            if d > max_v {
                max_v = d;
            }
        }
        return max_v;
    }
    // Scale-stabilized L2 and general Lp (prevents overflow/underflow for extreme magnitudes).
    let mut max_abs = 0.0f64;
    for (&av, &bv) in a.iter().zip(b.iter()) {
        let d = (av - bv).abs();
        if d.is_nan() {
            return f64::NAN;
        }
        if d > max_abs {
            max_abs = d;
        }
    }
    if max_abs.is_infinite() {
        return f64::INFINITY;
    }
    if max_abs == 0.0 {
        return 0.0;
    }
    if p == 2.0 {
        let mut s = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            let r = (av - bv).abs() / max_abs;
            s += r * r;
        }
        max_abs * s.sqrt()
    } else {
        let mut s = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            let r = (av - bv).abs() / max_abs;
            if r > 0.0 {
                s += r.powf(p);
            }
        }
        max_abs * s.powf(1.0 / p)
    }
}

/// Computes batched pairwise p-norm distances `[..., P, M] x [..., R, M] -> [..., P, R]` on CPU.
pub fn run_cdist(
    pool: &Arc<CpuSlabPool>,
    x1: TensorView<'_>,
    x2: TensorView<'_>,
    p: f64,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let spec = validate_cdist(&x1, &x2, p, "cdist")?;
    let out_numel = spec.out_shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(out_numel, x1.dtype, "cdist")?)?;
    if out_numel == 0 || spec.m_cols == 0 {
        return Ok((spec.out_shape, out));
    }

    let x1_mat = materialize_contiguous(pool, x1)?;
    let x2_mat = materialize_contiguous(pool, x2)?;
    let x1_bytes = x1_mat.as_slice();
    let x2_bytes = x2_mat.as_slice();
    let dtype = x1.dtype;

    let x1_numel = x1.shape.checked_numel()?;
    let x2_numel = x2.shape.checked_numel()?;
    let mut x1_f64 = Vec::with_capacity(x1_numel);
    for idx in 0..x1_numel {
        x1_f64.push(read_f64_at(x1_bytes, dtype, idx)?);
    }
    let mut x2_f64 = Vec::with_capacity(x2_numel);
    for idx in 0..x2_numel {
        x2_f64.push(read_f64_at(x2_bytes, dtype, idx)?);
    }

    let p_rows = spec.p_rows;
    let r_rows = spec.r_rows;
    let m_cols = spec.m_cols;
    let dst = out.as_mut_slice();

    for b in 0..spec.batch_numel {
        let b1 = spec.b1_strides.offset_for_flat(&spec.out_batch, 0, b);
        let b2 = spec.b2_strides.offset_for_flat(&spec.out_batch, 0, b);
        let x1_b_base = b1 * p_rows * m_cols;
        let x2_b_base = b2 * r_rows * m_cols;
        let out_b_base = b * p_rows * r_rows;
        for i in 0..p_rows {
            let row1 = &x1_f64[x1_b_base + i * m_cols..x1_b_base + (i + 1) * m_cols];
            for j in 0..r_rows {
                let row2 = &x2_f64[x2_b_base + j * m_cols..x2_b_base + (j + 1) * m_cols];
                let d = cdist_pair_distance(row1, row2, p);
                write_f64_at(dst, dtype, out_b_base + i * r_rows + j, d)?;
            }
        }
    }
    Ok((spec.out_shape, out))
}

#[inline]
fn sign_f64(v: f64) -> f64 {
    if v.is_nan() {
        f64::NAN
    } else if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// Computes analytical gradients `(grad_x1, grad_x2)` for `cdist` on CPU,
/// properly reducing over broadcasted leading batch dimensions and guarding `dist == 0.0`.
pub fn run_cdist_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x1: TensorView<'_>,
    x2: TensorView<'_>,
    dist: TensorView<'_>,
    p: f64,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer)> {
    let spec = validate_cdist_backward(&grad_out, &x1, &x2, &dist, p)?;
    let dtype = x1.dtype;
    let x1_numel = x1.shape.checked_numel()?;
    let x2_numel = x2.shape.checked_numel()?;
    let mut gx1_buf = pool.alloc_zeroed(checked_out_bytes(x1_numel, dtype, "cdist_backward")?)?;
    let mut gx2_buf = pool.alloc_zeroed(checked_out_bytes(x2_numel, dtype, "cdist_backward")?)?;

    let out_numel = spec.out_shape.checked_numel()?;
    if out_numel == 0 || spec.m_cols == 0 || p == 0.0 {
        return Ok((gx1_buf, gx2_buf));
    }

    let g_mat = materialize_contiguous(pool, grad_out)?;
    let x1_mat = materialize_contiguous(pool, x1)?;
    let x2_mat = materialize_contiguous(pool, x2)?;
    let d_mat = materialize_contiguous(pool, dist)?;

    let mut x1_f64 = Vec::with_capacity(x1_numel);
    for idx in 0..x1_numel {
        x1_f64.push(read_f64_at(x1_mat.as_slice(), dtype, idx)?);
    }
    let mut x2_f64 = Vec::with_capacity(x2_numel);
    for idx in 0..x2_numel {
        x2_f64.push(read_f64_at(x2_mat.as_slice(), dtype, idx)?);
    }
    let mut gx1_acc = vec![0.0f64; x1_numel];
    let mut gx2_acc = vec![0.0f64; x2_numel];

    let p_rows = spec.p_rows;
    let r_rows = spec.r_rows;
    let m_cols = spec.m_cols;
    let g_bytes = g_mat.as_slice();
    let d_bytes = d_mat.as_slice();

    for b in 0..spec.batch_numel {
        let b1 = spec.b1_strides.offset_for_flat(&spec.out_batch, 0, b);
        let b2 = spec.b2_strides.offset_for_flat(&spec.out_batch, 0, b);
        let x1_b_base = b1 * p_rows * m_cols;
        let x2_b_base = b2 * r_rows * m_cols;
        let out_b_base = b * p_rows * r_rows;

        for i in 0..p_rows {
            let i_base = x1_b_base + i * m_cols;
            for j in 0..r_rows {
                let out_idx = out_b_base + i * r_rows + j;
                let g = read_f64_at(g_bytes, dtype, out_idx)?;
                let d = read_f64_at(d_bytes, dtype, out_idx)?;
                if d == 0.0 {
                    continue;
                }
                let j_base = x2_b_base + j * m_cols;
                for k in 0..m_cols {
                    let diff = x1_f64[i_base + k] - x2_f64[j_base + k];
                    let contrib = if p == 1.0 {
                        g * sign_f64(diff)
                    } else if p == 2.0 {
                        g * diff / d
                    } else if p.is_infinite() {
                        let abs_q = quantize_to_dtype_f64(diff.abs(), dtype);
                        if abs_q == d && diff != 0.0 {
                            g * sign_f64(diff)
                        } else if diff.is_nan() || d.is_nan() {
                            f64::NAN
                        } else {
                            0.0
                        }
                    } else if diff == 0.0 {
                        0.0
                    } else {
                        let ratio = diff.abs() / d;
                        g * sign_f64(diff) * ratio.powf(p - 1.0)
                    };
                    gx1_acc[i_base + k] += contrib;
                    gx2_acc[j_base + k] -= contrib;
                }
            }
        }
    }

    let gx1_dst = gx1_buf.as_mut_slice();
    for (idx, &v) in gx1_acc.iter().enumerate() {
        write_f64_at(gx1_dst, dtype, idx, v)?;
    }
    let gx2_dst = gx2_buf.as_mut_slice();
    for (idx, &v) in gx2_acc.iter().enumerate() {
        write_f64_at(gx2_dst, dtype, idx, v)?;
    }
    Ok((gx1_buf, gx2_buf))
}

// Binary Search: `searchsorted`

/// Validated geometry for `searchsorted`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SearchsortedSpec {
    pub seq_len: usize,
    pub num_rows: usize,
    pub vals_per_row: usize,
    pub boundaries_is_1d: bool,
    pub out_dtype: DType,
}

pub(crate) fn validate_searchsorted(
    boundaries: &TensorView<'_>,
    values: &TensorView<'_>,
    out_int32: bool,
) -> FireResult<SearchsortedSpec> {
    ensure_real_scalar_dtype(boundaries.dtype, "searchsorted")?;
    ensure_real_scalar_dtype(values.dtype, "searchsorted")?;
    let rb = boundaries.shape.rank();
    if rb == 0 {
        return Err(FireError::ShapeMismatch(
            "searchsorted: boundaries must be at least 1-D".into(),
        ));
    }
    let b_dims = boundaries.shape.dims();
    let seq_len = b_dims[rb - 1];
    let out_dtype = if out_int32 { DType::I32 } else { DType::I64 };

    if rb == 1 {
        let v_numel = values.shape.checked_numel()?;
        return Ok(SearchsortedSpec {
            seq_len,
            num_rows: 1,
            vals_per_row: v_numel,
            boundaries_is_1d: true,
            out_dtype,
        });
    }

    let rv = values.shape.rank();
    if rv != rb {
        return Err(FireError::ShapeMismatch(format!(
            "searchsorted: N-D boundaries ({}) and values ({}) must have the same rank",
            boundaries.shape, values.shape
        )));
    }
    let v_dims = values.shape.dims();
    if b_dims[..rb - 1] != v_dims[..rv - 1] {
        return Err(FireError::ShapeMismatch(format!(
            "searchsorted: leading dimensions of boundaries ({}) and values ({}) must match",
            boundaries.shape, values.shape
        )));
    }
    let num_rows: usize = b_dims[..rb - 1].iter().copied().product();
    let vals_per_row = v_dims[rv - 1];
    Ok(SearchsortedSpec {
        seq_len,
        num_rows,
        vals_per_row,
        boundaries_is_1d: false,
        out_dtype,
    })
}

#[inline]
fn searchsorted_one_f64(row: &[f64], val: f64, right: bool) -> usize {
    let s = row.len();
    if val.is_nan() {
        return s;
    }
    let mut lo = 0usize;
    let mut hi = s;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let b = row[mid];
        if b.is_nan() {
            hi = mid;
        } else if right {
            if b <= val {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        } else if b < val {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

#[inline]
fn searchsorted_one_i128(row: &[i128], val: i128, right: bool) -> usize {
    let mut lo = 0usize;
    let mut hi = row.len();
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let b = row[mid];
        if right {
            if b <= val {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        } else if b < val {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

#[inline]
fn searchsorted_one_i128_vs_f64(row: &[i128], val: f64, right: bool) -> usize {
    let s = row.len();
    if val.is_nan() {
        return s;
    }
    let mut lo = 0usize;
    let mut hi = s;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let ord = cmp_i128_f64(row[mid], val);
        let go_right = if right {
            ord != Ordering::Greater
        } else {
            ord == Ordering::Less
        };
        if go_right {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

#[inline]
fn searchsorted_one_f64_vs_i128(row: &[f64], val: i128, right: bool) -> usize {
    let mut lo = 0usize;
    let mut hi = row.len();
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let b = row[mid];
        if b.is_nan() {
            hi = mid;
        } else {
            let ord = cmp_i128_f64(val, b).reverse();
            let go_right = if right {
                ord != Ordering::Greater
            } else {
                ord == Ordering::Less
            };
            if go_right {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
    }
    lo
}

/// Performs lower-bound (`right=false`) or upper-bound (`right=true`) binary search on CPU.
pub fn run_searchsorted(
    pool: &Arc<CpuSlabPool>,
    boundaries: TensorView<'_>,
    values: TensorView<'_>,
    right: bool,
    out_int32: bool,
) -> FireResult<PooledCpuBuffer> {
    let spec = validate_searchsorted(&boundaries, &values, out_int32)?;
    let out_numel = values.shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(
        out_numel,
        spec.out_dtype,
        "searchsorted",
    )?)?;
    if out_numel == 0 || spec.seq_len == 0 {
        return Ok(out);
    }

    let b_mat = materialize_contiguous(pool, boundaries)?;
    let v_mat = materialize_contiguous(pool, values)?;
    let b_bytes = b_mat.as_slice();
    let v_bytes = v_mat.as_slice();
    let dst = out.as_mut_slice();

    let b_is_int = is_int_or_bool_dtype(boundaries.dtype);
    let v_is_int = is_int_or_bool_dtype(values.dtype);
    let seq_len = spec.seq_len;

    match (b_is_int, v_is_int) {
        (true, true) => {
            let mut b_vals = Vec::with_capacity(spec.num_rows * seq_len);
            for idx in 0..(spec.num_rows * seq_len) {
                b_vals.push(read_i128_any(
                    b_bytes,
                    boundaries.dtype,
                    idx,
                    "searchsorted",
                )?);
            }
            for row_idx in 0..spec.num_rows {
                let row = &b_vals[row_idx * seq_len..(row_idx + 1) * seq_len];
                let v_base = row_idx * spec.vals_per_row;
                for j in 0..spec.vals_per_row {
                    let v = read_i128_any(v_bytes, values.dtype, v_base + j, "searchsorted")?;
                    let pos = searchsorted_one_i128(row, v, right) as i128;
                    write_i128_any(dst, spec.out_dtype, v_base + j, pos, "searchsorted")?;
                }
            }
        }
        (true, false) => {
            let mut b_vals = Vec::with_capacity(spec.num_rows * seq_len);
            for idx in 0..(spec.num_rows * seq_len) {
                b_vals.push(read_i128_any(
                    b_bytes,
                    boundaries.dtype,
                    idx,
                    "searchsorted",
                )?);
            }
            for row_idx in 0..spec.num_rows {
                let row = &b_vals[row_idx * seq_len..(row_idx + 1) * seq_len];
                let v_base = row_idx * spec.vals_per_row;
                for j in 0..spec.vals_per_row {
                    let v = read_f64_at(v_bytes, values.dtype, v_base + j)?;
                    let pos = searchsorted_one_i128_vs_f64(row, v, right) as i128;
                    write_i128_any(dst, spec.out_dtype, v_base + j, pos, "searchsorted")?;
                }
            }
        }
        (false, true) => {
            let mut b_vals = Vec::with_capacity(spec.num_rows * seq_len);
            for idx in 0..(spec.num_rows * seq_len) {
                b_vals.push(read_f64_at(b_bytes, boundaries.dtype, idx)?);
            }
            for row_idx in 0..spec.num_rows {
                let row = &b_vals[row_idx * seq_len..(row_idx + 1) * seq_len];
                let v_base = row_idx * spec.vals_per_row;
                for j in 0..spec.vals_per_row {
                    let v = read_i128_any(v_bytes, values.dtype, v_base + j, "searchsorted")?;
                    let pos = searchsorted_one_f64_vs_i128(row, v, right) as i128;
                    write_i128_any(dst, spec.out_dtype, v_base + j, pos, "searchsorted")?;
                }
            }
        }
        (false, false) => {
            let mut b_vals = Vec::with_capacity(spec.num_rows * seq_len);
            for idx in 0..(spec.num_rows * seq_len) {
                b_vals.push(read_f64_at(b_bytes, boundaries.dtype, idx)?);
            }
            for row_idx in 0..spec.num_rows {
                let row = &b_vals[row_idx * seq_len..(row_idx + 1) * seq_len];
                let v_base = row_idx * spec.vals_per_row;
                for j in 0..spec.vals_per_row {
                    let v = read_f64_at(v_bytes, values.dtype, v_base + j)?;
                    let pos = searchsorted_one_f64(row, v, right) as i128;
                    write_i128_any(dst, spec.out_dtype, v_base + j, pos, "searchsorted")?;
                }
            }
        }
    }
    Ok(out)
}

// Histograms: `histc` and `histogram`

pub(crate) fn validate_histc(
    input: &TensorView<'_>,
    bins: usize,
    min: f64,
    max: f64,
) -> FireResult<()> {
    if !(input.dtype.is_floating_point() || input.dtype.is_integer()) {
        return Err(FireError::DTypeMismatch(format!(
            "histc requires a floating-point or integer dtype, got {}",
            input.dtype
        )));
    }
    if bins == 0 {
        return Err(FireError::InvalidArgument("histc: bins must be > 0".into()));
    }
    if !min.is_finite() || !max.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "histc: range [{min}, {max}] must be finite"
        )));
    }
    if min > max {
        return Err(FireError::InvalidArgument(format!(
            "histc: min ({min}) must be <= max ({max})"
        )));
    }
    Ok(())
}

pub(crate) fn validate_histogram(
    input: &TensorView<'_>,
    bin_edges: Option<&TensorView<'_>>,
    num_bins: usize,
    range: Option<(f64, f64)>,
    weight: Option<&TensorView<'_>>,
) -> FireResult<usize> {
    ensure_float_dtype(input.dtype, "histogram")?;
    if let Some(w) = weight {
        if w.dtype != input.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "histogram: weight dtype ({}) must match input dtype ({})",
                w.dtype, input.dtype
            )));
        }
        if w.shape != input.shape {
            return Err(FireError::ShapeMismatch(format!(
                "histogram: weight shape ({}) must match input shape ({})",
                w.shape, input.shape
            )));
        }
    }
    if let Some(edges) = bin_edges {
        if range.is_some() {
            return Err(FireError::InvalidArgument(
                "histogram: range cannot be specified when explicit bin_edges are provided".into(),
            ));
        }
        if edges.dtype != input.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "histogram: bin_edges dtype ({}) must match input dtype ({})",
                edges.dtype, input.dtype
            )));
        }
        if edges.shape.rank() != 1 || edges.shape.numel() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "histogram: bin_edges must be 1-D with at least 2 elements, got {}",
                edges.shape
            )));
        }
        Ok(edges.shape.numel() - 1)
    } else {
        if num_bins == 0 {
            return Err(FireError::InvalidArgument(
                "histogram: bins must be > 0".into(),
            ));
        }
        if let Some((rmin, rmax)) = range {
            if !rmin.is_finite() || !rmax.is_finite() {
                return Err(FireError::InvalidArgument(format!(
                    "histogram: range [{rmin}, {rmax}] must be finite"
                )));
            }
            if rmin > rmax {
                return Err(FireError::InvalidArgument(format!(
                    "histogram: range min ({rmin}) must be <= max ({rmax})"
                )));
            }
        }
        Ok(num_bins)
    }
}

/// Computes `[lo, hi]` auto-range from finite input values (PyTorch 2.14.1 parity):
/// - Empty input returns `(0.0, 1.0)`.
/// - Non-empty all-NaN or infinite input returns `Err(InvalidArgument)`.
/// - Non-empty constant input expands by `±degenerate_pad` (`±1.0` for `histc`, `±0.5` for `histogram`).
fn resolve_auto_range_cpu(
    bytes: &[u8],
    view: &TensorView<'_>,
    op: &str,
    degenerate_pad: f64,
) -> FireResult<(f64, f64)> {
    let numel = view.shape.checked_numel()?;
    if numel == 0 {
        return Ok((0.0, 1.0));
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut saw_finite = false;
    for flat in 0..numel {
        let off = view_elem_offset(view, flat);
        let v = read_real_as_f64(bytes, view.dtype, off, op)?;
        if v.is_nan() {
            continue;
        }
        if v.is_infinite() {
            return Err(FireError::InvalidArgument(format!(
                "{op}: input contains non-finite value {v}, cannot infer finite histogram range"
            )));
        }
        saw_finite = true;
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    if !saw_finite {
        return Err(FireError::InvalidArgument(format!(
            "{op}: input contains only NaN values, cannot infer finite histogram range"
        )));
    }
    if lo == hi {
        Ok((lo - degenerate_pad, hi + degenerate_pad))
    } else {
        Ok((lo, hi))
    }
}

/// Computes a 1-D histogram of `input` into `bins` uniform bins over `[min, max]` on CPU.
pub fn run_histc(
    pool: &Arc<CpuSlabPool>,
    input: TensorView<'_>,
    bins: usize,
    min: f64,
    max: f64,
) -> FireResult<PooledCpuBuffer> {
    validate_histc(&input, bins, min, max)?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(bins, input.dtype, "histc")?)?;
    let numel = input.shape.checked_numel()?;
    if numel == 0 {
        return Ok(out);
    }

    let src_buf = require_cpu_buf(&input)?;
    let src_bytes = src_buf.as_slice();
    let mut counts = vec![0u64; bins];

    if input.dtype.is_integer() {
        if min == max {
            let mut min_i = i128::MAX;
            let mut max_i = i128::MIN;
            for flat in 0..numel {
                let off = view_elem_offset(&input, flat);
                let v = read_i128_any(src_bytes, input.dtype, off, "histc")?;
                if v < min_i {
                    min_i = v;
                }
                if v > max_i {
                    max_i = v;
                }
            }
            if min_i == max_i {
                // Constant range expanded by ±1.0 places every element at the exact midpoint.
                counts[bins / 2] = numel as u64;
            } else {
                let span_u = (max_i - min_i) as u128;
                let bins_u = bins as u128;
                for flat in 0..numel {
                    let off = view_elem_offset(&input, flat);
                    let v = read_i128_any(src_bytes, input.dtype, off, "histc")?;
                    let bin = if v == max_i {
                        bins - 1
                    } else {
                        let off_u = (v - min_i) as u128;
                        (off_u.saturating_mul(bins_u) / span_u).min((bins - 1) as u128) as usize
                    };
                    counts[bin] += 1;
                }
            }
        } else if let (Some(lo_i), Some(hi_i)) = (f64_to_exact_i128(min), f64_to_exact_i128(max)) {
            let span_u = (hi_i - lo_i) as u128;
            let bins_u = bins as u128;
            for flat in 0..numel {
                let off = view_elem_offset(&input, flat);
                let v = read_i128_any(src_bytes, input.dtype, off, "histc")?;
                if v < lo_i || v > hi_i {
                    continue;
                }
                let bin = if v == hi_i {
                    bins - 1
                } else {
                    let off_u = (v - lo_i) as u128;
                    (off_u.saturating_mul(bins_u) / span_u).min((bins - 1) as u128) as usize
                };
                counts[bin] += 1;
            }
        } else {
            let span = max - min;
            let bins_f64 = bins as f64;
            for flat in 0..numel {
                let off = view_elem_offset(&input, flat);
                let v_i = read_i128_any(src_bytes, input.dtype, off, "histc")?;
                if cmp_i128_f64(v_i, min) == Ordering::Less
                    || cmp_i128_f64(v_i, max) == Ordering::Greater
                {
                    continue;
                }
                let bin = if cmp_i128_f64(v_i, max) == Ordering::Equal {
                    bins - 1
                } else {
                    let v = v_i as f64;
                    let raw = if span.is_finite() {
                        (((v - min) * bins_f64) / span).floor()
                    } else {
                        let half_span = max * 0.5 - min * 0.5;
                        (((v * 0.5 - min * 0.5) * bins_f64) / half_span).floor()
                    };
                    if raw < 0.0 {
                        0
                    } else {
                        (raw as usize).min(bins - 1)
                    }
                };
                counts[bin] += 1;
            }
        }
    } else {
        let (lo, hi) = if min == max {
            resolve_auto_range_cpu(src_bytes, &input, "histc", 1.0)?
        } else {
            (min, max)
        };
        let span = hi - lo;
        let bins_f64 = bins as f64;
        for flat in 0..numel {
            let off = view_elem_offset(&input, flat);
            let v = read_f64_at(src_bytes, input.dtype, off)?;
            if v.is_nan() || v < lo || v > hi {
                continue;
            }
            let bin = if v == hi {
                bins - 1
            } else {
                let raw = if span.is_finite() {
                    (((v - lo) * bins_f64) / span).floor()
                } else {
                    let half_span = hi * 0.5 - lo * 0.5;
                    (((v * 0.5 - lo * 0.5) * bins_f64) / half_span).floor()
                };
                if raw < 0.0 {
                    0
                } else {
                    (raw as usize).min(bins - 1)
                }
            };
            counts[bin] += 1;
        }
    }

    let dst = out.as_mut_slice();
    if input.dtype.is_floating_point() {
        for (b, &cnt) in counts.iter().enumerate() {
            write_f64_at(dst, input.dtype, b, cnt as f64)?;
        }
    } else {
        for (b, &cnt) in counts.iter().enumerate() {
            write_i128_any(dst, input.dtype, b, i128::from(cnt), "histc")?;
        }
    }
    Ok(out)
}

/// Computes `(hist, bin_edges)` on CPU supporting uniform `num_bins` (+ optional `range`)
/// or explicit monotonically non-decreasing `bin_edges`, optional `weight`, and `density`.
pub fn run_histogram(
    pool: &Arc<CpuSlabPool>,
    input: TensorView<'_>,
    bin_edges: Option<TensorView<'_>>,
    num_bins: usize,
    range: Option<(f64, f64)>,
    weight: Option<TensorView<'_>>,
    density: bool,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer)> {
    let b_count = validate_histogram(&input, bin_edges.as_ref(), num_bins, range, weight.as_ref())?;
    let dtype = input.dtype;
    let src_buf = require_cpu_buf(&input)?;
    let src_bytes = src_buf.as_slice();

    let edges_f64: Vec<f64> = if let Some(edges_view) = bin_edges {
        let e_buf = require_cpu_buf(&edges_view)?;
        let e_bytes = e_buf.as_slice();
        let mut vals = Vec::with_capacity(b_count + 1);
        for k in 0..=b_count {
            let off = view_elem_offset(&edges_view, k);
            let e = read_f64_at(e_bytes, dtype, off)?;
            if !e.is_finite() {
                return Err(FireError::InvalidArgument(format!(
                    "histogram: bin_edges must be finite, got {e} at index {k}"
                )));
            }
            if let Some(&prev) = vals.last() {
                if e < prev {
                    return Err(FireError::InvalidArgument(format!(
                        "histogram: bin_edges must be monotonically increasing ({prev} > {e} at index {k})"
                    )));
                }
            }
            vals.push(e);
        }
        vals
    } else {
        let (lo, hi) = match range {
            Some((rmin, rmax)) => {
                if rmin == rmax {
                    (rmin - 0.5, rmax + 0.5)
                } else {
                    (rmin, rmax)
                }
            }
            None => resolve_auto_range_cpu(src_bytes, &input, "histogram", 0.5)?,
        };
        let span = hi - lo;
        let mut vals = Vec::with_capacity(b_count + 1);
        for k in 0..=b_count {
            let e = if k == 0 {
                lo
            } else if k == b_count {
                hi
            } else if span.is_finite() {
                lo + span * (k as f64) / (b_count as f64)
            } else {
                let t = (k as f64) / (b_count as f64);
                lo * (1.0 - t) + hi * t
            };
            vals.push(quantize_to_dtype_f64(e, dtype));
        }
        vals
    };

    let mut hist_buf = pool.alloc_zeroed(checked_out_bytes(b_count, dtype, "histogram")?)?;
    let mut edges_buf = pool.alloc_zeroed(checked_out_bytes(b_count + 1, dtype, "histogram")?)?;
    for (k, &e) in edges_f64.iter().enumerate() {
        write_f64_at(edges_buf.as_mut_slice(), dtype, k, e)?;
    }

    let mut acc = vec![0.0f64; b_count];
    let numel = input.shape.checked_numel()?;
    let w_bytes = match weight {
        Some(ref wv) => Some(require_cpu_buf(wv)?.as_slice()),
        None => None,
    };

    let lo = edges_f64[0];
    let hi = edges_f64[b_count];
    for flat in 0..numel {
        let off = view_elem_offset(&input, flat);
        let v = read_f64_at(src_bytes, dtype, off)?;
        if v.is_nan() || v < lo || v > hi {
            continue;
        }
        let bin = if v == hi {
            b_count - 1
        } else {
            // Upper-bound search in `edges_f64`: first index `u` with `edges_f64[u] > v`, then `u - 1`.
            let u = searchsorted_one_f64(&edges_f64, v, true);
            u.saturating_sub(1).min(b_count - 1)
        };
        let w = match (weight.as_ref(), w_bytes) {
            (Some(wv), Some(wb)) => {
                let w_off = view_elem_offset(wv, flat);
                read_f64_at(wb, dtype, w_off)?
            }
            _ => 1.0,
        };
        acc[bin] += w;
    }

    if density {
        let total: f64 = acc.iter().sum();
        for b in 0..b_count {
            let width = edges_f64[b + 1] - edges_f64[b];
            acc[b] /= total * width;
        }
    }

    let h_dst = hist_buf.as_mut_slice();
    for (b, &val) in acc.iter().enumerate() {
        write_f64_at(h_dst, dtype, b, val)?;
    }
    Ok((hist_buf, edges_buf))
}

// Set Membership: `isin`

/// Tests elementwise membership `elements in test_elements` (or inverted), returning `DType::Bool`.
pub fn run_isin(
    pool: &Arc<CpuSlabPool>,
    elements: TensorView<'_>,
    test_elements: TensorView<'_>,
    invert: bool,
) -> FireResult<PooledCpuBuffer> {
    ensure_real_scalar_dtype(elements.dtype, "isin")?;
    ensure_real_scalar_dtype(test_elements.dtype, "isin")?;
    let n = elements.shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(n, DType::Bool, "isin")?)?;
    if n == 0 {
        return Ok(out);
    }

    let m = test_elements.shape.checked_numel()?;
    if m == 0 {
        if invert {
            out.as_mut_slice().fill(1u8);
        }
        return Ok(out);
    }

    let e_buf = require_cpu_buf(&elements)?;
    let t_buf = require_cpu_buf(&test_elements)?;
    let e_bytes = e_buf.as_slice();
    let t_bytes = t_buf.as_slice();
    let dst = out.as_mut_slice();

    let e_is_int = is_int_or_bool_dtype(elements.dtype);
    let t_is_int = is_int_or_bool_dtype(test_elements.dtype);
    match (e_is_int, t_is_int) {
        (true, true) => {
            let mut set = Vec::with_capacity(m);
            for flat in 0..m {
                let off = view_elem_offset(&test_elements, flat);
                set.push(read_i128_any(t_bytes, test_elements.dtype, off, "isin")?);
            }
            set.sort_unstable();
            set.dedup();
            for (flat, slot) in dst.iter_mut().enumerate().take(n) {
                let off = view_elem_offset(&elements, flat);
                let v = read_i128_any(e_bytes, elements.dtype, off, "isin")?;
                let found = set.binary_search(&v).is_ok();
                *slot = u8::from(found ^ invert);
            }
        }
        (true, false) => {
            let mut set = Vec::with_capacity(m);
            for flat in 0..m {
                let off = view_elem_offset(&test_elements, flat);
                let v = read_f64_at(t_bytes, test_elements.dtype, off)?;
                if let Some(iv) = f64_to_exact_i128(v) {
                    set.push(iv);
                }
            }
            set.sort_unstable();
            set.dedup();
            for (flat, slot) in dst.iter_mut().enumerate().take(n) {
                let off = view_elem_offset(&elements, flat);
                let v = read_i128_any(e_bytes, elements.dtype, off, "isin")?;
                let found = set.binary_search(&v).is_ok();
                *slot = u8::from(found ^ invert);
            }
        }
        (false, true) => {
            let mut set = Vec::with_capacity(m);
            for flat in 0..m {
                let off = view_elem_offset(&test_elements, flat);
                set.push(read_i128_any(t_bytes, test_elements.dtype, off, "isin")?);
            }
            set.sort_unstable();
            set.dedup();
            for (flat, slot) in dst.iter_mut().enumerate().take(n) {
                let off = view_elem_offset(&elements, flat);
                let v = read_f64_at(e_bytes, elements.dtype, off)?;
                let found = f64_to_exact_i128(v).is_some_and(|iv| set.binary_search(&iv).is_ok());
                *slot = u8::from(found ^ invert);
            }
        }
        (false, false) => {
            let mut set = Vec::with_capacity(m);
            for flat in 0..m {
                let off = view_elem_offset(&test_elements, flat);
                let v = read_f64_at(t_bytes, test_elements.dtype, off)?;
                if !v.is_nan() {
                    set.push(if v == 0.0 { 0.0 } else { v });
                }
            }
            set.sort_by(f64::total_cmp);
            set.dedup_by(|a, b| a.total_cmp(b) == Ordering::Equal);
            for (flat, slot) in dst.iter_mut().enumerate().take(n) {
                let off = view_elem_offset(&elements, flat);
                let v = read_f64_at(e_bytes, elements.dtype, off)?;
                let found = if v.is_nan() {
                    false
                } else {
                    let key = if v == 0.0 { 0.0 } else { v };
                    set.binary_search_by(|x| x.total_cmp(&key)).is_ok()
                };
                *slot = u8::from(found ^ invert);
            }
        }
    }
    Ok(out)
}
