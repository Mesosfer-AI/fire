//! BSR SpMM, CSR SDDMM (`sampled_addmm`), `threshold`, and `rrelu` CUDA dispatchers.

use fire_types::{FireError, FireResult, Shape};

use super::super::flex_attention::{
    f32_to_le_bytes, read_f32_slice, read_idx_as_i64, require_f32, require_index_dtype,
};
use super::super::{
    arg_ptr, checked_elem_bytes, checked_u32, checked_u64, grid_1d_strided as grid_1d,
    is_mock_cuda, CudaBufRef, BLOCK_1D,
};
use crate::cuda::async_rt::current_cuda_stream;
use crate::cuda::kernels_flex_sparse::{
    CudaRreluThresholdMode, CUDA_WAVE14_BSR_SPMM_F32_SRC, CUDA_WAVE14_RRELU_THRESHOLD_F32_SRC,
    CUDA_WAVE14_SAMPLED_ADDMM_CSR_F32_SRC,
};
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::TensorView;

#[inline]
fn splitmix_uniform_host(seed: u64, idx: u64, lower: f32, upper: f32) -> f32 {
    let mut z = seed.wrapping_add(idx.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u = ((z >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0);
    let mut val = (f64::from(lower) + u * (f64::from(upper) - f64::from(lower))) as f32;
    if lower < upper && val >= upper {
        val = lower + 0.999_999_9f32 * (upper - lower);
    }
    val
}

impl CudaContext {
    /// Executes Block CSR SpMM `C [M, N] = A_bsr [M, K] @ B [K, N]` via `fire_cuda_bsr_spmm_f32`.
    pub fn run_bsr_spmm_cuda(
        &self,
        crow_indices: TensorView<'_>,
        col_indices: TensorView<'_>,
        values: TensorView<'_>,
        dense_b: TensorView<'_>,
        m: usize,
        k: usize,
    ) -> FireResult<(Shape, CudaBuffer)> {
        const OP: &str = "CudaContext::run_bsr_spmm_cuda";
        let crow_is_i64 = require_index_dtype(&crow_indices, OP, "crow_indices")?;
        let col_is_i64 = require_index_dtype(&col_indices, OP, "col_indices")?;
        if crow_is_i64 != col_is_i64 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: crow_indices ({}) and col_indices ({}) must share dtype",
                crow_indices.dtype, col_indices.dtype
            )));
        }
        require_f32(&values, OP, "values")?;
        require_f32(&dense_b, OP, "dense_b")?;
        if values.shape.rank() != 3 || dense_b.shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: values must be 3D [nnzb, br, bc] and dense_b 2D [K, N], got {} and {}",
                values.shape, dense_b.shape
            )));
        }
        let vd = values.shape.dims();
        let bd = dense_b.shape.dims();
        let (nnzb, br, bc) = (vd[0], vd[1], vd[2]);
        let (kb_dense, n) = (bd[0], bd[1]);
        if br == 0 || bc == 0 || !m.is_multiple_of(br) || !k.is_multiple_of(bc) || kb_dense != k {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: invalid BSR block/matrix dims m={m}, k={k}, br={br}, bc={bc}, dense_b={}",
                dense_b.shape
            )));
        }
        let mb = m / br;
        let kb = k / bc;
        if crow_indices.shape.dims() != [mb + 1] || col_indices.shape.dims() != [nnzb] {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: crow ({}) or col ({}) shape mismatch (expected [{}], [{nnzb}])",
                crow_indices.shape,
                col_indices.shape,
                mb + 1
            )));
        }

        let out_shape = Shape::try_new(&[m, n])?;
        let out_numel = out_shape.checked_numel()?;
        let (crow_buf, crow_off_sz) =
            self.ensure_contiguous_cuda_w14(crow_indices, OP, "crow_indices")?;
        let (col_buf, col_off_sz) =
            self.ensure_contiguous_cuda_w14(col_indices, OP, "col_indices")?;
        let (val_buf, val_off_sz) = self.ensure_contiguous_cuda_w14(values, OP, "values")?;
        let (b_buf, b_off_sz) = self.ensure_contiguous_cuda_w14(dense_b, OP, "dense_b")?;
        let mut out_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 4, OP, "out")?)?;
        if out_numel == 0 {
            return Ok((out_shape, out_buf));
        }

        let mut crow_ptr = crow_buf.device_ptr();
        let mut col_ptr = col_buf.device_ptr();
        let mut val_ptr = val_buf.device_ptr();
        let mut b_ptr = b_buf.device_ptr();
        let mut out_ptr = out_buf.device_ptr();
        let mut crow_off = checked_u64(crow_off_sz, OP, "crow_off")?;
        let mut col_off = checked_u64(col_off_sz, OP, "col_off")?;
        let mut val_off = checked_u64(val_off_sz, OP, "val_off")?;
        let mut b_off = checked_u64(b_off_sz, OP, "b_off")?;
        let mut m_u32 = checked_u32(m, OP, "m")?;
        let mut k_u32 = checked_u32(k, OP, "k")?;
        let mut n_u32 = checked_u32(n, OP, "n")?;
        let mut br_u32 = checked_u32(br, OP, "br")?;
        let mut bc_u32 = checked_u32(bc, OP, "bc")?;
        let mut nnzb_u64 = checked_u64(nnzb, OP, "nnzb")?;
        let mut idx_i64 = i32::from(crow_is_i64);

        let mut args = [
            arg_ptr(&mut crow_ptr),
            arg_ptr(&mut col_ptr),
            arg_ptr(&mut val_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut crow_off),
            arg_ptr(&mut col_off),
            arg_ptr(&mut val_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut m_u32),
            arg_ptr(&mut k_u32),
            arg_ptr(&mut n_u32),
            arg_ptr(&mut br_u32),
            arg_ptr(&mut bc_u32),
            arg_ptr(&mut nnzb_u64),
            arg_ptr(&mut idx_i64),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_cuda_bsr_spmm_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_bsr_spmm_f32",
                CUDA_WAVE14_BSR_SPMM_F32_SRC,
                &[],
                grid_1d(out_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let crow = read_idx_as_i64(crow_buf.as_buf(), crow_off_sz, mb + 1, crow_is_i64)?;
            let cols = read_idx_as_i64(col_buf.as_buf(), col_off_sz, nnzb, col_is_i64)?;
            let vals = read_f32_slice(val_buf.as_buf(), val_off_sz, nnzb * br * bc)?;
            let bv = read_f32_slice(b_buf.as_buf(), b_off_sz, k * n)?;
            let mut ov = vec![0.0f32; out_numel];
            let blk_elems = br * bc;
            for row in 0..m {
                let br_idx = row / br;
                let r_in = row % br;
                let rs = crow[br_idx].max(0) as usize;
                let re = (crow[br_idx + 1].max(0) as usize).max(rs).min(nnzb);
                for col in 0..n {
                    let mut acc = 0.0f32;
                    for (b_idx, &cb_raw) in cols.iter().enumerate().take(re).skip(rs) {
                        if cb_raw < 0 || (cb_raw as usize) >= kb {
                            continue;
                        }
                        let k_base = (cb_raw as usize) * bc;
                        let v_base = b_idx * blk_elems + r_in * bc;
                        for c_in in 0..bc {
                            acc += vals[v_base + c_in] * bv[(k_base + c_in) * n + col];
                        }
                    }
                    ov[row * n + col] = acc;
                }
            }
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&ov))?;
        }

        Ok((out_shape, out_buf))
    }

    /// Executes CSR SDDMM `out_vals = alpha * (mat1 @ mat2)[csr] + beta * vals` via
    /// `fire_cuda_sampled_addmm_csr_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_sampled_addmm_csr_cuda(
        &self,
        crow_indices: TensorView<'_>,
        col_indices: TensorView<'_>,
        values: TensorView<'_>,
        mat1: TensorView<'_>,
        mat2: TensorView<'_>,
        alpha: f32,
        beta: f32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_sampled_addmm_csr_cuda";
        let crow_is_i64 = require_index_dtype(&crow_indices, OP, "crow_indices")?;
        let col_is_i64 = require_index_dtype(&col_indices, OP, "col_indices")?;
        if crow_is_i64 != col_is_i64 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: crow_indices ({}) and col_indices ({}) must share dtype",
                crow_indices.dtype, col_indices.dtype
            )));
        }
        require_f32(&values, OP, "values")?;
        require_f32(&mat1, OP, "mat1")?;
        require_f32(&mat2, OP, "mat2")?;
        if mat1.shape.rank() != 2 || mat2.shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: mat1 and mat2 must be 2D, got {} and {}",
                mat1.shape, mat2.shape
            )));
        }
        let m = mat1.shape.dims()[0];
        let k = mat1.shape.dims()[1];
        let k2 = mat2.shape.dims()[0];
        let n = mat2.shape.dims()[1];
        if !alpha.is_finite() || !beta.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: alpha ({alpha}) and beta ({beta}) must be finite"
            )));
        }
        if k != k2 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: inner dim mismatch mat1={} vs mat2={}",
                mat1.shape, mat2.shape
            )));
        }
        if crow_indices.shape.dims() != [m + 1]
            || col_indices.shape.rank() != 1
            || values.shape != col_indices.shape
        {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: invalid CSR shapes crow={}, col={}, values={}",
                crow_indices.shape, col_indices.shape, values.shape
            )));
        }
        let nnz = values.shape.dims()[0];
        if nnz > 0 && (m == 0 || n == 0) {
            return Err(FireError::OutOfBounds(format!(
                "{OP}: non-empty CSR values (nnz={nnz}) require positive matrix dimensions, got m={m}, n={n}"
            )));
        }

        let (crow_buf, crow_off_sz) =
            self.ensure_contiguous_cuda_w14(crow_indices, OP, "crow_indices")?;
        let (col_buf, col_off_sz) =
            self.ensure_contiguous_cuda_w14(col_indices, OP, "col_indices")?;
        let (val_buf, val_off_sz) = self.ensure_contiguous_cuda_w14(values, OP, "values")?;
        let (m1_buf, m1_off_sz) = self.ensure_contiguous_cuda_w14(mat1, OP, "mat1")?;
        let (m2_buf, m2_off_sz) = self.ensure_contiguous_cuda_w14(mat2, OP, "mat2")?;

        let mut out_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(nnz, 4, OP, "out_values")?)?;
        if nnz == 0 {
            return Ok(out_buf);
        }

        let mut crow_ptr = crow_buf.device_ptr();
        let mut col_ptr = col_buf.device_ptr();
        let mut val_ptr = val_buf.device_ptr();
        let mut m1_ptr = m1_buf.device_ptr();
        let mut m2_ptr = m2_buf.device_ptr();
        let mut out_ptr = out_buf.device_ptr();
        let mut crow_off = checked_u64(crow_off_sz, OP, "crow_off")?;
        let mut col_off = checked_u64(col_off_sz, OP, "col_off")?;
        let mut val_off = checked_u64(val_off_sz, OP, "val_off")?;
        let mut m1_off = checked_u64(m1_off_sz, OP, "m1_off")?;
        let mut m2_off = checked_u64(m2_off_sz, OP, "m2_off")?;
        let mut m_u32 = checked_u32(m, OP, "m")?;
        let mut k_u32 = checked_u32(k, OP, "k")?;
        let mut n_u32 = checked_u32(n, OP, "n")?;
        let mut nnz_u64 = checked_u64(nnz, OP, "nnz")?;
        let mut alpha_f = alpha;
        let mut beta_f = beta;
        let mut idx_i64 = i32::from(crow_is_i64);

        let mut args = [
            arg_ptr(&mut crow_ptr),
            arg_ptr(&mut col_ptr),
            arg_ptr(&mut val_ptr),
            arg_ptr(&mut m1_ptr),
            arg_ptr(&mut m2_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut crow_off),
            arg_ptr(&mut col_off),
            arg_ptr(&mut val_off),
            arg_ptr(&mut m1_off),
            arg_ptr(&mut m2_off),
            arg_ptr(&mut m_u32),
            arg_ptr(&mut k_u32),
            arg_ptr(&mut n_u32),
            arg_ptr(&mut nnz_u64),
            arg_ptr(&mut alpha_f),
            arg_ptr(&mut beta_f),
            arg_ptr(&mut idx_i64),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_cuda_sampled_addmm_csr_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_sampled_addmm_csr_f32",
                CUDA_WAVE14_SAMPLED_ADDMM_CSR_F32_SRC,
                &[],
                grid_1d(nnz, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let crow = read_idx_as_i64(crow_buf.as_buf(), crow_off_sz, m + 1, crow_is_i64)?;
            let cols = read_idx_as_i64(col_buf.as_buf(), col_off_sz, nnz, col_is_i64)?;
            let vals = read_f32_slice(val_buf.as_buf(), val_off_sz, nnz)?;
            let m1v = read_f32_slice(m1_buf.as_buf(), m1_off_sz, m * k)?;
            let m2v = read_f32_slice(m2_buf.as_buf(), m2_off_sz, k * n)?;
            let mut ov = vec![0.0f32; nnz];
            for nz in 0..nnz {
                let mut lo = 0usize;
                let mut hi = m;
                while lo + 1 < hi {
                    let mid = lo + ((hi - lo) >> 1);
                    if crow[mid] <= nz as i64 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let row = lo;
                let col_raw = cols[nz];
                let mut dot = 0.0f32;
                if alpha != 0.0f32 && col_raw >= 0 && (col_raw as usize) < n {
                    let col = col_raw as usize;
                    for kk in 0..k {
                        dot += m1v[row * k + kk] * m2v[kk * n + col];
                    }
                }
                let a_term = if alpha == 0.0f32 { 0.0f32 } else { alpha * dot };
                let b_term = if beta == 0.0f32 {
                    0.0f32
                } else {
                    beta * vals[nz]
                };
                ov[nz] = a_term + b_term;
            }
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&ov))?;
        }

        Ok(out_buf)
    }

    // 13-16. Threshold & RReLU Forward/Backward (`fire_cuda_rrelu_threshold_f32`)

    /// Executes `threshold` forward (`x > threshold ? x : value`) via `fire_cuda_rrelu_threshold_f32`.
    pub fn run_threshold_fwd_cuda(
        &self,
        x: TensorView<'_>,
        threshold: f32,
        value: f32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_threshold_fwd_cuda";
        require_f32(&x, OP, "x")?;
        if !threshold.is_finite() || !value.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: threshold ({threshold}) and value ({value}) must be finite"
            )));
        }
        let numel = x.shape.checked_numel()?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w14(x, OP, "x")?;
        let mut out_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(numel, 4, OP, "out")?)?;
        if numel == 0 {
            return Ok(out_buf);
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut null_ptr = 0u64;
        let mut out_ptr = out_buf.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut zero_off = 0u64;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut mode = CudaRreluThresholdMode::ThresholdFwd.code();
        let mut p0 = threshold;
        let mut p1 = value;
        let mut train = 0i32;
        let mut use_noise = 0i32;
        let mut seed = 0u64;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut null_ptr),
            arg_ptr(&mut null_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut zero_off),
            arg_ptr(&mut zero_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut mode),
            arg_ptr(&mut p0),
            arg_ptr(&mut p1),
            arg_ptr(&mut train),
            arg_ptr(&mut use_noise),
            arg_ptr(&mut seed),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_cuda_rrelu_threshold_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_rrelu_threshold_f32",
                CUDA_WAVE14_RRELU_THRESHOLD_F32_SRC,
                &[],
                grid_1d(numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let xv = read_f32_slice(x_buf.as_buf(), x_off_sz, numel)?;
            let ov: Vec<f32> = xv
                .into_iter()
                .map(|v| if v > threshold { v } else { value })
                .collect();
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&ov))?;
        }
        Ok(out_buf)
    }

    /// Executes `threshold` backward (`x > threshold ? grad_out : 0.0`) via
    /// `fire_cuda_rrelu_threshold_f32`.
    pub fn run_threshold_bwd_cuda(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        threshold: f32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_threshold_bwd_cuda";
        require_f32(&grad_out, OP, "grad_out")?;
        require_f32(&x, OP, "x")?;
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out ({}) and x ({}) shapes must match",
                grad_out.shape, x.shape
            )));
        }
        if !threshold.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: threshold ({threshold}) must be finite"
            )));
        }
        let numel = x.shape.checked_numel()?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w14(x, OP, "x")?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda_w14(grad_out, OP, "grad_out")?;
        let mut gi_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(numel, 4, OP, "grad_in")?)?;
        if numel == 0 {
            return Ok(gi_buf);
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut go_ptr = go_buf.device_ptr();
        let mut null_ptr = 0u64;
        let mut gi_ptr = gi_buf.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut zero_off = 0u64;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut mode = CudaRreluThresholdMode::ThresholdBwd.code();
        let mut p0 = threshold;
        let mut p1 = 0.0f32;
        let mut train = 0i32;
        let mut use_noise = 0i32;
        let mut seed = 0u64;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut null_ptr),
            arg_ptr(&mut gi_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut go_off),
            arg_ptr(&mut zero_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut mode),
            arg_ptr(&mut p0),
            arg_ptr(&mut p1),
            arg_ptr(&mut train),
            arg_ptr(&mut use_noise),
            arg_ptr(&mut seed),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_cuda_rrelu_threshold_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_rrelu_threshold_f32",
                CUDA_WAVE14_RRELU_THRESHOLD_F32_SRC,
                &[],
                grid_1d(numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let xv = read_f32_slice(x_buf.as_buf(), x_off_sz, numel)?;
            let gov = read_f32_slice(go_buf.as_buf(), go_off_sz, numel)?;
            let giv: Vec<f32> = xv
                .iter()
                .zip(gov.iter())
                .map(|(&v, &g)| if v > threshold { g } else { 0.0f32 })
                .collect();
            gi_buf.write_from_host_bytes(&f32_to_le_bytes(&giv))?;
        }
        Ok(gi_buf)
    }

    /// Executes `rrelu` forward via `fire_cuda_rrelu_threshold_f32`.
    ///
    /// Returns `(out_buf, noise_buf)` where `noise_buf` holds the exact per-element negative slope
    /// applied so [`Self::run_rrelu_bwd_cuda`] computes exact gradients.
    pub fn run_rrelu_fwd_cuda(
        &self,
        x: TensorView<'_>,
        lower: f32,
        upper: f32,
        training: bool,
        seed: u64,
        provided_noise: Option<TensorView<'_>>,
    ) -> FireResult<(CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_rrelu_fwd_cuda";
        require_f32(&x, OP, "x")?;
        if !lower.is_finite() || !upper.is_finite() || lower > upper {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: requires finite lower <= upper, got lower={lower}, upper={upper}"
            )));
        }
        let numel = x.shape.checked_numel()?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w14(x, OP, "x")?;
        let (prov_ref, prov_off_sz) = if let Some(nv) = provided_noise {
            require_f32(&nv, OP, "provided_noise")?;
            if nv.shape != x.shape {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: provided_noise shape {} must match x {}",
                    nv.shape, x.shape
                )));
            }
            let (b, off) = self.ensure_contiguous_cuda_w14(nv, OP, "provided_noise")?;
            (Some(b), off)
        } else {
            (None, 0)
        };

        let bytes = checked_elem_bytes(numel, 4, OP, "out")?;
        let mut out_buf = self.pool.alloc_uninit(bytes)?;
        let mut noise_buf = self.pool.alloc_uninit(bytes)?;
        if numel == 0 {
            return Ok((out_buf, noise_buf));
        }

        let use_prov = training && lower < upper && prov_ref.is_some();
        let mut x_ptr = x_buf.device_ptr();
        let mut prov_ptr = if use_prov {
            prov_ref.as_ref().map_or(0u64, CudaBufRef::device_ptr)
        } else {
            0u64
        };
        let mut noise_ptr = noise_buf.device_ptr();
        let mut out_ptr = out_buf.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut prov_off = if use_prov {
            checked_u64(prov_off_sz, OP, "prov_off")?
        } else {
            0u64
        };
        let mut zero_off = 0u64;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut mode = CudaRreluThresholdMode::RreluFwd.code();
        let mut p0 = lower;
        let mut p1 = upper;
        let mut train_i32 = i32::from(training);
        let mut use_prov_i32 = i32::from(use_prov);
        let mut seed_u64 = seed;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut prov_ptr),
            arg_ptr(&mut noise_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut prov_off),
            arg_ptr(&mut zero_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut mode),
            arg_ptr(&mut p0),
            arg_ptr(&mut p1),
            arg_ptr(&mut train_i32),
            arg_ptr(&mut use_prov_i32),
            arg_ptr(&mut seed_u64),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_cuda_rrelu_threshold_f32`.
        // `noise_buf` (`noise_ptr`) is always written directly on-stream (including when
        // `use_prov` reads `prov_ptr` at `prov_off`), so graph capture never needs host sync
        // and `noise_buf` is never left uninitialized.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_rrelu_threshold_f32",
                CUDA_WAVE14_RRELU_THRESHOLD_F32_SRC,
                &[],
                grid_1d(numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let xv = read_f32_slice(x_buf.as_buf(), x_off_sz, numel)?;
            let prov_v = if use_prov {
                match &prov_ref {
                    Some(pr) => Some(read_f32_slice(pr.as_buf(), prov_off_sz, numel)?),
                    None => None,
                }
            } else {
                None
            };
            let mut ov = vec![0.0f32; numel];
            let mut nv = vec![0.0f32; numel];
            let mid = 0.5f32 * (lower + upper);
            for i in 0..numel {
                let v = xv[i];
                if !training || lower == upper {
                    if v > 0.0f32 {
                        ov[i] = v;
                        nv[i] = 1.0f32;
                    } else {
                        ov[i] = v * mid;
                        nv[i] = mid;
                    }
                } else if let Some(ref p) = prov_v {
                    ov[i] = if v > 0.0f32 { v } else { v * p[i] };
                    nv[i] = p[i];
                } else if v > 0.0f32 {
                    ov[i] = v;
                    nv[i] = 1.0f32;
                } else {
                    let slope = splitmix_uniform_host(seed, i as u64, lower, upper);
                    ov[i] = v * slope;
                    nv[i] = slope;
                }
            }
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&ov))?;
            noise_buf.write_from_host_bytes(&f32_to_le_bytes(&nv))?;
        }

        Ok((out_buf, noise_buf))
    }

    /// Executes `rrelu` backward via `fire_cuda_rrelu_threshold_f32` using saved `noise`
    /// (or midpoint slope `0.5 * (lower + upper)` when `noise` is `None`).
    pub fn run_rrelu_bwd_cuda(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        noise: Option<TensorView<'_>>,
        lower: f32,
        upper: f32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_rrelu_bwd_cuda";
        require_f32(&grad_out, OP, "grad_out")?;
        require_f32(&x, OP, "x")?;
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out ({}) and x ({}) shapes must match",
                grad_out.shape, x.shape
            )));
        }
        if !lower.is_finite() || !upper.is_finite() || lower > upper {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: requires finite lower <= upper, got lower={lower}, upper={upper}"
            )));
        }
        let numel = x.shape.checked_numel()?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w14(x, OP, "x")?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda_w14(grad_out, OP, "grad_out")?;
        let (noise_ref, noise_off_sz) = if let Some(nv) = noise {
            require_f32(&nv, OP, "noise")?;
            if nv.shape != x.shape {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: noise shape {} must match x {}",
                    nv.shape, x.shape
                )));
            }
            let (b, off) = self.ensure_contiguous_cuda_w14(nv, OP, "noise")?;
            (Some(b), off)
        } else {
            (None, 0)
        };

        let mut gi_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(numel, 4, OP, "grad_in")?)?;
        if numel == 0 {
            return Ok(gi_buf);
        }

        let mid = 0.5f32 * (lower + upper);
        let mut x_ptr = x_buf.device_ptr();
        let mut go_ptr = go_buf.device_ptr();
        let mut noise_ptr = noise_ref.as_ref().map_or(0u64, CudaBufRef::device_ptr);
        let mut gi_ptr = gi_buf.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut n_off = checked_u64(noise_off_sz, OP, "noise_off")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut mode = CudaRreluThresholdMode::RreluBwd.code();
        let mut p0 = mid;
        let mut p1 = 0.0f32;
        let mut train = 0i32;
        let mut use_noise = 0i32;
        let mut seed = 0u64;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut noise_ptr),
            arg_ptr(&mut gi_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut go_off),
            arg_ptr(&mut n_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut mode),
            arg_ptr(&mut p0),
            arg_ptr(&mut p1),
            arg_ptr(&mut train),
            arg_ptr(&mut use_noise),
            arg_ptr(&mut seed),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_cuda_rrelu_threshold_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_rrelu_threshold_f32",
                CUDA_WAVE14_RRELU_THRESHOLD_F32_SRC,
                &[],
                grid_1d(numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let xv = read_f32_slice(x_buf.as_buf(), x_off_sz, numel)?;
            let gov = read_f32_slice(go_buf.as_buf(), go_off_sz, numel)?;
            let nv = match &noise_ref {
                Some(nr) => Some(read_f32_slice(nr.as_buf(), noise_off_sz, numel)?),
                None => None,
            };
            let mut giv = vec![0.0f32; numel];
            for i in 0..numel {
                if xv[i] > 0.0f32 {
                    giv[i] = gov[i];
                } else {
                    let slope = nv.as_ref().map_or(mid, |n| n[i]);
                    giv[i] = gov[i] * slope;
                }
            }
            gi_buf.write_from_host_bytes(&f32_to_le_bytes(&giv))?;
        }
        Ok(gi_buf)
    }
}
