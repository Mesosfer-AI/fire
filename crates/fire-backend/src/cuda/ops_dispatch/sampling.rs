//! Native CUDA `topk` (radix selection + bitonic sort) and `multinomial`
//! (CDF and Gumbel-top-k) dispatchers with deterministic mock-CUDA simulators.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::ffi::c_void;
use std::ptr;

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use super::{
    arg_ptr, checked_elem_bytes, checked_u32, checked_u64, grid_1d_strided, is_mock_cuda, BLOCK_1D,
    MAX_GRID_X,
};
use crate::cuda::async_rt::current_cuda_stream;
use crate::cuda::kernels_moe_dtype17::{cuda_wave13_dtype17_code, cuda_wave13_float_dtype_code};
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::{StorageBuffer, TensorView};

#[path = "sampling_kernels.rs"]
mod sampling_kernels;

use sampling_kernels::{CUDA_MULTINOMIAL_SRC, CUDA_TOPK_SRC};

const TOPK_RADIX_MAX_K: usize = 512;
const MULTINOMIAL_INLINE_MAX_SAMPLES: usize = 16;

/// Randomness input for [`CudaContext::run_multinomial_cuda`].
#[derive(Debug, Clone, Copy)]
pub enum MultinomialRngInput<'a> {
    /// Pre-drawn host `f32` uniform values in `[0, 1)` (`rows * num_samples` for CDF
    /// sampling or `rows * cols` for Gumbel-top-k sampling without replacement).
    Uniforms(&'a [f32]),
    /// Deterministic 64-bit SplitMix64 seed consumed directly on-device.
    Seed(u64),
}

#[inline]
fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(4));
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Widens host-simulated `i32` indices into the public `I64` index byte layout.
#[inline]
fn i32_slice_to_i64_le_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(8));
    for &v in vals {
        out.extend_from_slice(&i64::from(v).to_le_bytes());
    }
    out
}

/// Bit-exact Rust mirror of `fire_splitmix_open01` in `CUDA_MULTINOMIAL_SRC`.
#[inline]
fn splitmix_open01_host(seed: u64, row: u64, col: u64) -> f32 {
    let mut z = seed
        ^ row.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ col
            .wrapping_mul(0xBF58_476D_1CE4_E5B9)
            .wrapping_add(0x94D0_49BB_1331_11EB);
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u23 = (z >> 41) as u32;
    ((u23 as f32) + 0.5f32) * f32::from_bits(0x3400_0000)
}

#[inline]
fn clamp_open01_f32(u: f32) -> f32 {
    const LO: f32 = 5.960_464_5e-8;
    const HI: f32 = 0.999_999_94;
    if u.is_nan() {
        LO
    } else {
        u.clamp(LO, HI)
    }
}

/// Ascending float order matching PyTorch `sort`/`topk` (`NaN > +Inf`, `-0.0 == +0.0`).
#[inline]
fn cmp_f64_asc(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
    }
}

#[inline]
fn decode_float_elem_f64(raw: &[u8], elem_idx: usize, dtype: DType) -> f64 {
    match dtype {
        DType::F32 => {
            let s = elem_idx * 4;
            f64::from(f32::from_le_bytes([
                raw[s],
                raw[s + 1],
                raw[s + 2],
                raw[s + 3],
            ]))
        }
        DType::F16 => {
            let s = elem_idx * 2;
            f64::from(DType::f16_bits_to_f32(u16::from_le_bytes([
                raw[s],
                raw[s + 1],
            ])))
        }
        DType::BF16 => {
            let s = elem_idx * 2;
            f64::from(DType::bf16_bits_to_f32(u16::from_le_bytes([
                raw[s],
                raw[s + 1],
            ])))
        }
        DType::F8E4M3Fn => f64::from(DType::f8e4m3fn_bits_to_f32(raw[elem_idx])),
        DType::F8E5M2 => f64::from(DType::f8e5m2_bits_to_f32(raw[elem_idx])),
        DType::F64 => {
            let s = elem_idx * 8;
            f64::from_le_bytes([
                raw[s],
                raw[s + 1],
                raw[s + 2],
                raw[s + 3],
                raw[s + 4],
                raw[s + 5],
                raw[s + 6],
                raw[s + 7],
            ])
        }
        _ => 0.0,
    }
}

#[inline]
fn decode_signed_elem_i64(raw: &[u8], elem_idx: usize, dtype: DType) -> i64 {
    match dtype {
        DType::I8 => i64::from(raw[elem_idx] as i8),
        DType::I16 => {
            let s = elem_idx * 2;
            i64::from(i16::from_le_bytes([raw[s], raw[s + 1]]))
        }
        DType::I32 => {
            let s = elem_idx * 4;
            i64::from(i32::from_le_bytes([
                raw[s],
                raw[s + 1],
                raw[s + 2],
                raw[s + 3],
            ]))
        }
        DType::I64 => {
            let s = elem_idx * 8;
            i64::from_le_bytes([
                raw[s],
                raw[s + 1],
                raw[s + 2],
                raw[s + 3],
                raw[s + 4],
                raw[s + 5],
                raw[s + 6],
                raw[s + 7],
            ])
        }
        _ => 0,
    }
}

#[inline]
fn decode_unsigned_elem_u64(raw: &[u8], elem_idx: usize, dtype: DType) -> u64 {
    match dtype {
        DType::Bool => u64::from(raw[elem_idx] != 0),
        DType::U8 => u64::from(raw[elem_idx]),
        DType::U16 => {
            let s = elem_idx * 2;
            u64::from(u16::from_le_bytes([raw[s], raw[s + 1]]))
        }
        DType::U32 => {
            let s = elem_idx * 4;
            u64::from(u32::from_le_bytes([
                raw[s],
                raw[s + 1],
                raw[s + 2],
                raw[s + 3],
            ]))
        }
        DType::U64 => {
            let s = elem_idx * 8;
            u64::from_le_bytes([
                raw[s],
                raw[s + 1],
                raw[s + 2],
                raw[s + 3],
                raw[s + 4],
                raw[s + 5],
                raw[s + 6],
                raw[s + 7],
            ])
        }
        _ => 0,
    }
}

#[inline]
fn cmp_raw_elems(raw: &[u8], idx_a: usize, idx_b: usize, dtype: DType, largest: bool) -> Ordering {
    let ord = if dtype.is_floating_point() {
        cmp_f64_asc(
            decode_float_elem_f64(raw, idx_a, dtype),
            decode_float_elem_f64(raw, idx_b, dtype),
        )
    } else if matches!(dtype, DType::I8 | DType::I16 | DType::I32 | DType::I64) {
        decode_signed_elem_i64(raw, idx_a, dtype).cmp(&decode_signed_elem_i64(raw, idx_b, dtype))
    } else {
        decode_unsigned_elem_u64(raw, idx_a, dtype)
            .cmp(&decode_unsigned_elem_u64(raw, idx_b, dtype))
    };
    if largest {
        ord.reverse()
    } else {
        ord
    }
}

struct TopkLayout {
    outer: usize,
    axis: usize,
    inner: usize,
    k: usize,
    src_off: usize,
    dtype: DType,
    largest: bool,
}

fn simulate_topk_host(src_bytes: &[u8], layout: &TopkLayout) -> (Vec<u8>, Vec<i32>) {
    let eb = layout.dtype.byte_size();
    let out_numel = layout.outer * layout.k * layout.inner;
    let mut vals = vec![0u8; out_numel * eb];
    let mut idxs = vec![0i32; out_numel];
    let mut lane: Vec<(usize, usize)> = Vec::with_capacity(layout.axis);

    for o in 0..layout.outer {
        for i in 0..layout.inner {
            lane.clear();
            for a in 0..layout.axis {
                let elem_idx = layout.src_off + (o * layout.axis + a) * layout.inner + i;
                lane.push((a, elem_idx));
            }
            lane.sort_by(|&(a, ea), &(b, eb_idx)| {
                cmp_raw_elems(src_bytes, ea, eb_idx, layout.dtype, layout.largest)
                    .then_with(|| a.cmp(&b))
            });
            for (j, &(a, src_elem)) in lane.iter().take(layout.k).enumerate() {
                let dst_elem = (o * layout.k + j) * layout.inner + i;
                idxs[dst_elem] = a as i32;
                let s0 = src_elem * eb;
                let d0 = dst_elem * eb;
                vals[d0..d0 + eb].copy_from_slice(&src_bytes[s0..s0 + eb]);
            }
        }
    }
    (vals, idxs)
}

struct MultinomialLayout {
    probs_off: usize,
    rows: usize,
    cols: usize,
    num_samples: usize,
    replacement: bool,
    dtype: DType,
}

fn validate_multinomial_row_host(
    row: &[f64],
    num_samples: usize,
    replacement: bool,
) -> FireResult<(f64, usize)> {
    let mut total = 0.0f64;
    let mut num_nonzero = 0usize;
    for &w in row {
        if !w.is_finite() || w < 0.0 {
            return Err(FireError::InvalidArgument(
                "multinomial(): weights must be finite and non-negative".into(),
            ));
        }
        if w > 0.0 {
            total += w;
            num_nonzero += 1;
        }
    }
    if total <= 0.0 || !total.is_finite() {
        return Err(FireError::InvalidArgument(
            "multinomial(): row weight sum must be positive and finite".into(),
        ));
    }
    if !replacement && num_samples > num_nonzero {
        return Err(FireError::InvalidArgument(format!(
            "multinomial(): cannot sample {num_samples} items without replacement from {num_nonzero} positive weights"
        )));
    }
    Ok((total, num_nonzero))
}

fn simulate_multinomial_cdf_host(
    probs_bytes: &[u8],
    layout: &MultinomialLayout,
    uniforms: &[f32],
) -> FireResult<Vec<i32>> {
    let mut out = Vec::with_capacity(layout.rows * layout.num_samples);
    let mut row_w = vec![0.0f64; layout.cols];
    let mut cdf = Vec::with_capacity(layout.cols);

    for r in 0..layout.rows {
        for (c, slot) in row_w.iter_mut().enumerate() {
            let idx = layout.probs_off + r * layout.cols + c;
            *slot = decode_float_elem_f64(probs_bytes, idx, layout.dtype);
        }
        let (total, _) =
            validate_multinomial_row_host(&row_w, layout.num_samples, layout.replacement)?;
        cdf.clear();
        let mut acc = 0.0f64;
        for &w in &row_w {
            acc += w;
            cdf.push(acc / total);
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }
        let last_pos = row_w.iter().rposition(|&w| w > 0.0).unwrap_or(0);
        for s in 0..layout.num_samples {
            let u = f64::from(uniforms[r * layout.num_samples + s]);
            let pos = cdf.partition_point(|&c| c <= u);
            let chosen = if pos < layout.cols && row_w[pos] > 0.0 {
                pos
            } else {
                last_pos
            };
            out.push(chosen as i32);
        }
    }
    Ok(out)
}

fn simulate_gumbel_scores_host(
    probs_bytes: &[u8],
    layout: &MultinomialLayout,
    rng_input: MultinomialRngInput<'_>,
) -> FireResult<Vec<f32>> {
    let mut scores = Vec::with_capacity(layout.rows * layout.cols);
    let mut row_w = vec![0.0f64; layout.cols];

    for r in 0..layout.rows {
        for (c, slot) in row_w.iter_mut().enumerate() {
            let idx = layout.probs_off + r * layout.cols + c;
            *slot = decode_float_elem_f64(probs_bytes, idx, layout.dtype);
        }
        let _ = validate_multinomial_row_host(&row_w, layout.num_samples, false)?;
        for (c, &w) in row_w.iter().enumerate() {
            if w > 0.0 {
                let u = match rng_input {
                    MultinomialRngInput::Seed(seed) => {
                        splitmix_open01_host(seed, r as u64, c as u64)
                    }
                    MultinomialRngInput::Uniforms(us) => clamp_open01_f32(us[r * layout.cols + c]),
                };
                let g = w.ln() - (-f64::from(u).ln()).ln();
                scores.push(g as f32);
            } else {
                scores.push(f32::NEG_INFINITY);
            }
        }
    }
    Ok(scores)
}

impl CudaContext {
    /// Runs stable `topk` along `dim` natively on CUDA across all 15 non-complex dtypes,
    /// returning `(out_shape, values_buf, i64_indices_buf)`.
    ///
    /// Uses single-CTA radix selection + bitonic sort for `k <= 512` and multi-launch GPU
    /// bitonic sort for `k > 512` with zero host fallbacks.
    pub fn run_topk_cuda(
        &self,
        x: TensorView<'_>,
        k: usize,
        dim: usize,
        largest: bool,
        sorted: bool,
    ) -> FireResult<(Shape, CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_topk_cuda";
        let _ = sorted;
        if x.dtype.is_complex() {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: sort/topk does not support complex dtype {}",
                x.dtype
            )));
        }
        let _ = self.require_cuda_buf(&x, OP, "x")?;
        let dims = x.shape.dims();
        if dim >= dims.len() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: topk dim {dim} out of range for shape {}",
                x.shape
            )));
        }
        let axis = dims[dim];
        if k > axis {
            return Err(FireError::OutOfBounds(format!(
                "{OP}: selected index k ({k}) out of range for dim {dim} (size {axis})"
            )));
        }
        if axis > i32::MAX as usize {
            return Err(FireError::OutOfBounds(format!(
                "{OP}: topk dim {dim} size {axis} exceeds I32"
            )));
        }

        let mut out_dims = dims.to_vec();
        out_dims[dim] = k;
        let out_shape = Shape::try_new(&out_dims)?;
        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
            ));
        }

        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda(x, OP, "x")?;
        let outer = dims[..dim]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: outer dimension overflow")))?;
        let inner = dims[dim + 1..]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: inner dimension overflow")))?;
        let lanes = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: lane count overflow")))?;

        let elem_bytes = x.dtype.byte_size();
        let mut out_vals = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, elem_bytes, OP, "out_vals")?)?;
        let mut out_idxs = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 8, OP, "out_idxs")?)?;

        let mut src_ptr = x_buf.device_ptr();
        let mut vals_ptr = out_vals.device_ptr();
        let mut idxs_ptr = out_idxs.device_ptr();
        let mut src_off = checked_u64(x_off_sz, OP, "src_off")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis, OP, "axis")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let mut dt_i32 = cuda_wave13_dtype17_code(x.dtype);
        let mut largest_i32 = i32::from(largest);

        if k <= TOPK_RADIX_MAX_K {
            let mut k_u32 = checked_u32(k, OP, "k")?;
            let gx = checked_u32(lanes.min(MAX_GRID_X), OP, "grid_x")?;
            let mut args = [
                arg_ptr(&mut src_ptr),
                arg_ptr(&mut vals_ptr),
                arg_ptr(&mut idxs_ptr),
                arg_ptr(&mut src_off),
                arg_ptr(&mut outer_u64),
                arg_ptr(&mut axis_u64),
                arg_ptr(&mut inner_u64),
                arg_ptr(&mut k_u32),
                arg_ptr(&mut eb_u32),
                arg_ptr(&mut dt_i32),
                arg_ptr(&mut largest_i32),
            ];
            // SAFETY: All device pointers belong to `self.pool` with checked capacities;
            // `k <= 512` fits shared candidate buffers; `args` matches `fire_cuda_topk_radix`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_topk_radix",
                    CUDA_TOPK_SRC,
                    &[],
                    [gx, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        } else {
            let pad_n = axis.checked_next_power_of_two().ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "{OP}: axis ({axis}) next_power_of_two overflow"
                ))
            })?;
            let total_padded = lanes.checked_mul(pad_n).ok_or_else(|| {
                FireError::InvalidArgument(format!("{OP}: padded scratch size overflow"))
            })?;
            let scratch_keys =
                self.pool
                    .alloc_uninit(checked_elem_bytes(total_padded, 8, OP, "scratch_keys")?)?;
            let scratch_idxs =
                self.pool
                    .alloc_uninit(checked_elem_bytes(total_padded, 4, OP, "scratch_idxs")?)?;

            let mut sk_ptr = scratch_keys.device_ptr();
            let mut si_ptr = scratch_idxs.device_ptr();
            let mut pad_n_u64 = checked_u64(pad_n, OP, "pad_n")?;
            let mut lanes_u64 = checked_u64(lanes, OP, "lanes")?;
            let mut k_u64 = checked_u64(k, OP, "k")?;

            let mut init_args = [
                arg_ptr(&mut src_ptr),
                arg_ptr(&mut sk_ptr),
                arg_ptr(&mut si_ptr),
                arg_ptr(&mut src_off),
                arg_ptr(&mut outer_u64),
                arg_ptr(&mut axis_u64),
                arg_ptr(&mut inner_u64),
                arg_ptr(&mut pad_n_u64),
                arg_ptr(&mut dt_i32),
                arg_ptr(&mut largest_i32),
            ];
            // SAFETY: Buffers belong to `self.pool` with validated capacities; `init_args`
            // matches `fire_cuda_topk_init_pairs`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_topk_init_pairs",
                    CUDA_TOPK_SRC,
                    &[],
                    grid_1d_strided(total_padded, OP)?,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut init_args,
                )?;
            }

            let step_grid = grid_1d_strided(total_padded >> 1, OP)?;
            let mut size = 2usize;
            while size <= pad_n {
                let mut stride = size >> 1;
                while stride > 0 {
                    let mut size_u64 = checked_u64(size, OP, "bitonic_size")?;
                    let mut stride_u64 = checked_u64(stride, OP, "bitonic_stride")?;
                    let mut step_args = [
                        arg_ptr(&mut sk_ptr),
                        arg_ptr(&mut si_ptr),
                        arg_ptr(&mut lanes_u64),
                        arg_ptr(&mut pad_n_u64),
                        arg_ptr(&mut size_u64),
                        arg_ptr(&mut stride_u64),
                    ];
                    // SAFETY: Scratch buffers cover `lanes * pad_n` entries; `step_args` matches
                    // `fire_cuda_bitonic_step`.
                    unsafe {
                        self.launch_cached_kernel(
                            "fire_cuda_bitonic_step",
                            CUDA_TOPK_SRC,
                            &[],
                            step_grid,
                            [BLOCK_1D, 1, 1],
                            0,
                            &mut step_args,
                        )?;
                    }
                    stride >>= 1;
                }
                size <<= 1;
            }

            let mut gather_args = [
                arg_ptr(&mut src_ptr),
                arg_ptr(&mut si_ptr),
                arg_ptr(&mut vals_ptr),
                arg_ptr(&mut idxs_ptr),
                arg_ptr(&mut src_off),
                arg_ptr(&mut outer_u64),
                arg_ptr(&mut axis_u64),
                arg_ptr(&mut inner_u64),
                arg_ptr(&mut k_u64),
                arg_ptr(&mut pad_n_u64),
                arg_ptr(&mut eb_u32),
            ];
            // SAFETY: All buffers belong to `self.pool` with checked capacities; `gather_args`
            // matches `fire_cuda_topk_gather_pairs`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_topk_gather_pairs",
                    CUDA_TOPK_SRC,
                    &[],
                    grid_1d_strided(out_numel, OP)?,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut gather_args,
                )?;
            }
            drop(scratch_keys);
            drop(scratch_idxs);
        }

        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let src_bytes = x_buf.as_buf().read_to_host_bytes()?;
            let layout = TopkLayout {
                outer,
                axis,
                inner,
                k,
                src_off: x_off_sz,
                dtype: x.dtype,
                largest,
            };
            let (host_vals, host_idxs) = simulate_topk_host(&src_bytes, &layout);
            out_vals.write_from_host_bytes(&host_vals)?;
            out_idxs.write_from_host_bytes(&i32_slice_to_i64_le_bytes(&host_idxs))?;
        }

        Ok((out_shape, out_vals, out_idxs))
    }

    /// Draws `num_samples` `I64` category indices per row from 1-D `[C]` or 2-D `[B, C]`
    /// floating-point weights natively on CUDA.
    ///
    /// Uses inline-uniform CDF sampling (`<= 16` total samples, zero HtoD) or device-buffer
    /// CDF sampling for `replacement || num_samples == 1`, and Gumbel-top-k scoring followed
    /// by [`Self::run_topk_cuda`] for `!replacement && num_samples > 1`.
    pub fn run_multinomial_cuda(
        &self,
        probs: TensorView<'_>,
        num_samples: usize,
        replacement: bool,
        rng_input: MultinomialRngInput<'_>,
    ) -> FireResult<(Shape, CudaBuffer)> {
        const OP: &str = "CudaContext::run_multinomial_cuda";
        if !probs.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: multinomial() requires floating-point weights, got {}",
                probs.dtype
            )));
        }
        let mut dt = cuda_wave13_float_dtype_code(probs.dtype)?;
        if num_samples == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: num_samples must be > 0"
            )));
        }

        let (rows, cols, out_shape) = match probs.shape.dims() {
            [c] => (1usize, *c, Shape::try_new(&[num_samples])?),
            [b, c] => (*b, *c, Shape::try_new(&[*b, num_samples])?),
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: expects a 1D or 2D tensor, got shape {}",
                    probs.shape
                )));
            }
        };
        if cols == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: categories dimension must be > 0"
            )));
        }
        if cols > i32::MAX as usize {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: categories dimension ({cols}) exceeds I32 range"
            )));
        }
        if !replacement && num_samples > cols {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: cannot sample {num_samples} items without replacement from {cols} categories"
            )));
        }

        let _ = self.require_cuda_buf(&probs, OP, "probs")?;
        let out_numel = out_shape.checked_numel()?;
        let use_cdf = replacement || num_samples == 1;
        let expected_uniforms = if use_cdf {
            out_numel
        } else {
            rows.checked_mul(cols)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: rows * cols overflow")))?
        };
        match rng_input {
            MultinomialRngInput::Uniforms(u) if u.len() != expected_uniforms => {
                return Err(FireError::InvalidArgument(format!(
                    "{OP}: expected {expected_uniforms} uniform samples, got {}",
                    u.len()
                )));
            }
            _ => {}
        }
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?));
        }

        let (probs_buf, probs_off_sz) = self.ensure_contiguous_cuda(probs, OP, "probs")?;
        let mut probs_ptr = probs_buf.device_ptr();
        let mut probs_off = checked_u64(probs_off_sz, OP, "probs_off")?;
        let mut rows_u64 = checked_u64(rows, OP, "rows")?;
        let mut cols_u64 = checked_u64(cols, OP, "cols")?;
        let layout = MultinomialLayout {
            probs_off: probs_off_sz,
            rows,
            cols,
            num_samples,
            replacement,
            dtype: probs.dtype,
        };

        if use_cdf {
            let uniforms: Cow<'_, [f32]> = match rng_input {
                MultinomialRngInput::Uniforms(u) => Cow::Borrowed(u),
                MultinomialRngInput::Seed(seed) => {
                    let mut generated = Vec::with_capacity(out_numel);
                    for r in 0..rows {
                        for s in 0..num_samples {
                            generated.push(splitmix_open01_host(seed, r as u64, s as u64));
                        }
                    }
                    Cow::Owned(generated)
                }
            };

            let mut out = self
                .pool
                .alloc_uninit(checked_elem_bytes(out_numel, 8, OP, "out")?)?;
            let mut out_ptr = out.device_ptr();
            let mut num_samples_u64 = checked_u64(num_samples, OP, "num_samples")?;
            let gx = checked_u32(rows.min(MAX_GRID_X), OP, "grid_x")?;

            if out_numel <= MULTINOMIAL_INLINE_MAX_SAMPLES {
                let mut u_pad = [0.0f32; MULTINOMIAL_INLINE_MAX_SAMPLES];
                u_pad[..out_numel].copy_from_slice(&uniforms);
                let mut args: [*mut c_void; 23] = [ptr::null_mut(); 23];
                args[0] = arg_ptr(&mut probs_ptr);
                args[1] = arg_ptr(&mut out_ptr);
                args[2] = arg_ptr(&mut probs_off);
                args[3] = arg_ptr(&mut rows_u64);
                args[4] = arg_ptr(&mut cols_u64);
                args[5] = arg_ptr(&mut num_samples_u64);
                args[6] = arg_ptr(&mut dt);
                for (slot, val) in args[7..].iter_mut().zip(u_pad.iter_mut()) {
                    *slot = arg_ptr(val);
                }
                // SAFETY: `probs_buf` and `out` belong to `self.pool` with checked capacities;
                // `u_pad` stays live across the launch; `args` matches
                // `fire_cuda_multinomial_cdf_small`.
                unsafe {
                    self.launch_cached_kernel(
                        "fire_cuda_multinomial_cdf_small",
                        CUDA_MULTINOMIAL_SRC,
                        &[],
                        [gx, 1, 1],
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut args,
                    )?;
                }
            } else {
                let u_buf = self
                    .pool
                    .alloc_from_bytes(&f32_slice_to_le_bytes(&uniforms))?;
                let mut u_ptr = u_buf.device_ptr();
                let mut args = [
                    arg_ptr(&mut probs_ptr),
                    arg_ptr(&mut u_ptr),
                    arg_ptr(&mut out_ptr),
                    arg_ptr(&mut probs_off),
                    arg_ptr(&mut rows_u64),
                    arg_ptr(&mut cols_u64),
                    arg_ptr(&mut num_samples_u64),
                    arg_ptr(&mut dt),
                ];
                // SAFETY: All buffers belong to `self.pool` with checked capacities; `args`
                // matches `fire_cuda_multinomial_cdf_buf`.
                unsafe {
                    self.launch_cached_kernel(
                        "fire_cuda_multinomial_cdf_buf",
                        CUDA_MULTINOMIAL_SRC,
                        &[],
                        [gx, 1, 1],
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut args,
                    )?;
                }
                drop(u_buf);
            }

            if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
                let probs_bytes = probs_buf.as_buf().read_to_host_bytes()?;
                let host_idxs = simulate_multinomial_cdf_host(&probs_bytes, &layout, &uniforms)?;
                out.write_from_host_bytes(&i32_slice_to_i64_le_bytes(&host_idxs))?;
            }
            return Ok((out_shape, out));
        }

        // `!replacement && num_samples > 1`: Gumbel-top-k log-race + `run_topk_cuda`.
        let total_scores = rows
            .checked_mul(cols)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: rows * cols overflow")))?;
        let mut scores_buf =
            self.pool
                .alloc_uninit(checked_elem_bytes(total_scores, 4, OP, "gumbel_scores")?)?;
        let (u_buf_opt, mut seed_u64, mut has_u_i32) = match rng_input {
            MultinomialRngInput::Seed(seed) => (None, seed, 0i32),
            MultinomialRngInput::Uniforms(u) => (
                Some(self.pool.alloc_from_bytes(&f32_slice_to_le_bytes(u))?),
                0u64,
                1i32,
            ),
        };
        let mut u_ptr = u_buf_opt.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut scores_ptr = scores_buf.device_ptr();
        let mut args = [
            arg_ptr(&mut probs_ptr),
            arg_ptr(&mut u_ptr),
            arg_ptr(&mut scores_ptr),
            arg_ptr(&mut probs_off),
            arg_ptr(&mut rows_u64),
            arg_ptr(&mut cols_u64),
            arg_ptr(&mut seed_u64),
            arg_ptr(&mut has_u_i32),
            arg_ptr(&mut dt),
        ];
        // SAFETY: `probs_buf` and `scores_buf` belong to `self.pool` with checked capacities;
        // `u_ptr` is only read when `has_u_i32 != 0`; `args` matches `fire_cuda_gumbel_scores`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_gumbel_scores",
                CUDA_MULTINOMIAL_SRC,
                &[],
                grid_1d_strided(total_scores, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        drop(u_buf_opt);

        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let probs_bytes = probs_buf.as_buf().read_to_host_bytes()?;
            let host_scores = simulate_gumbel_scores_host(&probs_bytes, &layout, rng_input)?;
            scores_buf.write_from_host_bytes(&f32_slice_to_le_bytes(&host_scores))?;
        }

        let scores_shape = Shape::try_new(&[rows, cols])?;
        let scores_strides = Strides::contiguous(&scores_shape);
        let scores_storage = StorageBuffer::Cuda(scores_buf);
        let scores_view = TensorView {
            buf: &scores_storage,
            shape: &scores_shape,
            strides: &scores_strides,
            offset: 0,
            dtype: DType::F32,
        };
        let (_, _vals, idxs_buf) = self.run_topk_cuda(scores_view, num_samples, 1, true, true)?;
        Ok((out_shape, idxs_buf))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use fire_types::{DType, Shape, Strides};

    use super::{
        cmp_f64_asc, f32_slice_to_le_bytes, splitmix_open01_host, MultinomialRngInput,
        CUDA_MULTINOMIAL_SRC, CUDA_TOPK_SRC,
    };
    use crate::cuda::ops_dispatch::{mock_cuda_launch_count, new_mock_cuda_context};
    use crate::cuda::pool::CudaBuffer;
    use crate::{StorageBuffer, TensorView};

    fn read_f32s(buf: &CudaBuffer) -> Vec<f32> {
        let bytes = buf.read_to_host_bytes().expect("d2h f32");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    /// Reads `I64` index bytes, narrowing to `i32` for compact assertions.
    fn read_idxs(buf: &CudaBuffer) -> Vec<i32> {
        let bytes = buf.read_to_host_bytes().expect("d2h idx");
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i32::try_from(i64::from_le_bytes(*c)).expect("idx fits i32"))
            .collect()
    }

    fn read_i64s(buf: &CudaBuffer) -> Vec<i64> {
        let bytes = buf.read_to_host_bytes().expect("d2h i64");
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c))
            .collect()
    }

    fn read_f16s(buf: &CudaBuffer) -> Vec<f32> {
        let bytes = buf.read_to_host_bytes().expect("d2h f16");
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| DType::f16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect()
    }

    fn read_bf16s(buf: &CudaBuffer) -> Vec<f32> {
        let bytes = buf.read_to_host_bytes().expect("d2h bf16");
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| DType::bf16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect()
    }

    fn f16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&DType::f32_to_f16_bits(v).to_le_bytes());
        }
        out
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&DType::f32_to_bf16_bits(v).to_le_bytes());
        }
        out
    }

    fn i64_bytes(vals: &[i64]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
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

    fn assert_balanced_delimiters(name: &str, src: &str) {
        let mut stack = Vec::new();
        let mut in_str = false;
        let mut esc = false;
        for ch in src.chars() {
            if in_str {
                if esc {
                    esc = false;
                } else if ch == '\\' {
                    esc = true;
                } else if ch == '"' {
                    in_str = false;
                }
                continue;
            }
            match ch {
                '"' => in_str = true,
                '{' | '(' | '[' => stack.push(ch),
                '}' => assert_eq!(stack.pop(), Some('{'), "unbalanced '}}' in {name}"),
                ')' => assert_eq!(stack.pop(), Some('('), "unbalanced ')' in {name}"),
                ']' => assert_eq!(stack.pop(), Some('['), "unbalanced ']' in {name}"),
                _ => {}
            }
        }
        assert!(!in_str, "unterminated string in {name}");
        assert!(stack.is_empty(), "unclosed delimiters {stack:?} in {name}");
    }

    fn f32_sortable_key_u64(v: f32, largest: bool) -> u64 {
        let mut bits = v.to_bits();
        let mut k32 = if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            0xFFFF_FFFF
        } else {
            if (bits & 0x7FFF_FFFF) == 0 {
                bits = 0;
            }
            if (bits & 0x8000_0000) != 0 {
                !bits
            } else {
                bits ^ 0x8000_0000
            }
        };
        if largest {
            k32 = !k32;
        }
        u64::from(k32)
    }

    #[test]
    fn sampling_kernels_are_standalone_balanced_and_fast_cache_compatible() {
        let expected_topk = [
            "fire_cuda_topk_radix",
            "fire_cuda_topk_init_pairs",
            "fire_cuda_bitonic_step",
            "fire_cuda_topk_gather_pairs",
        ];
        assert!(!CUDA_TOPK_SRC.contains("#include"));
        assert_balanced_delimiters("CUDA_TOPK_SRC", CUDA_TOPK_SRC);
        for entry in expected_topk {
            assert!(!entry.contains("fused"));
            assert!(
                CUDA_TOPK_SRC.contains(&format!(r#"extern "C" __global__ void {entry}("#)),
                "missing kernel {entry}"
            );
        }

        let expected_mn = [
            "fire_cuda_multinomial_cdf_small",
            "fire_cuda_multinomial_cdf_buf",
            "fire_cuda_gumbel_scores",
        ];
        assert!(!CUDA_MULTINOMIAL_SRC.contains("#include"));
        assert_balanced_delimiters("CUDA_MULTINOMIAL_SRC", CUDA_MULTINOMIAL_SRC);
        for entry in expected_mn {
            assert!(!entry.contains("fused"));
            assert!(
                CUDA_MULTINOMIAL_SRC.contains(&format!(r#"extern "C" __global__ void {entry}("#)),
                "missing kernel {entry}"
            );
        }
    }

    #[test]
    fn sortable_key_bijection_matches_pytorch_float_ordering_and_open01_bounds() {
        let samples = [
            f32::NEG_INFINITY,
            -1e10,
            -1.0,
            -f32::MIN_POSITIVE,
            -0.0,
            0.0,
            f32::MIN_POSITIVE,
            1.0,
            1e10,
            f32::INFINITY,
            f32::NAN,
            f32::from_bits(0xFFC0_1234),
        ];
        for &largest in &[false, true] {
            for &a in &samples {
                for &b in &samples {
                    let expected = if largest {
                        cmp_f64_asc(f64::from(b), f64::from(a))
                    } else {
                        cmp_f64_asc(f64::from(a), f64::from(b))
                    };
                    let actual =
                        f32_sortable_key_u64(a, largest).cmp(&f32_sortable_key_u64(b, largest));
                    assert_eq!(
                        actual, expected,
                        "mismatch for ({a:?}, {b:?}) largest={largest}"
                    );
                }
            }
        }
        for row in 0..8u64 {
            for col in 0..64u64 {
                let u = splitmix_open01_host(42, row, col);
                assert!(u > 0.0 && u < 1.0, "u={u} must lie strictly in (0, 1)");
            }
        }
    }

    #[test]
    fn run_topk_cuda_f32_nan_neg_zero_ties_and_largest_toggle() {
        let ctx = new_mock_cuda_context(0).expect("mock cuda ctx");
        let before = mock_cuda_launch_count();

        let data = [
            1.0f32,
            f32::INFINITY,
            -0.0f32,
            f32::NAN,
            0.0f32,
            -2.0f32,
            f32::NAN,
            0.0f32,
        ];
        let sh = Shape::new(&[8]);
        let st = Strides::contiguous(&sh);
        let xb = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32_slice_to_le_bytes(&data))
                .expect("x"),
        );

        let (out_sh, vals, idxs) = ctx
            .run_topk_cuda(view_of(&xb, &sh, &st, DType::F32), 6, 0, true, true)
            .expect("topk largest");
        assert_eq!(out_sh.dims(), &[6]);
        let v = read_f32s(&vals);
        let idx = read_idxs(&idxs);
        assert!(v[0].is_nan() && v[1].is_nan());
        assert_eq!(idx, vec![3, 6, 1, 0, 2, 4]);
        assert_eq!(v[2], f32::INFINITY);
        assert_eq!(v[3], 1.0);
        assert_eq!(v[4].to_bits(), (-0.0f32).to_bits());
        assert_eq!(v[5].to_bits(), 0.0f32.to_bits());

        let (out_sh_s, vals_s, idxs_s) = ctx
            .run_topk_cuda(view_of(&xb, &sh, &st, DType::F32), 5, 0, false, true)
            .expect("topk smallest");
        assert_eq!(out_sh_s.dims(), &[5]);
        assert_eq!(read_idxs(&idxs_s), vec![5, 2, 4, 7, 0]);
        let vs = read_f32s(&vals_s);
        assert_eq!(vs[0], -2.0);
        assert_eq!(vs[1].to_bits(), (-0.0f32).to_bits());
        assert_eq!(vs[2].to_bits(), 0.0f32.to_bits());
        assert_eq!(vs[3].to_bits(), 0.0f32.to_bits());
        assert_eq!(vs[4], 1.0);

        // k = 0 and k = 1 edge cases.
        let (sh0, v0, i0) = ctx
            .run_topk_cuda(view_of(&xb, &sh, &st, DType::F32), 0, 0, true, true)
            .expect("topk k=0");
        assert_eq!(sh0.dims(), &[0]);
        assert_eq!(v0.len(), 0);
        assert_eq!(i0.len(), 0);

        let (sh1, v1, i1) = ctx
            .run_topk_cuda(view_of(&xb, &sh, &st, DType::F32), 1, 0, false, true)
            .expect("topk k=1");
        assert_eq!(sh1.dims(), &[1]);
        assert_eq!(read_f32s(&v1), vec![-2.0]);
        assert_eq!(read_idxs(&i1), vec![5]);

        assert!(mock_cuda_launch_count() > before);
    }

    #[test]
    fn run_topk_cuda_f16_bf16_i64_k50_non_last_dim_strided_and_general_k_gt_512() {
        let ctx = new_mock_cuda_context(0).expect("mock cuda ctx");

        // F16
        let f16_data = [0.5f32, -1.5, 3.0, 3.0, 2.0];
        let sh5 = Shape::new(&[5]);
        let st5 = Strides::contiguous(&sh5);
        let f16_buf =
            StorageBuffer::Cuda(ctx.alloc_from_bytes(&f16_bytes(&f16_data)).expect("f16"));
        let (_, v_f16, i_f16) = ctx
            .run_topk_cuda(view_of(&f16_buf, &sh5, &st5, DType::F16), 3, 0, true, true)
            .expect("topk f16");
        assert_eq!(read_f16s(&v_f16), vec![3.0, 3.0, 2.0]);
        assert_eq!(read_idxs(&i_f16), vec![2, 3, 4]);

        // BF16
        let bf16_buf =
            StorageBuffer::Cuda(ctx.alloc_from_bytes(&bf16_bytes(&f16_data)).expect("bf16"));
        let (_, v_bf16, i_bf16) = ctx
            .run_topk_cuda(
                view_of(&bf16_buf, &sh5, &st5, DType::BF16),
                2,
                0,
                false,
                true,
            )
            .expect("topk bf16");
        assert_eq!(read_bf16s(&v_bf16), vec![-1.5, 0.5]);
        assert_eq!(read_idxs(&i_bf16), vec![1, 0]);

        // I64 with values beyond f64 mantissa precision (2^53)
        let i64_data = [
            i64::MIN,
            (1i64 << 55) + 1,
            (1i64 << 55) + 2,
            i64::MAX,
            (1i64 << 55) + 2,
        ];
        let i64_buf =
            StorageBuffer::Cuda(ctx.alloc_from_bytes(&i64_bytes(&i64_data)).expect("i64"));
        let (_, v_i64, i_i64) = ctx
            .run_topk_cuda(view_of(&i64_buf, &sh5, &st5, DType::I64), 4, 0, true, true)
            .expect("topk i64");
        assert_eq!(
            read_i64s(&v_i64),
            vec![
                i64::MAX,
                (1i64 << 55) + 2,
                (1i64 << 55) + 2,
                (1i64 << 55) + 1,
            ]
        );
        assert_eq!(read_idxs(&i_i64), vec![3, 2, 4, 1]);

        // k = 50 on 2D [2, 128]
        let mut data_128 = Vec::with_capacity(256);
        for row in 0..2 {
            for c in 0..128 {
                data_128.push(((c * 37 + row * 11) % 128) as f32);
            }
        }
        let sh_128 = Shape::new(&[2, 128]);
        let st_128 = Strides::contiguous(&sh_128);
        let b128 = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32_slice_to_le_bytes(&data_128))
                .expect("b128"),
        );
        let (out_50, v_50, i_50) = ctx
            .run_topk_cuda(
                view_of(&b128, &sh_128, &st_128, DType::F32),
                50,
                1,
                true,
                true,
            )
            .expect("topk k=50");
        assert_eq!(out_50.dims(), &[2, 50]);
        let v50_vec = read_f32s(&v_50);
        let i50_vec = read_idxs(&i_50);
        for row in 0..2 {
            for r in 0..50 {
                let expected = (127 - r) as f32;
                assert_eq!(v50_vec[row * 50 + r], expected);
                let idx = i50_vec[row * 50 + r] as usize;
                assert_eq!(data_128[row * 128 + idx], expected);
            }
        }

        // Non-last dim (dim = 1 on [2, 4, 3])
        let d3: Vec<f32> = (0..24).map(|x| ((x * 7 + 3) % 13) as f32).collect();
        let sh3 = Shape::new(&[2, 4, 3]);
        let st3 = Strides::contiguous(&sh3);
        let b3 = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32_slice_to_le_bytes(&d3))
                .expect("b3"),
        );
        let (out3, v3, i3) = ctx
            .run_topk_cuda(view_of(&b3, &sh3, &st3, DType::F32), 2, 1, true, true)
            .expect("topk dim=1");
        assert_eq!(out3.dims(), &[2, 2, 3]);
        let v3_vec = read_f32s(&v3);
        let i3_vec = read_idxs(&i3);
        for o in 0..2 {
            for inner in 0..3 {
                let mut lane: Vec<(f32, i32)> = (0..4)
                    .map(|a| (d3[(o * 4 + a) * 3 + inner], a as i32))
                    .collect();
                lane.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                for (r, &(val, idx)) in lane.iter().enumerate().take(2) {
                    let pos = (o * 2 + r) * 3 + inner;
                    assert_eq!(v3_vec[pos], val);
                    assert_eq!(i3_vec[pos], idx);
                }
            }
        }

        // Non-contiguous transposed 2D view [3, 2] over [2, 3] storage
        let mat = [1.0f32, 9.0, 4.0, 8.0, 2.0, 6.0];
        let sh_t = Shape::new(&[3, 2]);
        let st_t = Strides::new(&[1, 3]);
        let b_t = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32_slice_to_le_bytes(&mat))
                .expect("b_t"),
        );
        let (out_t, v_t, i_t) = ctx
            .run_topk_cuda(view_of(&b_t, &sh_t, &st_t, DType::F32), 1, 1, true, true)
            .expect("topk strided");
        assert_eq!(out_t.dims(), &[3, 1]);
        assert_eq!(read_f32s(&v_t), vec![8.0, 9.0, 6.0]);
        assert_eq!(read_idxs(&i_t), vec![1, 0, 1]);

        // General path: k > 512 (full sort of 600 elements)
        let n_big = 600usize;
        let big: Vec<f32> = (0..n_big).map(|i| ((i * 97 + 13) % n_big) as f32).collect();
        let sh_big = Shape::new(&[n_big]);
        let st_big = Strides::contiguous(&sh_big);
        let b_big = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32_slice_to_le_bytes(&big))
                .expect("b_big"),
        );
        let (out_big, v_big, i_big) = ctx
            .run_topk_cuda(
                view_of(&b_big, &sh_big, &st_big, DType::F32),
                n_big,
                0,
                false,
                true,
            )
            .expect("topk general k=600");
        assert_eq!(out_big.dims(), &[n_big]);
        let vb = read_f32s(&v_big);
        let ib = read_idxs(&i_big);
        for r in 0..n_big {
            assert_eq!(vb[r], r as f32);
            assert_eq!(big[ib[r] as usize], r as f32);
        }
    }

    #[test]
    fn run_multinomial_cuda_1d_2d_dtypes_replacement_without_replacement_and_validation() {
        let ctx = new_mock_cuda_context(0).expect("mock cuda ctx");

        // 1D F32 with zero weights skipped, num_samples = 1 (inline CDF small path)
        let w1 = [0.0f32, 0.25, 0.0, 0.75, 0.0];
        let sh1 = Shape::new(&[5]);
        let st1 = Strides::contiguous(&sh1);
        let b1 = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32_slice_to_le_bytes(&w1))
                .expect("w1"),
        );
        let (os1, out1) = ctx
            .run_multinomial_cuda(
                view_of(&b1, &sh1, &st1, DType::F32),
                1,
                false,
                MultinomialRngInput::Uniforms(&[0.0]),
            )
            .expect("mn 1d s=1 u=0");
        assert_eq!(os1.dims(), &[1]);
        assert_eq!(read_idxs(&out1), vec![1]);

        let (_, out1b) = ctx
            .run_multinomial_cuda(
                view_of(&b1, &sh1, &st1, DType::F32),
                1,
                false,
                MultinomialRngInput::Uniforms(&[0.9999]),
            )
            .expect("mn 1d s=1 u~1");
        assert_eq!(read_idxs(&out1b), vec![3]);

        // 2D F16 with replacement (> 16 total samples to exercise cdf_buf path)
        let w2 = [0.0f32, 1.0, 0.0, 3.0, 2.0, 0.0, 2.0, 0.0];
        let sh2 = Shape::new(&[2, 4]);
        let st2 = Strides::contiguous(&sh2);
        let b2_f16 = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f16_bytes(&w2)).expect("w2 f16"));
        let uniforms_20: Vec<f32> = (0..20).map(|i| (i as f32 + 0.5) / 20.0).collect();
        let (os2, out2) = ctx
            .run_multinomial_cuda(
                view_of(&b2_f16, &sh2, &st2, DType::F16),
                10,
                true,
                MultinomialRngInput::Uniforms(&uniforms_20),
            )
            .expect("mn 2d f16 replacement");
        assert_eq!(os2.dims(), &[2, 10]);
        let idx2 = read_idxs(&out2);
        for &c in &idx2[0..10] {
            assert!(c == 1 || c == 3, "row 0 sampled zero-weight category {c}");
        }
        for &c in &idx2[10..20] {
            assert!(c == 0 || c == 2, "row 1 sampled zero-weight category {c}");
        }

        // 2D BF16 without replacement, num_samples > 1 (Gumbel-top-k + Seed path)
        let w_nr = [
            0.0f32, 1.0, 2.0, 0.0, 3.0, 4.0, 5.0, 0.0, 0.0, 1.0, 2.0, 3.0,
        ];
        let sh_nr = Shape::new(&[2, 6]);
        let st_nr = Strides::contiguous(&sh_nr);
        let b_bf16 =
            StorageBuffer::Cuda(ctx.alloc_from_bytes(&bf16_bytes(&w_nr)).expect("w_nr bf16"));
        let (os_nr, out_nr) = ctx
            .run_multinomial_cuda(
                view_of(&b_bf16, &sh_nr, &st_nr, DType::BF16),
                3,
                false,
                MultinomialRngInput::Seed(12345),
            )
            .expect("mn 2d bf16 without replacement");
        assert_eq!(os_nr.dims(), &[2, 3]);
        let nr_idx = read_idxs(&out_nr);
        for row in 0..2 {
            let slice = &nr_idx[row * 3..(row + 1) * 3];
            let unique: HashSet<i32> = slice.iter().copied().collect();
            assert_eq!(unique.len(), 3, "row {row} must draw unique categories");
            for &c in slice {
                assert!(
                    w_nr[row * 6 + c as usize] > 0.0,
                    "row {row} sampled zero-weight category {c}"
                );
            }
        }

        // Non-contiguous transposed 2D weights [2, 3] over [3, 2] storage
        let w_t = [0.0f32, 1.0, 1.0, 0.0, 0.0, 0.0];
        let sh_wt = Shape::new(&[2, 3]);
        let st_wt = Strides::new(&[1, 2]);
        let b_wt = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32_slice_to_le_bytes(&w_t))
                .expect("w_t"),
        );
        let (os_wt, out_wt) = ctx
            .run_multinomial_cuda(
                view_of(&b_wt, &sh_wt, &st_wt, DType::F32),
                1,
                false,
                MultinomialRngInput::Uniforms(&[0.5, 0.5]),
            )
            .expect("mn strided 2d");
        assert_eq!(os_wt.dims(), &[2, 1]);
        assert_eq!(read_idxs(&out_wt), vec![1, 0]);

        // Invalid weights rejected on mock CUDA: negative, NaN, all-zero, too few positive weights
        let bad_cases: [(&str, [f32; 4], usize, bool); 4] = [
            ("negative", [1.0, -0.1, 0.5, 0.5], 1, true),
            ("nan", [1.0, f32::NAN, 0.5, 0.5], 1, true),
            ("all_zero", [0.0, 0.0, 0.0, 0.0], 1, true),
            ("too_few_positive", [0.0, 1.0, 0.0, 0.0], 2, false),
        ];
        let sh4 = Shape::new(&[4]);
        let st4 = Strides::contiguous(&sh4);
        for (label, vals, n_samp, repl) in bad_cases {
            let bb = StorageBuffer::Cuda(
                ctx.alloc_from_bytes(&f32_slice_to_le_bytes(&vals))
                    .expect(label),
            );
            let rng = if !repl && n_samp > 1 {
                MultinomialRngInput::Seed(7)
            } else {
                MultinomialRngInput::Uniforms(&[0.5])
            };
            let res =
                ctx.run_multinomial_cuda(view_of(&bb, &sh4, &st4, DType::F32), n_samp, repl, rng);
            assert!(res.is_err(), "expected error for invalid case '{label}'");
        }
    }
}
