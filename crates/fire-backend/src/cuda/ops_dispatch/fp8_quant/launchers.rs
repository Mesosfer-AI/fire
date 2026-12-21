//! Host-side CUDA launchers and amax ring-slot allocator for FP8 tensorwise quantization.

use std::borrow::Cow;
use std::sync::Arc;

use fire_types::{DType, FireError, FireResult};

use super::super::{
    arg_ptr, checked_u32, checked_u64, grid_1d_strided, is_mock_cuda, BLOCK_1D, MAX_GRID_X,
};
use super::{
    CUDA_FP8_QUANT_SRC, FP8_AMAX_MAX_BLOCKS, FP8_AMAX_RING_BYTES, FP8_AMAX_SLOT_BYTES,
    FP8_E4M3_MAX, FP8_E5M2_MAX, FP8_EPS,
};
use crate::cuda::pool::CudaBuffer;
use crate::cuda::{CudaContext, FP8_AMAX_RING_SLOTS};
use crate::TensorView;

fn validate_fp8_in_dtype(dtype: DType, op: &str) -> FireResult<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: input dtype must be F32, F16, or BF16, got {other}"
        ))),
    }
}

fn validate_fp8_out_dtype(fp8_dtype: DType, op: &str) -> FireResult<(i32, f64)> {
    match fp8_dtype {
        DType::F8E4M3Fn => Ok((3, FP8_E4M3_MAX)),
        DType::F8E5M2 => Ok((4, FP8_E5M2_MAX)),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: target fp8_dtype must be F8E4M3Fn or F8E5M2, got {other}"
        ))),
    }
}

#[inline]
fn fp8_vec_elems(dtype: DType) -> usize {
    if dtype == DType::F32 {
        4
    } else {
        8
    }
}

fn fp8_amax_grid_x(n: usize, dtype: DType, op: &str) -> FireResult<u32> {
    if n == 0 {
        return Ok(0);
    }
    let n_vec = n.div_ceil(fp8_vec_elems(dtype));
    checked_u32(
        n_vec
            .div_ceil(BLOCK_1D as usize)
            .clamp(1, FP8_AMAX_MAX_BLOCKS),
        op,
        "grid_amax_x",
    )
}

#[allow(clippy::too_many_arguments)]
fn mock_fp8_quantize_fill(
    x_buf: &CudaBuffer,
    x_off: usize,
    in_dtype: DType,
    fp8_dtype: DType,
    fp8_max: f32,
    n: usize,
    out_q: Option<&mut CudaBuffer>,
    out_qt: Option<(&mut CudaBuffer, usize, usize)>,
    inv_scale_buf: &mut CudaBuffer,
) -> FireResult<()> {
    let x_raw = x_buf.read_to_host_bytes()?;
    let mut amax_bits = 0u32;
    let mut vals = Vec::with_capacity(n);
    for i in 0..n {
        let v = crate::cpu::read_float_at(&x_raw, in_dtype, x_off + i)?;
        let mut u = v.to_bits() & 0x7FFF_FFFF;
        if u > 0x7F80_0000 {
            u = 0x7FC0_0000;
        }
        if u > amax_bits {
            amax_bits = u;
        }
        vals.push(v);
    }
    let amax = f64::from(f32::from_bits(amax_bits));
    let clamped = if amax.is_nan() {
        amax
    } else {
        amax.max(FP8_EPS)
    };
    let scale_d = f64::from(fp8_max) / clamped;
    let scale = scale_d as f32;
    let inv_scale = (1.0_f64 / scale_d) as f32;

    let quant = |v: f32| -> u8 {
        let vs = v * scale;
        let q = if v.is_nan() || vs.is_nan() {
            vs
        } else {
            vs.clamp(-fp8_max, fp8_max)
        };
        match fp8_dtype {
            DType::F8E4M3Fn => DType::f32_to_f8e4m3fn_bits(q),
            DType::F8E5M2 => DType::f32_to_f8e5m2_bits(q),
            _ => unreachable!("validated fp8_dtype"),
        }
    };

    let q_bytes: Vec<u8> = vals.into_iter().map(quant).collect();
    if let Some(q_buf) = out_q {
        q_buf.write_from_host_bytes(&q_bytes)?;
    }
    if let Some((qt_buf, rows, cols)) = out_qt {
        let mut t = vec![0u8; n];
        for r in 0..rows {
            for c in 0..cols {
                t[c * rows + r] = q_bytes[r * cols + c];
            }
        }
        qt_buf.write_from_host_bytes(&t)?;
    }
    inv_scale_buf.write_from_host_bytes(&inv_scale.to_le_bytes())
}

pub(super) enum Fp8AmaxBacking {
    Owned(CudaBuffer),
    Ring(Arc<CudaBuffer>),
}

impl Fp8AmaxBacking {
    #[inline]
    fn base_ptr(&self) -> u64 {
        match self {
            Self::Owned(buf) => buf.device_ptr(),
            Self::Ring(buf) => buf.device_ptr(),
        }
    }
}

pub(super) struct Fp8AmaxLease {
    pub(super) ptr: u64,
    pub(super) _backing: Fp8AmaxBacking,
}

impl CudaContext {
    fn fp8_quant_arch_opt(&self) -> Option<Cow<'static, str>> {
        let cc = self.compute_capability();
        if cc < (8, 9) {
            return None;
        }
        Some(match cc {
            (8, 9) => Cow::Borrowed("--gpu-architecture=compute_89"),
            (9, 0) => Cow::Borrowed("--gpu-architecture=compute_90"),
            (10, 0) => Cow::Borrowed("--gpu-architecture=compute_100"),
            (12, 0) => Cow::Borrowed("--gpu-architecture=compute_120"),
            _ => Cow::Owned(self.nvrtc_compute_arch_flag((8, 9))),
        })
    }

    pub(super) fn acquire_fp8_amax_slot(&self, bytes: usize) -> FireResult<Fp8AmaxLease> {
        let cur = crate::cuda::async_rt::current_cuda_stream(self.ordinal);
        if !cur.is_default()
            || cur.is_capturing()
            || is_mock_cuda(self)
            || bytes > FP8_AMAX_SLOT_BYTES
        {
            let backing = Fp8AmaxBacking::Owned(self.pool.alloc_zeroed(bytes)?);
            let ptr = backing.base_ptr();
            return Ok(Fp8AmaxLease {
                ptr,
                _backing: backing,
            });
        }

        // Fast path: grab the next 8-byte slot from the active zeroed ring epoch.
        let recycle_candidate: Option<Arc<CudaBuffer>> = {
            let mut ring = self.fp8_amax_ring.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ref buf) = ring.buf {
                if ring.next_slot < FP8_AMAX_RING_SLOTS {
                    let slot = ring.next_slot;
                    let backing = Fp8AmaxBacking::Ring(Arc::clone(buf));
                    ring.next_slot += 1;
                    let ptr = backing
                        .base_ptr()
                        .checked_add((slot * FP8_AMAX_SLOT_BYTES) as u64)
                        .ok_or_else(|| {
                            FireError::OutOfBounds("FP8 amax ring pointer overflow".into())
                        })?;
                    return Ok(Fp8AmaxLease {
                        ptr,
                        _backing: backing,
                    });
                }
            }
            // Epoch exhausted (1 in 256 calls). Only recycle the existing buffer in-place when
            // `strong_count == 1` (no concurrent caller still holds a slot from this epoch).
            if ring.buf.as_ref().is_some_and(|b| Arc::strong_count(b) == 1) {
                ring.next_slot = 0;
                ring.buf.take()
            } else {
                None
            }
        };

        // Zero or allocate the next 2 KiB epoch outside `fp8_amax_ring` lock so `handle.stream`
        // is never acquired while holding `fp8_amax_ring`.
        let fresh = if let Some(buf) = recycle_candidate {
            self.pool
                .memset_zero(buf.device_ptr(), FP8_AMAX_RING_BYTES)?;
            buf
        } else {
            Arc::new(self.pool.alloc_zeroed_unplanned(FP8_AMAX_RING_BYTES)?)
        };

        let (lease, extra) = {
            let mut ring = self.fp8_amax_ring.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ref buf) = ring.buf {
                if ring.next_slot < FP8_AMAX_RING_SLOTS {
                    let slot = ring.next_slot;
                    let backing = Fp8AmaxBacking::Ring(Arc::clone(buf));
                    ring.next_slot += 1;
                    let ptr = backing
                        .base_ptr()
                        .checked_add((slot * FP8_AMAX_SLOT_BYTES) as u64)
                        .ok_or_else(|| {
                            FireError::OutOfBounds("FP8 amax ring pointer overflow".into())
                        })?;
                    (
                        Fp8AmaxLease {
                            ptr,
                            _backing: backing,
                        },
                        Some(fresh),
                    )
                } else {
                    let old = ring.buf.replace(Arc::clone(&fresh));
                    ring.next_slot = 1;
                    let backing = Fp8AmaxBacking::Ring(fresh);
                    let ptr = backing.base_ptr();
                    (
                        Fp8AmaxLease {
                            ptr,
                            _backing: backing,
                        },
                        old,
                    )
                }
            } else {
                ring.buf = Some(Arc::clone(&fresh));
                ring.next_slot = 1;
                let backing = Fp8AmaxBacking::Ring(fresh);
                let ptr = backing.base_ptr();
                (
                    Fp8AmaxLease {
                        ptr,
                        _backing: backing,
                    },
                    None,
                )
            }
        };
        drop(extra);
        Ok(lease)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_fp8_amax(
        &self,
        mut x_ptr: u64,
        mut amax_ptr: u64,
        x_off_sz: usize,
        n: usize,
        in_dtype: DType,
        mut in_dt: i32,
        op: &str,
    ) -> FireResult<()> {
        let grid_amax_x = fp8_amax_grid_x(n, in_dtype, op)?;
        let mut x_off = checked_u64(x_off_sz, op, "x_off")?;
        let mut n_u64 = checked_u64(n, op, "n")?;
        let mut amax_args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut amax_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut in_dt),
        ];
        // SAFETY: `x_ptr` and `amax_ptr` belong to `self.pool` with validated capacities;
        // `amax_ptr` points to a 4-byte zero-initialized buffer; `amax_args` matches
        // `fire_cuda_fp8_amax`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_fp8_amax",
                CUDA_FP8_QUANT_SRC,
                &[],
                [grid_amax_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut amax_args,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_fp8_quant_cast(
        &self,
        mut x_ptr: u64,
        mut amax_ptr: u64,
        mut out_ptr: u64,
        mut inv_scale_ptr: u64,
        x_off_sz: usize,
        n: usize,
        in_dtype: DType,
        mut fp8_max: f32,
        mut in_dt: i32,
        mut out_dt: i32,
        op: &str,
    ) -> FireResult<()> {
        let n_vec = n.div_ceil(fp8_vec_elems(in_dtype));
        let grid_cast = grid_1d_strided(n_vec, op)?;
        let mut x_off = checked_u64(x_off_sz, op, "x_off")?;
        let mut n_u64 = checked_u64(n, op, "n")?;
        let mut cast_args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut amax_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut inv_scale_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut fp8_max),
            arg_ptr(&mut in_dt),
            arg_ptr(&mut out_dt),
        ];
        let arch_opt = self.fp8_quant_arch_opt();
        let arch_slice: [&str; 1];
        let opts: &[&str] = if let Some(ref flag) = arch_opt {
            arch_slice = [flag.as_ref()];
            &arch_slice
        } else {
            &[]
        };
        // SAFETY: All device pointers belong to `self.pool` with validated capacities;
        // `cast_args` matches `fire_cuda_fp8_quant_cast` on the same FIFO stream.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_fp8_quant_cast",
                CUDA_FP8_QUANT_SRC,
                opts,
                grid_cast,
                [BLOCK_1D, 1, 1],
                0,
                &mut cast_args,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_fp8_quant_dual(
        &self,
        mut x_ptr: u64,
        mut amax_ptr: u64,
        mut out_q_ptr: u64,
        mut out_qt_ptr: u64,
        mut inv_scale_ptr: u64,
        x_off_sz: usize,
        rows: usize,
        cols: usize,
        mut fp8_max: f32,
        mut in_dt: i32,
        mut out_dt: i32,
        op: &str,
    ) -> FireResult<()> {
        let mut x_off = checked_u64(x_off_sz, op, "x_off")?;
        let mut rows_u64 = checked_u64(rows, op, "rows")?;
        let mut cols_u64 = checked_u64(cols, op, "cols")?;
        let grid_x = checked_u32(cols.div_ceil(64).max(1), op, "grid_x")?;
        let grid_y = checked_u32(rows.div_ceil(64).clamp(1, MAX_GRID_X), op, "grid_y")?;
        let mut dual_args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut amax_ptr),
            arg_ptr(&mut out_q_ptr),
            arg_ptr(&mut out_qt_ptr),
            arg_ptr(&mut inv_scale_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut rows_u64),
            arg_ptr(&mut cols_u64),
            arg_ptr(&mut fp8_max),
            arg_ptr(&mut in_dt),
            arg_ptr(&mut out_dt),
        ];
        let arch_opt = self.fp8_quant_arch_opt();
        let arch_slice: [&str; 1];
        let opts: &[&str] = if let Some(ref flag) = arch_opt {
            arch_slice = [flag.as_ref()];
            &arch_slice
        } else {
            &[]
        };
        // SAFETY: All non-null device pointers belong to `self.pool` with validated capacities;
        // `out_q_ptr` may be 0 for transpose-only mode; `dual_args` matches
        // `fire_cuda_fp8_quant_dual` on the same FIFO stream.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_fp8_quant_dual",
                CUDA_FP8_QUANT_SRC,
                opts,
                [grid_x, grid_y, 1],
                [16, 16, 1],
                0,
                &mut dual_args,
            )?;
        }
        Ok(())
    }

    fn alloc_fp8_quant_outputs(
        &self,
        n: usize,
        need_t: bool,
        empty_inv_bytes: &[u8; 4],
    ) -> FireResult<(CudaBuffer, Option<CudaBuffer>, CudaBuffer)> {
        if n == 0 {
            let qt = if need_t {
                Some(self.pool.alloc_zeroed(0)?)
            } else {
                None
            };
            Ok((
                self.pool.alloc_zeroed(0)?,
                qt,
                self.pool.alloc_from_bytes(empty_inv_bytes)?,
            ))
        } else {
            let qt = if need_t {
                Some(self.pool.alloc_uninit(n)?)
            } else {
                None
            };
            Ok((
                self.pool.alloc_uninit(n)?,
                qt,
                self.pool.alloc_uninit(std::mem::size_of::<f32>())?,
            ))
        }
    }

    /// Dynamically quantizes an `F32`/`F16`/`BF16` CUDA tensor into `F8E4M3Fn` or `F8E5M2`
    /// entirely on-device with zero D2H host syncs, returning `(fp8_out, inv_scale_f32_buf)`.
    ///
    /// When `transpose` is `true`, requires a 2D `[M, N]` input and writes contiguous `[N, M]`
    /// quantized FP8 bytes via the vectorized `64x64` shared-memory transpose kernel.
    pub fn run_fp8_quantize(
        &self,
        x: TensorView<'_>,
        fp8_dtype: DType,
        transpose: bool,
    ) -> FireResult<(CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_fp8_quantize";
        let in_dt = validate_fp8_in_dtype(x.dtype, OP)?;
        let (out_dt, fp8_max_f64) = validate_fp8_out_dtype(fp8_dtype, OP)?;
        if transpose && x.shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: transpose requires 2D input [M, N], got {}",
                x.shape
            )));
        }

        let n = x.shape.checked_numel()?;
        let (x_ref, x_off_sz) = self.ensure_contiguous_cuda_nc(x, OP, "x")?;
        let fp8_max = fp8_max_f64 as f32;

        if n == 0 {
            let inv_scale = (FP8_EPS / fp8_max_f64) as f32;
            let out_buf = self.pool.alloc_zeroed(0)?;
            let inv_scale_buf = self.pool.alloc_from_bytes(&inv_scale.to_le_bytes())?;
            return Ok((out_buf, inv_scale_buf));
        }

        let amax_lease = self.acquire_fp8_amax_slot(std::mem::size_of::<u32>())?;
        let amax_ptr = amax_lease.ptr;
        let mut inv_scale_buf = self.pool.alloc_uninit(std::mem::size_of::<f32>())?;
        let mut out_buf = self.pool.alloc_uninit(n)?;

        self.launch_fp8_amax(
            x_ref.device_ptr(),
            amax_ptr,
            x_off_sz,
            n,
            x.dtype,
            in_dt,
            OP,
        )?;

        if transpose {
            let rows = x.shape.dims()[0];
            let cols = x.shape.dims()[1];
            self.launch_fp8_quant_dual(
                x_ref.device_ptr(),
                amax_ptr,
                0u64,
                out_buf.device_ptr(),
                inv_scale_buf.device_ptr(),
                x_off_sz,
                rows,
                cols,
                fp8_max,
                in_dt,
                out_dt,
                OP,
            )?;
        } else {
            self.launch_fp8_quant_cast(
                x_ref.device_ptr(),
                amax_ptr,
                out_buf.device_ptr(),
                inv_scale_buf.device_ptr(),
                x_off_sz,
                n,
                x.dtype,
                fp8_max,
                in_dt,
                out_dt,
                OP,
            )?;
        }
        drop(amax_lease);

        if is_mock_cuda(self)
            && !crate::cuda::async_rt::current_cuda_stream(self.ordinal).is_capturing()
        {
            if transpose {
                mock_fp8_quantize_fill(
                    x_ref.as_buf(),
                    x_off_sz,
                    x.dtype,
                    fp8_dtype,
                    fp8_max,
                    n,
                    None,
                    Some((&mut out_buf, x.shape.dims()[0], x.shape.dims()[1])),
                    &mut inv_scale_buf,
                )?;
            } else {
                mock_fp8_quantize_fill(
                    x_ref.as_buf(),
                    x_off_sz,
                    x.dtype,
                    fp8_dtype,
                    fp8_max,
                    n,
                    Some(&mut out_buf),
                    None,
                    &mut inv_scale_buf,
                )?;
            }
        }

        Ok((out_buf, inv_scale_buf))
    }

    /// Dynamically quantizes a 2D `[rows, cols]` CUDA tensor into both row-major `[rows, cols]`
    /// and transposed row-major `[cols, rows]` FP8 buffers using 1 amax pass and 1 dual pass.
    /// Returns `(q_row_major, q_transposed_row_major, inv_scale_f32)`.
    pub fn run_fp8_quantize_dual(
        &self,
        x: TensorView<'_>,
        fp8_dtype: DType,
    ) -> FireResult<(CudaBuffer, CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_fp8_quantize_dual";
        let in_dt = validate_fp8_in_dtype(x.dtype, OP)?;
        let (out_dt, fp8_max_f64) = validate_fp8_out_dtype(fp8_dtype, OP)?;
        if x.shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: dual quantize requires 2D input [M, N], got {}",
                x.shape
            )));
        }

        let n = x.shape.checked_numel()?;
        let (x_ref, x_off_sz) = self.ensure_contiguous_cuda_nc(x, OP, "x")?;
        let fp8_max = fp8_max_f64 as f32;

        if n == 0 {
            let inv_scale = (FP8_EPS / fp8_max_f64) as f32;
            let out_q = self.pool.alloc_zeroed(0)?;
            let out_qt = self.pool.alloc_zeroed(0)?;
            let inv_scale_buf = self.pool.alloc_from_bytes(&inv_scale.to_le_bytes())?;
            return Ok((out_q, out_qt, inv_scale_buf));
        }

        let rows = x.shape.dims()[0];
        let cols = x.shape.dims()[1];
        let amax_lease = self.acquire_fp8_amax_slot(std::mem::size_of::<u32>())?;
        let amax_ptr = amax_lease.ptr;
        let mut inv_scale_buf = self.pool.alloc_uninit(std::mem::size_of::<f32>())?;
        let mut out_q = self.pool.alloc_uninit(n)?;
        let mut out_qt = self.pool.alloc_uninit(n)?;

        self.launch_fp8_amax(
            x_ref.device_ptr(),
            amax_ptr,
            x_off_sz,
            n,
            x.dtype,
            in_dt,
            OP,
        )?;
        self.launch_fp8_quant_dual(
            x_ref.device_ptr(),
            amax_ptr,
            out_q.device_ptr(),
            out_qt.device_ptr(),
            inv_scale_buf.device_ptr(),
            x_off_sz,
            rows,
            cols,
            fp8_max,
            in_dt,
            out_dt,
            OP,
        )?;
        drop(amax_lease);

        if is_mock_cuda(self)
            && !crate::cuda::async_rt::current_cuda_stream(self.ordinal).is_capturing()
        {
            mock_fp8_quantize_fill(
                x_ref.as_buf(),
                x_off_sz,
                x.dtype,
                fp8_dtype,
                fp8_max,
                n,
                Some(&mut out_q),
                Some((&mut out_qt, rows, cols)),
                &mut inv_scale_buf,
            )?;
        }

        Ok((out_q, out_qt, inv_scale_buf))
    }

    /// Dynamically quantizes `a` and `b` on this CUDA device into `fp8_dtype` using 1 shared
    /// 8-byte zeroed amax buffer and 1 `fire_cuda_fp8_amax_pair` launch.
    /// Returns `(a_q, a_qt_opt, a_inv, b_q, b_qt_opt, b_inv)`.
    #[allow(clippy::type_complexity)]
    pub fn run_fp8_quantize_pair(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        fp8_dtype: DType,
        need_a_t: bool,
        need_b_t: bool,
    ) -> FireResult<(
        CudaBuffer,
        Option<CudaBuffer>,
        CudaBuffer,
        CudaBuffer,
        Option<CudaBuffer>,
        CudaBuffer,
    )> {
        const OP: &str = "CudaContext::run_fp8_quantize_pair";
        let mut a_dt = validate_fp8_in_dtype(a.dtype, OP)?;
        let mut b_dt = validate_fp8_in_dtype(b.dtype, OP)?;
        let (out_dt, fp8_max_f64) = validate_fp8_out_dtype(fp8_dtype, OP)?;
        if need_a_t && a.shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: transpose of 'a' requires 2D input [M, N], got {}",
                a.shape
            )));
        }
        if need_b_t && b.shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: transpose of 'b' requires 2D input [M, N], got {}",
                b.shape
            )));
        }

        let n_a = a.shape.checked_numel()?;
        let n_b = b.shape.checked_numel()?;
        let (a_ref, a_off_sz) = self.ensure_contiguous_cuda_nc(a, OP, "a")?;
        let (b_ref, b_off_sz) = self.ensure_contiguous_cuda_nc(b, OP, "b")?;
        let fp8_max = fp8_max_f64 as f32;
        let empty_inv_bytes = ((FP8_EPS / fp8_max_f64) as f32).to_le_bytes();

        let (mut a_q, mut a_qt, mut a_inv) =
            self.alloc_fp8_quant_outputs(n_a, need_a_t, &empty_inv_bytes)?;
        let (mut b_q, mut b_qt, mut b_inv) =
            self.alloc_fp8_quant_outputs(n_b, need_b_t, &empty_inv_bytes)?;

        if n_a > 0 || n_b > 0 {
            let amax_lease = self.acquire_fp8_amax_slot(2 * std::mem::size_of::<u32>())?;
            let mut grid_a = fp8_amax_grid_x(n_a, a.dtype, OP)?;
            let grid_b = fp8_amax_grid_x(n_b, b.dtype, OP)?;
            let total_grid = grid_a
                .checked_add(grid_b)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: amax grid overflow")))?;

            let mut a_ptr = a_ref.device_ptr();
            let mut b_ptr = b_ref.device_ptr();
            let mut amax_pair_ptr = amax_lease.ptr;
            let amax_b_ptr = amax_pair_ptr.checked_add(4).ok_or_else(|| {
                FireError::InvalidArgument(format!("{OP}: amax_pair pointer overflow"))
            })?;
            let mut a_off = checked_u64(a_off_sz, OP, "a_off")?;
            let mut n_a_u64 = checked_u64(n_a, OP, "n_a")?;
            let mut b_off = checked_u64(b_off_sz, OP, "b_off")?;
            let mut n_b_u64 = checked_u64(n_b, OP, "n_b")?;

            let mut amax_args = [
                arg_ptr(&mut a_ptr),
                arg_ptr(&mut b_ptr),
                arg_ptr(&mut amax_pair_ptr),
                arg_ptr(&mut a_off),
                arg_ptr(&mut n_a_u64),
                arg_ptr(&mut a_dt),
                arg_ptr(&mut b_off),
                arg_ptr(&mut n_b_u64),
                arg_ptr(&mut b_dt),
                arg_ptr(&mut grid_a),
            ];
            // SAFETY: `a_ptr`, `b_ptr`, and `amax_pair_ptr` belong to `self.pool`; `amax_pair` is
            // 8-byte zero-initialized; zero-length side receives 0 blocks and never dereferences
            // its pointer; `amax_args` matches `fire_cuda_fp8_amax_pair`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_fp8_amax_pair",
                    CUDA_FP8_QUANT_SRC,
                    &[],
                    [total_grid, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut amax_args,
                )?;
            }

            if n_a > 0 {
                if let Some(qt) = a_qt.as_ref() {
                    self.launch_fp8_quant_dual(
                        a_ptr,
                        amax_pair_ptr,
                        a_q.device_ptr(),
                        qt.device_ptr(),
                        a_inv.device_ptr(),
                        a_off_sz,
                        a.shape.dims()[0],
                        a.shape.dims()[1],
                        fp8_max,
                        a_dt,
                        out_dt,
                        OP,
                    )?;
                } else {
                    self.launch_fp8_quant_cast(
                        a_ptr,
                        amax_pair_ptr,
                        a_q.device_ptr(),
                        a_inv.device_ptr(),
                        a_off_sz,
                        n_a,
                        a.dtype,
                        fp8_max,
                        a_dt,
                        out_dt,
                        OP,
                    )?;
                }
            }

            if n_b > 0 {
                if let Some(qt) = b_qt.as_ref() {
                    self.launch_fp8_quant_dual(
                        b_ptr,
                        amax_b_ptr,
                        b_q.device_ptr(),
                        qt.device_ptr(),
                        b_inv.device_ptr(),
                        b_off_sz,
                        b.shape.dims()[0],
                        b.shape.dims()[1],
                        fp8_max,
                        b_dt,
                        out_dt,
                        OP,
                    )?;
                } else {
                    self.launch_fp8_quant_cast(
                        b_ptr,
                        amax_b_ptr,
                        b_q.device_ptr(),
                        b_inv.device_ptr(),
                        b_off_sz,
                        n_b,
                        b.dtype,
                        fp8_max,
                        b_dt,
                        out_dt,
                        OP,
                    )?;
                }
            }
            drop(amax_lease);

            if is_mock_cuda(self)
                && !crate::cuda::async_rt::current_cuda_stream(self.ordinal).is_capturing()
            {
                if n_a > 0 {
                    let a_qt_opt = a_qt
                        .as_mut()
                        .map(|buf| (buf, a.shape.dims()[0], a.shape.dims()[1]));
                    mock_fp8_quantize_fill(
                        a_ref.as_buf(),
                        a_off_sz,
                        a.dtype,
                        fp8_dtype,
                        fp8_max,
                        n_a,
                        Some(&mut a_q),
                        a_qt_opt,
                        &mut a_inv,
                    )?;
                }
                if n_b > 0 {
                    let b_qt_opt = b_qt
                        .as_mut()
                        .map(|buf| (buf, b.shape.dims()[0], b.shape.dims()[1]));
                    mock_fp8_quantize_fill(
                        b_ref.as_buf(),
                        b_off_sz,
                        b.dtype,
                        fp8_dtype,
                        fp8_max,
                        n_b,
                        Some(&mut b_q),
                        b_qt_opt,
                        &mut b_inv,
                    )?;
                }
            }
        }

        Ok((a_q, a_qt, a_inv, b_q, b_qt, b_inv))
    }
}
