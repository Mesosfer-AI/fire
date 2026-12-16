//! FP16 NanoChat logits to FP32 loss input. Recompute tanh from the saved
//! half input in backward to avoid keeping a full FP32 activation alive.
use super::*;
use crate::cuda::kernels::cuda_dtype_header_str;

const SOFTCAP: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_softcap15(
    const unsigned char* x, const float* grad, unsigned char* out,
    unsigned long long xo, unsigned long long go, unsigned long long n) {
    const unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        float y = tanhf(__fdiv_rn(fire_load_elem(x, xo + i, 1), 15.f));
        if (grad) {
            // Preserve each FP32 rounding boundary of eager backward.
            float dy = __fsub_rn(1.f, __fmul_rn(y, y));
            float g = __fmul_rn(__fmul_rn(grad[go + i], 15.f), dy);
            fire_store_elem(out, i, 1, __fdiv_rn(g, 15.f));
        } else {
            ((float*)out)[i] = __fmul_rn(y, 15.f);
        }
    }
}
"#
);

impl crate::cuda::CudaContext {
    pub(crate) fn run_softcap15(
        &self,
        x: TensorView<'_>,
        grad: Option<TensorView<'_>>,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "softcap15";
        if x.dtype != DType::F16 || grad.is_some_and(|g| g.dtype != DType::F32) {
            return Err(FireError::DTypeMismatch(
                "softcap15 requires FP16 logits and FP32 gradient".into(),
            ));
        }
        if grad.is_some_and(|g| g.shape != x.shape) {
            return Err(FireError::ShapeMismatch("softcap15 gradient shape".into()));
        }
        let n = x.shape.checked_numel()?;
        let (input, offset) = self.ensure_contiguous_cuda_nc(x, OP, "x")?;
        let upstream = grad
            .map(|g| self.ensure_contiguous_cuda_nc(g, OP, "grad"))
            .transpose()?;
        if n == 0 {
            return self.pool.alloc_zeroed(0);
        }
        let out = self.pool.alloc_uninit(checked_elem_bytes(
            n,
            if grad.is_some() { 2 } else { 4 },
            OP,
            "out",
        )?)?;
        let mut xp = input.as_buf().device_ptr();
        let (mut gp, grad_offset) = upstream
            .as_ref()
            .map_or((0, 0), |(buf, off)| (buf.as_buf().device_ptr(), *off));
        let mut yp = out.device_ptr();
        let mut xo = checked_u64(offset, OP, "offset")?;
        let mut go = checked_u64(grad_offset, OP, "grad_offset")?;
        let mut count = checked_u64(n, OP, "n")?;
        let mut args = [
            arg_ptr(&mut xp),
            arg_ptr(&mut gp),
            arg_ptr(&mut yp),
            arg_ptr(&mut xo),
            arg_ptr(&mut go),
            arg_ptr(&mut count),
        ];
        // SAFETY: contiguous views have checked capacities and offsets. Null gp selects forward.
        unsafe {
            self.launch_cached_kernel(
                "fire_softcap15",
                SOFTCAP,
                &[],
                grid_1d_strided(n, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }
}
