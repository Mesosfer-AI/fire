//! Host-RAM mock kernel dispatch simulator for core, extended, 17-dtype, training, and P2/P3
//! CUDA kernels.

use std::ffi::c_void;

use super::mock_math;
use super::mock_runtime::{clone_vram, read_arg, write_vram};

/// Executes real math inside the mock VRAM table for known Fire CUDA kernel names.
///
/// # Safety
/// `params` must match the ABI of `kernel_name` as constructed by `CudaContext::launch_*`.
pub(super) unsafe fn simulate_cuda_kernel(
    kernel_name: &str,
    grid: [u32; 3],
    params: *mut *mut c_void,
) {
    if params.is_null() {
        return;
    }
    match kernel_name {
        "fire_cuda_unary" => {
            // SAFETY: `fire_cuda_unary` passes 6 typed args matching `CudaContext::launch_unary`.
            let (Some(x_ptr), Some(out_ptr), Some(x_off), Some(n), Some(op), Some(dt)) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u32>(params, 4),
                    read_arg::<i32>(params, 5),
                )
            }) else {
                return;
            };
            if let Some(x) = clone_vram(x_ptr) {
                let n_u = n as usize;
                let mut out =
                    vec![0u8; n_u.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_unary(&x, &mut out, x_off as usize, n_u, op, dt);
                write_vram(out_ptr, &out);
            }
        }
        "fire_cuda_binary_dense" => {
            // SAFETY: `fire_cuda_binary_dense` passes 8 typed args.
            let (
                Some(a_ptr),
                Some(b_ptr),
                Some(out_ptr),
                Some(a_off),
                Some(b_off),
                Some(n),
                Some(op),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return;
            };
            if let (Some(a), Some(b)) = (clone_vram(a_ptr), clone_vram(b_ptr)) {
                let n_u = n as usize;
                let mut out =
                    vec![0u8; n_u.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_binary_dense(
                    &a,
                    &b,
                    &mut out,
                    a_off as usize,
                    b_off as usize,
                    n_u,
                    op,
                    dt,
                );
                write_vram(out_ptr, &out);
            }
        }
        "fire_cuda_matmul_tiled" => {
            // SAFETY: `fire_cuda_matmul_tiled` passes 10 typed args.
            let (
                Some(a_ptr),
                Some(b_ptr),
                Some(c_ptr),
                Some(a_off),
                Some(b_off),
                Some(batch),
                Some(m),
                Some(k),
                Some(n),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u32>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<u32>(params, 7),
                    read_arg::<u32>(params, 8),
                    read_arg::<i32>(params, 9),
                )
            })
            else {
                return;
            };
            if let (Some(a), Some(b)) = (clone_vram(a_ptr), clone_vram(b_ptr)) {
                let out_elems = (batch as usize)
                    .saturating_mul(m as usize)
                    .saturating_mul(n as usize);
                let mut out =
                    vec![0u8; out_elems.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_matmul_tiled(
                    &a,
                    &b,
                    &mut out,
                    a_off as usize,
                    b_off as usize,
                    batch as usize,
                    m as usize,
                    k as usize,
                    n as usize,
                    dt,
                );
                write_vram(c_ptr, &out);
            }
        }
        "fire_cuda_softmax" => {
            // SAFETY: `fire_cuda_softmax` passes 8 typed args.
            let (
                Some(x_ptr),
                Some(out_ptr),
                Some(x_off),
                Some(outer),
                Some(axis),
                Some(inner),
                Some(log_mode),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<i32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return;
            };
            if let Some(x) = clone_vram(x_ptr) {
                let total = (outer as usize)
                    .saturating_mul(axis as usize)
                    .saturating_mul(inner as usize);
                let mut out =
                    vec![0u8; total.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_softmax(
                    &x,
                    &mut out,
                    x_off as usize,
                    outer as usize,
                    axis as usize,
                    inner as usize,
                    log_mode != 0,
                    dt,
                );
                write_vram(out_ptr, &out);
            }
        }
        "fire_cuda_rms_norm" => {
            // SAFETY: `fire_cuda_rms_norm` passes 10 typed args.
            let (
                Some(x_ptr),
                Some(w_ptr),
                Some(out_ptr),
                Some(x_off),
                Some(w_off),
                Some(rows),
                Some(dim),
                Some(eps),
                Some(has_w),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<f32>(params, 7),
                    read_arg::<i32>(params, 8),
                    read_arg::<i32>(params, 9),
                )
            })
            else {
                return;
            };
            if let Some(x) = clone_vram(x_ptr) {
                let w = if has_w != 0 { clone_vram(w_ptr) } else { None };
                let total = (rows as usize).saturating_mul(dim as usize);
                let mut out =
                    vec![0u8; total.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_rms_norm(
                    &x,
                    w.as_deref(),
                    &mut out,
                    x_off as usize,
                    w_off as usize,
                    rows as usize,
                    dim as usize,
                    eps,
                    dt,
                );
                write_vram(out_ptr, &out);
            }
        }
        "fire_cuda_layer_norm_fwd" => {
            // SAFETY: `fire_cuda_layer_norm_fwd` passes 16 typed args.
            let (
                Some(x_ptr),
                Some(w_ptr),
                Some(b_ptr),
                Some(out_ptr),
                Some(mean_ptr),
                Some(rstd_ptr),
                Some(x_off),
                Some(w_off),
                Some(b_off),
                Some(rows),
                Some(dim),
                Some(eps),
                Some(has_w),
                Some(has_b),
                Some(save_stats),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                    read_arg::<u64>(params, 9),
                    read_arg::<u64>(params, 10),
                    read_arg::<f32>(params, 11),
                    read_arg::<i32>(params, 12),
                    read_arg::<i32>(params, 13),
                    read_arg::<i32>(params, 14),
                    read_arg::<i32>(params, 15),
                )
            })
            else {
                return;
            };
            if let Some(x) = clone_vram(x_ptr) {
                let w = if has_w != 0 { clone_vram(w_ptr) } else { None };
                let b = if has_b != 0 { clone_vram(b_ptr) } else { None };
                let rows_u = rows as usize;
                let dim_u = dim as usize;
                let mut out = vec![
                    0u8;
                    rows_u
                        .saturating_mul(dim_u)
                        .saturating_mul(mock_math::elem_bytes_for_float_code(dt))
                ];
                let mut mean_buf = (save_stats != 0).then(|| vec![0u8; rows_u * 4]);
                let mut rstd_buf = (save_stats != 0).then(|| vec![0u8; rows_u * 4]);
                mock_math::eval_layer_norm(
                    &x,
                    w.as_deref(),
                    b.as_deref(),
                    &mut out,
                    mean_buf.as_deref_mut(),
                    rstd_buf.as_deref_mut(),
                    x_off as usize,
                    w_off as usize,
                    b_off as usize,
                    rows_u,
                    dim_u,
                    eps,
                    dt,
                );
                write_vram(out_ptr, &out);
                if let Some(mb) = mean_buf.as_deref() {
                    write_vram(mean_ptr, mb);
                }
                if let Some(rb) = rstd_buf.as_deref() {
                    write_vram(rstd_ptr, rb);
                }
            }
        }
        "fire_cuda_reduce_axis" => {
            // SAFETY: `fire_cuda_reduce_axis` passes 8 typed args.
            let (
                Some(x_ptr),
                Some(out_ptr),
                Some(x_off),
                Some(outer),
                Some(axis),
                Some(inner),
                Some(op),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return;
            };
            let x = clone_vram(x_ptr).unwrap_or_default();
            let out_elems = (outer as usize).saturating_mul(inner as usize);
            let mut out =
                vec![0u8; out_elems.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
            mock_math::eval_reduce_axis(
                &x,
                &mut out,
                x_off as usize,
                outer as usize,
                axis as usize,
                inner as usize,
                op,
                dt,
            );
            write_vram(out_ptr, &out);
        }
        "fire_cuda_int4_linear" => {
            // SAFETY: `fire_cuda_int4_linear` passes 20 typed args.
            let (
                Some(x_ptr),
                Some(w_ptr),
                Some(s_ptr),
                Some(z_ptr),
                Some(b_ptr),
                Some(out_ptr),
                Some(x_off),
                Some(w_off),
                Some(s_off),
                Some(z_off),
                Some(b_off),
                Some(m),
                Some(out_f),
                Some(in_f),
                Some(packed_cols),
                Some(group_size),
                Some(num_groups),
                Some(has_zeros),
                Some(has_bias),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                    read_arg::<u64>(params, 9),
                    read_arg::<u64>(params, 10),
                    read_arg::<u32>(params, 11),
                    read_arg::<u32>(params, 12),
                    read_arg::<u32>(params, 13),
                    read_arg::<u32>(params, 14),
                    read_arg::<u32>(params, 15),
                    read_arg::<u32>(params, 16),
                    read_arg::<i32>(params, 17),
                    read_arg::<i32>(params, 18),
                    read_arg::<i32>(params, 19),
                )
            })
            else {
                return;
            };
            if let (Some(x), Some(w), Some(s)) =
                (clone_vram(x_ptr), clone_vram(w_ptr), clone_vram(s_ptr))
            {
                let z = if has_zeros != 0 {
                    clone_vram(z_ptr)
                } else {
                    None
                };
                let b = if has_bias != 0 {
                    clone_vram(b_ptr)
                } else {
                    None
                };
                let out_elems = (m as usize).saturating_mul(out_f as usize);
                let mut out =
                    vec![0u8; out_elems.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_int4_linear(
                    &x,
                    &w,
                    &s,
                    z.as_deref(),
                    None,
                    b.as_deref(),
                    &mut out,
                    x_off as usize,
                    w_off as usize,
                    s_off as usize,
                    z_off as usize,
                    b_off as usize,
                    m as usize,
                    out_f as usize,
                    in_f as usize,
                    packed_cols as usize,
                    group_size as usize,
                    num_groups as usize,
                    dt,
                );
                write_vram(out_ptr, &out);
            }
        }
        "fire_cuda_nf4_linear" => {
            // SAFETY: `fire_cuda_nf4_linear` passes 19 typed args.
            let (
                Some(x_ptr),
                Some(w_ptr),
                Some(abs_ptr),
                Some(dq_ptr),
                Some(b_ptr),
                Some(out_ptr),
                Some(x_off),
                Some(w_off),
                Some(abs_off),
                Some(dq_off),
                Some(b_off),
                Some(m),
                Some(out_f),
                Some(in_f),
                Some(blk),
                Some(dq_blk),
                Some(has_dq),
                Some(has_bias),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                    read_arg::<u64>(params, 9),
                    read_arg::<u64>(params, 10),
                    read_arg::<u32>(params, 11),
                    read_arg::<u32>(params, 12),
                    read_arg::<u32>(params, 13),
                    read_arg::<u64>(params, 14),
                    read_arg::<u64>(params, 15),
                    read_arg::<i32>(params, 16),
                    read_arg::<i32>(params, 17),
                    read_arg::<i32>(params, 18),
                )
            })
            else {
                return;
            };
            if let (Some(x), Some(w), Some(abs)) =
                (clone_vram(x_ptr), clone_vram(w_ptr), clone_vram(abs_ptr))
            {
                let dq = if has_dq != 0 {
                    clone_vram(dq_ptr)
                } else {
                    None
                };
                let b = if has_bias != 0 {
                    clone_vram(b_ptr)
                } else {
                    None
                };
                let out_elems = (m as usize).saturating_mul(out_f as usize);
                let mut out =
                    vec![0u8; out_elems.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_nf4_linear(
                    &x,
                    &w,
                    &abs,
                    dq.as_deref(),
                    b.as_deref(),
                    &mut out,
                    x_off as usize,
                    w_off as usize,
                    abs_off as usize,
                    dq_off as usize,
                    b_off as usize,
                    m as usize,
                    out_f as usize,
                    in_f as usize,
                    blk as usize,
                    dq_blk as usize,
                    false,
                    dt,
                );
                write_vram(out_ptr, &out);
            }
        }
        "fire_cuda_fake_quantize_per_tensor" => {
            // SAFETY: `fire_cuda_fake_quantize_per_tensor` passes 11 typed args.
            let (
                Some(x_ptr),
                Some(out_ptr),
                Some(mask_ptr),
                Some(x_off),
                Some(n),
                Some(scale),
                Some(zp),
                Some(qmin),
                Some(qmax),
                Some(write_mask),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<f32>(params, 5),
                    read_arg::<i32>(params, 6),
                    read_arg::<i32>(params, 7),
                    read_arg::<i32>(params, 8),
                    read_arg::<i32>(params, 9),
                    read_arg::<i32>(params, 10),
                )
            })
            else {
                return;
            };
            if let Some(x) = clone_vram(x_ptr) {
                let n_u = n as usize;
                let mut out =
                    vec![0u8; n_u.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                let mut mb = (write_mask != 0).then(|| vec![0u8; n_u]);
                mock_math::eval_fake_quantize_per_tensor(
                    &x,
                    &mut out,
                    mb.as_deref_mut(),
                    x_off as usize,
                    n_u,
                    scale,
                    zp,
                    qmin,
                    qmax,
                    dt,
                );
                write_vram(out_ptr, &out);
                if let Some(m_bytes) = mb.as_deref() {
                    write_vram(mask_ptr, m_bytes);
                }
            }
        }
        "fire_cuda_cdist_fwd" => {
            // SAFETY: `fire_cuda_cdist_fwd` passes 11 typed args.
            let (
                Some(x1_ptr),
                Some(x2_ptr),
                Some(out_ptr),
                Some(x1_off),
                Some(x2_off),
                Some(batch),
                Some(n1),
                Some(n2),
                Some(d),
                Some(p),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u32>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<u32>(params, 7),
                    read_arg::<u32>(params, 8),
                    read_arg::<f32>(params, 9),
                    read_arg::<i32>(params, 10),
                )
            })
            else {
                return;
            };
            let x1 = clone_vram(x1_ptr).unwrap_or_default();
            let x2 = clone_vram(x2_ptr).unwrap_or_default();
            let out_elems = (batch as usize)
                .saturating_mul(n1 as usize)
                .saturating_mul(n2 as usize);
            let mut out =
                vec![0u8; out_elems.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
            mock_math::eval_cdist(
                &x1,
                &x2,
                &mut out,
                x1_off as usize,
                x2_off as usize,
                batch as usize,
                n1 as usize,
                n2 as usize,
                d as usize,
                p,
                dt,
            );
            write_vram(out_ptr, &out);
        }
        "fire_cuda_special_unary" => {
            // SAFETY: `fire_cuda_special_unary` passes 7 typed args.
            let (Some(x_ptr), Some(out_ptr), Some(x_off), Some(n), Some(op), Some(param), Some(dt)) =
                (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u32>(params, 4),
                        read_arg::<f32>(params, 5),
                        read_arg::<i32>(params, 6),
                    )
                })
            else {
                return;
            };
            if let Some(x) = clone_vram(x_ptr) {
                let n_u = n as usize;
                let mut out =
                    vec![0u8; n_u.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_cuda_special_unary(
                    &x,
                    &mut out,
                    x_off as usize,
                    n_u,
                    op,
                    param,
                    dt,
                );
                write_vram(out_ptr, &out);
            }
        }
        "fire_cuda_special_binary" => {
            // SAFETY: `fire_cuda_special_binary` passes 8 typed args.
            let (
                Some(a_ptr),
                Some(b_ptr),
                Some(out_ptr),
                Some(a_off),
                Some(b_off),
                Some(n),
                Some(op),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return;
            };
            if let (Some(a), Some(b)) = (clone_vram(a_ptr), clone_vram(b_ptr)) {
                let n_u = n as usize;
                let mut out =
                    vec![0u8; n_u.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_cuda_special_binary(
                    &a,
                    &b,
                    &mut out,
                    a_off as usize,
                    b_off as usize,
                    n_u,
                    op,
                    dt,
                );
                write_vram(out_ptr, &out);
            }
        }
        "fire_cuda_bitwise_int" => {
            // SAFETY: `fire_cuda_bitwise_int` passes 8 typed args.
            let (
                Some(a_ptr),
                Some(b_ptr),
                Some(out_ptr),
                Some(a_off),
                Some(b_off),
                Some(n),
                Some(op),
                Some(idt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return;
            };
            if let Some(a) = clone_vram(a_ptr) {
                let b = clone_vram(b_ptr);
                let n_u = n as usize;
                let elem_sz = match idt {
                    0 => 4,
                    1 => 8,
                    _ => 1,
                };
                let mut out = vec![0u8; n_u.saturating_mul(elem_sz)];
                mock_math::eval_bitwise_int(
                    &a,
                    b.as_deref(),
                    &mut out,
                    a_off as usize,
                    b_off as usize,
                    n_u,
                    op,
                    idt,
                );
                write_vram(out_ptr, &out);
            }
        }
        "fire_cuda_searchsorted" => {
            // SAFETY: `fire_cuda_searchsorted` passes 11 typed args.
            let (
                Some(s_ptr),
                Some(v_ptr),
                Some(out_ptr),
                Some(s_off),
                Some(v_off),
                Some(num_rows),
                Some(sorted_rows),
                Some(sorted_len),
                Some(vpr),
                Some(right),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                    read_arg::<i32>(params, 9),
                    read_arg::<i32>(params, 10),
                )
            })
            else {
                return;
            };
            let s = clone_vram(s_ptr).unwrap_or_default();
            if let Some(v) = clone_vram(v_ptr) {
                let total = (num_rows as usize).saturating_mul(vpr as usize);
                let mut out = vec![0u8; total.saturating_mul(4)];
                mock_math::eval_searchsorted(
                    &s,
                    &v,
                    &mut out,
                    s_off as usize,
                    v_off as usize,
                    num_rows as usize,
                    sorted_rows as usize,
                    sorted_len as usize,
                    vpr as usize,
                    right != 0,
                    dt,
                );
                write_vram(out_ptr, &out);
            }
        }
        "fire_cuda_masked_reduce" => {
            // SAFETY: `fire_cuda_masked_reduce` passes 10 typed args.
            let (
                Some(x_ptr),
                Some(m_ptr),
                Some(out_ptr),
                Some(x_off),
                Some(m_off),
                Some(outer),
                Some(axis),
                Some(inner),
                Some(op),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u32>(params, 8),
                    read_arg::<i32>(params, 9),
                )
            })
            else {
                return;
            };
            let x = clone_vram(x_ptr).unwrap_or_default();
            let m = clone_vram(m_ptr).unwrap_or_default();
            let out_elems = (outer as usize).saturating_mul(inner as usize);
            let mut out =
                vec![0u8; out_elems.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
            mock_math::eval_masked_reduce(
                &x,
                &m,
                &mut out,
                x_off as usize,
                m_off as usize,
                outer as usize,
                axis as usize,
                inner as usize,
                op,
                false,
                dt,
            );
            write_vram(out_ptr, &out);
        }
        "cast_17dtype_kernel" => {
            // SAFETY: `cast_17dtype_kernel` passes 9 typed args.
            let (
                Some(src_ptr),
                Some(dst_ptr),
                Some(meta_ptr),
                Some(src_off),
                Some(n),
                Some(rank),
                Some(is_contig),
                Some(src_dt),
                Some(dst_dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u32>(params, 5),
                    read_arg::<i32>(params, 6),
                    read_arg::<i32>(params, 7),
                    read_arg::<i32>(params, 8),
                )
            })
            else {
                return;
            };
            if let Some(src) = clone_vram(src_ptr) {
                let meta = if is_contig == 0 && meta_ptr != 0 {
                    clone_vram(meta_ptr)
                } else {
                    None
                };
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(mock_math::dtype17_elem_bytes(dst_dt))];
                mock_math::eval_cast_dtype17(
                    &src,
                    &mut out,
                    meta.as_deref(),
                    src_off as usize,
                    n_u,
                    rank as usize,
                    is_contig != 0,
                    src_dt,
                    dst_dt,
                );
                write_vram(dst_ptr, &out);
            }
        }
        "contiguous_copy_17dtype_kernel" => {
            // SAFETY: `contiguous_copy_17dtype_kernel` passes 7 typed args.
            let (
                Some(src_ptr),
                Some(dst_ptr),
                Some(meta_ptr),
                Some(src_off),
                Some(n),
                Some(rank),
                Some(elem_bytes),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u32>(params, 5),
                    read_arg::<u32>(params, 6),
                )
            })
            else {
                return;
            };
            if let Some(src) = clone_vram(src_ptr) {
                let meta = if meta_ptr != 0 {
                    clone_vram(meta_ptr)
                } else {
                    None
                };
                let n_u = n as usize;
                let eb = elem_bytes as usize;
                let mut out = vec![0u8; n_u.saturating_mul(eb)];
                mock_math::eval_contiguous_copy17(
                    &src,
                    &mut out,
                    meta.as_deref(),
                    src_off as usize,
                    n_u,
                    rank as usize,
                    eb,
                );
                write_vram(dst_ptr, &out);
            }
        }
        "int17_unary_kernel" => {
            // SAFETY: `int17_unary_kernel` passes 6 typed args.
            let (Some(x_ptr), Some(out_ptr), Some(x_off), Some(n), Some(op), Some(dt17)) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u32>(params, 4),
                    read_arg::<i32>(params, 5),
                )
            }) else {
                return;
            };
            if let Some(x) = clone_vram(x_ptr) {
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(mock_math::dtype17_elem_bytes(dt17))];
                mock_math::eval_int17_unary(&x, &mut out, x_off as usize, n_u, op, dt17);
                write_vram(out_ptr, &out);
            }
        }
        "int17_binary_kernel" => {
            // SAFETY: `int17_binary_kernel` passes 8 typed args.
            let (
                Some(a_ptr),
                Some(b_ptr),
                Some(out_ptr),
                Some(a_off),
                Some(b_off),
                Some(n),
                Some(op),
                Some(dt17),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return;
            };
            if let (Some(a), Some(b)) = (clone_vram(a_ptr), clone_vram(b_ptr)) {
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(mock_math::dtype17_elem_bytes(dt17))];
                mock_math::eval_int17_binary(
                    &a,
                    &b,
                    &mut out,
                    a_off as usize,
                    b_off as usize,
                    n_u,
                    op,
                    dt17,
                );
                write_vram(out_ptr, &out);
            }
        }
        "int17_bitwise_kernel" => {
            // SAFETY: `int17_bitwise_kernel` passes 8 typed args.
            let (
                Some(a_ptr),
                Some(b_ptr),
                Some(out_ptr),
                Some(a_off),
                Some(b_off),
                Some(n),
                Some(op),
                Some(dt17),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return;
            };
            if let Some(a) = clone_vram(a_ptr) {
                let b = if b_ptr != 0 { clone_vram(b_ptr) } else { None };
                let n_u = n as usize;
                let mut out = vec![0u8; n_u.saturating_mul(mock_math::dtype17_elem_bytes(dt17))];
                mock_math::eval_int17_bitwise(
                    &a,
                    b.as_deref(),
                    &mut out,
                    a_off as usize,
                    b_off as usize,
                    n_u,
                    op,
                    dt17,
                );
                write_vram(out_ptr, &out);
            }
        }
        "int17_compare_kernel" => {
            // SAFETY: `int17_compare_kernel` passes 8 typed args.
            let (
                Some(a_ptr),
                Some(b_ptr),
                Some(out_ptr),
                Some(a_off),
                Some(b_off),
                Some(n),
                Some(cmp_code),
                Some(dt17),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return;
            };
            if let (Some(a), Some(b)) = (clone_vram(a_ptr), clone_vram(b_ptr)) {
                let n_u = n as usize;
                let mut out = vec![0u8; n_u];
                mock_math::eval_int17_compare(
                    &a,
                    &b,
                    &mut out,
                    a_off as usize,
                    b_off as usize,
                    n_u,
                    cmp_code,
                    dt17,
                );
                write_vram(out_ptr, &out);
            }
        }
        "int17_reduce_kernel" => {
            // SAFETY: `int17_reduce_kernel` passes 9 typed args.
            let (
                Some(x_ptr),
                Some(out_ptr),
                Some(x_off),
                Some(outer),
                Some(axis),
                Some(inner),
                Some(op_code),
                Some(in_dt17),
                Some(out_dt17),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<i32>(params, 7),
                    read_arg::<i32>(params, 8),
                )
            })
            else {
                return;
            };
            let x = clone_vram(x_ptr).unwrap_or_default();
            let slices = (outer as usize).saturating_mul(inner as usize);
            let mut out = vec![0u8; slices.saturating_mul(mock_math::dtype17_elem_bytes(out_dt17))];
            mock_math::eval_int17_reduce(
                &x,
                &mut out,
                x_off as usize,
                outer as usize,
                axis as usize,
                inner as usize,
                op_code,
                in_dt17,
                out_dt17,
            );
            write_vram(out_ptr, &out);
        }
        "int17_pred_kernel" => {
            // SAFETY: `int17_pred_kernel` passes 11 typed args.
            let (
                Some(x_ptr),
                Some(y_ptr),
                Some(out_ptr),
                Some(x_off),
                Some(y_off),
                Some(n),
                Some(op_code),
                Some(p0),
                Some(p1),
                Some(p2),
                Some(dt17),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<f64>(params, 7),
                    read_arg::<f64>(params, 8),
                    read_arg::<f64>(params, 9),
                    read_arg::<i32>(params, 10),
                )
            })
            else {
                return;
            };
            if let Some(x) = clone_vram(x_ptr) {
                let y = if y_ptr != 0 { clone_vram(y_ptr) } else { None };
                let n_u = n as usize;
                let elem_b = if op_code == 5 {
                    mock_math::dtype17_elem_bytes(dt17)
                } else {
                    1
                };
                let mut out = vec![0u8; n_u.saturating_mul(elem_b)];
                mock_math::eval_int17_pred(
                    &x,
                    y.as_deref(),
                    &mut out,
                    x_off as usize,
                    y_off as usize,
                    n_u,
                    op_code,
                    p0,
                    p1,
                    p2,
                    dt17,
                );
                write_vram(out_ptr, &out);
            }
        }
        "int17_where_kernel" => {
            // SAFETY: `int17_where_kernel` passes 9 typed args.
            let (
                Some(c_ptr),
                Some(a_ptr),
                Some(b_ptr),
                Some(out_ptr),
                Some(c_off),
                Some(a_off),
                Some(b_off),
                Some(n),
                Some(elem_bytes),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u32>(params, 8),
                )
            })
            else {
                return;
            };
            if let (Some(c), Some(a), Some(b)) =
                (clone_vram(c_ptr), clone_vram(a_ptr), clone_vram(b_ptr))
            {
                let n_u = n as usize;
                let eb = elem_bytes as usize;
                let mut out = vec![0u8; n_u.saturating_mul(eb)];
                mock_math::eval_int17_where(
                    &c,
                    &a,
                    &b,
                    &mut out,
                    c_off as usize,
                    a_off as usize,
                    b_off as usize,
                    n_u,
                    eb,
                );
                write_vram(out_ptr, &out);
            }
        }
        "int17_gather_kernel" => {
            // SAFETY: `int17_gather_kernel` passes 12 typed args.
            let (
                Some(x_ptr),
                Some(idx_ptr),
                Some(out_ptr),
                Some(err_ptr),
                Some(x_off),
                Some(idx_off),
                Some(outer),
                Some(src_dim),
                Some(idx_dim),
                Some(inner),
                Some(idx_is_i64),
                Some(elem_bytes),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                    read_arg::<u64>(params, 9),
                    read_arg::<i32>(params, 10),
                    read_arg::<u32>(params, 11),
                )
            })
            else {
                return;
            };
            if let (Some(x), Some(idx)) = (clone_vram(x_ptr), clone_vram(idx_ptr)) {
                let total = (outer as usize)
                    .saturating_mul(idx_dim as usize)
                    .saturating_mul(inner as usize);
                let eb = elem_bytes as usize;
                let mut out = vec![0u8; total.saturating_mul(eb)];
                let oob = mock_math::eval_int17_gather(
                    &x,
                    &idx,
                    &mut out,
                    x_off as usize,
                    idx_off as usize,
                    outer as usize,
                    src_dim as usize,
                    idx_dim as usize,
                    inner as usize,
                    idx_is_i64 != 0,
                    eb,
                );
                write_vram(out_ptr, &out);
                if oob && err_ptr != 0 {
                    write_vram(err_ptr, &1u32.to_le_bytes());
                }
            }
        }
        "int17_index_select_kernel" => {
            // SAFETY: `int17_index_select_kernel` passes 12 typed args.
            let (
                Some(x_ptr),
                Some(idx_ptr),
                Some(out_ptr),
                Some(err_ptr),
                Some(x_off),
                Some(idx_off),
                Some(outer),
                Some(src_dim),
                Some(idx_len),
                Some(inner),
                Some(idx_is_i64),
                Some(elem_bytes),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                    read_arg::<u64>(params, 9),
                    read_arg::<i32>(params, 10),
                    read_arg::<u32>(params, 11),
                )
            })
            else {
                return;
            };
            if let (Some(x), Some(idx)) = (clone_vram(x_ptr), clone_vram(idx_ptr)) {
                let total = (outer as usize)
                    .saturating_mul(idx_len as usize)
                    .saturating_mul(inner as usize);
                let eb = elem_bytes as usize;
                let mut out = vec![0u8; total.saturating_mul(eb)];
                let oob = mock_math::eval_int17_index_select(
                    &x,
                    &idx,
                    &mut out,
                    x_off as usize,
                    idx_off as usize,
                    outer as usize,
                    src_dim as usize,
                    idx_len as usize,
                    inner as usize,
                    idx_is_i64 != 0,
                    eb,
                );
                write_vram(out_ptr, &out);
                if oob && err_ptr != 0 {
                    write_vram(err_ptr, &1u32.to_le_bytes());
                }
            }
        }
        _ => {
            // SAFETY: `params` is a valid CUDA launch parameter array for the kernel named
            // by `kernel_name`, and `clone_vram`/`write_vram` access the mock VRAM map safely.
            let handled = unsafe {
                super::training_mock::try_eval_mock_nanochat_kernel(
                    kernel_name,
                    params,
                    clone_vram,
                    write_vram,
                )
            };
            if !handled {
                // SAFETY: Same contract for Wave 2 (`P2`) CUDA kernels.
                let p2_handled = unsafe {
                    super::flash_mock_tests::try_eval_mock_p2_kernel(
                        kernel_name,
                        params,
                        clone_vram,
                        write_vram,
                    )
                };
                if !p2_handled {
                    // SAFETY: Same contract for performance-v5 CUDA kernels.
                    let _ = unsafe {
                        super::mock_dispatch_perf::try_eval_mock_perf_kernel(
                            kernel_name,
                            grid,
                            params,
                        )
                    };
                }
            }
        }
    }
}
