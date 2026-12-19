use super::kernels::*;
use crate::{BinaryOp, ReduceOp, UnaryOp};
use fire_types::DType;
use std::collections::HashSet;

#[test]
fn full_hip_kernel_catalog_declares_56_standalone_entry_points() {
    let catalog = full_kernel_catalog();
    assert_eq!(catalog.len(), 56);
    assert!(catalog.len() >= 31);

    let names = rocm_kernel_names();
    assert_eq!(names.len(), catalog.len());
    let unique: HashSet<&str> = names.iter().copied().collect();
    assert_eq!(unique.len(), catalog.len(), "kernel names must be unique");

    for &(entry, src) in catalog {
        assert!(!src.is_empty());
        let sig = format!(r#"extern "C" __global__ void {entry}("#);
        assert!(
            src.contains(&sig),
            "HIP kernel source for '{entry}' missing expected signature '{sig}'"
        );
        assert!(
            !src.contains("#include"),
            "HIP kernel '{entry}' must be #include-free for standalone HIPRTC compilation"
        );
    }
}

#[test]
fn rocm_op_codes_and_dtype_codes_are_unique_and_valid() {
    let all_unary = [
        UnaryOp::Neg,
        UnaryOp::Abs,
        UnaryOp::Exp,
        UnaryOp::Log,
        UnaryOp::Sqrt,
        UnaryOp::Rsqrt,
        UnaryOp::Silu,
        UnaryOp::Gelu,
        UnaryOp::Relu,
        UnaryOp::Tanh,
        UnaryOp::Sigmoid,
        UnaryOp::Sin,
        UnaryOp::Cos,
        UnaryOp::Square,
        UnaryOp::Reciprocal,
        UnaryOp::Asin,
        UnaryOp::Acos,
        UnaryOp::Atan,
        UnaryOp::Sinh,
        UnaryOp::Cosh,
        UnaryOp::Erf,
        UnaryOp::Erfc,
        UnaryOp::Expm1,
        UnaryOp::Log1p,
        UnaryOp::Floor,
        UnaryOp::Ceil,
        UnaryOp::Round,
        UnaryOp::Trunc,
        UnaryOp::Sign,
        UnaryOp::Acosh,
        UnaryOp::Asinh,
        UnaryOp::Atanh,
    ];
    let unary_codes: HashSet<u32> = all_unary.iter().map(|&op| rocm_unary_op_code(op)).collect();
    assert_eq!(unary_codes.len(), all_unary.len());

    let all_binary = [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Maximum,
        BinaryOp::Minimum,
    ];
    let binary_codes: HashSet<u32> = all_binary
        .iter()
        .map(|&op| rocm_binary_op_code(op))
        .collect();
    assert_eq!(binary_codes.len(), all_binary.len());

    let all_reduce = [ReduceOp::Sum, ReduceOp::Mean, ReduceOp::Var, ReduceOp::Max];
    let reduce_codes: HashSet<u32> = all_reduce
        .iter()
        .map(|&op| rocm_reduce_op_code(op))
        .collect();
    assert_eq!(reduce_codes.len(), all_reduce.len());

    assert_eq!(rocm_float_dtype_code(DType::F32).expect("f32"), 0);
    assert_eq!(rocm_float_dtype_code(DType::F16).expect("f16"), 1);
    assert_eq!(rocm_float_dtype_code(DType::BF16).expect("bf16"), 2);
    assert_eq!(rocm_float_dtype_code(DType::F8E4M3Fn).expect("f8e4m3"), 3);
    assert_eq!(rocm_float_dtype_code(DType::F8E5M2).expect("f8e5m2"), 4);
    assert!(rocm_float_dtype_code(DType::I32).is_err());
}

#[test]
fn f8e4m3fn_nan_payload_matches_canonical_7ff00000() {
    let start = HIP_DTYPE_HEADER
        .find("fire_f8e4m3fn_to_f32")
        .expect("fire_f8e4m3fn_to_f32 must exist in HIP_DTYPE_HEADER");
    let end = HIP_DTYPE_HEADER[start..]
        .find("fire_f32_to_f8e4m3fn")
        .expect("fire_f32_to_f8e4m3fn must follow fire_f8e4m3fn_to_f32");
    let fn_body = &HIP_DTYPE_HEADER[start..start + end];
    assert!(
        fn_body.contains("0x7FF00000u"),
        "fire_f8e4m3fn_to_f32 must emit canonical 0x7FF00000u NaN payload"
    );
    assert!(
        !fn_body.contains("0x7FC00000u"),
        "fire_f8e4m3fn_to_f32 must not use 0x7FC00000u"
    );
}

#[test]
fn hip_kernels_enforce_fp32_sdpa_and_wave10_parity_invariants() {
    // C3: fire_hip_sdpa_tiled_fwd accumulates in FP32 and writes `out` only once after the K loop.
    let sdpa_start = HIP_ATTENTION_SRC
        .find("fire_hip_sdpa_tiled_fwd")
        .expect("fire_hip_sdpa_tiled_fwd must exist");
    let sdpa_end = HIP_ATTENTION_SRC[sdpa_start..]
        .find("fire_hip_rope_fwd")
        .expect("fire_hip_rope_fwd must follow");
    let sdpa_body = &HIP_ATTENTION_SRC[sdpa_start..sdpa_start + sdpa_end];
    assert!(sdpa_body.contains("float acc = 0.0f;"));
    assert_eq!(
        sdpa_body.matches("fire_store_elem(out,").count(),
        1,
        "fire_hip_sdpa_tiled_fwd must quantize/store to `out` exactly once after K loop"
    );
    assert!(
        !sdpa_body.contains("fire_load_elem(out,"),
        "fire_hip_sdpa_tiled_fwd must never read intermediate sums back from `out`"
    );

    // Minor #6: conv2d guards against c_in < groups || c_out < groups.
    assert!(HIP_VISION_SRC.contains("groups == 0u || c_in < groups || c_out < groups"));
    // Minor #7: pool2d latches the first NaN.
    assert!(HIP_VISION_SRC.contains(
        "(!found) || (fire_isnan_f32(v) && !fire_isnan_f32(best)) || (!fire_isnan_f32(best) && v > best)"
    ));

    // M6 + M11: cdist p==0 propagates NaN, uses fire_isinf_f32(p_norm), and scales L2/Lp by max_abs.
    assert!(!HIP_TENSOR_OPS_SRC.contains("p_norm > 1.0e30f"));
    assert!(HIP_TENSOR_OPS_SRC.contains("fire_isinf_f32(p_norm)"));
    assert!(HIP_TENSOR_OPS_SRC.contains("/ max_abs"));
    // M10: logcumsumexp inf guard & searchsorted NaN -> seq_len.
    assert!(HIP_TENSOR_OPS_SRC.contains("fire_isinf_f32(hi) ? hi"));
    assert!(HIP_TENSOR_OPS_SRC.contains("if (fire_isnan_f32(target))"));

    // M8: bitwise_int uses unsigned left shift and [0, 64) range check (no & 63LL wrap).
    assert!(!HIP_SPECIAL_BITWISE_MASKED_SRC.contains("bv & 63LL"));
    assert!(HIP_SPECIAL_BITWISE_MASKED_SRC
        .contains("((unsigned long long)av) << (unsigned long long)bv"));

    // M10: digamma signed zero, i0 inf, entr NaN-first, logaddexp/logaddexp2 inf guard.
    assert!(HIP_SPECIAL_BITWISE_MASKED_SRC
        .contains("if (x == 0.0f) return copysignf(fire_u32_to_f32(0x7F800000u), -x);"));
    assert!(HIP_SPECIAL_BITWISE_MASKED_SRC
        .contains("if (fire_isinf_f32(ax)) return fire_u32_to_f32(0x7F800000u);"));
    assert!(HIP_SPECIAL_BITWISE_MASKED_SRC.contains("float h = expf(0.5f * ax);"));
    assert!(HIP_SPECIAL_BITWISE_MASKED_SRC.contains("return (h / sqrtf(ax)) * poly * h;"));
    assert!(!HIP_SPECIAL_BITWISE_MASKED_SRC.contains("(expf(ax) / sqrtf(ax))"));
    assert!(HIP_SPECIAL_BITWISE_MASKED_SRC.contains("if (fire_isnan_f32(v)) r = v;"));
    assert!(HIP_SPECIAL_BITWISE_MASKED_SRC.contains("fire_isinf_f32(hi) ? hi"));

    // Minor #5: masked_reduce empty Max/Min return -inf/+inf.
    let mr_start = HIP_SPECIAL_BITWISE_MASKED_SRC
        .find("fire_hip_masked_reduce")
        .expect("fire_hip_masked_reduce must exist");
    let mr_body = &HIP_SPECIAL_BITWISE_MASKED_SRC[mr_start..];
    assert!(mr_body.contains("(count > 0ULL) ? best_max : fire_u32_to_f32(0xFF800000u)"));
    assert!(mr_body.contains("(count > 0ULL) ? best_min : fire_u32_to_f32(0x7F800000u)"));
}
