use super::kernels_core_ext::*;
use crate::cuda::kernels::core_kernel_catalog;
use crate::cuda::kernels_spatial_fft::wave12_kernel_catalog;
use crate::ReduceOp;
use fire_types::DType;
use std::collections::HashSet;

fn assert_balanced_delimiters(entry: &str, src: &str) {
    let mut stack: Vec<char> = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    for ch in src.chars() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' | '(' | '[' => stack.push(ch),
            '}' => assert_eq!(
                stack.pop(),
                Some('{'),
                "unbalanced '}}' in kernel '{entry}'"
            ),
            ')' => assert_eq!(stack.pop(), Some('('), "unbalanced ')' in kernel '{entry}'"),
            ']' => assert_eq!(stack.pop(), Some('['), "unbalanced ']' in kernel '{entry}'"),
            _ => {}
        }
    }
    assert!(
        !in_string,
        "unterminated string literal in kernel '{entry}'"
    );
    assert!(
        stack.is_empty(),
        "unclosed delimiter(s) {stack:?} in kernel '{entry}'"
    );
}

#[test]
fn full_kernel_catalog_is_standalone_unique_balanced_and_complete() {
    let ext = extended_kernel_catalog();
    assert_eq!(ext.len(), 31);

    let full = full_kernel_catalog();
    assert!(full.len() >= 31);
    assert_eq!(
        full.len(),
        core_kernel_catalog().len() + ext.len() + wave12_kernel_catalog().len()
    );

    let names = cuda_kernel_names();
    assert_eq!(names.len(), full.len());

    let mut seen = HashSet::new();
    for &(entry, src) in &full {
        assert!(
            seen.insert(entry),
            "duplicate kernel entry symbol '{entry}' in full_kernel_catalog"
        );
        assert!(!src.is_empty(), "empty CUDA source for '{entry}'");
        assert!(
            !src.contains("#include"),
            "kernel '{entry}' must compile standalone via NVRTC with zero #include directives"
        );

        let sig = format!(r#"extern "C" __global__ void {entry}("#);
        let sig_pos = src
            .find(&sig)
            .unwrap_or_else(|| panic!("kernel '{entry}' missing expected signature '{sig}'"));
        let after_sig = &src[sig_pos + sig.len()..];
        let close_paren = after_sig
            .find(')')
            .unwrap_or_else(|| panic!("kernel '{entry}' parameter list missing ')'"));
        let params = after_sig[..close_paren].trim();
        assert!(
            !params.is_empty(),
            "kernel '{entry}' should declare typed parameters"
        );
        let after_params = after_sig[close_paren + 1..].trim_start();
        assert!(
            after_params.starts_with('{'),
            "kernel '{entry}' signature must be followed by a function body"
        );

        assert_balanced_delimiters(entry, src);
    }
    assert_eq!(seen.len(), 56);
}

#[test]
fn extended_opcodes_and_int_dtype_codes_are_unique_and_valid() {
    let reduce_codes: HashSet<u32> = [
        CudaReduceOp::Sum,
        CudaReduceOp::Mean,
        CudaReduceOp::Var,
        CudaReduceOp::Max,
        CudaReduceOp::Min,
    ]
    .iter()
    .map(|op| op.code())
    .collect();
    assert_eq!(reduce_codes.len(), 5);
    assert_eq!(CudaReduceOp::from(ReduceOp::Sum), CudaReduceOp::Sum);
    assert_eq!(CudaReduceOp::from(ReduceOp::Mean), CudaReduceOp::Mean);
    assert_eq!(CudaReduceOp::from(ReduceOp::Var), CudaReduceOp::Var);
    assert_eq!(CudaReduceOp::from(ReduceOp::Max), CudaReduceOp::Max);

    let special_unary: HashSet<u32> = [
        CudaSpecialUnaryOp::Erf,
        CudaSpecialUnaryOp::Erfc,
        CudaSpecialUnaryOp::Erfinv,
        CudaSpecialUnaryOp::Exp2,
        CudaSpecialUnaryOp::Log2,
        CudaSpecialUnaryOp::Log10,
        CudaSpecialUnaryOp::Expm1,
        CudaSpecialUnaryOp::Log1p,
        CudaSpecialUnaryOp::Lgamma,
        CudaSpecialUnaryOp::Digamma,
        CudaSpecialUnaryOp::Logit,
        CudaSpecialUnaryOp::Expit,
        CudaSpecialUnaryOp::Sinc,
        CudaSpecialUnaryOp::Ndtr,
        CudaSpecialUnaryOp::NdtrInv,
        CudaSpecialUnaryOp::BesselJ0,
        CudaSpecialUnaryOp::BesselJ1,
        CudaSpecialUnaryOp::BesselI0,
        CudaSpecialUnaryOp::BesselI1,
        CudaSpecialUnaryOp::Entr,
    ]
    .iter()
    .map(|op| op.code())
    .collect();
    assert_eq!(special_unary.len(), 20);

    let special_binary: HashSet<u32> = [
        CudaSpecialBinaryOp::Xlogy,
        CudaSpecialBinaryOp::Xlog1py,
        CudaSpecialBinaryOp::LogAddExp,
        CudaSpecialBinaryOp::LogAddExp2,
        CudaSpecialBinaryOp::Hypot,
        CudaSpecialBinaryOp::Atan2,
        CudaSpecialBinaryOp::Pow,
        CudaSpecialBinaryOp::Beta,
        CudaSpecialBinaryOp::Copysign,
        CudaSpecialBinaryOp::Fmod,
    ]
    .iter()
    .map(|op| op.code())
    .collect();
    assert_eq!(special_binary.len(), 10);

    let bitwise: HashSet<u32> = [
        CudaBitwiseOp::And,
        CudaBitwiseOp::Or,
        CudaBitwiseOp::Xor,
        CudaBitwiseOp::Not,
        CudaBitwiseOp::LeftShift,
        CudaBitwiseOp::RightShift,
    ]
    .iter()
    .map(|op| op.code())
    .collect();
    assert_eq!(bitwise.len(), 6);

    let masked: HashSet<u32> = [
        CudaMaskedReduceOp::Sum,
        CudaMaskedReduceOp::Mean,
        CudaMaskedReduceOp::Var,
        CudaMaskedReduceOp::Max,
        CudaMaskedReduceOp::Min,
        CudaMaskedReduceOp::Prod,
    ]
    .iter()
    .map(|op| op.code())
    .collect();
    assert_eq!(masked.len(), 6);

    assert_eq!(cuda_int_dtype_code(DType::I32).unwrap(), 0);
    assert_eq!(cuda_int_dtype_code(DType::I64).unwrap(), 1);
    assert_eq!(cuda_int_dtype_code(DType::I8).unwrap(), 2);
    assert_eq!(cuda_int_dtype_code(DType::U8).unwrap(), 3);
    assert_eq!(cuda_int_dtype_code(DType::Bool).unwrap(), 4);
    assert!(cuda_int_dtype_code(DType::F32).is_err());
    assert!(cuda_int_dtype_code(DType::F16).is_err());
}

#[test]
fn cuda_wave10_kernels_enforce_parity_invariants() {
    // Minor #4: embedding forward must NOT zero out padding_idx (matches PyTorch F.embedding).
    assert!(
        !CUDA_EMBEDDING_FWD_SRC.contains("tok != padding_idx"),
        "fire_cuda_embedding_fwd must read weight[padding_idx] in forward"
    );
    // M6 + M11: cdist propagates NaN at p==0 and uses two-pass max_abs scaling for L2/Lp.
    assert!(CUDA_CDIST_FWD_SRC.contains("if (isnan(diff))"));
    assert!(CUDA_CDIST_FWD_SRC.contains("max_abs"));
    assert!(CUDA_CDIST_FWD_SRC.contains("/ max_abs"));
    // M11: digamma signed zero + fractional reduction before tanf.
    assert!(CUDA_SPECIAL_UNARY_SRC
        .contains("if (x == 0.0f) return copysignf(__uint_as_float(0x7F800000u), -x);"));
    assert!(CUDA_SPECIAL_UNARY_SRC.contains("float frac = x - floorf(x);"));
    // M11: logit clamps whenever param >= 0.0f (allowing eps=Some(0.0)).
    assert!(CUDA_SPECIAL_UNARY_SRC.contains("if (param >= 0.0f && !isnan(z))"));
    // M11: beta tracks Gamma signs via fire_lgamma_sign.
    assert!(CUDA_SPECIAL_BINARY_SRC.contains("fire_lgamma_sign"));
    assert!(CUDA_SPECIAL_BINARY_SRC
        .contains("fire_lgamma_sign(x) * fire_lgamma_sign(y) * fire_lgamma_sign(x + y)"));
}
