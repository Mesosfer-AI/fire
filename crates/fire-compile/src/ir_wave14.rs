//! Extended SSA graph builder methods, shape/dtype inference validators, and
//! forward + liveness test coverage for extended [`crate::ir::IrOp`] variants.

mod builder_attn_moe_spatial;
mod builder_scan_index_math;
mod shape_validators;
#[cfg(test)]
mod tests;

pub use shape_validators::{
    FLEX_SCORE_MOD_ALIBI, FLEX_SCORE_MOD_CAUSAL, FLEX_SCORE_MOD_NOOP,
    FLEX_SCORE_MOD_SLIDING_WINDOW, FLEX_SCORE_MOD_SOFTCAP, FLEX_SCORE_MOD_SOFTCAP_CAUSAL,
};

pub(crate) use shape_validators::{infer_rope_shape, validate_flex_attention_params};
