//! C-ABI shared library binding exposing the Fire Rust deep learning core to Python and C/C++.
//!
//! All `extern "C"` entrypoints trap Rust panics at the FFI boundary via `catch_unwind` and
//! surface structured error diagnostics via `fire_last_error` / `fire_last_error_code`.

pub mod adv_dist_vision_api;
pub mod adv_func_quant_api;
pub mod comp_special_api;
pub mod comp_tensor_linalg_api;
pub mod compile_api;
pub mod compile_wave12_api;
pub mod data_amp_api;
pub mod dist_api;
pub mod dlpack_api;
pub mod dropin_subsystems_api;
pub mod dropin_tensor_api;
pub mod handles;
pub mod high_priority_api;
pub mod indexing_api;
pub mod linalg_fft_api;
pub mod longtail_sys_api;
pub mod longtail_tensor_api;
pub mod med_nn_optim_api;
pub mod nn_optim_api;
pub mod ops_api;
pub mod subsystems_api;
pub mod surface_subsystems_api;
pub mod surface_tensor_api;
pub mod tensor_api;
pub mod wave14_sys_compile_api;
pub mod wave14_tensor_attn_api;
