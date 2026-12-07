#![forbid(unsafe_code)]
//! Layer 1 foundational metadata types for the Fire deep learning framework.

pub mod device;
pub mod dtype;
pub mod error;
pub mod finfo;
pub mod memory_format;
pub mod rng;
pub mod runtime_state;
pub mod shape;
pub mod stride;

pub use device::{Device, ExecutedBackend};
pub use dtype::DType;
pub use error::{FireError, FireResult};
pub use finfo::{finfo, iinfo, FInfo, IInfo};
pub use memory_format::{
    compute_strides_for_memory_format, is_channels_last_strides_2d, is_channels_last_strides_3d,
    is_contiguous_for_format, suggest_memory_format, MemoryFormat,
};
pub use rng::Generator;
pub use runtime_state::{
    get_default_device, get_default_dtype, get_float32_matmul_precision, get_num_threads,
    get_rng_state_bytes, initial_seed, manual_seed, seed_random, set_default_device,
    set_default_dtype, set_float32_matmul_precision, set_num_threads, set_rng_state_bytes,
    with_default_generator, Float32MatmulPrecision,
};
pub use shape::Shape;
pub use stride::Strides;
