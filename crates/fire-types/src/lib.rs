#![forbid(unsafe_code)]
//! Layer 1 foundational metadata types for the Fire deep learning framework.

pub mod device;
pub mod dtype;
pub mod error;
pub mod finfo;
pub mod rng;
pub mod shape;
pub mod stride;

pub use device::{Device, ExecutedBackend};
pub use dtype::DType;
pub use error::{FireError, FireResult};
pub use finfo::{finfo, iinfo, FInfo, IInfo};
pub use rng::Generator;
pub use shape::Shape;
pub use stride::Strides;
