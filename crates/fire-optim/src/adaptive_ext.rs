//! Device-resident adaptive optimizers (`Adam`, `RMSprop`, `Adagrad`, `Adadelta`, `NAdam`,
//! `RAdam`, and `Adafactor`) with multi-`ParamGroup` support, checkpointable `OptimizerStateDict`
//! serialization, exact PyTorch 2.14.1 numerical parity, and zero host-CPU fallbacks on `Device::Igpu`.

pub mod adafactor;
pub mod adam_nadam_radam;
pub mod rmsprop_adagrad_adadelta;

pub use adafactor::*;
pub use adam_nadam_radam::*;
pub use rmsprop_adagrad_adadelta::*;

#[cfg(test)]
mod tests;
