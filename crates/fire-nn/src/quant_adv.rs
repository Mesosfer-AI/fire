//! Low-bit quantization layers (`Int4Linear`, `Nf4Linear`), PTQ observers (`MinMaxObserver`,
//! `MovingAverageMinMaxObserver`, `PerChannelMinMaxObserver`, `HistogramObserver`),
//! `FakeQuantize`, and `DynamicQuantizedLinear`.

pub mod fake_dynamic_quant;
pub mod int4_nf4_linear;
pub mod observers;

pub use fake_dynamic_quant::*;
pub use int4_nf4_linear::*;
pub use observers::*;

#[cfg(test)]
mod tests;
