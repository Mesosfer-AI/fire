//! Drop-in learning rate schedulers (`ConstantLR`, `MultiplicativeLR`,
//! `CosineAnnealingWarmRestarts`, `CyclicLR`, `ChainedScheduler`, `SequentialLR`)
//! plus unified [`Scheduler`] trait and [`AnyScheduler`] wrapper matching PyTorch 2.14.1.

pub mod basic_cyclic_warm;
pub mod chained_sequential;

pub use basic_cyclic_warm::*;
pub use chained_sequential::*;

#[cfg(test)]
mod tests;
