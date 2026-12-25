//! High-level document editing and query operations built on the lossless CST and columnar engine.

#![forbid(unsafe_code)]

#[cfg(feature = "ops-diff")]
pub mod diff;
#[cfg(feature = "cst")]
pub mod edit;
#[cfg(feature = "ops-query")]
pub mod query;
