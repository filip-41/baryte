//! High-level document editing and query operations built on the lossless CST and columnar engine.

#![forbid(unsafe_code)]

#[cfg(feature = "cst")]
pub mod diff;
#[cfg(feature = "cst")]
pub mod edit;
#[cfg(feature = "query-core")]
pub mod query;
#[cfg(feature = "schema-validate")]
pub mod schema;
#[cfg(feature = "dbsty")]
pub mod store;
