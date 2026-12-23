//! Parsers and stream processors for supported structured data formats.

/// Strict RFC 8259 JSON parser and parallel NDJSON / RFC 7464 / concatenated stream engine.
#[cfg(feature = "fmt-json")]
pub mod json;
