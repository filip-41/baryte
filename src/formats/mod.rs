//! Parsers and stream processors for supported structured data formats.

/// Strict RFC 8259 JSON parser (single-thread and parallel single-document) and parallel NDJSON /
/// RFC 7464 / concatenated stream engine.
#[cfg(feature = "fmt-json")]
pub mod json;
