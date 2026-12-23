//! Parsers and stream processors for supported structured data formats.

/// Parallel SIMD CSV/TSV reader and schema sniffer.
#[cfg(feature = "fmt-csv")]
pub mod csv;
/// Strict RFC 8259 JSON parser (single-thread and parallel single-document) and parallel NDJSON /
/// RFC 7464 / concatenated stream engine.
#[cfg(feature = "fmt-json")]
pub mod json;
/// Native parallel Apache Parquet reader with Page Index pruning and dictionary pushdown.
#[cfg(feature = "fmt-parquet")]
pub mod parquet;
/// XML 1.0 + Namespaces lossless Concrete Syntax Tree (CST) parser, tape projector, and edit driver.
#[cfg(feature = "fmt-xml")]
pub mod xml;
/// YAML 1.2 lossless Concrete Syntax Tree (CST) parser, tape projector, and edit driver.
#[cfg(feature = "fmt-yaml")]
pub mod yaml;
