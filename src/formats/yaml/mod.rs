//! YAML 1.2 lossless Concrete Syntax Tree (CST) parser, tape projector, and byte-preserving
//! edit driver.

#![forbid(unsafe_code)]

/// Lossless YAML 1.2 CST parser, scalar codec, tape/facts projector, and edit driver.
pub mod cst;
/// Streaming YAML 1.2 document and columnar batch writers.
pub mod write;
