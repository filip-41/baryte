//! XML 1.0 + Namespaces lossless Concrete Syntax Tree (CST) parser, tape projector, and
//! byte-preserving edit driver.

#![forbid(unsafe_code)]

/// Lossless XML 1.0 + Namespaces CST parser, tape/facts projector, namespace fixup pass, and
/// edit driver.
pub mod cst;
