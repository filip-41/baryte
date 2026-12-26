//! XML 1.0 + Namespaces lossless Concrete Syntax Tree (CST) parser, direct zero-CST
//! `TreeTape` parser, tape projector, and byte-preserving edit driver.

#![forbid(unsafe_code)]

/// Lossless XML 1.0 + Namespaces CST parser, tape/facts projector, namespace fixup pass, and
/// edit driver.
pub mod cst;
mod tape;
/// Streaming XML 1.0 + Namespaces document and columnar batch writers.
pub mod write;

pub use tape::{
    parse_xml_to_tape, parse_xml_to_tape_with_depth, validate_xml, validate_xml_with_depth,
};
