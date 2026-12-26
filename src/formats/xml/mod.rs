//! XML 1.0 + Namespaces lossless Concrete Syntax Tree (CST) parser, direct zero-CST
//! `TreeTape` parser, tape projector, and byte-preserving edit driver.

#![forbid(unsafe_code)]

/// Lossless XML 1.0 + Namespaces CST parser, tape/facts projector, namespace fixup pass, and
/// edit driver.
pub mod cst;
mod tape;
/// Streaming XML 1.0 + Namespaces document and columnar batch writers.
pub mod write;

use crate::model::cst::layout::EditError;

pub use cst::{parse_xml_cst, project_xml_tape};
pub use tape::{
    parse_xml_to_tape, parse_xml_to_tape_with_depth, validate_xml, validate_xml_with_depth,
};
#[cfg(feature = "__columnar")]
pub use write::XmlBatchWriter;
pub use write::{XmlWriteOptions, XmlWriter};

/// Validates raw UTF-8 bytes as well-formed, namespace-valid XML 1.0.
pub fn validate(src: &[u8]) -> Result<(), EditError> {
    validate_xml(src)
}
