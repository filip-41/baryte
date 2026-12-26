//! YAML 1.2 lossless Concrete Syntax Tree (CST) parser, tape projector, and byte-preserving
//! edit driver.

#![forbid(unsafe_code)]

/// Lossless YAML 1.2 CST parser, scalar codec, tape/facts projector, and edit driver.
pub mod cst;
/// Streaming YAML 1.2 document and columnar batch writers.
pub mod write;

use crate::model::cst::layout::EditError;
use crate::model::cst::source::SourceBuf;

pub use cst::{parse_yaml_cst, project_yaml_tape};
#[cfg(feature = "__columnar")]
pub use write::YamlBatchWriter;
pub use write::{YamlWriteOptions, YamlWriter};

/// Validates raw UTF-8 bytes as YAML 1.2.
pub fn validate(src: &[u8]) -> Result<(), EditError> {
    let tree = parse_yaml_cst(SourceBuf::from_utf8(src.to_vec())?)?;
    project_yaml_tape(&tree).map(|_| ())
}
