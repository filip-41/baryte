//! Parsers, stream processors, and streaming writers for supported structured data formats.

/// Parallel SIMD CSV/TSV reader, schema sniffer, and streaming writer.
#[cfg(feature = "fmt-csv")]
pub mod csv;
/// Strict RFC 8259 JSON parser (single-thread and parallel single-document), parallel NDJSON /
/// RFC 7464 / concatenated stream engine, and streaming JSON/NDJSON/RFC 7464 writers.
#[cfg(feature = "fmt-json")]
pub mod json;
/// Native parallel Apache Parquet reader with Page Index pruning and dictionary pushdown.
#[cfg(feature = "fmt-parquet")]
pub mod parquet;
/// Streaming `.xlsx`/`.xlsm` and `.ods` spreadsheet reader, formula engine, and surgical writeback.
#[cfg(feature = "fmt-sheet")]
pub mod sheet;
/// XML 1.0 + Namespaces lossless Concrete Syntax Tree (CST) parser, tape projector, and edit driver.
#[cfg(feature = "fmt-xml")]
pub mod xml;
/// YAML 1.2 lossless Concrete Syntax Tree (CST) parser, tape projector, and edit driver.
#[cfg(feature = "fmt-yaml")]
pub mod yaml;

use alloc::boxed::Box;

use crate::model::format::{CapFlags, FormatId};
use crate::model::write::{FormatWriter, WriteError, WriteOptions};

#[cfg(feature = "__columnar")]
use crate::model::write::FormatBatchWriter;

/// Constructs a streaming [`FormatWriter`] for `fmt`, validating `opts` against `fmt.caps()`.
pub fn make_tree_writer(
    fmt: FormatId,
    opts: WriteOptions,
) -> Result<Box<dyn FormatWriter>, WriteError> {
    let caps = fmt.caps();
    if !caps.flags.contains(CapFlags::WRITE_TREE) {
        return Err(WriteError::BadOption(
            "tree output writer is not implemented for this format",
        ));
    }
    if opts.tab && !caps.flags.contains(CapFlags::WRITE_PRETTY) {
        return Err(WriteError::BadOption(
            "--tab is not supported for this output format",
        ));
    }
    match fmt {
        #[cfg(feature = "fmt-json")]
        FormatId::Json | FormatId::Ndjson | FormatId::Rfc7464 => {
            Ok(Box::new(json::write::JsonWriter::new(fmt, opts)?))
        }
        _ => Err(WriteError::BadOption(
            "tree output writer feature is not enabled for this format",
        )),
    }
}

/// Constructs a streaming columnar [`FormatBatchWriter`] for `fmt`, validating `opts` against
/// `fmt.caps()`.
#[cfg(feature = "__columnar")]
pub fn make_batch_writer(
    fmt: FormatId,
    opts: WriteOptions,
) -> Result<Box<dyn FormatBatchWriter>, WriteError> {
    let caps = fmt.caps();
    if !caps.flags.contains(CapFlags::WRITE_BATCH) {
        return Err(WriteError::BadOption(
            "batch output writer is not implemented for this format",
        ));
    }
    if opts.tab && !caps.flags.contains(CapFlags::WRITE_PRETTY) {
        return Err(WriteError::BadOption(
            "--tab is not supported for this output format",
        ));
    }
    match fmt {
        #[cfg(feature = "fmt-json")]
        FormatId::Json | FormatId::Ndjson | FormatId::Rfc7464 => {
            Ok(Box::new(json::write::JsonBatchWriter::new(fmt, opts)?))
        }
        #[cfg(feature = "fmt-csv")]
        FormatId::Csv | FormatId::Tsv => Ok(Box::new(csv::write::CsvBatchWriter::new(fmt, opts)?)),
        _ => Err(WriteError::BadOption(
            "batch output writer feature is not enabled for this format",
        )),
    }
}
