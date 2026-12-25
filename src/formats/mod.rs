//! Parsers, stream processors, and streaming writers for supported structured data formats.

/// Zero-dependency Apache Arrow IPC (File & Stream) reader and streaming batch writer.
#[cfg(feature = "fmt-arrow")]
pub mod arrow;
/// RFC 8949 CBOR streaming reader (`TreeTape` + `TreeFacts`) and deterministic writer.
#[cfg(feature = "fmt-cbor")]
pub mod cbor;
/// Parallel SIMD CSV/TSV reader, schema sniffer, and streaming writer.
#[cfg(feature = "fmt-csv")]
pub mod csv;
/// Non-draining multi-format binary, compression, archive, and text stream sniffer.
pub mod detect;
/// Dotenv (`.env`) lossless Concrete Syntax Tree (CST) parser, tape projector, edit driver, and
/// streaming writer.
#[cfg(feature = "fmt-dotenv")]
pub mod dotenv;
/// HCL2 lossless Concrete Syntax Tree (CST) parser, tape projector, edit driver, and streaming writer.
#[cfg(feature = "fmt-hcl")]
pub mod hcl;
/// WHATWG HTML5 tolerant parser, streaming HTML5 writer, and constant-RAM streaming HTML rewriter.
#[cfg(feature = "fmt-html")]
pub mod html;
/// INI configuration format lossless Concrete Syntax Tree (CST) parser, tape projector, edit
/// driver, and streaming writer.
#[cfg(feature = "fmt-ini")]
pub mod ini;
/// Strict RFC 8259 JSON parser (single-thread and parallel single-document), parallel NDJSON /
/// RFC 7464 / concatenated stream engine, and streaming JSON/NDJSON/RFC 7464 writers.
#[cfg(feature = "fmt-json")]
pub mod json;
/// Lua 5.4 data-table lossless Concrete Syntax Tree (CST) parser, tape projector, edit driver,
/// and streaming writer.
#[cfg(feature = "fmt-lua")]
pub mod lua;
/// MessagePack streaming reader (`TreeTape` + `TreeFacts`) and writer.
#[cfg(feature = "fmt-msgpack")]
pub mod msgpack;
/// Native parallel Apache Parquet reader with Page Index pruning and dictionary pushdown.
#[cfg(feature = "fmt-parquet")]
pub mod parquet;
/// Java `.properties` lossless Concrete Syntax Tree (CST) parser, tape projector, edit driver,
/// and streaming writer.
#[cfg(feature = "fmt-properties")]
pub mod properties;
/// Streaming `.xlsx`/`.xlsm` and `.ods` spreadsheet reader, formula engine, and surgical writeback.
#[cfg(feature = "fmt-sheet")]
pub mod sheet;
/// TOML 1.0/1.1 lossless Concrete Syntax Tree (CST) parser, tape projector, edit driver, and streaming writer.
#[cfg(feature = "fmt-toml")]
pub mod toml;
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
        #[cfg(feature = "fmt-toml")]
        FormatId::Toml => Ok(Box::new(toml::write::TomlWriter::new(opts)?)),
        #[cfg(feature = "fmt-hcl")]
        FormatId::Hcl => Ok(Box::new(hcl::write::HclWriter::new(opts)?)),
        #[cfg(feature = "fmt-yaml")]
        FormatId::Yaml => Ok(Box::new(yaml::write::YamlWriter::new(opts)?)),
        #[cfg(feature = "fmt-xml")]
        FormatId::Xml => Ok(Box::new(xml::write::XmlWriter::new(opts)?)),
        #[cfg(feature = "fmt-html")]
        FormatId::Html => Ok(Box::new(html::write::HtmlWriter::new(opts)?)),
        #[cfg(feature = "fmt-ini")]
        FormatId::Ini => Ok(Box::new(ini::write::IniWriter::new(opts)?)),
        #[cfg(feature = "fmt-dotenv")]
        FormatId::Dotenv => Ok(Box::new(dotenv::write::DotenvWriter::new(opts)?)),
        #[cfg(feature = "fmt-properties")]
        FormatId::Properties => Ok(Box::new(properties::write::PropertiesWriter::new(opts)?)),
        #[cfg(feature = "fmt-lua")]
        FormatId::Lua => Ok(Box::new(lua::write::LuaWriter::new(opts)?)),
        #[cfg(feature = "fmt-cbor")]
        FormatId::Cbor => Ok(Box::new(cbor::CborWriter::from_write_options(opts)?)),
        #[cfg(feature = "fmt-msgpack")]
        FormatId::MsgPack => Ok(Box::new(msgpack::MsgPackWriter::from_write_options(opts)?)),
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
        #[cfg(feature = "fmt-yaml")]
        FormatId::Yaml => Ok(Box::new(yaml::write::YamlBatchWriter::new(opts)?)),
        #[cfg(feature = "fmt-xml")]
        FormatId::Xml => Ok(Box::new(xml::write::XmlBatchWriter::new(opts)?)),
        #[cfg(feature = "fmt-parquet")]
        FormatId::Parquet => Ok(Box::new(parquet::write::ParquetBatchWriter::new(opts)?)),
        #[cfg(feature = "fmt-arrow")]
        FormatId::ArrowIpc => Ok(Box::new(arrow::ArrowBatchWriter::from_write_options(opts)?)),
        _ => Err(WriteError::BadOption(
            "batch output writer feature is not enabled for this format",
        )),
    }
}
