//! Single format dispatch gateway (`match FormatId`) for tree readers, multi-doc streaming,
//! validators, columnar batch readers, CST edit drivers, and streaming writers.

#![forbid(unsafe_code)]

use alloc::boxed::Box;
#[cfg(any(feature = "fmt-html", feature = "cst"))]
use alloc::format;
#[cfg(any(feature = "fmt-parquet", feature = "fmt-arrow"))]
use alloc::sync::Arc;
#[cfg(feature = "__columnar")]
use alloc::{string::String, vec::Vec};

#[allow(unused_imports)]
use crate::formats as fmts;
use crate::host::{CancelToken, Executor};
#[cfg(feature = "__columnar")]
use crate::model::columnar::{LogicalType, OwnedBatch};
#[cfg(feature = "cst")]
use crate::model::cst::{driver::CstEditDriver, layout::EditError, source::SourceBuf};
use crate::model::facts::TreeFacts;
use crate::model::format::{CapFlags as C, FormatId as F};
#[cfg(feature = "__columnar")]
use crate::model::write::FormatBatchWriter;
use crate::model::write::{FormatWriter, WriteError, WriteOptions};
use crate::model::{SourceError, SourceErrorKind as K, TreeTape};

/// Format-agnostic options passed to dispatch readers and validators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ReadOptions {
    /// Preserve semantic facts (`TreeFacts`) when `true`; allow direct zero-CST fast paths
    /// (e.g. `toml::parse_toml_tape`) when `false`.
    pub preserve_facts: bool,
    /// Optional delimited field separator override (`None` uses `,` for CSV and `\t` for TSV).
    pub delimiter: Option<u8>,
}

/// Columnar tabular scan output returned by [`read_table_batches`].
#[cfg(feature = "__columnar")]
#[derive(Debug)]
pub struct TableBatches {
    /// Column names in output order.
    pub names: Vec<String>,
    /// Logical column types matching `names`.
    pub schema: Vec<LogicalType>,
    /// Materialized owned batches in deterministic input order.
    pub batches: Vec<OwnedBatch>,
}

#[allow(unused_macros)]
macro_rules! bx {
    ($e:expr) => {
        Ok(Box::new($e?))
    };
}

fn se(fmt: F, k: K, msg: &str) -> SourceError {
    SourceError::new(fmt.name(), k, msg)
}

#[cfg(feature = "cst")]
fn ed(fmt: F, e: EditError) -> SourceError {
    use crate::model::cst::CstLimitError;
    se(
        fmt,
        if matches!(e, EditError::Limit(l) if l != CstLimitError::InvalidUtf8) {
            K::OutOfMemory
        } else {
            K::Corrupt
        },
        &format!("{e}"),
    )
}

fn chk_w(fmt: F, cap: C, opts: &WriteOptions, msg: &'static str) -> Result<(), WriteError> {
    let fl = fmt.caps().flags;
    if !fl.contains(cap) {
        return Err(WriteError::BadOption(msg));
    }
    if opts.tab && !fl.contains(C::WRITE_PRETTY) {
        return Err(WriteError::BadOption("--tab unsupported"));
    }
    Ok(())
}

struct RefuseFactsWriter {
    inner: Box<dyn FormatWriter>,
    native_facts: crate::model::facts::FactMask,
}

impl FormatWriter for RefuseFactsWriter {
    #[inline]
    fn format(&self) -> F {
        self.inner.format()
    }
    fn write_tree(
        &mut self,
        tape: &TreeTape<'_>,
        facts: Option<&TreeFacts>,
        out: &mut dyn crate::host::ByteWrite,
    ) -> Result<crate::model::write::WriteReport, WriteError> {
        let unsupported = crate::model::write::present_facts(tape, facts) - self.native_facts;
        if !unsupported.is_empty() {
            return Err(WriteError::UnsupportedValue(
                "conversion would drop semantic facts",
            ));
        }
        let rep = self.inner.write_tree(tape, facts, out)?;
        if !rep.dropped_facts.is_empty() {
            return Err(WriteError::UnsupportedValue(
                "conversion would drop semantic facts",
            ));
        }
        Ok(rep)
    }
    #[cfg(feature = "__columnar")]
    fn write_scalar(
        &mut self,
        value: &crate::model::columnar::ScalarValue,
        out: &mut dyn crate::host::ByteWrite,
    ) -> Result<crate::model::write::WriteReport, WriteError> {
        let rep = self.inner.write_scalar(value, out)?;
        if !rep.dropped_facts.is_empty() {
            return Err(WriteError::UnsupportedValue(
                "conversion would drop semantic facts",
            ));
        }
        Ok(rep)
    }
    fn finish(
        &mut self,
        out: &mut dyn crate::host::ByteWrite,
    ) -> Result<crate::model::write::WriteReport, WriteError> {
        let rep = self.inner.finish(out)?;
        if !rep.dropped_facts.is_empty() {
            return Err(WriteError::UnsupportedValue(
                "conversion would drop semantic facts",
            ));
        }
        Ok(rep)
    }
}

/// Constructs a streaming [`FormatWriter`] for `fmt`, validating `opts` against `fmt.caps()`.
pub fn make_tree_writer(fmt: F, opts: WriteOptions) -> Result<Box<dyn FormatWriter>, WriteError> {
    chk_w(fmt, C::WRITE_TREE, &opts, "tree writer not implemented")?;
    let refuse = opts.facts_policy == crate::model::write::FactsPolicy::Refuse;
    let _ = &opts;
    let writer: Result<Box<dyn FormatWriter>, WriteError> = match fmt {
        #[cfg(feature = "fmt-json")]
        F::Json | F::Ndjson | F::Rfc7464 => bx!(fmts::json::write::JsonWriter::new(fmt, opts)),
        #[cfg(feature = "fmt-config")]
        F::Toml => bx!(fmts::toml::write::TomlWriter::new(opts)),
        #[cfg(feature = "fmt-config")]
        F::Hcl => bx!(fmts::hcl::write::HclWriter::new(opts)),
        #[cfg(feature = "fmt-yaml")]
        F::Yaml => bx!(fmts::yaml::write::YamlWriter::new(opts)),
        #[cfg(feature = "fmt-xml")]
        F::Xml => bx!(fmts::xml::write::XmlWriter::new(opts)),
        #[cfg(feature = "fmt-html")]
        F::Html => bx!(fmts::html::write::HtmlWriter::new(opts)),
        #[cfg(feature = "fmt-config")]
        F::Ini => bx!(fmts::ini::write::IniWriter::new(opts)),
        #[cfg(feature = "fmt-config")]
        F::Dotenv => bx!(fmts::dotenv::write::DotenvWriter::new(opts)),
        #[cfg(feature = "fmt-config")]
        F::Properties => bx!(fmts::properties::write::PropertiesWriter::new(opts)),
        #[cfg(feature = "fmt-config")]
        F::Lua => bx!(fmts::lua::write::LuaWriter::new(opts)),
        #[cfg(feature = "fmt-binary")]
        F::Cbor => bx!(fmts::cbor::CborWriter::from_write_options(opts)),
        #[cfg(feature = "fmt-binary")]
        F::MsgPack => bx!(fmts::msgpack::MsgPackWriter::from_write_options(opts)),
        _ => Err(WriteError::BadOption("feature not enabled: tree writer")),
    };
    let writer = writer?;
    if refuse {
        Ok(Box::new(RefuseFactsWriter {
            inner: writer,
            native_facts: fmt.caps().native_facts,
        }))
    } else {
        Ok(writer)
    }
}

/// Constructs a streaming columnar [`FormatBatchWriter`] for `fmt`.
#[cfg(feature = "__columnar")]
pub fn make_batch_writer(
    fmt: F,
    opts: WriteOptions,
) -> Result<Box<dyn FormatBatchWriter>, WriteError> {
    chk_w(fmt, C::WRITE_BATCH, &opts, "batch writer not implemented")?;
    let _ = &opts;
    match fmt {
        #[cfg(feature = "fmt-json")]
        F::Json | F::Ndjson | F::Rfc7464 => bx!(fmts::json::write::JsonBatchWriter::new(fmt, opts)),
        #[cfg(feature = "fmt-csv")]
        F::Csv | F::Tsv => bx!(fmts::csv::write::CsvBatchWriter::new(fmt, opts)),
        #[cfg(feature = "fmt-yaml")]
        F::Yaml => bx!(fmts::yaml::write::YamlBatchWriter::new(opts)),
        #[cfg(feature = "fmt-xml")]
        F::Xml => bx!(fmts::xml::write::XmlBatchWriter::new(opts)),
        #[cfg(feature = "fmt-parquet")]
        F::Parquet => bx!(fmts::parquet::write::ParquetBatchWriter::new(opts)),
        #[cfg(feature = "fmt-arrow")]
        F::ArrowIpc => bx!(fmts::arrow::ArrowBatchWriter::from_write_options(opts)),
        #[cfg(feature = "fmt-sheet")]
        F::Xlsx | F::Ods => bx!(fmts::sheet::SheetBatchWriter::new(fmt, opts)),
        _ => Err(WriteError::BadOption("feature not enabled: batch writer")),
    }
}

/// Returns the lossless [`CstEditDriver`] for `fmt` when supported and compiled in.
#[cfg(feature = "cst")]
#[must_use]
pub(crate) fn cst_driver(fmt: F) -> Option<&'static dyn CstEditDriver> {
    match fmt {
        #[cfg(feature = "fmt-json")]
        F::Json | F::Jsonc | F::Json5 => {
            fmts::json::cst::JsonDialect::from_format_id(fmt).map(fmts::json::cst::json_driver)
        }
        #[cfg(feature = "fmt-yaml")]
        F::Yaml => Some(fmts::yaml::cst::yaml_driver()),
        #[cfg(feature = "fmt-xml")]
        F::Xml => Some(fmts::xml::cst::xml_driver()),
        #[cfg(feature = "fmt-config")]
        F::Toml => Some(fmts::toml::toml_driver()),
        #[cfg(feature = "fmt-config")]
        F::Hcl => Some(fmts::hcl::hcl_driver()),
        #[cfg(feature = "fmt-config")]
        F::Ini => Some(fmts::ini::ini_driver()),
        #[cfg(feature = "fmt-config")]
        F::Dotenv => Some(fmts::dotenv::dotenv_driver()),
        #[cfg(feature = "fmt-config")]
        F::Properties => Some(fmts::properties::properties_driver()),
        #[cfg(feature = "fmt-config")]
        F::Lua => Some(fmts::lua::lua_driver()),
        _ => None,
    }
}

#[cfg(feature = "fmt-sheet")]
fn open_sheet(bytes: &[u8], fmt: F) -> Result<super::sheet::SheetReader<'_>, SourceError> {
    let r = super::sheet::SheetReader::open(bytes).map_err(|e| {
        let s = SourceError::from(e);
        se(fmt, s.kind, &s.message)
    })?;
    if (fmt == F::Xlsx) != (r.format() == super::sheet::SheetFormat::Xlsx) {
        return Err(se(fmt, K::Corrupt, "spreadsheet container mismatch"));
    }
    Ok(r)
}

/// Parses a single document in `fmt` into a zero-copy [`TreeTape`] (and optional [`TreeFacts`]).
pub fn with_doc_tape<T, E: From<SourceError>>(
    bytes: &[u8],
    fmt: F,
    opts: &ReadOptions,
    f: impl FnOnce(&TreeTape<'_>, Option<&TreeFacts>) -> Result<T, E>,
) -> Result<T, E> {
    if !fmt.caps().flags.contains(C::READ_TREE) {
        return Err(se(fmt, K::Unsupported, "format has no tree reader").into());
    }
    let _ = (bytes, opts, &f);
    match fmt {
        #[cfg(feature = "fmt-json")]
        F::Json | F::Ndjson | F::Rfc7464 => {
            let b = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
            let body = if fmt == F::Rfc7464 {
                b.strip_prefix(b"\x1E")
                    .ok_or_else(|| se(fmt, K::Corrupt, "RFC 7464 must start with 0x1E"))?
            } else {
                bytes
            };
            f(
                &fmts::json::build(body).map_err(|e| {
                    let s = SourceError::from(e);
                    se(fmt, s.kind, &s.message)
                })?,
                None,
            )
        }
        #[cfg(feature = "fmt-xml")]
        F::Xml => {
            let (t, fa) = fmts::xml::parse_xml_to_tape(bytes).map_err(|e| ed(fmt, e))?;
            f(&t, fa.as_ref())
        }
        #[cfg(feature = "fmt-html")]
        F::Html => {
            let (t, fa) = fmts::html::parse_html(bytes)
                .map_err(|e| se(fmt, K::OutOfMemory, &format!("{e}")))?;
            f(&t, fa.as_ref())
        }
        #[cfg(feature = "fmt-config")]
        F::Toml if !opts.preserve_facts => f(
            &fmts::toml::parse_toml_tape(bytes).map_err(|e| ed(fmt, e))?,
            None,
        ),
        #[cfg(feature = "fmt-binary")]
        F::Cbor => {
            let d = fmts::cbor::parse(bytes).map_err(SourceError::from)?;
            f(&d.tape, (!d.facts.is_empty()).then_some(&d.facts))
        }
        #[cfg(feature = "fmt-binary")]
        F::MsgPack => {
            let d = fmts::msgpack::parse(bytes).map_err(SourceError::from)?;
            f(&d.tape, (!d.facts.is_empty()).then_some(&d.facts))
        }
        #[cfg(feature = "fmt-sheet")]
        F::Xlsx | F::Ods => {
            let t = open_sheet(bytes, fmt)?
                .to_tree_tape(&Default::default())
                .map_err(|e| {
                    let s = SourceError::from(e);
                    se(fmt, s.kind, &s.message)
                })?;
            f(&t, None)
        }
        _ => {
            #[cfg(feature = "cst")]
            if let Some(drv) = cst_driver(fmt) {
                let sb = SourceBuf::from_utf8(bytes.to_vec())
                    .map_err(|e| ed(fmt, EditError::Limit(e)))?;
                let tree = drv.parse(sb).map_err(|e| ed(fmt, e))?;
                let (t, fa, _) = drv.project_tape(&tree).map_err(|e| ed(fmt, e))?;
                return f(&t, fa.as_ref());
            }
            Err(se(fmt, K::Unsupported, "feature not enabled: tree reader").into())
        }
    }
}

/// Streams zero or more documents in `fmt` as [`TreeTape`]s into `f` (multi-doc for `Ndjson`,
/// `Rfc7464`, `Cbor`, `MsgPack`, `Yaml`; single-doc otherwise).
pub fn for_each_doc_tape<E: From<SourceError>>(
    bytes: &[u8],
    fmt: F,
    opts: &ReadOptions,
    #[allow(unused_mut)] mut f: impl FnMut(&TreeTape<'_>, Option<&TreeFacts>) -> Result<(), E>,
) -> Result<(), E> {
    #[cfg(feature = "fmt-binary")]
    macro_rules! bstream {
        ($err:ty, $fn:path) => {{
            enum Se<U> {
                B($err),
                U(U),
            }
            impl<U> From<$err> for Se<U> {
                fn from(e: $err) -> Self {
                    Self::B(e)
                }
            }
            $fn(bytes, |t, fa| f(t, fa).map_err(Se::U)).map_err(|e| match e {
                Se::B(b) => SourceError::from(b).into(),
                Se::U(u) => u,
            })
        }};
    }
    match fmt {
        #[cfg(feature = "fmt-json")]
        F::Ndjson | F::Rfc7464 => {
            let rs = fmt == F::Rfc7464;
            let (bom_len, body) = match bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
                Some(rest) => (3usize, rest),
                None => (0usize, bytes),
            };
            if rs && !body.is_empty() && body[0] != 0x1E {
                return Err(se(fmt, K::Corrupt, "RFC 7464 must start with 0x1E").into());
            }
            let (delim, mut pos) = (if rs { 0x1E } else { b'\n' }, 0usize);
            let po = fmts::json::ParseOptions {
                allow_bom: false,
                ..Default::default()
            };
            while pos < body.len() {
                let s = pos + usize::from(rs);
                let e = memchr::memchr(delim, &body[s..]).map_or(body.len(), |r| s + r);
                let raw_rec = &body[s..e];
                if rs
                    && raw_rec
                        .last()
                        .is_some_and(|&b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
                    && let Some(fi) = raw_rec
                        .iter()
                        .position(|&b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
                    && (raw_rec[fi] == b'-' || raw_rec[fi].is_ascii_digit())
                    && raw_rec[fi..].iter().all(|&b| {
                        b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E')
                    })
                {
                    return Err(se(
                        fmt,
                        K::Corrupt,
                        &alloc::format!(
                            "RFC 7464 truncated number without trailing whitespace at byte {}",
                            s + bom_len
                        ),
                    )
                    .into());
                }
                let rec = raw_rec.strip_suffix(b"\r").unwrap_or(raw_rec);
                if !rec
                    .iter()
                    .all(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
                {
                    let t = fmts::json::build_with_options(rec, po).map_err(|mut err| {
                        err.offset = err.offset.saturating_add((s + bom_len) as u64);
                        let se_err = SourceError::from(err);
                        se(fmt, se_err.kind, &se_err.message)
                    })?;
                    f(&t, None)?;
                }
                pos = e + usize::from(!rs);
            }
            Ok(())
        }
        #[cfg(feature = "fmt-binary")]
        F::Cbor => bstream!(fmts::cbor::CborError, fmts::cbor::parse_stream_each),
        #[cfg(feature = "fmt-binary")]
        F::MsgPack => bstream!(
            fmts::msgpack::MsgPackError,
            fmts::msgpack::parse_stream_each
        ),
        #[cfg(feature = "fmt-yaml")]
        F::Yaml => {
            use fmts::yaml::cst::{self as yc, DuplicateKeyPolicy as D};
            let sb =
                SourceBuf::from_utf8(bytes.to_vec()).map_err(|e| ed(fmt, EditError::Limit(e)))?;
            let tree = yc::parse_yaml_cst(sb).map_err(|e| ed(fmt, e))?;
            for i in 0..yc::document_nodes(&tree).len() {
                let (t, fa, _) =
                    yc::project_yaml_document_tape(&tree, i, D::Refuse).map_err(|e| ed(fmt, e))?;
                f(&t, fa.as_ref())?;
            }
            Ok(())
        }
        _ => with_doc_tape(bytes, fmt, opts, f),
    }
}

/// Validates `bytes` as `fmt` (fast native validators -> columnar drain -> [`with_doc_tape`]).
pub fn validate_bytes(
    bytes: &[u8],
    fmt: F,
    opts: &ReadOptions,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<(), SourceError> {
    if cancel.is_cancelled() {
        return Err(se(fmt, K::Cancelled, "cancelled"));
    }
    let _ = (exec, cancel);
    match fmt {
        #[cfg(feature = "fmt-json")]
        F::Json => fmts::json::validate_parallel(bytes, Default::default(), exec, cancel)
            .map_err(Into::into),
        #[cfg(feature = "fmt-json")]
        F::Ndjson | F::Rfc7464 => {
            use fmts::json::Framing::{Ndjson, Rfc7464};
            let fr = if fmt == F::Ndjson { Ndjson } else { Rfc7464 };
            fmts::json::validate_stream(bytes, fr, Default::default(), exec, cancel)
                .map(|_| ())
                .map_err(|e| {
                    let s = SourceError::from(e);
                    se(fmt, s.kind, &s.message)
                })
        }
        #[cfg(feature = "fmt-config")]
        F::Toml => fmts::toml::validate(bytes).map_err(|e| ed(fmt, e)),
        #[cfg(feature = "fmt-yaml")]
        F::Yaml => for_each_doc_tape::<SourceError>(bytes, F::Yaml, opts, |_, _| Ok(())),
        #[cfg(feature = "fmt-binary")]
        F::Cbor => for_each_doc_tape::<SourceError>(bytes, F::Cbor, opts, |_, _| Ok(())),
        #[cfg(feature = "fmt-binary")]
        F::MsgPack => for_each_doc_tape::<SourceError>(bytes, F::MsgPack, opts, |_, _| Ok(())),
        #[cfg(feature = "fmt-sheet")]
        F::Xlsx | F::Ods => {
            open_sheet(bytes, fmt)?
                .read_workbook(&Default::default())
                .map_err(|e| {
                    let s = SourceError::from(e);
                    se(fmt, s.kind, &s.message)
                })?;
            Ok(())
        }
        #[cfg(feature = "__columnar")]
        f if f.caps().flags.contains(C::READ_TABLE) && !f.caps().flags.contains(C::READ_TREE) => {
            read_table_batches(bytes, fmt, opts, exec, cancel).map(|_| ())
        }
        f if f.caps().flags.contains(C::READ_TREE) => {
            with_doc_tape(bytes, fmt, opts, |_, _| Ok(()))
        }
        _ => Err(se(fmt, K::Unsupported, "feature not enabled: validator")),
    }
}

#[cfg(feature = "__columnar")]
#[allow(dead_code)]
fn mk_tbl(
    names: Vec<String>,
    schema: Vec<LogicalType>,
    batches: Vec<OwnedBatch>,
) -> Result<TableBatches, SourceError> {
    Ok(TableBatches {
        names,
        schema,
        batches,
    })
}

/// Reads native tabular formats (`Csv`, `Tsv`, `Parquet`, `ArrowIpc`, `Xlsx`, `Ods`) into [`TableBatches`].
#[cfg(feature = "__columnar")]
pub fn read_table_batches(
    bytes: &[u8],
    fmt: F,
    opts: &ReadOptions,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<TableBatches, SourceError> {
    if !fmt.caps().flags.contains(C::READ_TABLE) {
        return Err(se(fmt, K::Unsupported, "format has no table reader"));
    }
    let _ = (bytes, opts, exec, cancel);
    #[cfg(any(feature = "fmt-parquet", feature = "fmt-arrow"))]
    let rd = || -> Arc<dyn crate::host::ReadAt> {
        Arc::new(crate::host::OwnedReadAt::from_vec(bytes.to_vec()))
    };
    match fmt {
        #[cfg(feature = "fmt-json")]
        F::Ndjson => read_ndjson_table_batches(bytes, opts, exec, cancel),
        #[cfg(feature = "fmt-csv")]
        F::Csv | F::Tsv => {
            let co = fmts::csv::CsvOptions {
                delimiter: opts.delimiter.or((fmt == F::Tsv).then_some(b'\t')),
                ..Default::default()
            };
            let (sh, bs) = fmts::csv::read_csv_batches(bytes, co, None, Vec::new(), exec, cancel)
                .map_err(|e| {
                let s = SourceError::from(e);
                se(fmt, s.kind, &s.message)
            })?;
            let (n, s) = sh
                .columns
                .into_iter()
                .map(|c| (c.name, c.logical_type))
                .unzip();
            mk_tbl(n, s, bs.into_iter().map(|b| b.into_owned()).collect())
        }
        #[cfg(feature = "fmt-parquet")]
        F::Parquet => {
            let r = rd();
            let p = fmts::parquet::ParquetSource::new(Arc::clone(&r), None, Vec::new(), None)?;
            let n = p.file_schema().iter().map(|m| m.name.clone()).collect();
            let bs = fmts::parquet::read_parquet_batches(r, None, Vec::new(), exec, cancel)?;
            mk_tbl(n, p.logical_schema(), bs)
        }
        #[cfg(feature = "fmt-arrow")]
        F::ArrowIpc => {
            if cancel.is_cancelled() {
                return Err(se(fmt, K::Cancelled, "cancelled"));
            }
            let (sh, bs) = if bytes.starts_with(fmts::arrow::ARROW_MAGIC) {
                fmts::arrow::read_arrow_file(rd(), Default::default(), exec, cancel)?
            } else {
                fmts::arrow::read_arrow_stream(bytes, Default::default())?
            };
            if cancel.is_cancelled() {
                return Err(se(fmt, K::Cancelled, "cancelled"));
            }
            mk_tbl(
                sh.fields.iter().map(|f| f.name.clone()).collect(),
                sh.logical_types(),
                bs,
            )
        }
        #[cfg(feature = "fmt-sheet")]
        F::Xlsx | F::Ods => {
            let (sh, bs) = open_sheet(bytes, fmt)?
                .read_batches(&Default::default())
                .map_err(|e| {
                    let s = SourceError::from(e);
                    se(fmt, s.kind, &s.message)
                })?;
            let (n, s) = sh
                .columns
                .into_iter()
                .map(|c| (c.name, c.logical_type))
                .unzip();
            mk_tbl(n, s, bs)
        }
        _ => Err(se(fmt, K::Unsupported, "feature not enabled: table reader")),
    }
}

#[cfg(all(feature = "fmt-json", feature = "__columnar"))]
fn read_ndjson_table_batches(
    bytes: &[u8],
    opts: &ReadOptions,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<TableBatches, SourceError> {
    use crate::model::columnar::{ColSpec, DynMorselSource, NumericDriftMode, ProjectionPlan};
    use crate::model::format::Duplicates;
    use crate::model::{NodeKind as NK, node_flags};

    let (mut names, mut schema, mut sc) =
        (Vec::<String>::new(), Vec::<LogicalType>::new(), Vec::new());
    for_each_doc_tape::<SourceError>(bytes, F::Ndjson, opts, |tape, _| {
        let nodes = tape.nodes();
        if nodes.first().and_then(|n| n.kind()) != Some(NK::Object) {
            return Err(se(
                F::Ndjson,
                K::TypeMismatch,
                "NDJSON table reader requires top-level JSON objects",
            ));
        }
        let end = (nodes[0].n() as usize).min(nodes.len());
        let mut ki = 1usize;
        while ki < end {
            let vi = tape.next_sibling(ki);
            if vi >= end {
                break;
            }
            let kn = nodes[ki];
            let kb = if (kn.flags() & node_flags::NEEDS_DECODE) == 0 {
                tape.raw_bytes(kn).unwrap_or(&[])
            } else {
                sc.clear();
                let _ = tape.decode_string(kn, &mut sc);
                sc.as_slice()
            };
            let key = core::str::from_utf8(kb).unwrap_or("");
            let vn = nodes[vi];
            let ty = match vn.kind() {
                Some(NK::Null) => LogicalType::Null,
                Some(NK::True | NK::False) => LogicalType::Bool,
                Some(NK::Int) => LogicalType::Int64,
                Some(NK::Uint) => LogicalType::UInt64,
                Some(NK::Float) => LogicalType::Float64,
                Some(NK::Number) => {
                    if (vn.flags() & node_flags::HAS_FRAC_OR_EXP) != 0 {
                        LogicalType::Float64
                    } else {
                        let raw = tape
                            .raw_bytes(vn)
                            .and_then(|b| core::str::from_utf8(b).ok())
                            .unwrap_or("");
                        if raw.parse::<i64>().is_ok() {
                            LogicalType::Int64
                        } else if raw.parse::<u64>().is_ok() {
                            LogicalType::UInt64
                        } else if raw.parse::<i128>().is_ok()
                            && raw.strip_prefix('-').unwrap_or(raw).len() <= 38
                        {
                            LogicalType::Decimal {
                                precision: 38,
                                scale: 0,
                            }
                        } else if raw.parse::<f64>().is_ok_and(f64::is_finite) {
                            LogicalType::Float64
                        } else {
                            LogicalType::Variant
                        }
                    }
                }
                Some(NK::String) => LogicalType::Utf8,
                _ => LogicalType::Variant,
            };
            if let Some(pos) = names.iter().position(|n| n == key) {
                schema[pos] = match (&schema[pos], &ty) {
                    (LogicalType::Null, t) | (t, LogicalType::Null) => t.clone(),
                    (a, b) if a == b => a.clone(),
                    (LogicalType::Int64, LogicalType::UInt64)
                    | (LogicalType::UInt64, LogicalType::Int64) => LogicalType::Decimal {
                        precision: 20,
                        scale: 0,
                    },
                    (
                        LogicalType::Int64 | LogicalType::UInt64 | LogicalType::Decimal { .. },
                        LogicalType::Decimal { .. },
                    )
                    | (LogicalType::Decimal { .. }, LogicalType::Int64 | LogicalType::UInt64) => {
                        LogicalType::Decimal {
                            precision: 38,
                            scale: 0,
                        }
                    }
                    (
                        LogicalType::Int64 | LogicalType::UInt64 | LogicalType::Decimal { .. },
                        LogicalType::Float64,
                    )
                    | (
                        LogicalType::Float64,
                        LogicalType::Int64 | LogicalType::UInt64 | LogicalType::Decimal { .. },
                    ) => LogicalType::Float64,
                    _ => LogicalType::Variant,
                };
            } else {
                names.push(String::from(key));
                schema.push(ty);
            }
            ki = tape.next_sibling(vi);
        }
        Ok(())
    })?;
    if names.is_empty() {
        return mk_tbl(names, schema, Vec::new());
    }
    for ty in &mut schema {
        if *ty == LogicalType::Null {
            *ty = LogicalType::Utf8;
        }
    }
    let path_slices: Vec<[&str; 1]> = names.iter().map(|n| [n.as_str()]).collect();
    let specs: Vec<(&[&str], ColSpec)> = path_slices
        .iter()
        .zip(&schema)
        .map(|(p, t)| {
            let cs = match t {
                LogicalType::Int64 => ColSpec::Int64,
                LogicalType::UInt64 => ColSpec::Decimal128 {
                    precision: 20,
                    scale: 0,
                },
                LogicalType::Decimal { precision, scale } => ColSpec::Decimal128 {
                    precision: *precision,
                    scale: *scale,
                },
                LogicalType::Float64 => ColSpec::Float64,
                LogicalType::Bool => ColSpec::Bool,
                LogicalType::Utf8 => ColSpec::Utf8,
                _ => ColSpec::Dynamic,
            };
            (p.as_slice(), cs)
        })
        .collect();
    let plan = ProjectionPlan::compile(&specs, Duplicates::Last, NumericDriftMode::Sql3vl)?;
    let src = fmts::json::NdjsonSource::new(bytes, plan, fmts::json::NdjsonScanOptions::default())?;
    let out_schema = src.projected_types().to_vec();
    let next_idx = core::sync::atomic::AtomicUsize::new(0);
    let mut batches = <dyn DynMorselSource<'static>>::drain_parallel(
        &out_schema,
        src.num_morsels().max(1),
        exec,
        cancel,
        || se(F::Ndjson, K::Cancelled, "cancelled"),
        || src.new_worker_state(),
        || {
            src.claim_morsel().map(|m| {
                (
                    next_idx.fetch_add(1, core::sync::atomic::Ordering::Relaxed),
                    m,
                )
            })
        },
        |m, st, out| {
            src.next_batch(m, st, out, cancel).map_err(|e| {
                let s = SourceError::from(e);
                se(F::Ndjson, s.kind, &s.message)
            })
        },
    )?;
    batches.sort_by_key(|b| (b.batch_seq, b.batch_sub_seq));
    mk_tbl(
        names,
        out_schema,
        batches.into_iter().map(|b| b.into_owned()).collect(),
    )
}

#[cfg(all(
    test,
    feature = "fmt-json",
    feature = "fmt-csv",
    feature = "fmt-yaml",
    feature = "fmt-xml",
    feature = "fmt-html",
    feature = "fmt-config",
    feature = "fmt-binary",
    feature = "fmt-parquet",
    feature = "fmt-arrow",
    feature = "fmt-sheet"
))]
mod tests {
    #[allow(unused_imports)]
    use super::*;
    use crate::host::{InlineExecutor, NeverCancel};
    use alloc::vec;

    const ALL_FORMATS: [F; 22] = [
        F::Json,
        F::Jsonc,
        F::Json5,
        F::Yaml,
        F::Xml,
        F::Ndjson,
        F::Rfc7464,
        F::Csv,
        F::Tsv,
        F::Parquet,
        F::Toml,
        F::Html,
        F::Cbor,
        F::MsgPack,
        F::Ini,
        F::Dotenv,
        F::Hcl,
        F::Properties,
        F::Lua,
        F::Xlsx,
        F::Ods,
        F::ArrowIpc,
    ];

    fn sample_bytes(fmt: F) -> Vec<u8> {
        match fmt {
            F::Json => br#"{"a":1,"b":"ok"}"#.to_vec(),
            F::Jsonc => b"// note\n{\"a\":1,}\n".to_vec(),
            F::Json5 => b"{a: 1, /* c */ b: 'ok',}".to_vec(),
            F::Ndjson => b"{\"a\":1,\"b\":\"ok\"}\n{\"a\":2,\"b\":\"hi\"}\n".to_vec(),
            F::Rfc7464 => b"\x1e{\"a\":1}\n\x1e{\"a\":2}\n".to_vec(),
            F::Csv => b"a,b\n1,ok\n2,hi\n".to_vec(),
            F::Tsv => b"a\tb\n1\tok\n2\thi\n".to_vec(),
            F::Yaml => b"a: 1\nb: ok\n".to_vec(),
            F::Xml => b"<root><a>1</a></root>".to_vec(),
            F::Html => b"<!DOCTYPE html><html><body><p>hi</p></body></html>".to_vec(),
            F::Toml => b"# comment\na = 1\nb = \"ok\"\n".to_vec(),
            F::Hcl => b"a = 1\nb = \"ok\"\n".to_vec(),
            F::Ini => b"[s]\na = 1\n".to_vec(),
            F::Dotenv => b"A=1\nB=ok\n".to_vec(),
            F::Properties => b"a=1\nb=ok\n".to_vec(),
            F::Lua => b"return { a = 1, b = \"ok\" }\n".to_vec(),
            F::Cbor | F::MsgPack => {
                let tape = crate::formats::json::build(br#"{"a":1}"#).unwrap();
                let mut w = make_tree_writer(fmt, WriteOptions::default()).unwrap();
                let mut out = Vec::new();
                w.write_tree(&tape, None, &mut out).unwrap();
                w.finish(&mut out).unwrap();
                out
            }
            F::Parquet | F::ArrowIpc | F::Xlsx | F::Ods => {
                let tbl = read_table_batches(
                    b"a,b\n1,ok\n2,hi\n",
                    F::Csv,
                    &ReadOptions::default(),
                    &InlineExecutor,
                    &NeverCancel,
                )
                .unwrap();
                let mut w = make_batch_writer(fmt, WriteOptions::default()).unwrap();
                let names: Vec<&str> = tbl.names.iter().map(String::as_str).collect();
                let mut out = Vec::new();
                w.begin(&names, &tbl.schema, &mut out).unwrap();
                for b in &tbl.batches {
                    w.write_batch(b, &mut out).unwrap();
                }
                w.finish(&mut out).unwrap();
                out
            }
        }
    }

    #[test]
    fn capflags_match_dispatch_1_to_1_for_all_22_formats() {
        for fmt in ALL_FORMATS {
            let flags = fmt.caps().flags;
            let bytes = sample_bytes(fmt);
            assert_eq!(
                cst_driver(fmt).is_some(),
                flags.contains(C::HAS_CST),
                "HAS_CST {fmt}"
            );
            assert_eq!(
                make_tree_writer(fmt, WriteOptions::default()).is_ok(),
                flags.contains(C::WRITE_TREE),
                "WRITE_TREE {fmt}"
            );
            assert_eq!(
                make_batch_writer(fmt, WriteOptions::default()).is_ok(),
                flags.contains(C::WRITE_BATCH),
                "WRITE_BATCH {fmt}"
            );
            let single = match fmt {
                F::Ndjson => b"{\"a\":1}\n".to_vec(),
                F::Rfc7464 => b"\x1e{\"a\":1}\n".to_vec(),
                _ => bytes.clone(),
            };
            let tr = with_doc_tape::<usize, SourceError>(
                &single,
                fmt,
                &ReadOptions::default(),
                |t, _| Ok(t.nodes().len()),
            );
            assert_eq!(
                tr.is_ok(),
                flags.contains(C::READ_TREE),
                "READ_TREE {fmt}: {tr:?}"
            );
            let tb = read_table_batches(
                &bytes,
                fmt,
                &ReadOptions::default(),
                &InlineExecutor,
                &NeverCancel,
            );
            assert_eq!(
                tb.is_ok(),
                flags.contains(C::READ_TABLE),
                "READ_TABLE {fmt}: {tb:?}"
            );
            validate_bytes(
                &bytes,
                fmt,
                &ReadOptions::default(),
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap_or_else(|e| panic!("validate_bytes failed for {fmt}: {e}"));
        }
    }

    #[test]
    fn toml_preserve_facts_selects_direct_vs_cst() {
        let src = b"# header\nkey = 42\n";
        let no_f =
            with_doc_tape::<bool, SourceError>(src, F::Toml, &ReadOptions::default(), |_, f| {
                Ok(f.is_some())
            })
            .unwrap();
        let with_f = with_doc_tape::<bool, SourceError>(
            src,
            F::Toml,
            &ReadOptions {
                preserve_facts: true,
                ..ReadOptions::default()
            },
            |_, f| Ok(f.is_some()),
        )
        .unwrap();
        assert!(!no_f && with_f);
    }

    #[test]
    fn odin_format_aliases_resolve() {
        for (alias, expected) in vec![
            ("xlsm", F::Xlsx),
            ("excel", F::Xlsx),
            ("odf", F::Ods),
            ("opendocument", F::Ods),
            ("mpk", F::MsgPack),
            ("msgpk", F::MsgPack),
            ("arrows", F::ArrowIpc),
            ("arrow:stream", F::ArrowIpc),
            ("arrow:file", F::ArrowIpc),
            ("hcl2", F::Hcl),
            ("java-properties", F::Properties),
            ("lua5.4", F::Lua),
            ("lua-config", F::Lua),
            ("html5", F::Html),
            ("ldjson", F::Ndjson),
            ("jsonlines", F::Ndjson),
            ("parq", F::Parquet),
            ("tab", F::Tsv),
            ("toml1.0", F::Toml),
            ("toml1.1", F::Toml),
            ("toml:1.0", F::Toml),
            ("toml:1.1", F::Toml),
        ] {
            assert_eq!(F::from_name(alias), Some(expected), "alias {alias}");
        }
    }
}
