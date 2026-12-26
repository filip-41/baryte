//! Single format dispatch gateway (`match FormatId`) for tree readers, multi-doc streaming,
//! validators, columnar batch readers, CST edit drivers, and streaming writers.

#![forbid(unsafe_code)]

use alloc::boxed::Box;
#[cfg(any(feature = "fmt-html", feature = "cst", feature = "fmt-json"))]
use alloc::format;
use alloc::string::String;
#[cfg(any(feature = "fmt-parquet", feature = "fmt-arrow", feature = "fmt-sty"))]
use alloc::sync::Arc;
use alloc::vec::Vec;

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
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ReadOptions {
    /// Preserve semantic facts (`TreeFacts`) when `true`; allow direct zero-CST fast paths
    /// (e.g. `toml::parse_toml_tape`, zero-CST YAML) when `false`.
    pub preserve_facts: bool,
    /// Optional delimited field separator override (`None` uses `,` for CSV and `\t` for TSV).
    pub delimiter: Option<u8>,
    /// Optional maximum container nesting depth (`None` uses the format's default limit).
    pub max_depth: Option<usize>,
    /// Optional maximum tree tape node count (`None` imposes no explicit node-count cap).
    pub max_nodes: Option<usize>,
    /// Optional worksheet name or zero-based index for spreadsheet formats (`Xlsx`, `Ods`).
    pub sheet: Option<String>,
    /// Re-evaluate spreadsheet formulas through the DAG instead of trusting cached values.
    pub eval_formulas: bool,
    /// Expand `$VAR` / `${VAR}` references in Dotenv values (`Dotenv`).
    pub dotenv_expand: bool,
    /// Optional explicit CSV header override (`Some(true)` forces header, `Some(false)` headerless,
    /// `None` auto-sniffs).
    pub csv_header: Option<bool>,
    /// Optional explicit CSV quote byte override (`None` defaults to `b'"'`).
    pub csv_quote: Option<u8>,
    /// Disable CSV/TSV type inference and read every column as `Utf8` strings.
    pub csv_all_strings: bool,
    /// Optional single-byte CSV/TSV comment prefix (e.g. `Some(b'#')`).
    pub csv_comment: Option<u8>,
    /// Optional TOML spec minor version (`Some(0)` = TOML 1.0, `Some(1)` = TOML 1.1; `None` = 1.1).
    pub toml_spec: Option<u8>,
}

/// Columnar tabular scan output returned by [`read_table_batches`].
#[cfg(feature = "__columnar")]
#[derive(Debug)]
pub(crate) struct TableBatches {
    /// Column names in output order.
    pub(crate) names: Vec<String>,
    /// Logical column types matching `names`.
    pub(crate) schema: Vec<LogicalType>,
    /// Materialized owned batches in deterministic input order.
    pub(crate) batches: Vec<OwnedBatch>,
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

#[cfg(any(feature = "fmt-json", feature = "fmt-csv"))]
fn retag_src(fmt: F, mut s: SourceError) -> SourceError {
    s.format = fmt.name();
    s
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

fn refuse_facts_msg(dropped: crate::model::facts::FactMask) -> &'static str {
    use crate::model::facts::FactMask as FM;
    const XML_ALL: FM = FM::XML_ATTR
        .union(FM::XML_NAMESPACE)
        .union(FM::XML_PI)
        .union(FM::XML_DOCTYPE)
        .union(FM::XML_CDATA)
        .union(FM::COMMENT);
    const YAML_ALL: FM = FM::YAML_TAG
        .union(FM::YAML_ANCHOR)
        .union(FM::YAML_ALIAS)
        .union(FM::STYLE)
        .union(FM::COMMENT);
    match dropped {
        FM::XML_ATTR => "conversion would drop semantic facts: xml-attr",
        FM::XML_NAMESPACE => "conversion would drop semantic facts: xml-namespace",
        FM::XML_PI => "conversion would drop semantic facts: xml-pi",
        FM::XML_DOCTYPE => "conversion would drop semantic facts: xml-doctype",
        FM::XML_CDATA => "conversion would drop semantic facts: xml-cdata",
        FM::YAML_TAG => "conversion would drop semantic facts: yaml-tag",
        FM::YAML_ANCHOR => "conversion would drop semantic facts: yaml-anchor",
        FM::YAML_ALIAS => "conversion would drop semantic facts: yaml-alias",
        FM::STYLE => "conversion would drop semantic facts: style",
        FM::COMMENT => "conversion would drop semantic facts: comment",
        FM::CBOR_TAG => "conversion would drop semantic facts: cbor-tag",
        FM::MSGPACK_EXT => "conversion would drop semantic facts: msgpack-ext",
        FM::RAW_NUMERIC => "conversion would drop semantic facts: raw-numeric",
        FM::TEMPLATE_EXPR => "conversion would drop semantic facts: template-expr",
        m if m == (FM::STYLE | FM::COMMENT) => {
            "conversion would drop semantic facts: style, comment"
        }
        m if (m - XML_ALL).is_empty() => {
            "conversion would drop semantic facts: xml markup/comments"
        }
        m if (m - YAML_ALL).is_empty() => {
            "conversion would drop semantic facts: yaml tags/anchors/style/comments"
        }
        _ => "conversion would drop semantic facts: multiple fact kinds",
    }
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
            return Err(WriteError::UnsupportedValue(refuse_facts_msg(unsupported)));
        }
        let rep = self.inner.write_tree(tape, facts, out)?;
        if !rep.dropped_facts.is_empty() {
            return Err(WriteError::UnsupportedValue(refuse_facts_msg(
                rep.dropped_facts,
            )));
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
            return Err(WriteError::UnsupportedValue(refuse_facts_msg(
                rep.dropped_facts,
            )));
        }
        Ok(rep)
    }
    fn finish(
        &mut self,
        out: &mut dyn crate::host::ByteWrite,
    ) -> Result<crate::model::write::WriteReport, WriteError> {
        let rep = self.inner.finish(out)?;
        if !rep.dropped_facts.is_empty() {
            return Err(WriteError::UnsupportedValue(refuse_facts_msg(
                rep.dropped_facts,
            )));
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
        F::Json | F::Jsonc | F::Json5 | F::Ndjson | F::Rfc7464 => {
            bx!(fmts::json::write::JsonWriter::new(fmt, opts))
        }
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
        #[cfg(feature = "fmt-sty")]
        F::Sty => bx!(fmts::sty::StyWriter::from_write_options(opts)),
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

#[cfg(feature = "fmt-sheet")]
fn sheet_read_options(
    reader: &super::sheet::SheetReader<'_>,
    opts: &ReadOptions,
) -> super::sheet::SheetReadOptions {
    use super::sheet::{SheetReadOptions, SheetSelector};
    let sheet = match opts.sheet.as_deref() {
        None => SheetSelector::First,
        Some(name) => {
            let by_name = SheetSelector::Name(String::from(name));
            if reader.resolve_sheet(&by_name).is_ok() {
                by_name
            } else if let Ok(idx) = name.parse::<usize>() {
                SheetSelector::Index(idx)
            } else {
                by_name
            }
        }
    };
    SheetReadOptions {
        sheet,
        evaluate_formulas: opts.eval_formulas,
        ..SheetReadOptions::default()
    }
}

fn tape_max_depth(tape: &TreeTape<'_>) -> usize {
    let nodes = tape.nodes();
    let mut ends: Vec<usize> = Vec::new();
    let mut max_depth = 0usize;
    for (i, &n) in nodes.iter().enumerate() {
        while ends.last().is_some_and(|&e| i >= e) {
            ends.pop();
        }
        if n.is_container() && n.kind() != Some(crate::model::NodeKind::Document) {
            ends.push(i.saturating_add((n.n() as usize).max(1)));
            if ends.len() > max_depth {
                max_depth = ends.len();
            }
        }
    }
    max_depth
}

fn check_tape_limits(fmt: F, opts: &ReadOptions, tape: &TreeTape<'_>) -> Result<(), SourceError> {
    if let Some(max_n) = opts.max_nodes
        && tape.nodes().len() > max_n
    {
        return Err(se(
            fmt,
            K::OutOfMemory,
            "node count exceeds --max-nodes limit",
        ));
    }
    if let Some(max_d) = opts.max_depth
        && tape_max_depth(tape) > max_d
    {
        return Err(se(
            fmt,
            K::Corrupt,
            "nesting depth exceeds --max-depth limit",
        ));
    }
    Ok(())
}

#[inline(never)]
fn with_doc_tape_dyn(
    bytes: &[u8],
    fmt: F,
    opts: &ReadOptions,
    cb: &mut dyn FnMut(&TreeTape<'_>, Option<&TreeFacts>),
) -> Result<(), SourceError> {
    if !fmt.caps().flags.contains(C::READ_TREE) {
        return Err(se(fmt, K::Unsupported, "format has no tree reader"));
    }
    let _ = (bytes, opts, &cb);
    #[allow(unused_variables, unused_mut)]
    let mut invoke = |tape: &TreeTape<'_>, facts: Option<&TreeFacts>| -> Result<(), SourceError> {
        check_tape_limits(fmt, opts, tape)?;
        cb(tape, facts);
        Ok(())
    };
    match fmt {
        #[cfg(feature = "fmt-json")]
        F::Json | F::Ndjson | F::Rfc7464 => {
            let (bom_len, b) = match bytes.strip_prefix(b"\xEF\xBB\xBF") {
                Some(rest) => (3usize, rest),
                None => (0usize, bytes),
            };
            let body = if fmt == F::Rfc7464 {
                let ws = b
                    .iter()
                    .position(|&c| !matches!(c, b' ' | b'\t' | b'\r' | b'\n'))
                    .unwrap_or(b.len());
                b[ws..].strip_prefix(b"\x1E").ok_or_else(|| {
                    se(
                        fmt,
                        K::Corrupt,
                        &format!("RFC 7464 must start with 0x1E at byte {}", bom_len + ws),
                    )
                    .with_offset((bom_len + ws) as u64)
                })?
            } else {
                bytes
            };
            let po = fmts::json::ParseOptions {
                max_depth: opts.max_depth.unwrap_or(10_000),
                ..Default::default()
            };
            let tape = fmts::json::build_with_options(body, po)
                .map_err(|e| retag_src(fmt, SourceError::from(e)))?;
            invoke(&tape, None)
        }
        #[cfg(feature = "fmt-xml")]
        F::Xml => {
            let md = opts.max_depth.unwrap_or(fmts::xml::cst::MAX_XML_DEPTH);
            let (t, fa) =
                fmts::xml::parse_xml_to_tape_with_depth(bytes, md).map_err(|e| ed(fmt, e))?;
            invoke(&t, fa.as_ref())
        }
        #[cfg(feature = "fmt-yaml")]
        F::Yaml if !opts.preserve_facts => {
            let md = opts.max_depth.unwrap_or(128);
            let t = fmts::yaml::cst::parse_yaml_to_tape_with_depth(
                bytes,
                md,
                fmts::yaml::cst::DuplicateKeyPolicy::Last,
            )
            .map_err(|e| ed(fmt, e))?;
            invoke(&t, None)
        }
        #[cfg(feature = "fmt-html")]
        F::Html => {
            let (t, fa) = fmts::html::parse_html(bytes)
                .map_err(|e| se(fmt, K::OutOfMemory, &format!("{e}")))?;
            invoke(&t, fa.as_ref())
        }
        #[cfg(feature = "fmt-config")]
        F::Toml if !opts.preserve_facts => {
            let spec = if opts.toml_spec == Some(0) {
                fmts::toml::TomlSpec::V1_0
            } else {
                fmts::toml::TomlSpec::V1_1
            };
            let t = fmts::toml::parse_toml_tape_with_options(
                bytes,
                &fmts::toml::TomlParseOptions {
                    spec,
                    limits: fmts::toml::TomlLimits {
                        max_depth: opts.max_depth.unwrap_or(crate::model::DEFAULT_MAX_DEPTH),
                        max_nodes: opts.max_nodes.unwrap_or(0),
                    },
                },
            )
            .map_err(|e| ed(fmt, e))?;
            invoke(&t, None)
        }
        #[cfg(all(feature = "fmt-config", feature = "cst"))]
        F::Toml if opts.toml_spec == Some(0) => {
            let sb =
                SourceBuf::from_utf8(bytes.to_vec()).map_err(|e| ed(fmt, EditError::Limit(e)))?;
            let tree = fmts::toml::parse_toml_cst_with_spec(sb, fmts::toml::TomlSpec::V1_0)
                .map_err(|e| ed(fmt, e))?;
            let (t, fa, _) = fmts::toml::project_toml_tape(&tree).map_err(|e| ed(fmt, e))?;
            invoke(&t, fa.as_ref())
        }
        #[cfg(all(feature = "fmt-config", feature = "cst"))]
        F::Dotenv if opts.dotenv_expand => {
            let sb =
                SourceBuf::from_utf8(bytes.to_vec()).map_err(|e| ed(fmt, EditError::Limit(e)))?;
            let do_opts = fmts::dotenv::DotenvOptions {
                expand: true,
                max_nodes: opts.max_nodes.unwrap_or(0),
                ..Default::default()
            };
            let tree =
                fmts::dotenv::parse_dotenv_cst_with_options(sb, do_opts).map_err(|e| ed(fmt, e))?;
            let (t, fa, _) = fmts::dotenv::project_dotenv_tape_with_options(&tree, do_opts)
                .map_err(|e| ed(fmt, e))?;
            invoke(&t, fa.as_ref())
        }
        #[cfg(feature = "fmt-binary")]
        F::Cbor => {
            let d = fmts::cbor::parse(bytes).map_err(SourceError::from)?;
            invoke(&d.tape, (!d.facts.is_empty()).then_some(&d.facts))
        }
        #[cfg(feature = "fmt-binary")]
        F::MsgPack => {
            let d = fmts::msgpack::parse(bytes).map_err(SourceError::from)?;
            invoke(&d.tape, (!d.facts.is_empty()).then_some(&d.facts))
        }
        #[cfg(feature = "fmt-sheet")]
        F::Xlsx | F::Ods => {
            let r = open_sheet(bytes, fmt)?;
            let mut so = sheet_read_options(&r, opts);
            if let Some(h) = opts.csv_header {
                so.has_header = h;
            }
            let t = r.to_tree_tape(&so).map_err(|e| {
                let s = SourceError::from(e);
                se(fmt, s.kind, &s.message)
            })?;
            invoke(&t, None)
        }
        _ => {
            #[cfg(all(feature = "fmt-json", feature = "cst"))]
            if matches!(fmt, F::Jsonc | F::Json5)
                && let Some(md) = opts.max_depth
            {
                let dialect = fmts::json::cst::JsonDialect::from_format_id(fmt).unwrap();
                let sb = SourceBuf::from_utf8(bytes.to_vec())
                    .map_err(|e| ed(fmt, EditError::Limit(e)))?;
                let tree = fmts::json::cst::parse_json_cst_with_depth(sb, dialect, md)
                    .map_err(|e| ed(fmt, e))?;
                let (t, fa, _) =
                    fmts::json::cst::project_json_tape(&tree).map_err(|e| ed(fmt, e))?;
                return invoke(&t, fa.as_ref());
            }
            #[cfg(feature = "cst")]
            if let Some(drv) = cst_driver(fmt) {
                let sb = SourceBuf::from_utf8(bytes.to_vec())
                    .map_err(|e| ed(fmt, EditError::Limit(e)))?;
                let tree = drv.parse(sb).map_err(|e| ed(fmt, e))?;
                let (t, fa, _) = drv.project_tape(&tree).map_err(|e| ed(fmt, e))?;
                return invoke(&t, fa.as_ref());
            }
            Err(se(fmt, K::Unsupported, "feature not enabled: tree reader"))
        }
    }
}

/// Parses a single document in `fmt` into a zero-copy [`TreeTape`] (and optional [`TreeFacts`]).
#[doc(hidden)]
pub fn with_doc_tape<T, E: From<SourceError>>(
    bytes: &[u8],
    fmt: F,
    opts: &ReadOptions,
    f: impl FnOnce(&TreeTape<'_>, Option<&TreeFacts>) -> Result<T, E>,
) -> Result<T, E> {
    let mut f = Some(f);
    let mut out: Option<Result<T, E>> = None;
    with_doc_tape_dyn(bytes, fmt, opts, &mut |t, fa| {
        if let Some(func) = f.take() {
            out = Some(func(t, fa));
        }
    })?;
    match out {
        Some(res) => res,
        None => Err(se(fmt, K::Corrupt, "tree reader produced no document").into()),
    }
}

/// Returns the starting index of a truncated top-level RFC 7464 JSON number record lacking
/// trailing whitespace, if `seg` matches that condition (RFC 7464 §2.3).
#[doc(hidden)]
#[inline]
#[must_use]
pub fn is_truncated_rs_number(seg: &[u8]) -> Option<usize> {
    if seg
        .last()
        .is_some_and(|&b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
        && let Some(fi) = seg
            .iter()
            .position(|&b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
        && (seg[fi] == b'-' || seg[fi].is_ascii_digit())
        && seg[fi..]
            .iter()
            .all(|&b| b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E'))
    {
        Some(fi)
    } else {
        None
    }
}

#[inline(never)]
fn for_each_doc_tape_dyn(
    bytes: &[u8],
    fmt: F,
    opts: &ReadOptions,
    cb: &mut dyn FnMut(&TreeTape<'_>, Option<&TreeFacts>) -> bool,
) -> Result<(), SourceError> {
    #[cfg(feature = "fmt-binary")]
    macro_rules! bstream {
        ($err:ty, $fn:path) => {{
            enum Se {
                B($err),
                Lim(SourceError),
                Stop,
            }
            impl From<$err> for Se {
                fn from(e: $err) -> Self {
                    Self::B(e)
                }
            }
            let res = $fn(bytes, |t, fa| {
                if let Err(le) = check_tape_limits(fmt, opts, t) {
                    return Err(Se::Lim(le));
                }
                if cb(t, fa) { Ok(()) } else { Err(Se::Stop) }
            });
            match res {
                Ok(()) | Err(Se::Stop) => Ok(()),
                Err(Se::Lim(le)) => Err(le),
                Err(Se::B(b)) => Err(SourceError::from(b)),
            }
        }};
    }
    match fmt {
        #[cfg(feature = "fmt-json")]
        F::Ndjson | F::Rfc7464 => {
            let rs = fmt == F::Rfc7464;
            let (bom_len, raw_body) = match bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
                Some(rest) => (3usize, rest),
                None => (0usize, bytes),
            };
            let lead_ws = if rs {
                raw_body
                    .iter()
                    .position(|&b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
                    .unwrap_or(raw_body.len())
            } else {
                0
            };
            let base_off = bom_len + lead_ws;
            let body = &raw_body[lead_ws..];
            if rs && !body.is_empty() && body[0] != 0x1E {
                return Err(se(
                    fmt,
                    K::Corrupt,
                    &format!("RFC 7464 must start with 0x1E at byte {base_off}"),
                )
                .with_offset(base_off as u64));
            }
            let (delim, mut pos) = (if rs { 0x1E } else { b'\n' }, 0usize);
            let po = fmts::json::ParseOptions {
                allow_bom: false,
                max_depth: opts.max_depth.unwrap_or(10_000),
                ..Default::default()
            };
            while pos < body.len() {
                let s = pos + usize::from(rs);
                let e = memchr::memchr(delim, &body[s..]).map_or(body.len(), |r| s + r);
                let raw_rec = &body[s..e];
                if rs && is_truncated_rs_number(raw_rec).is_some() {
                    return Err(se(
                        fmt,
                        K::Corrupt,
                        &format!(
                            "RFC 7464 truncated number without trailing whitespace at byte {}",
                            s + base_off
                        ),
                    )
                    .with_offset((s + base_off) as u64));
                }
                let rec = raw_rec.strip_suffix(b"\r").unwrap_or(raw_rec);
                if !rec
                    .iter()
                    .all(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
                {
                    let t = fmts::json::build_with_options(rec, po).map_err(|mut err| {
                        err.offset = err.offset.saturating_add((s + base_off) as u64);
                        retag_src(fmt, SourceError::from(err))
                    })?;
                    check_tape_limits(fmt, opts, &t)?;
                    if !cb(&t, None) {
                        return Ok(());
                    }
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
        F::Yaml if !opts.preserve_facts => {
            use fmts::yaml::cst::{self as yc, DuplicateKeyPolicy as D};
            enum Ye {
                Edit(EditError),
                Lim(SourceError),
                Stop,
            }
            impl From<EditError> for Ye {
                fn from(e: EditError) -> Self {
                    Self::Edit(e)
                }
            }
            let md = opts.max_depth.unwrap_or(128);
            match yc::for_each_yaml_doc_tape(bytes, md, D::Last, |t| {
                if let Err(le) = check_tape_limits(fmt, opts, t) {
                    return Err(Ye::Lim(le));
                }
                if cb(t, None) { Ok(()) } else { Err(Ye::Stop) }
            }) {
                Ok(()) | Err(Ye::Stop) => Ok(()),
                Err(Ye::Lim(le)) => Err(le),
                Err(Ye::Edit(e)) => Err(ed(fmt, e)),
            }
        }
        #[cfg(feature = "fmt-yaml")]
        F::Yaml => {
            use fmts::yaml::cst::{self as yc, DuplicateKeyPolicy as D};
            let sb =
                SourceBuf::from_utf8(bytes.to_vec()).map_err(|e| ed(fmt, EditError::Limit(e)))?;
            let md = opts.max_depth.unwrap_or(128);
            let tree = yc::parse_yaml_cst_with_depth(sb, md).map_err(|e| ed(fmt, e))?;
            for i in 0..yc::document_nodes(&tree).len() {
                let (t, fa, _) =
                    yc::project_yaml_document_tape(&tree, i, D::Last).map_err(|e| ed(fmt, e))?;
                check_tape_limits(fmt, opts, &t)?;
                if !cb(&t, fa.as_ref()) {
                    return Ok(());
                }
            }
            Ok(())
        }
        _ => with_doc_tape_dyn(bytes, fmt, opts, &mut |t, fa| {
            let _ = cb(t, fa);
        }),
    }
}

/// Streams zero or more documents in `fmt` as [`TreeTape`]s into `f` (multi-doc for `Ndjson`,
/// `Rfc7464`, `Cbor`, `MsgPack`, `Yaml`; single-doc otherwise).
#[doc(hidden)]
pub fn for_each_doc_tape<E: From<SourceError>>(
    bytes: &[u8],
    fmt: F,
    opts: &ReadOptions,
    mut f: impl FnMut(&TreeTape<'_>, Option<&TreeFacts>) -> Result<(), E>,
) -> Result<(), E> {
    let mut err: Option<E> = None;
    let res = for_each_doc_tape_dyn(bytes, fmt, opts, &mut |t, fa| match f(t, fa) {
        Ok(()) => true,
        Err(e) => {
            err = Some(e);
            false
        }
    });
    if let Some(e) = err {
        return Err(e);
    }
    res.map_err(Into::into)
}

/// Validates `bytes` as `fmt` (fast native validators -> columnar drain -> [`with_doc_tape`]).
#[doc(hidden)]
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
    let has_node_cap = opts.max_nodes.is_some();
    let _ = (exec, cancel, has_node_cap);
    match fmt {
        #[cfg(feature = "fmt-json")]
        F::Json if !has_node_cap => {
            let po = fmts::json::ParseOptions {
                max_depth: opts.max_depth.unwrap_or(10_000),
                ..Default::default()
            };
            fmts::json::validate_parallel(bytes, po, exec, cancel).map_err(Into::into)
        }
        #[cfg(feature = "fmt-json")]
        F::Json => with_doc_tape_dyn(bytes, fmt, opts, &mut |_, _| {}),
        #[cfg(feature = "fmt-json")]
        F::Ndjson | F::Rfc7464 if !has_node_cap => {
            use fmts::json::Framing::{Ndjson, Rfc7464};
            let fr = if fmt == F::Ndjson { Ndjson } else { Rfc7464 };
            let so = fmts::json::StreamOptions {
                parse: fmts::json::ParseOptions {
                    max_depth: opts.max_depth.unwrap_or(10_000),
                    ..Default::default()
                },
                ..Default::default()
            };
            fmts::json::validate_stream(bytes, fr, so, exec, cancel)
                .map(|_| ())
                .map_err(|e| retag_src(fmt, SourceError::from(e)))
        }
        #[cfg(feature = "fmt-json")]
        F::Ndjson | F::Rfc7464 => for_each_doc_tape_dyn(bytes, fmt, opts, &mut |_, _| true),
        #[cfg(feature = "fmt-config")]
        F::Toml if opts.max_depth.is_none() && !has_node_cap => {
            if opts.toml_spec == Some(0) {
                fmts::toml::validate_with_spec(bytes, fmts::toml::TomlSpec::V1_0)
                    .map_err(|e| ed(fmt, e))
            } else {
                fmts::toml::validate(bytes).map_err(|e| ed(fmt, e))
            }
        }
        #[cfg(feature = "fmt-config")]
        F::Hcl if opts.max_depth.is_none() && !has_node_cap => {
            fmts::hcl::validate(bytes).map_err(|e| ed(fmt, e))
        }
        #[cfg(feature = "fmt-xml")]
        F::Xml if !has_node_cap => {
            let md = opts.max_depth.unwrap_or(fmts::xml::cst::MAX_XML_DEPTH);
            fmts::xml::validate_xml_with_depth(bytes, md).map_err(|e| ed(fmt, e))
        }
        #[cfg(feature = "fmt-yaml")]
        F::Yaml if !has_node_cap => {
            let md = opts.max_depth.unwrap_or(128);
            fmts::yaml::cst::validate_yaml_with_depth(bytes, md).map_err(|e| ed(fmt, e))
        }
        #[cfg(feature = "fmt-yaml")]
        F::Yaml => for_each_doc_tape_dyn(bytes, F::Yaml, opts, &mut |_, _| true),
        #[cfg(feature = "fmt-binary")]
        F::Cbor if !has_node_cap => {
            let mut co = fmts::cbor::CborOptions::default();
            if let Some(md) = opts.max_depth {
                co.max_depth = md;
            }
            fmts::cbor::validate_stream_with_options(bytes, co).map_err(SourceError::from)
        }
        #[cfg(feature = "fmt-binary")]
        F::Cbor => for_each_doc_tape_dyn(bytes, F::Cbor, opts, &mut |_, _| true),
        #[cfg(feature = "fmt-binary")]
        F::MsgPack if !has_node_cap => {
            let mut mo = fmts::msgpack::MsgPackOptions::default();
            if let Some(md) = opts.max_depth {
                mo.max_depth = md;
            }
            fmts::msgpack::validate_stream_with_options(bytes, mo).map_err(SourceError::from)
        }
        #[cfg(feature = "fmt-binary")]
        F::MsgPack => for_each_doc_tape_dyn(bytes, F::MsgPack, opts, &mut |_, _| true),
        #[cfg(feature = "fmt-sheet")]
        F::Xlsx | F::Ods => {
            let r = open_sheet(bytes, fmt)?;
            let so = sheet_read_options(&r, opts);
            if opts.sheet.is_some() {
                r.read_sheet(&so).map_err(|e| {
                    let s = SourceError::from(e);
                    se(fmt, s.kind, &s.message)
                })?;
            } else {
                r.read_workbook(&so).map_err(|e| {
                    let s = SourceError::from(e);
                    se(fmt, s.kind, &s.message)
                })?;
            }
            Ok(())
        }
        #[cfg(feature = "fmt-sty")]
        F::Sty => {
            let r: Arc<dyn crate::host::ReadAt> =
                Arc::new(crate::host::OwnedReadAt::from_vec(bytes.to_vec()));
            fmts::sty::validate_sty(r, exec, cancel)
                .map(|_| ())
                .map_err(Into::into)
        }
        #[cfg(feature = "__columnar")]
        f if f.caps().flags.contains(C::READ_TABLE) && !f.caps().flags.contains(C::READ_TREE) => {
            read_table_batches(bytes, fmt, opts, exec, cancel).map(|_| ())
        }
        f if f.caps().flags.contains(C::READ_TREE) => {
            with_doc_tape_dyn(bytes, fmt, opts, &mut |_, _| {})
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
pub(crate) fn read_table_batches(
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
    #[cfg(any(feature = "fmt-parquet", feature = "fmt-arrow", feature = "fmt-sty"))]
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
                has_header: opts.csv_header,
                quote: opts.csv_quote.unwrap_or(b'"'),
                all_strings: opts.csv_all_strings,
                comment: opts.csv_comment,
                ..Default::default()
            };
            let (sh, bs) = fmts::csv::read_csv_batches(bytes, co, None, Vec::new(), exec, cancel)
                .map_err(|e| retag_src(fmt, SourceError::from(e)))?;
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
        #[cfg(feature = "fmt-sty")]
        F::Sty => {
            let (meta, bs) = fmts::sty::read_sty_batches(rd(), Default::default(), exec, cancel)?;
            mk_tbl(meta.column_names(), meta.logical_types(), bs)
        }
        #[cfg(feature = "fmt-sheet")]
        F::Xlsx | F::Ods => {
            let r = open_sheet(bytes, fmt)?;
            let so = sheet_read_options(&r, opts);
            let (sh, bs) = r.read_batches(&so).map_err(|e| {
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
    feature = "fmt-sheet",
    feature = "fmt-sty"
))]
mod tests {
    #[allow(unused_imports)]
    use super::*;
    use crate::host::{InlineExecutor, NeverCancel};
    use alloc::vec;

    const ALL_FORMATS: [F; 23] = [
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
        F::Sty,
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
            F::Parquet | F::ArrowIpc | F::Sty | F::Xlsx | F::Ods => {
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
    fn yaml_preserve_facts_selects_zero_cst_vs_cst_and_unifies_last_dup_policy() {
        let src = b"# comment\na: 1\na: 2\n";
        let (no_f, val) = with_doc_tape::<(bool, Vec<u8>), SourceError>(
            src,
            F::Yaml,
            &ReadOptions::default(),
            |t, f| {
                let v = t.raw_bytes(t.nodes()[2]).unwrap_or(&[]).to_vec();
                Ok((f.is_some(), v))
            },
        )
        .unwrap();
        assert!(!no_f && val == b"2");
        let with_f = with_doc_tape::<bool, SourceError>(
            src,
            F::Yaml,
            &ReadOptions {
                preserve_facts: true,
                ..ReadOptions::default()
            },
            |_, f| Ok(f.is_some()),
        )
        .unwrap();
        assert!(with_f);
        // Multi-doc stream also unifies DuplicateKeyPolicy::Last on both zero-CST and CST paths.
        let multi = b"---\na: 1\na: 2\n---\nb: 3\nb: 4\n";
        let mut docs = 0usize;
        for_each_doc_tape::<SourceError>(multi, F::Yaml, &ReadOptions::default(), |_, _| {
            docs += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(docs, 2);
        let mut cst_docs = 0usize;
        for_each_doc_tape::<SourceError>(
            multi,
            F::Yaml,
            &ReadOptions {
                preserve_facts: true,
                ..ReadOptions::default()
            },
            |_, _| {
                cst_docs += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(cst_docs, 2);
    }

    #[test]
    fn sheet_read_options_selects_worksheet_and_evaluates_formulas() {
        use super::super::sheet::{CellData, CellValue, SheetData, SheetFormat, WorkbookData};
        let mut s1 = SheetData::new("First");
        s1.set(0, 0, CellData::value(CellValue::Str("k".into())));
        s1.set(1, 0, CellData::value(CellValue::Int(10)));
        let mut s2 = SheetData::new("Second");
        s2.set(0, 0, CellData::value(CellValue::Str("v".into())));
        s2.set(1, 0, CellData::formula("2+3", CellValue::Int(999)));
        let wb = WorkbookData {
            format: SheetFormat::Xlsx,
            sheets: vec![s1, s2],
            date_1904: false,
        };
        let xlsx = super::super::sheet::write_xlsx_workbook(&wb).unwrap();

        let ro_cached = ReadOptions {
            sheet: Some(String::from("Second")),
            eval_formulas: false,
            ..Default::default()
        };
        let t_cached =
            read_table_batches(&xlsx, F::Xlsx, &ro_cached, &InlineExecutor, &NeverCancel).unwrap();
        assert_eq!(t_cached.names, vec!["v"]);
        assert_eq!(
            t_cached.batches[0].columns[0].slice_row_typed_scalar(0),
            crate::model::columnar::ScalarValue::Int64(999)
        );

        let ro_eval = ReadOptions {
            sheet: Some(String::from("1")),
            eval_formulas: true,
            ..Default::default()
        };
        let t_eval =
            read_table_batches(&xlsx, F::Xlsx, &ro_eval, &InlineExecutor, &NeverCancel).unwrap();
        assert_eq!(t_eval.names, vec!["v"]);
        assert_eq!(
            t_eval.batches[0].columns[0].slice_row_typed_scalar(0),
            crate::model::columnar::ScalarValue::Int64(5)
        );
    }

    #[test]
    fn odin_format_aliases_resolve() {
        for (alias, expected) in vec![
            ("sty", F::Sty),
            ("styf", F::Sty),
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
