//! Ergonomic top-level public facade (`stury::*`) for format detection, validation, streaming
//! cross-format conversion, byte-preserving CST editing, and semantic diffing (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

#[cfg(feature = "cst")]
use alloc::string::String;
use alloc::{borrow::Cow, boxed::Box, vec::Vec};
use core::fmt;

#[cfg(feature = "cst")]
use crate::formats::dispatch;
use crate::formats::dispatch::{for_each_doc_tape, make_tree_writer, validate_bytes};
#[cfg(feature = "__columnar")]
use crate::formats::dispatch::{make_batch_writer, read_table_batches};
use crate::host::{InlineExecutor, IoError, NeverCancel};
use crate::model::{SourceError, SourceErrorKind as SK, write::WriteError};

pub use crate::formats::detect::{CompressionKind, SniffConfidence, SniffResult, TextEncoding};
pub use crate::formats::dispatch::ReadOptions;
pub use crate::model::format::{CapFlags, Duplicates, FormatCaps, FormatId, RecordFraming};
pub use crate::model::write::{FactsPolicy, WriteOptions, WriteReport};
#[cfg(feature = "cst")]
pub use crate::ops::diff::{DiffOp, DiffOptions, DiffValue};
#[cfg(feature = "cst")]
pub use crate::ops::edit::{
    CommitResult, EditOptions, EditSession, EditStep, EditTarget, InsertSpec, Position, ValueSpec,
};
#[cfg(feature = "query-core")]
pub use crate::ops::query::QueryEngine;

/// Coarse error classification returned by top-level [`crate`] facade functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// Input document violated format syntax or structural rules.
    Syntax,
    /// Requested operation is not supported for the given [`FormatId`].
    UnsupportedFormat,
    /// Required format or operation Cargo feature was not compiled in.
    UnsupportedFeature,
    /// Caller supplied an invalid or incompatible option.
    InvalidOption,
    /// Value or column type did not match the target format or operation.
    TypeMismatch,
    /// Nesting depth, node count, memory budget, or allocation limit was exceeded.
    LimitExceeded,
    /// Underlying byte stream or random-access I/O failure.
    Io,
    /// Operation was cancelled via a [`CancelToken`](crate::host::CancelToken).
    Cancelled,
    /// Semantic diff or patch operation failed.
    Diff,
    /// Byte-preserving CST edit failed.
    Edit,
    /// Query compilation or execution failed.
    Query,
}

/// Unified error returned by top-level [`crate`] facade functions.
#[derive(Debug)]
pub struct Error {
    kind: ErrorKind,
    format: Option<FormatId>,
    offset: Option<u64>,
    message: Cow<'static, str>,
    source: Option<Box<dyn core::error::Error + Send + Sync + 'static>>,
}

impl Error {
    fn msg(kind: ErrorKind, format: Option<FormatId>, message: &'static str) -> Self {
        Self {
            kind,
            format,
            offset: None,
            message: Cow::Borrowed(message),
            source: None,
        }
    }
    fn tag(mut self, fmt: FormatId) -> Self {
        self.format = Some(fmt);
        self
    }
    /// Coarse [`ErrorKind`] classification.
    #[must_use]
    pub const fn kind(&self) -> ErrorKind {
        self.kind
    }
    /// Associated [`FormatId`], if any.
    #[must_use]
    pub const fn format(&self) -> Option<FormatId> {
        self.format
    }
    /// Associated byte offset, if known.
    #[must_use]
    pub const fn offset(&self) -> Option<u64> {
        self.offset
    }
    /// Human-readable error message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let has_off = self.message.contains("at byte ") || self.message.contains("at offset ");
        match (self.format, self.offset.filter(|_| !has_off)) {
            (Some(id), Some(off)) => write!(f, "{id} error at byte {off}: {}", self.message),
            (Some(id), None) => write!(f, "{id} error: {}", self.message),
            (None, Some(off)) => write!(f, "error at byte {off}: {}", self.message),
            (None, None) => f.write_str(&self.message),
        }
    }
}

impl core::error::Error for Error {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        self.source
            .as_deref()
            .map(|e| e as &(dyn core::error::Error + 'static))
    }
}

impl From<SourceError> for Error {
    fn from(err: SourceError) -> Self {
        use ErrorKind as E;
        let kind = match err.kind {
            SK::Corrupt => E::Syntax,
            SK::TypeMismatch => E::TypeMismatch,
            SK::Unsupported if err.message.contains("feature not enabled") => E::UnsupportedFeature,
            SK::Unsupported => E::UnsupportedFormat,
            SK::InvalidArgument => E::InvalidOption,
            SK::Io(_) => E::Io,
            SK::OutOfMemory => E::LimitExceeded,
            SK::Cancelled => E::Cancelled,
        };
        let off = ["at byte ", "at offset ", "at "].iter().find_map(|p| {
            let tail = err.message.rsplit_once(p)?.1;
            tail.split(|c: char| !c.is_ascii_digit())
                .next()?
                .parse()
                .ok()
        });
        let (format, message) = (
            FormatId::from_name(err.format),
            Cow::Owned(err.message.clone()),
        );
        Self {
            kind,
            format,
            offset: off,
            message,
            source: Some(Box::new(err)),
        }
    }
}

macro_rules! err_from { ($($(#[$m:meta])* $ty:ty => |$e:ident| $k:expr;)*) => {$(
    $(#[$m])* impl From<$ty> for Error {
        fn from($e: $ty) -> Self {
            Self { kind: $k, format: None, offset: None, message: Cow::Owned(alloc::format!("{}", $e)), source: Some(Box::new($e)) }
        }
    }
)*}; }

err_from! {
    WriteError => |e| match e {
        WriteError::Io(_) => ErrorKind::Io,
        WriteError::UnsupportedValue(_) => ErrorKind::TypeMismatch,
        WriteError::BadOption(m) if m.contains("feature not enabled") => ErrorKind::UnsupportedFeature,
        WriteError::BadOption(_) => ErrorKind::InvalidOption,
        WriteError::OutOfMemory => ErrorKind::LimitExceeded,
    };
    IoError => |e| if e == IoError::OutOfMemory { ErrorKind::LimitExceeded } else { ErrorKind::Io };
    #[cfg(feature = "cst")]
    crate::ops::edit::EditError => |e| match e {
        crate::ops::edit::EditError::SyntaxError
        | crate::ops::edit::EditError::Limit(crate::model::cst::CstLimitError::InvalidUtf8) => ErrorKind::Syntax,
        crate::ops::edit::EditError::Limit(_) => ErrorKind::LimitExceeded,
        _ => ErrorKind::Edit,
    };
    #[cfg(feature = "cst")]
    crate::ops::diff::DiffError => |e| if matches!(e, crate::ops::diff::DiffError::DepthExceeded) { ErrorKind::LimitExceeded } else { ErrorKind::Diff };
    #[cfg(feature = "query-core")]
    crate::ops::query::QueryError => |_e| ErrorKind::Query;
}

/// Semantic diff result returned by [`diff`].
#[cfg(feature = "cst")]
#[derive(Debug, Clone, PartialEq)]
pub struct DiffResult {
    /// Ordered RFC 6902 structural operations transforming `old` into `new`.
    pub ops: Vec<DiffOp>,
}

#[cfg(feature = "cst")]
impl DiffResult {
    /// Returns `true` when both documents are semantically equal.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }
    /// Returns the number of emitted diff operations.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ops.len()
    }
    /// Serializes the diff operations as an RFC 6902 JSON Patch string.
    pub fn to_json_patch(&self) -> Result<String, Error> {
        Ok(crate::ops::diff::diff_to_json_patch(&self.ops)?)
    }
}

/// Inspects a byte prefix to detect its [`FormatId`], outer compression, and text encoding.
#[must_use]
pub fn sniff(bytes: &[u8]) -> SniffResult {
    crate::formats::detect::sniff_bytes(bytes)
}

/// Strictly validates `bytes` as `format` using default options on the calling thread.
pub fn validate(bytes: &[u8], format: FormatId) -> Result<(), Error> {
    let ro = ReadOptions::default();
    validate_bytes(bytes, format, &ro, &InlineExecutor, &NeverCancel).map_err(Error::from)
}

#[cfg(feature = "__columnar")]
fn emit_batches(
    to: FormatId,
    opts: &WriteOptions,
    names: &[alloc::string::String],
    schema: &[crate::model::columnar::LogicalType],
    batches: &[crate::model::columnar::OwnedBatch],
) -> Result<Vec<u8>, Error> {
    let tag = |e: WriteError| Error::from(e).tag(to);
    let mut w = make_batch_writer(to, opts.clone()).map_err(tag)?;
    let refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    let mut out = Vec::new();
    w.begin(&refs, schema, &mut out).map_err(tag)?;
    for b in batches {
        w.write_batch(b, &mut out).map_err(tag)?;
    }
    w.finish(&mut out).map_err(tag)?;
    Ok(out)
}

/// Converts `bytes` from `from` into `to`, streaming multi-doc tree formats and columnar tables.
pub fn convert(
    bytes: &[u8],
    from: FormatId,
    to: FormatId,
    opts: &WriteOptions,
) -> Result<Vec<u8>, Error> {
    use CapFlags as C;
    let (fc, tc) = (from.caps(), to.caps());
    let (ff, tf) = (fc.flags, tc.flags);
    let ro = ReadOptions {
        preserve_facts: !fc.native_facts.is_empty()
            && (opts.facts_policy == FactsPolicy::Refuse || !tc.native_facts.is_empty()),
        ..Default::default()
    };
    let werr = |e: WriteError| Error::from(e).tag(to);

    if ff.contains(C::READ_TREE) && tf.contains(C::WRITE_TREE) {
        let mut w = make_tree_writer(to, opts.clone()).map_err(werr)?;
        let (mut out, mut docs) = (Vec::new(), 0usize);
        for_each_doc_tape::<Error>(bytes, from, &ro, |t, fa| {
            docs += 1;
            if docs > 1 && !tf.contains(C::MULTI_DOC) {
                return Err(Error::msg(
                    ErrorKind::TypeMismatch,
                    Some(to),
                    "target format does not support multiple documents",
                ));
            }
            let rep = w.write_tree(t, fa, &mut out).map_err(werr)?;
            if opts.facts_policy == FactsPolicy::Refuse && !rep.dropped_facts.is_empty() {
                return Err(Error::msg(
                    ErrorKind::TypeMismatch,
                    Some(to),
                    "conversion would drop semantic facts",
                ));
            }
            Ok(())
        })?;
        w.finish(&mut out).map_err(werr)?;
        return Ok(out);
    }

    #[cfg(feature = "__columnar")]
    if ff.contains(C::READ_TABLE) && tf.contains(C::WRITE_BATCH) && to != FormatId::Json {
        match read_table_batches(bytes, from, &ro, &InlineExecutor, &NeverCancel) {
            Ok(t) => return emit_batches(to, opts, &t.names, &t.schema, &t.batches),
            Err(e) if e.kind == SK::Unsupported && ff.contains(C::READ_TREE) => {}
            Err(e) => return Err(e.into()),
        }
    }

    #[cfg(feature = "__columnar")]
    if ff.contains(C::READ_TABLE) && tf.contains(C::WRITE_TREE) {
        use crate::model::columnar::ScalarValue;
        let tbl = read_table_batches(bytes, from, &ro, &InlineExecutor, &NeverCancel)?;
        let mut w = make_tree_writer(to, opts.clone()).map_err(werr)?;
        let mut out = Vec::new();
        if tf.contains(C::MULTI_DOC) {
            for b in &tbl.batches {
                for i in 0..b.len() {
                    let p = b.sel.as_ref().map_or(i, |s| s[i] as usize);
                    let row = tbl
                        .names
                        .iter()
                        .enumerate()
                        .map(|(c, n)| (n.as_str().into(), b.columns[c].slice_row_typed_scalar(p)))
                        .collect();
                    w.write_scalar(&ScalarValue::Struct(row), &mut out)
                        .map_err(werr)?;
                }
            }
        } else {
            let mut rows = Vec::new();
            for b in &tbl.batches {
                for i in 0..b.len() {
                    let p = b.sel.as_ref().map_or(i, |s| s[i] as usize);
                    let row =
                        tbl.names.iter().enumerate().map(|(c, n)| {
                            (n.as_str().into(), b.columns[c].slice_row_typed_scalar(p))
                        });
                    rows.push(ScalarValue::Struct(row.collect()));
                }
            }
            w.write_scalar(&ScalarValue::List(rows), &mut out)
                .map_err(werr)?;
        }
        w.finish(&mut out).map_err(werr)?;
        return Ok(out);
    }

    #[cfg(feature = "query-core")]
    if ff.contains(C::READ_TREE) && tf.contains(C::WRITE_BATCH) {
        use crate::lang::sql::TableSchema;
        use crate::model::columnar::{LogicalType, ScalarValue};
        use crate::ops::query::{BatchTableSource, QueryError, TableSource};
        let mut sources = Vec::new();
        for_each_doc_tape::<Error>(bytes, from, &ro, |tape, fa| {
            if opts.facts_policy == FactsPolicy::Refuse
                && !(crate::model::write::present_facts(tape, fa) - tc.native_facts).is_empty()
            {
                return Err(Error::msg(
                    ErrorKind::TypeMismatch,
                    Some(to),
                    "conversion would drop semantic facts",
                ));
            }
            sources.push(BatchTableSource::from_tree_tape(tape).map_err(QueryError::Engine)?);
            Ok(())
        })?;
        if sources.len() <= 1 {
            let (names, schema, batches) = match sources.into_iter().next() {
                Some(src) => {
                    let (n, s): (Vec<_>, Vec<_>) = src
                        .table_schema()
                        .columns
                        .into_iter()
                        .map(|c| (c.name, c.logical_type))
                        .unzip();
                    let bs = src
                        .scan(None, &[], &InlineExecutor, &NeverCancel)
                        .map_err(QueryError::Engine)?;
                    (n, s, bs)
                }
                None => (Vec::new(), Vec::new(), Vec::new()),
            };
            return emit_batches(to, opts, &names, &schema, &batches);
        }
        let (mut names, mut schema, mut raw_rows) = (
            Vec::<alloc::string::String>::new(),
            Vec::<LogicalType>::new(),
            Vec::<Vec<(usize, ScalarValue)>>::new(),
        );
        for src in sources {
            let cols = src.table_schema().columns;
            let col_map: Vec<usize> = cols
                .iter()
                .map(|c| {
                    if let Some(p) = names.iter().position(|n| n == &c.name) {
                        schema[p] = match (&schema[p], &c.logical_type) {
                            (LogicalType::Null, t) | (t, LogicalType::Null) => t.clone(),
                            (a, b) if a == b => a.clone(),
                            (LogicalType::Int64, LogicalType::UInt64)
                            | (LogicalType::UInt64, LogicalType::Int64) => LogicalType::Decimal {
                                precision: 20,
                                scale: 0,
                            },
                            (
                                LogicalType::Int64
                                | LogicalType::UInt64
                                | LogicalType::Decimal { .. },
                                LogicalType::Float64,
                            )
                            | (
                                LogicalType::Float64,
                                LogicalType::Int64
                                | LogicalType::UInt64
                                | LogicalType::Decimal { .. },
                            ) => LogicalType::Float64,
                            _ => LogicalType::Variant,
                        };
                        p
                    } else {
                        let p = names.len();
                        names.push(c.name.clone());
                        schema.push(c.logical_type.clone());
                        p
                    }
                })
                .collect();
            let bs = src
                .scan(None, &[], &InlineExecutor, &NeverCancel)
                .map_err(QueryError::Engine)?;
            for b in &bs {
                for r in 0..b.len() {
                    let phys = b.sel.as_ref().map_or(r, |s| s[r] as usize);
                    let row = col_map
                        .iter()
                        .enumerate()
                        .map(|(ci, &dst)| (dst, b.columns[ci].slice_row_typed_scalar(phys)))
                        .collect();
                    raw_rows.push(row);
                }
            }
        }
        let aligned: Vec<Vec<ScalarValue>> = raw_rows
            .into_iter()
            .map(|r| {
                let mut out = alloc::vec![ScalarValue::Null; names.len()];
                for (dst, v) in r {
                    out[dst] = match (&schema[dst], v) {
                        (LogicalType::Float64, ScalarValue::Int64(n)) => {
                            ScalarValue::Float64(n as f64)
                        }
                        (LogicalType::Float64, ScalarValue::UInt64(n)) => {
                            ScalarValue::Float64(n as f64)
                        }
                        (
                            LogicalType::Decimal {
                                precision,
                                scale: 0,
                            },
                            ScalarValue::Int64(n),
                        ) => ScalarValue::Decimal128 {
                            value: i128::from(n),
                            precision: *precision,
                            scale: 0,
                        },
                        (
                            LogicalType::Decimal {
                                precision,
                                scale: 0,
                            },
                            ScalarValue::UInt64(n),
                        ) => ScalarValue::Decimal128 {
                            value: i128::from(n),
                            precision: *precision,
                            scale: 0,
                        },
                        (_, v) => v,
                    };
                }
                out
            })
            .collect();
        let ts = TableSchema::from_pairs(
            names
                .iter()
                .zip(&schema)
                .map(|(n, t)| (n.as_str(), t.clone())),
        );
        let unified = BatchTableSource::from_rows(ts, &aligned).map_err(QueryError::Engine)?;
        let bs = unified
            .scan(None, &[], &InlineExecutor, &NeverCancel)
            .map_err(QueryError::Engine)?;
        return emit_batches(to, opts, &names, &schema, &bs);
    }

    let k = if (ff.contains(C::READ_TREE) || ff.contains(C::READ_TABLE))
        && (tf.contains(C::WRITE_TREE) || tf.contains(C::WRITE_BATCH))
    {
        ErrorKind::UnsupportedFeature
    } else {
        ErrorKind::UnsupportedFormat
    };
    Err(Error::msg(k, Some(to), "conversion not supported"))
}

/// Opens a lossless byte-preserving [`EditSession`] for `bytes` in `format`.
#[cfg(feature = "cst")]
pub fn edit(bytes: &[u8], format: FormatId) -> Result<EditSession, Error> {
    use ErrorKind as E;
    if !format.caps().flags.contains(CapFlags::HAS_CST) {
        return Err(Error::msg(E::UnsupportedFormat, Some(format), "no CST"));
    }
    if dispatch::cst_driver(format).is_none() {
        return Err(Error::msg(E::UnsupportedFeature, Some(format), "CST off"));
    }
    EditSession::parse(bytes, format).map_err(|e| Error::from(e).tag(format))
}

/// Computes a semantic structural diff between `old` and `new` in `format`.
#[cfg(feature = "cst")]
pub fn diff(
    old: &[u8],
    new: &[u8],
    format: FormatId,
    opts: &DiffOptions<'_>,
) -> Result<DiffResult, Error> {
    let ro = ReadOptions::default();
    dispatch::with_doc_tape::<DiffResult, Error>(old, format, &ro, |a, _| {
        dispatch::with_doc_tape::<DiffResult, Error>(new, format, &ro, |b, _| {
            Ok(DiffResult {
                ops: crate::ops::diff::diff_tapes(a, b, opts)?,
            })
        })
    })
}

#[cfg(all(
    test,
    feature = "fmt-json",
    feature = "fmt-csv",
    feature = "fmt-yaml",
    feature = "fmt-config",
    feature = "fmt-binary",
    feature = "fmt-parquet",
    feature = "fmt-arrow",
    feature = "fmt-sheet",
    feature = "cst",
    feature = "query-core"
))]
mod tests {
    use super::*;

    #[test]
    fn facade_sniff_validate_convert_diff_edit() {
        let json = br#"{"name":"ada","score":42}"#;
        assert_eq!(sniff(json).format, Some(FormatId::Json));
        validate(json, FormatId::Json).unwrap();

        let toml = convert(
            json,
            FormatId::Json,
            FormatId::Toml,
            &WriteOptions::default(),
        )
        .unwrap();
        validate(&toml, FormatId::Toml).unwrap();
        let cbor = convert(
            &toml,
            FormatId::Toml,
            FormatId::Cbor,
            &WriteOptions::default(),
        )
        .unwrap();
        let mp = convert(
            &cbor,
            FormatId::Cbor,
            FormatId::MsgPack,
            &WriteOptions::default(),
        )
        .unwrap();
        let back = convert(
            &mp,
            FormatId::MsgPack,
            FormatId::Json,
            &WriteOptions {
                compact: true,
                sort_keys: true,
                ..WriteOptions::default()
            },
        )
        .unwrap();
        assert_eq!(back, b"{\"name\":\"ada\",\"score\":42}\n");

        let ndjson = b"{\"k\":1}\n{\"k\":2}\n{\"k\":3}\n";
        let cbor_seq = convert(
            ndjson,
            FormatId::Ndjson,
            FormatId::Cbor,
            &WriteOptions::default(),
        )
        .unwrap();
        let mp_seq = convert(
            &cbor_seq,
            FormatId::Cbor,
            FormatId::MsgPack,
            &WriteOptions::default(),
        )
        .unwrap();
        assert_eq!(
            convert(
                &mp_seq,
                FormatId::MsgPack,
                FormatId::Ndjson,
                &WriteOptions::default()
            )
            .unwrap(),
            ndjson
        );
        let nd_pq = convert(
            ndjson,
            FormatId::Ndjson,
            FormatId::Parquet,
            &WriteOptions::default(),
        )
        .unwrap();
        validate(&nd_pq, FormatId::Parquet).unwrap();

        let csv = b"id,name\n1,alice\n2,bob\n";
        let pq = convert(
            csv,
            FormatId::Csv,
            FormatId::Parquet,
            &WriteOptions::default(),
        )
        .unwrap();
        let arrow = convert(
            &pq,
            FormatId::Parquet,
            FormatId::ArrowIpc,
            &WriteOptions::default(),
        )
        .unwrap();
        let xlsx = convert(
            &arrow,
            FormatId::ArrowIpc,
            FormatId::Xlsx,
            &WriteOptions::default(),
        )
        .unwrap();
        assert_eq!(
            convert(
                &xlsx,
                FormatId::Xlsx,
                FormatId::Csv,
                &WriteOptions::default()
            )
            .unwrap(),
            csv
        );

        let pq2 = convert(
            br#"[{"id":1,"name":"alice"},{"id":2,"name":"bob"}]"#,
            FormatId::Json,
            FormatId::Parquet,
            &WriteOptions::default(),
        )
        .unwrap();
        validate(&pq2, FormatId::Parquet).unwrap();
        let cbor_rows =
            convert(csv, FormatId::Csv, FormatId::Cbor, &WriteOptions::default()).unwrap();
        assert_eq!(
            convert(
                &cbor_rows,
                FormatId::Cbor,
                FormatId::Ndjson,
                &WriteOptions::default()
            )
            .unwrap(),
            b"{\"id\":1,\"name\":\"alice\"}\n{\"id\":2,\"name\":\"bob\"}\n"
        );

        let d = diff(
            br#"{"a":1,"b":2}"#,
            br#"{"a":1,"b":3}"#,
            FormatId::Json,
            &DiffOptions::default(),
        )
        .unwrap();
        assert_eq!(d.len(), 1);
        assert!(d.to_json_patch().unwrap().contains("\"replace\""));

        let mut sess = edit(br#"{"a": 1}"#, FormatId::Json).unwrap();
        sess.set(EditTarget::Path(&[EditStep::Key("a")]), ValueSpec::Int(9))
            .unwrap();
        assert_eq!(
            sess.commit(EditOptions::default()).unwrap().bytes,
            br#"{"a": 9}"#
        );

        let err = validate(b"{bad", FormatId::Json).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Syntax);
        assert_eq!(err.format(), Some(FormatId::Json));
        assert!(err.offset().is_some());
        assert!(core::error::Error::source(&err).is_some());
    }
}
