//! Ergonomic top-level public facade (`stury::*`) (`no_std + alloc`, `#![forbid(unsafe_code)]`):
//!
//! - [`sniff`], [`validate`] / [`validate_with_options`]: format detection and validation.
//! - [`format()`]: canonical reformatting within one format.
//! - [`convert`] / [`convert_with_read_options`]: streaming cross-format conversion, including
//!   native `.sty` columnar container read/write via [`FormatId::Sty`] (`fmt-sty`).
//! - [`edit`] (`cst`): byte-preserving CST editing through [`EditSession`].
//! - [`diff`] / [`diff_formats`], [`patch`], [`merge`] (`cst`): semantic diff, RFC 6902 patch
//!   application, and three-way merge.
//!
//! Every facade function returns [`Error`]; module errors (`.sty`, `.dbsty/`, schema, `serde`
//! bridge, edit, diff, query) convert into it with `?`, keeping the original as
//! [`core::error::Error::source`].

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
#[cfg(feature = "__columnar")]
pub use crate::model::columnar::ScalarValue;
pub use crate::model::format::{CapFlags, Duplicates, FormatCaps, FormatId, RecordFraming};
pub use crate::model::write::{FactsPolicy, WriteOptions, WriteReport};
#[cfg(feature = "cst")]
pub use crate::ops::diff::{
    ConflictKind, ConflictStrategy, DiffError, DiffOp, DiffOptions, DiffValue, MergeConflict,
    MergeError, MergeOptions, MergeResult, PatchError, PatchOptions,
};
#[cfg(feature = "cst")]
pub use crate::ops::edit::{
    CommitResult, EditError, EditOptions, EditSession, EditStep, EditTarget, InsertSpec, Position,
    ValueSpec,
};
#[cfg(feature = "query-core")]
pub use crate::ops::query::{QueryEngine, TableSource};
#[cfg(feature = "schema-validate")]
pub use crate::ops::schema::{
    EmptyResolver, MapResolver, SchemaDialect, SchemaDoc, SchemaError, SchemaLoadOptions,
    SchemaResolver, ValidateOptions, ValidateScratch, ValidationDetail, ValidationReport,
    load_ddl_schema, load_json_schema, load_schema, validate_json_bytes, validate_tape,
};
#[cfg(all(feature = "schema-validate", feature = "fmt-xml"))]
pub use crate::ops::schema::{load_xsd_schema, validate_xml_bytes};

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
    /// Native `.dbsty/` lock, catalog, read-only, or transaction conflict/constraint failure.
    Storage,
    /// Schema document is invalid, unresolvable, or uses an unsupported dialect feature.
    Schema,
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

const _: () = {
    const fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send_sync::<Error>();
    #[cfg(feature = "query-core")]
    assert_send_sync::<QueryEngine>();
    #[cfg(feature = "cst")]
    {
        assert_send_sync::<EditSession>();
        assert_send_sync::<crate::model::cst::CstTree>();
    }
    #[cfg(feature = "schema-validate")]
    assert_send_sync::<SchemaDoc>();
    #[cfg(feature = "dbsty")]
    {
        assert_send_sync::<crate::ops::store::DbEngine>();
        assert_send_sync::<crate::ops::store::ReadTx>();
        assert_send_sync::<crate::ops::store::OptimisticTx>();
    }
};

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
    fn dropped_facts(format: FormatId, dropped: crate::model::facts::FactMask) -> Self {
        Self {
            kind: ErrorKind::TypeMismatch,
            format: Some(format),
            offset: None,
            message: Cow::Owned(alloc::format!(
                "conversion would drop semantic facts: {dropped}"
            )),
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
        let off = err.offset.or_else(|| {
            ["at byte offset ", "at byte ", "at offset ", "at "]
                .iter()
                .find_map(|p| {
                    let tail = err.message.rsplit_once(p)?.1;
                    tail.split(|c: char| !c.is_ascii_digit())
                        .next()?
                        .parse()
                        .ok()
                })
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

macro_rules! err_from {
    (@opt) => { None };
    (@opt $x:expr) => { $x };
    ($($(#[$m:meta])* $ty:ty => |$e:ident| $k:expr $(, format $f:expr)? $(, offset $o:expr)?;)*) => {$(
        $(#[$m])* impl From<$ty> for Error {
            fn from($e: $ty) -> Self {
                Self {
                    kind: $k,
                    format: err_from!(@opt $($f)?),
                    offset: err_from!(@opt $($o)?),
                    message: Cow::Owned(alloc::format!("{}", $e)),
                    source: Some(Box::new($e)),
                }
            }
        }
    )*};
}

#[cfg(feature = "fmt-sty")]
const fn sty_kind(e: &crate::formats::sty::StyError) -> ErrorKind {
    use crate::formats::sty::StyError as S;
    match e {
        S::Io(_) => ErrorKind::Io,
        S::UnsupportedCapability(_) => ErrorKind::UnsupportedFormat,
        S::AddressSpaceOverflow | S::OutOfMemory => ErrorKind::LimitExceeded,
        S::InvalidArgument(_) => ErrorKind::InvalidOption,
        S::Cancelled => ErrorKind::Cancelled,
        _ => ErrorKind::Syntax,
    }
}

#[cfg(feature = "dbsty")]
const fn db_kind(e: &crate::ops::store::DbError) -> ErrorKind {
    use crate::ops::store::DbError as D;
    match e {
        D::Io(_) | D::IoPoisoned => ErrorKind::Io,
        D::Sty(s) => sty_kind(s),
        D::Locked | D::ReadOnly | D::NotFound(_) | D::AlreadyExists(_) => ErrorKind::Storage,
        D::InvalidArgument(_) => ErrorKind::InvalidOption,
        D::SchemaMismatch(_) => ErrorKind::TypeMismatch,
        D::OutOfMemory => ErrorKind::LimitExceeded,
        D::Cancelled => ErrorKind::Cancelled,
        _ => ErrorKind::Syntax,
    }
}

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
    #[cfg(feature = "cst")]
    crate::ops::diff::PatchError => |e| match e {
        crate::ops::diff::PatchError::DepthExceeded
        | crate::ops::diff::PatchError::BudgetExceeded => ErrorKind::LimitExceeded,
        crate::ops::diff::PatchError::InvalidPatchJson { .. }
        | crate::ops::diff::PatchError::InvalidPointer { .. } => ErrorKind::Syntax,
        crate::ops::diff::PatchError::UnspellableValue(_) => ErrorKind::TypeMismatch,
        crate::ops::diff::PatchError::CstEdit(
            crate::ops::edit::EditError::SyntaxError
            | crate::ops::edit::EditError::Limit(crate::model::cst::CstLimitError::InvalidUtf8),
        ) => ErrorKind::Syntax,
        crate::ops::diff::PatchError::CstEdit(crate::ops::edit::EditError::Limit(_)) => {
            ErrorKind::LimitExceeded
        }
        _ => ErrorKind::Diff,
    };
    #[cfg(feature = "cst")]
    crate::ops::diff::MergeError => |e| match e {
        crate::ops::diff::MergeError::DepthExceeded => ErrorKind::LimitExceeded,
        crate::ops::diff::MergeError::Patch(
            crate::ops::diff::PatchError::DepthExceeded
            | crate::ops::diff::PatchError::BudgetExceeded,
        ) => ErrorKind::LimitExceeded,
        crate::ops::diff::MergeError::CstEdit(
            crate::ops::edit::EditError::SyntaxError
            | crate::ops::edit::EditError::Limit(crate::model::cst::CstLimitError::InvalidUtf8),
        ) => ErrorKind::Syntax,
        crate::ops::diff::MergeError::CstEdit(crate::ops::edit::EditError::Limit(_)) => {
            ErrorKind::LimitExceeded
        }
        _ => ErrorKind::Diff,
    };
    #[cfg(feature = "query-core")]
    crate::ops::query::QueryError => |_e| ErrorKind::Query;
    #[cfg(feature = "fmt-sty")]
    crate::formats::sty::StyError => |e| sty_kind(&e), format Some(FormatId::Sty);
    #[cfg(feature = "dbsty")]
    crate::ops::store::DbError => |e| db_kind(&e);
    #[cfg(feature = "dbsty")]
    crate::ops::store::TxError => |e| match &e {
        crate::ops::store::TxError::IoPoisoned => ErrorKind::Io,
        crate::ops::store::TxError::Db(d) => db_kind(d),
        _ => ErrorKind::Storage,
    };
    #[cfg(feature = "schema-validate")]
    crate::ops::schema::SchemaError => |e| match e {
        crate::ops::schema::SchemaError::Syntax { .. } => ErrorKind::Syntax,
        crate::ops::schema::SchemaError::LimitExceeded { .. }
        | crate::ops::schema::SchemaError::OutOfMemory => ErrorKind::LimitExceeded,
        _ => ErrorKind::Schema,
    }, offset match e {
        crate::ops::schema::SchemaError::Syntax { offset, .. } => Some(offset as u64),
        _ => None,
    };
    #[cfg(feature = "serde")]
    crate::serde_bridge::BridgeError => |e| if e.offset().is_some() { ErrorKind::Syntax } else { ErrorKind::TypeMismatch }, offset e.offset();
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
    validate_with_options(bytes, format, &ReadOptions::default())
}

/// Strictly validates `bytes` as `format` using explicit [`ReadOptions`] on the calling thread.
pub fn validate_with_options(
    bytes: &[u8],
    format: FormatId,
    opts: &ReadOptions,
) -> Result<(), Error> {
    validate_bytes(bytes, format, opts, &InlineExecutor, &NeverCancel).map_err(Error::from)
}

/// Formats or pretty-prints `bytes` in `format` according to `opts`.
pub fn format(bytes: &[u8], format: FormatId, opts: &WriteOptions) -> Result<Vec<u8>, Error> {
    convert(bytes, format, format, opts)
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

fn wrap_json_docs_array(docs: Vec<Vec<u8>>, opts: &WriteOptions) -> Vec<u8> {
    if docs.len() <= 1 {
        return docs.into_iter().next().unwrap_or_default();
    }
    let total: usize = docs.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total + docs.len() * 4 + 8);
    if opts.compact {
        out.push(b'[');
        for (i, d) in docs.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            let body = d.strip_suffix(b"\n").unwrap_or(d);
            out.extend_from_slice(body);
        }
        out.extend_from_slice(b"]\n");
        return out;
    }
    let step: Vec<u8> = if opts.tab {
        alloc::vec![b'\t']
    } else {
        alloc::vec![b' '; opts.indent as usize]
    };
    out.extend_from_slice(b"[\n");
    for (i, d) in docs.iter().enumerate() {
        if i > 0 {
            out.extend_from_slice(b",\n");
        }
        let body = d.strip_suffix(b"\n").unwrap_or(d);
        for (li, line) in body.split(|&b| b == b'\n').enumerate() {
            if li > 0 {
                out.push(b'\n');
            }
            out.extend_from_slice(&step);
            out.extend_from_slice(line);
        }
    }
    out.extend_from_slice(b"\n]\n");
    out
}

#[cfg(feature = "cst")]
fn try_format_json_cst(
    bytes: &[u8],
    from: FormatId,
    to: FormatId,
    ro: &ReadOptions,
    opts: &WriteOptions,
) -> Result<Option<Vec<u8>>, Error> {
    if !matches!(from, FormatId::Jsonc | FormatId::Json5)
        || !matches!(to, FormatId::Jsonc | FormatId::Json5)
        || !from.is_strict_subset_of(to)
        || !ro.preserve_facts
        || opts.sort_keys
        || opts.ascii
        || opts.color
        || opts.raw_output
        || opts.join_output
        || opts.nul_terminated
    {
        return Ok(None);
    }
    if dispatch::cst_driver(from).is_none() {
        return Ok(None);
    }
    if ro.max_depth.is_some() || ro.max_nodes.is_some() {
        dispatch::with_doc_tape::<(), Error>(bytes, from, ro, |_, _| Ok(()))?;
    }
    let mut sess = EditSession::parse(bytes, from).map_err(|e| Error::from(e).tag(from))?;
    let fmt_res = if opts.compact {
        sess.block_to_flow(EditTarget::Path(&[]))
    } else {
        sess.flow_to_block(EditTarget::Path(&[]), opts.indent as usize, opts.tab)
    };
    match fmt_res {
        Ok(()) | Err(crate::ops::edit::EditError::InvalidTarget) => {}
        Err(crate::ops::edit::EditError::LayoutConflict)
            if opts.facts_policy != FactsPolicy::Refuse =>
        {
            return Ok(None);
        }
        Err(e) => return Err(Error::from(e).tag(to)),
    }
    let eo = EditOptions {
        target_format: Some(to),
        verify: false,
        ..Default::default()
    };
    let mut out = sess.commit(eo).map_err(|e| Error::from(e).tag(to))?.bytes;
    if !out.is_empty() && !out.ends_with(b"\n") {
        out.push(b'\n');
    }
    Ok(Some(out))
}

/// Converts `bytes` from `from` into `to`, streaming multi-doc tree formats and columnar tables.
pub fn convert(
    bytes: &[u8],
    from: FormatId,
    to: FormatId,
    opts: &WriteOptions,
) -> Result<Vec<u8>, Error> {
    let (fc, tc) = (from.caps(), to.caps());
    let ro = ReadOptions {
        preserve_facts: !fc.native_facts.is_empty()
            && (opts.facts_policy == FactsPolicy::Refuse || !tc.native_facts.is_empty()),
        ..Default::default()
    };
    convert_with_read_options(bytes, from, to, &ro, opts)
}

/// Converts `bytes` from `from` into `to` with explicit [`ReadOptions`] (depth/node caps,
/// semantic-fact preservation, spreadsheet sheet/formula options, and Dotenv expansion).
pub fn convert_with_read_options(
    bytes: &[u8],
    from: FormatId,
    to: FormatId,
    ro: &ReadOptions,
    opts: &WriteOptions,
) -> Result<Vec<u8>, Error> {
    convert_with_read_options_report(bytes, from, to, ro, opts).map(|(out, _)| out)
}

/// Converts `bytes` from `from` into `to` with explicit [`ReadOptions`], also returning the
/// aggregate [`FactMask`](crate::model::facts::FactMask) of any semantic facts dropped during
/// conversion (used by CLI `--facts-policy warn`).
#[doc(hidden)]
pub fn convert_with_read_options_report(
    bytes: &[u8],
    from: FormatId,
    to: FormatId,
    ro: &ReadOptions,
    opts: &WriteOptions,
) -> Result<(Vec<u8>, crate::model::facts::FactMask), Error> {
    use crate::model::facts::FactMask;
    use CapFlags as C;
    let (fc, tc) = (from.caps(), to.caps());
    let (ff, tf) = (fc.flags, tc.flags);
    let werr = |e: WriteError| Error::from(e).tag(to);
    let mut dropped_total = FactMask::NONE;

    #[cfg(feature = "cst")]
    if let Some(formatted) = try_format_json_cst(bytes, from, to, ro, opts)? {
        return Ok((formatted, FactMask::NONE));
    }

    if ff.contains(C::READ_TREE) && tf.contains(C::WRITE_TREE) {
        if to == FormatId::Json && ff.contains(C::MULTI_DOC) {
            let mut w = make_tree_writer(to, opts.clone()).map_err(werr)?;
            let mut docs = Vec::new();
            for_each_doc_tape::<Error>(bytes, from, ro, |t, fa| {
                let eff_fa = ro.preserve_facts.then_some(fa).flatten();
                let dropped = crate::model::write::present_facts(t, eff_fa) - tc.native_facts;
                if !dropped.is_empty() {
                    if opts.facts_policy == FactsPolicy::Refuse {
                        return Err(Error::dropped_facts(to, dropped));
                    }
                    dropped_total |= dropped;
                }
                let mut doc_buf = Vec::new();
                let rep = w.write_tree(t, eff_fa, &mut doc_buf).map_err(werr)?;
                if !rep.dropped_facts.is_empty() {
                    if opts.facts_policy == FactsPolicy::Refuse {
                        return Err(Error::dropped_facts(to, rep.dropped_facts));
                    }
                    dropped_total |= rep.dropped_facts;
                }
                docs.push(doc_buf);
                Ok(())
            })?;
            let mut tail = Vec::new();
            w.finish(&mut tail).map_err(werr)?;
            return Ok((wrap_json_docs_array(docs, opts), dropped_total));
        }
        let mut w = make_tree_writer(to, opts.clone()).map_err(werr)?;
        let (mut out, mut docs) = (Vec::new(), 0usize);
        for_each_doc_tape::<Error>(bytes, from, ro, |t, fa| {
            let eff_fa = ro.preserve_facts.then_some(fa).flatten();
            docs += 1;
            if docs > 1 && !tf.contains(C::MULTI_DOC) {
                return Err(Error::msg(
                    ErrorKind::TypeMismatch,
                    Some(to),
                    "target format does not support multiple documents",
                ));
            }
            let dropped = crate::model::write::present_facts(t, eff_fa) - tc.native_facts;
            if !dropped.is_empty() {
                if opts.facts_policy == FactsPolicy::Refuse {
                    return Err(Error::dropped_facts(to, dropped));
                }
                dropped_total |= dropped;
            }
            let rep = w.write_tree(t, eff_fa, &mut out).map_err(werr)?;
            if !rep.dropped_facts.is_empty() {
                if opts.facts_policy == FactsPolicy::Refuse {
                    return Err(Error::dropped_facts(to, rep.dropped_facts));
                }
                dropped_total |= rep.dropped_facts;
            }
            Ok(())
        })?;
        w.finish(&mut out).map_err(werr)?;
        return Ok((out, dropped_total));
    }

    #[cfg(feature = "__columnar")]
    if ff.contains(C::READ_TABLE) && tf.contains(C::WRITE_BATCH) && to != FormatId::Json {
        match read_table_batches(bytes, from, ro, &InlineExecutor, &NeverCancel) {
            Ok(t) => {
                return emit_batches(to, opts, &t.names, &t.schema, &t.batches)
                    .map(|b| (b, FactMask::NONE));
            }
            Err(e) if e.kind == SK::Unsupported && ff.contains(C::READ_TREE) => {}
            Err(e) => return Err(e.into()),
        }
    }

    #[cfg(feature = "__columnar")]
    if ff.contains(C::READ_TABLE) && tf.contains(C::WRITE_TREE) {
        use crate::model::columnar::ScalarValue;
        let tbl = read_table_batches(bytes, from, ro, &InlineExecutor, &NeverCancel)?;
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
        return Ok((out, FactMask::NONE));
    }

    #[cfg(feature = "query-core")]
    if ff.contains(C::READ_TREE) && tf.contains(C::WRITE_BATCH) {
        use crate::lang::sql::TableSchema;
        use crate::model::columnar::{LogicalType, ScalarValue};
        use crate::ops::query::{BatchTableSource, QueryError, TableSource};
        let mut sources = Vec::new();
        for_each_doc_tape::<Error>(bytes, from, ro, |tape, fa| {
            let dropped = crate::model::write::present_facts(tape, fa) - tc.native_facts;
            if !dropped.is_empty() {
                if opts.facts_policy == FactsPolicy::Refuse {
                    return Err(Error::dropped_facts(to, dropped));
                }
                dropped_total |= dropped;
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
            return emit_batches(to, opts, &names, &schema, &batches).map(|b| (b, dropped_total));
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
        return emit_batches(to, opts, &names, &schema, &bs).map(|b| (b, dropped_total));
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

/// Opens a lossless byte-preserving [`EditSession`] for `bytes` in `format`, automatically
/// handling UTF-8, UTF-8 BOM, and UTF-16 LE/BE inputs.
#[cfg(feature = "cst")]
pub fn edit(bytes: &[u8], format: FormatId) -> Result<EditSession, Error> {
    use ErrorKind as E;
    if !format.caps().flags.contains(CapFlags::HAS_CST) {
        return Err(Error::msg(E::UnsupportedFormat, Some(format), "no CST"));
    }
    if dispatch::cst_driver(format).is_none() {
        return Err(Error::msg(E::UnsupportedFeature, Some(format), "CST off"));
    }
    EditSession::parse_encoded(bytes, None, format).map_err(|e| Error::from(e).tag(format))
}

#[cfg(feature = "cst")]
fn load_diff_value(bytes: &[u8], fmt: FormatId) -> Result<DiffValue, Error> {
    let fl = fmt.caps().flags;
    let ro = ReadOptions::default();
    if fl.contains(CapFlags::READ_TREE) {
        let mut docs = Vec::new();
        for_each_doc_tape::<Error>(bytes, fmt, &ro, |t, _| {
            docs.push(DiffValue::from_tape(t, 0));
            Ok(())
        })?;
        return Ok(if docs.len() == 1 {
            docs.pop().unwrap()
        } else {
            DiffValue::Array(docs)
        });
    }
    #[cfg(feature = "__columnar")]
    if fl.contains(CapFlags::READ_TABLE) {
        use crate::model::columnar::ScalarValue;
        let tbl = read_table_batches(bytes, fmt, &ro, &InlineExecutor, &NeverCancel)?;
        let mut rows = Vec::new();
        for b in &tbl.batches {
            for i in 0..b.len() {
                let p = b.sel.as_ref().map_or(i, |s| s[i] as usize);
                let row = tbl
                    .names
                    .iter()
                    .enumerate()
                    .map(|(c, n)| (n.as_str().into(), b.columns[c].slice_row_typed_scalar(p)))
                    .collect();
                rows.push(ScalarValue::Struct(row));
            }
        }
        return Ok(DiffValue::from_scalar(&ScalarValue::List(rows)));
    }
    Err(Error::msg(
        ErrorKind::UnsupportedFormat,
        Some(fmt),
        "diff not supported for format",
    ))
}

/// Computes a semantic structural diff between `old` (in `old_fmt`) and `new` (in `new_fmt`).
///
/// Supports cross-format comparisons, multi-document streams (`ndjson`, `yaml`, `cbor`, `msgpack`,
/// `json-seq`), and columnar tabular formats (`csv`, `tsv`, `parquet`, `arrow`, `xlsx`, `ods`).
#[cfg(feature = "cst")]
pub fn diff_formats(
    old: &[u8],
    old_fmt: FormatId,
    new: &[u8],
    new_fmt: FormatId,
    opts: &DiffOptions<'_>,
) -> Result<DiffResult, Error> {
    let (of, nf) = (old_fmt.caps().flags, new_fmt.caps().flags);
    if of.contains(CapFlags::READ_TREE)
        && nf.contains(CapFlags::READ_TREE)
        && !of.contains(CapFlags::MULTI_DOC)
        && !nf.contains(CapFlags::MULTI_DOC)
    {
        let ro = ReadOptions::default();
        return dispatch::with_doc_tape::<DiffResult, Error>(old, old_fmt, &ro, |a, _| {
            dispatch::with_doc_tape::<DiffResult, Error>(new, new_fmt, &ro, |b, _| {
                Ok(DiffResult {
                    ops: crate::ops::diff::diff_tapes(a, b, opts)?,
                })
            })
        });
    }
    let a = load_diff_value(old, old_fmt)?;
    let b = load_diff_value(new, new_fmt)?;
    Ok(DiffResult {
        ops: crate::ops::diff::diff_values(&a, &b, opts)?,
    })
}

/// Computes a semantic structural diff between `old` and `new` in `format`.
#[cfg(feature = "cst")]
pub fn diff(
    old: &[u8],
    new: &[u8],
    format: FormatId,
    opts: &DiffOptions<'_>,
) -> Result<DiffResult, Error> {
    diff_formats(old, format, new, format, opts)
}

/// Performs a 3-way semantic merge of `(base, ours, theirs)` in `format`, preserving comments and
/// formatting losslessly for CST-backed formats.
#[cfg(feature = "cst")]
pub fn merge(
    base: &[u8],
    ours: &[u8],
    theirs: &[u8],
    format: FormatId,
    opts: &MergeOptions<'_>,
) -> Result<MergeResult, Error> {
    let fl = format.caps().flags;
    if fl.contains(CapFlags::HAS_CST) {
        if dispatch::cst_driver(format).is_none() {
            return Err(Error::msg(
                ErrorKind::UnsupportedFeature,
                Some(format),
                "CST driver feature not enabled",
            ));
        }
        return crate::ops::diff::merge_cst(base, ours, theirs, format, opts)
            .map_err(|e| Error::from(e).tag(format));
    }
    #[cfg(feature = "__columnar")]
    if fl.contains(CapFlags::READ_TREE | CapFlags::WRITE_TREE) {
        let (vb, vo, vt) = (
            load_diff_value(base, format)?,
            load_diff_value(ours, format)?,
            load_diff_value(theirs, format)?,
        );
        let (merged, conflicts) = crate::ops::diff::merge_values(&vb, &vo, &vt, opts)
            .map_err(|e| Error::from(e).tag(format))?;
        if !conflicts.is_empty() {
            return Ok(MergeResult::Conflicts {
                output: Vec::new(),
                conflicts,
            });
        }
        let mut out = Vec::new();
        let werr = |e: WriteError| Error::from(e).tag(format);
        let mut w = make_tree_writer(format, WriteOptions::default()).map_err(werr)?;
        w.write_scalar(&merged.to_scalar(), &mut out)
            .map_err(werr)?;
        w.finish(&mut out).map_err(werr)?;
        return Ok(MergeResult::Clean(out));
    }
    Err(Error::msg(
        ErrorKind::UnsupportedFormat,
        Some(format),
        "merge not supported for format",
    ))
}

/// Applies RFC 6902 [`DiffOp`] patch operations losslessly onto `bytes` in `format`.
#[cfg(feature = "cst")]
pub fn patch(
    bytes: &[u8],
    format: FormatId,
    ops: &[DiffOp],
    opts: EditOptions,
) -> Result<CommitResult, Error> {
    if !format.caps().flags.contains(CapFlags::HAS_CST) {
        return Err(Error::msg(
            ErrorKind::UnsupportedFormat,
            Some(format),
            "patch requires a CST-backed format",
        ));
    }
    if dispatch::cst_driver(format).is_none() {
        return Err(Error::msg(
            ErrorKind::UnsupportedFeature,
            Some(format),
            "CST driver feature not enabled",
        ));
    }
    crate::ops::diff::apply_patch_cst(bytes, format, ops, opts)
        .map_err(|e| Error::from(e).tag(format))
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
    use alloc::vec;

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

    #[test]
    fn facade_diff_formats_merge_patch_and_csv_error_offset() {
        // Cross-format diff (JSON vs YAML, JSON vs TOML, multi-doc NDJSON, CSV).
        let d_jy = diff_formats(
            br#"{"a":1,"b":"hi"}"#,
            FormatId::Json,
            b"a: 1\nb: bye\n",
            FormatId::Yaml,
            &DiffOptions::default(),
        )
        .unwrap();
        assert_eq!(d_jy.len(), 1);
        assert!(d_jy.to_json_patch().unwrap().contains("\"replace\""));

        let d_jt = diff_formats(
            br#"{"k":10}"#,
            FormatId::Json,
            b"k = 10\n",
            FormatId::Toml,
            &DiffOptions::default(),
        )
        .unwrap();
        assert!(d_jt.is_empty());

        let d_nd = diff_formats(
            b"{\"id\":1}\n{\"id\":2}\n",
            FormatId::Ndjson,
            b"{\"id\":1}\n{\"id\":3}\n",
            FormatId::Ndjson,
            &DiffOptions::default(),
        )
        .unwrap();
        assert_eq!(d_nd.len(), 1);

        let d_csv = diff_formats(
            b"id,name\n1,ada\n",
            FormatId::Csv,
            b"id,name\n1,grace\n",
            FormatId::Csv,
            &DiffOptions::default(),
        )
        .unwrap();
        assert_eq!(d_csv.len(), 1);

        // Lossless 3-way CST merge preserving comments.
        let base = b"// cfg\n{\n  \"a\": 1,\n  \"b\": 2\n}\n";
        let ours = b"// cfg\n{\n  \"a\": 10,\n  \"b\": 2\n}\n";
        let theirs = b"// cfg\n{\n  \"a\": 1,\n  \"b\": 20\n}\n";
        let merged = merge(
            base,
            ours,
            theirs,
            FormatId::Jsonc,
            &MergeOptions::default(),
        )
        .unwrap();
        let MergeResult::Clean(mbytes) = merged else {
            panic!("expected clean merge");
        };
        let ms = core::str::from_utf8(&mbytes).unwrap();
        assert!(ms.contains("// cfg"), "{ms}");
        assert!(ms.contains("\"a\": 10") && ms.contains("\"b\": 20"), "{ms}");

        // Lossless CST patch preserving comments.
        let ops = vec![DiffOp::Replace {
            path: "/b".into(),
            old_value: None,
            value: DiffValue::Int(99),
        }];
        let patched = patch(base, FormatId::Jsonc, &ops, EditOptions::default()).unwrap();
        let ps = core::str::from_utf8(&patched.bytes).unwrap();
        assert!(ps.contains("// cfg") && ps.contains("\"b\": 99"), "{ps}");

        // `From<PatchError>` and `From<MergeError>` convert into `stury::Error`.
        let perr: Error = PatchError::DepthExceeded.into();
        assert_eq!(perr.kind(), ErrorKind::LimitExceeded);
        let merr: Error = MergeError::DepthExceeded.into();
        assert_eq!(merr.kind(), ErrorKind::LimitExceeded);

        // CSV error extracts byte offset from `"at byte offset N"`.
        let csv_err = validate(b"a,b\n\"unclosed,1\n", FormatId::Csv).unwrap_err();
        assert_eq!(csv_err.kind(), ErrorKind::Syntax);
        assert_eq!(csv_err.format(), Some(FormatId::Csv));
        assert_eq!(csv_err.offset(), Some(4));
    }

    #[test]
    fn facade_convert_multidoc_to_json_array_and_jsonc_comment_preserve() {
        let compact = WriteOptions {
            compact: true,
            ..WriteOptions::default()
        };
        let ndjson = b"{\"k\":1}\n{\"k\":2}\n{\"k\":3}\n";
        let arr = convert(ndjson, FormatId::Ndjson, FormatId::Json, &compact).unwrap();
        assert_eq!(arr, b"[{\"k\":1},{\"k\":2},{\"k\":3}]\n");

        let pretty = convert(
            ndjson,
            FormatId::Ndjson,
            FormatId::Json,
            &WriteOptions::default(),
        )
        .unwrap();
        validate(&pretty, FormatId::Json).unwrap();
        assert!(pretty.starts_with(b"[\n  {\n"));

        let yaml_multi = b"---\na: 1\n---\na: 2\n";
        let y_arr = convert(yaml_multi, FormatId::Yaml, FormatId::Json, &compact).unwrap();
        assert_eq!(y_arr, b"[{\"a\":1},{\"a\":2}]\n");

        // RFC 7464 with leading whitespace before 0x1E works and wraps into JSON array.
        let rfc = b"  \n\x1e{\"n\":1}\n\x1e{\"n\":2}\n";
        let r_arr = convert(rfc, FormatId::Rfc7464, FormatId::Json, &compact).unwrap();
        assert_eq!(r_arr, b"[{\"n\":1},{\"n\":2}]\n");

        // JSONC and JSON5 formatting preserves comments.
        let jsonc = b"// header\n{\"a\": 1, /* mid */ \"b\": 2}\n";
        let jc_fmt = convert(
            jsonc,
            FormatId::Jsonc,
            FormatId::Jsonc,
            &WriteOptions::default(),
        )
        .unwrap();
        let jc_s = core::str::from_utf8(&jc_fmt).unwrap();
        assert!(
            jc_s.contains("// header") && jc_s.contains("/* mid */"),
            "{jc_s}"
        );
        validate(&jc_fmt, FormatId::Jsonc).unwrap();

        let json5 = b"// cfg\n{a: 'hi', b: 0x10,}\n";
        let j5_fmt = format(json5, FormatId::Json5, &WriteOptions::default()).unwrap();
        let j5_s = core::str::from_utf8(&j5_fmt).unwrap();
        assert!(j5_s.contains("// cfg") && j5_s.contains("'hi'"), "{j5_s}");
        validate(&j5_fmt, FormatId::Json5).unwrap();
    }

    #[test]
    fn facade_symmetry_validate_options_edit_encoded_strict_facts_and_dotenv_expand() {
        // validate_with_options enforces max_depth
        let deep_yaml = b"a:\n  b:\n    c: 1\n";
        let ro_ok = ReadOptions {
            max_depth: Some(3),
            ..Default::default()
        };
        let ro_bad = ReadOptions {
            max_depth: Some(2),
            ..Default::default()
        };
        validate_with_options(deep_yaml, FormatId::Yaml, &ro_ok).unwrap();
        assert!(validate_with_options(deep_yaml, FormatId::Yaml, &ro_bad).is_err());

        // stury::edit handles UTF-8 BOM and UTF-16 LE BOM cleanly
        let utf8_bom = b"\xEF\xBB\xBF{\"a\": 1}";
        let mut s_bom = edit(utf8_bom, FormatId::Json).unwrap();
        s_bom
            .set(EditTarget::Path(&[EditStep::Key("a")]), ValueSpec::Int(2))
            .unwrap();
        let res_bom = s_bom.commit(EditOptions::default()).unwrap();
        assert_eq!(res_bom.bytes, b"{\"a\": 2}");
        assert_eq!(
            res_bom.render_original_encoding(),
            b"\xEF\xBB\xBF{\"a\": 2}"
        );

        let enc = crate::model::cst::source::SourceEncoding::Utf16Le { has_bom: true };
        let utf16 = crate::model::cst::source::SourceBuf::encode_from_utf8(b"a: 1\n", enc).unwrap();
        let mut s16 = edit(&utf16, FormatId::Yaml).unwrap();
        s16.set(EditTarget::Path(&[EditStep::Key("a")]), ValueSpec::Int(7))
            .unwrap();
        let res16 = s16.commit(EditOptions::default()).unwrap();
        assert_eq!(res16.bytes, b"a: 7\n");
        assert!(res16.render_original_encoding().starts_with(&[0xFF, 0xFE]));

        // Strict facts error preserves dropped FactMask details
        let refuse = WriteOptions {
            facts_policy: FactsPolicy::Refuse,
            ..Default::default()
        };
        let err = convert(b"# hello\na: 1\n", FormatId::Yaml, FormatId::Json, &refuse).unwrap_err();
        assert!(err.message().contains("comment"), "{}", err.message());

        // convert_with_read_options supports dotenv_expand
        let env_ro = ReadOptions {
            dotenv_expand: true,
            ..Default::default()
        };
        let compact = WriteOptions {
            compact: true,
            ..Default::default()
        };
        let env_json = convert_with_read_options(
            b"BASE=/opt\nDIR=$BASE/bin\n",
            FormatId::Dotenv,
            FormatId::Json,
            &env_ro,
            &compact,
        )
        .unwrap();
        assert_eq!(env_json, b"{\"BASE\":\"/opt\",\"DIR\":\"/opt/bin\"}\n");

        // Re-exports ScalarValue and TableSource are accessible at crate root/api
        let _sv: ScalarValue = ScalarValue::Int64(1);
        fn _assert_table_source<T: TableSource + ?Sized>() {}
        _assert_table_source::<dyn TableSource>();
    }
}

#[cfg(test)]
mod error_conversion_tests {
    use super::*;
    use core::error::Error as _;

    fn check<E>(err: E, kind: ErrorKind) -> Error
    where
        E: core::error::Error + Send + Sync + 'static,
        Error: From<E>,
    {
        let shown = alloc::format!("{err}");
        let out = Error::from(err);
        assert_eq!(out.kind(), kind);
        assert_eq!(out.message(), shown);
        let src = out.source().expect("source preserved");
        assert_eq!(alloc::format!("{src}"), shown);
        assert!(src.downcast_ref::<E>().is_some());
        out
    }

    #[test]
    fn io_and_write_errors_convert() {
        check(IoError::OutOfMemory, ErrorKind::LimitExceeded);
        check(WriteError::BadOption("x"), ErrorKind::InvalidOption);
    }

    #[cfg(feature = "cst")]
    #[test]
    fn edit_error_converts() {
        check(EditError::SyntaxError, ErrorKind::Syntax);
        check(EditError::InvalidTarget, ErrorKind::Edit);
    }

    #[cfg(feature = "fmt-sty")]
    #[test]
    fn sty_error_converts() {
        use crate::formats::sty::StyError;
        let e = check(StyError::ChecksumMismatch("page"), ErrorKind::Syntax);
        assert_eq!(e.format(), Some(FormatId::Sty));
        assert!(alloc::format!("{e}").starts_with("sty error: "));
        check(StyError::OutOfMemory, ErrorKind::LimitExceeded);
        check(StyError::InvalidArgument("x"), ErrorKind::InvalidOption);
        check(
            StyError::UnsupportedCapability("x"),
            ErrorKind::UnsupportedFormat,
        );
        check(StyError::Cancelled, ErrorKind::Cancelled);
    }

    #[cfg(feature = "dbsty")]
    #[test]
    fn db_and_tx_errors_convert() {
        use crate::formats::sty::StyError;
        use crate::ops::store::{DbError, TxError};
        check(DbError::Locked, ErrorKind::Storage);
        check(DbError::CorruptManifest("x"), ErrorKind::Syntax);
        check(
            DbError::Sty(StyError::OutOfMemory),
            ErrorKind::LimitExceeded,
        );
        check(DbError::InvalidArgument("x"), ErrorKind::InvalidOption);
        check(TxError::WriteConflict, ErrorKind::Storage);
        check(TxError::IoPoisoned, ErrorKind::Io);
        check(
            TxError::Db(DbError::SchemaMismatch("x".into())),
            ErrorKind::TypeMismatch,
        );
    }

    #[cfg(feature = "schema-validate")]
    #[test]
    fn schema_error_converts() {
        use crate::ops::schema::{SchemaDialect, SchemaError};
        let syntax = SchemaError::Syntax {
            dialect: SchemaDialect::JsonDraft202012,
            offset: 7,
            message: "bad".into(),
        };
        assert_eq!(check(syntax, ErrorKind::Syntax).offset(), Some(7));
        let unresolved = SchemaError::UnresolvedRef { uri: "#/x".into() };
        assert_eq!(check(unresolved, ErrorKind::Schema).offset(), None);
        check(SchemaError::OutOfMemory, ErrorKind::LimitExceeded);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn bridge_error_converts() {
        use crate::model::{ParseError, ParseErrorKind};
        use crate::serde_bridge::BridgeError;
        let parse = BridgeError::from_parse(ParseError {
            offset: 3,
            kind: ParseErrorKind::UnexpectedByte,
        });
        assert_eq!(check(parse, ErrorKind::Syntax).offset(), Some(3));
        check(
            BridgeError::custom_msg("invalid type"),
            ErrorKind::TypeMismatch,
        );
    }
}
