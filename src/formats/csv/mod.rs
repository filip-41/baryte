//! Parallel SIMD RFC 4180 CSV/TSV reader with schema sniffing, projection, and filter pushdown.
//!
//! Built on stateless 64-byte SIMD structural kernels (`crate::kern::csv`) and Arrow-compatible
//! [`crate::model::columnar::VectorBatch`]es, with zero external dependencies and full
//! `no_std + alloc` / WebAssembly / Miri compatibility.

mod decode;
mod reader;
mod scan;
mod sniffer;
/// Streaming RFC 4180 CSV/TSV batch writer.
pub mod write;

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::host::IoError;
use crate::model::columnar::LogicalType;

pub use decode::CsvRawPrefilter;
#[doc(hidden)]
pub use reader::{CsvMorsel, CsvReadAtMorsel, CsvReadAtWorkerState, CsvWorkerState};
pub use reader::{
    CsvReadAtSource, CsvSource, read_csv_batches, read_csv_batches_with_schema,
    read_csv_read_at_batches,
};
pub use sniffer::{sniff_csv, sniff_csv_read_at};
pub use write::CsvBatchWriter;

/// Validates raw CSV/TSV bytes using default [`CsvOptions`].
pub fn validate(src: &[u8]) -> Result<(), CsvError> {
    read_csv_batches(
        src,
        CsvOptions::default(),
        None,
        Vec::new(),
        &crate::host::InlineExecutor,
        &crate::host::NeverCancel,
    )
    .map(|_| ())
}

/// Default parallel morsel chunk size (`2 MiB`).
#[doc(hidden)]
pub const DEFAULT_CHUNK_SIZE: usize = 2 << 20;

/// Maximum number of columns accepted during CSV sniffing and scanning.
pub(crate) const MAX_CSV_COLUMNS: usize = 16_384;

/// Validates that a CSV `(delimiter, quote)` pair is distinct and neither is a line break.
#[inline]
pub(crate) fn validate_csv_dialect(delimiter: u8, quote: u8) -> Result<(), CsvError> {
    if delimiter == quote || matches!(delimiter, b'\n' | b'\r') || matches!(quote, b'\n' | b'\r') {
        return Err(CsvError::Io(IoError::InvalidInput));
    }
    Ok(())
}

/// Configuration options for CSV/TSV sniffing and parallel scanning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvOptions {
    /// Column delimiter byte (`None` auto-sniffs from `,`, `\t`, `;`, `|`).
    pub delimiter: Option<u8>,
    /// Field quote byte (default: `b'"'`).
    pub quote: u8,
    /// Whether the first row is a header (`None` auto-sniffs).
    pub has_header: Option<bool>,
    /// Strict RFC 4180 validation: `true` rejects malformed quotes, ragged rows, invalid UTF-8,
    /// and type parse errors; `false` coerces bad cells to `NULL` and pads/truncates ragged rows.
    pub reject_errors: bool,
    /// Target byte size per parallel morsel chunk (default: `2 << 20` = 2 MiB).
    pub chunk_size: usize,
    /// Disable automatic type inference and treat every column as `Utf8` strings (default: `false`).
    pub all_strings: bool,
    /// Optional single-byte line-comment prefix (e.g. `Some(b'#')`) skipped during sniffing
    /// (default: `None`, zero cost on the SIMD scan path).
    pub comment: Option<u8>,
}

impl Default for CsvOptions {
    #[inline]
    fn default() -> Self {
        Self {
            delimiter: None,
            quote: b'"',
            has_header: None,
            reject_errors: true,
            chunk_size: DEFAULT_CHUNK_SIZE,
            all_strings: false,
            comment: None,
        }
    }
}

/// Column name and logical type metadata in a [`CsvSchema`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvColumn {
    /// Column header name (or synthesized `column0`, `column1`, ... when headerless).
    pub name: String,
    /// Logical columnar type.
    pub logical_type: LogicalType,
}

/// Resolved CSV/TSV dialect and column schema produced by [`sniff_csv`] or provided explicitly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvSchema {
    /// Ordered column definitions.
    pub columns: Vec<CsvColumn>,
    /// Resolved field delimiter byte.
    pub delimiter: u8,
    /// Resolved quote byte.
    pub quote: u8,
    /// `true` if row 0 was consumed as a header row.
    pub has_header: bool,
    /// Byte offset in `src` where data rows start (immediately after BOM and optional header line).
    pub data_start: usize,
}

/// Error returned by CSV sniffing or scanning.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CsvError {
    /// Input reached EOF inside an unclosed quoted field.
    UnclosedQuote {
        /// Byte offset of the unclosed field.
        offset: usize,
    },
    /// Unexpected quote or trailing characters outside RFC 4180 framing.
    MalformedQuote {
        /// Byte offset of the malformed quote or field.
        offset: usize,
    },
    /// A row had a different number of columns than the schema.
    ColumnCountMismatch {
        /// Byte offset of the row start.
        offset: usize,
        /// Expected column count from the schema.
        expected: usize,
        /// Actual field count found in the row.
        found: usize,
    },
    /// A non-empty cell could not be parsed as the column's [`LogicalType`].
    TypeParseError {
        /// Byte offset of the cell.
        offset: usize,
        /// Zero-based schema column index.
        column: usize,
        /// Expected logical type.
        expected: LogicalType,
    },
    /// Invalid UTF-8 bytes in a header or `Utf8` column.
    InvalidUtf8 {
        /// Byte offset of the invalid field.
        offset: usize,
    },
    /// Projection or predicate referenced a column index out of bounds.
    InvalidColumnIndex {
        /// Out-of-bounds index.
        index: usize,
        /// Available column count.
        num_columns: usize,
    },
    /// Field or decode buffer exceeded Arrow's 2 GiB - 1 (`i32::MAX`) limit.
    ScalarTooLarge {
        /// Byte offset of the oversized field.
        offset: usize,
    },
    /// Underlying [`crate::host::ReadAt`] I/O failure.
    Io(IoError),
    /// Allocation failed or exceeded the configured [`crate::model::columnar::BudgetAccount`].
    OutOfMemory,
    /// Scan was cancelled via [`crate::host::CancelToken`].
    Cancelled,
}

impl CsvError {
    #[inline]
    pub(crate) fn add_offset(self, base: usize) -> Self {
        if base == 0 {
            return self;
        }
        match self {
            Self::UnclosedQuote { offset } => Self::UnclosedQuote {
                offset: offset.saturating_add(base),
            },
            Self::MalformedQuote { offset } => Self::MalformedQuote {
                offset: offset.saturating_add(base),
            },
            Self::ColumnCountMismatch {
                offset,
                expected,
                found,
            } => Self::ColumnCountMismatch {
                offset: offset.saturating_add(base),
                expected,
                found,
            },
            Self::TypeParseError {
                offset,
                column,
                expected,
            } => Self::TypeParseError {
                offset: offset.saturating_add(base),
                column,
                expected,
            },
            Self::InvalidUtf8 { offset } => Self::InvalidUtf8 {
                offset: offset.saturating_add(base),
            },
            Self::ScalarTooLarge { offset } => Self::ScalarTooLarge {
                offset: offset.saturating_add(base),
            },
            other => other,
        }
    }
}

impl From<IoError> for CsvError {
    #[inline]
    fn from(err: IoError) -> Self {
        match err {
            IoError::OutOfMemory => Self::OutOfMemory,
            other => Self::Io(other),
        }
    }
}

fn fmt_logical_type_name(f: &mut fmt::Formatter<'_>, ty: &LogicalType) -> fmt::Result {
    match ty.unwrap_dict() {
        LogicalType::Null => f.write_str("null"),
        LogicalType::Bool => f.write_str("boolean"),
        LogicalType::Int32 | LogicalType::Int64 => f.write_str("integer"),
        LogicalType::UInt64 => f.write_str("unsigned integer"),
        LogicalType::Float64 => f.write_str("float"),
        LogicalType::Decimal { precision, scale } => write!(f, "decimal({precision}, {scale})"),
        LogicalType::Date32 => f.write_str("date"),
        LogicalType::Timestamp64 { .. } => f.write_str("timestamp"),
        LogicalType::Utf8 => f.write_str("string"),
        LogicalType::Binary => f.write_str("binary"),
        LogicalType::Variant => f.write_str("variant"),
        LogicalType::Struct(_) => f.write_str("struct"),
        LogicalType::List(_) => f.write_str("list"),
        LogicalType::Dict { .. } => unreachable!("unwrap_dict strips Dict"),
    }
}

impl fmt::Display for CsvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnclosedQuote { offset } => {
                write!(f, "unclosed quoted CSV field at byte offset {offset}")
            }
            Self::MalformedQuote { offset } => {
                write!(f, "malformed CSV quote at byte offset {offset}")
            }
            Self::ColumnCountMismatch {
                offset,
                expected,
                found,
            } => write!(
                f,
                "CSV row at byte offset {offset} has {found} columns, expected {expected}"
            ),
            Self::TypeParseError {
                offset,
                column,
                expected,
            } => {
                write!(
                    f,
                    "CSV cell at byte offset {offset} (column {column}) failed to parse as "
                )?;
                fmt_logical_type_name(f, expected)
            }
            Self::InvalidUtf8 { offset } => {
                write!(f, "invalid UTF-8 in CSV field at byte offset {offset}")
            }
            Self::InvalidColumnIndex { index, num_columns } => write!(
                f,
                "CSV column index {index} out of bounds for {num_columns} columns"
            ),
            Self::ScalarTooLarge { offset } => {
                write!(f, "CSV field at byte offset {offset} exceeds 2 GiB limit")
            }
            Self::Io(e) => write!(f, "CSV I/O error: {e}"),
            Self::OutOfMemory => f.write_str("CSV memory budget exceeded"),
            Self::Cancelled => f.write_str("CSV scan cancelled"),
        }
    }
}

impl core::error::Error for CsvError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<CsvError> for crate::model::SourceError {
    fn from(err: CsvError) -> Self {
        use crate::model::SourceErrorKind;
        let kind = match &err {
            CsvError::Cancelled => SourceErrorKind::Cancelled,
            CsvError::OutOfMemory => SourceErrorKind::OutOfMemory,
            CsvError::Io(e) => SourceErrorKind::Io(*e),
            CsvError::InvalidColumnIndex { .. } => SourceErrorKind::InvalidArgument,
            CsvError::TypeParseError { .. } => SourceErrorKind::TypeMismatch,
            CsvError::UnclosedQuote { .. }
            | CsvError::MalformedQuote { .. }
            | CsvError::ColumnCountMismatch { .. }
            | CsvError::InvalidUtf8 { .. }
            | CsvError::ScalarTooLarge { .. } => SourceErrorKind::Corrupt,
        };
        Self::new("csv", kind, alloc::format!("{err}"))
    }
}

crate::model::columnar::impl_format_morsel_source!(
    CsvSource<'src>, 'src, CsvMorsel, CsvWorkerState,
    |s, m, st, o, c| {
        if c.is_cancelled() { return Err(CsvError::Cancelled.into()); }
        CsvSource::next_batch(s, m, st, o).map_err(Into::into)
    };
    lt = 'src
);
crate::model::columnar::impl_format_morsel_source!(
    CsvReadAtSource, 'static, CsvReadAtMorsel, CsvReadAtWorkerState,
    |s, m, st, o, c| CsvReadAtSource::next_batch(s, m, st, o, c).map_err(Into::into)
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::{AtomicCancelToken, InlineExecutor, NeverCancel};
    use crate::model::columnar::{CmpOp, PredicateOp, ScalarValue, ScanPredicate, VectorBatch};
    use alloc::format;
    use alloc::string::String;
    use alloc::vec;

    fn collect_rows(batches: &[VectorBatch<'_>]) -> Vec<Vec<ScalarValue>> {
        let mut rows = Vec::new();
        for b in batches {
            for r in 0..b.len() {
                let phys = b.sel.as_ref().map_or(r, |s| s[r] as usize);
                let mut row = Vec::with_capacity(b.columns.len());
                for c in &b.columns {
                    row.push(c.slice_row_scalar(phys));
                }
                rows.push(row);
            }
        }
        rows
    }

    #[test]
    fn sniff_and_read_multi_type_bom_crlf_and_quotes() {
        let input = "\u{FEFF}id,name,score,active,created\r\n\
1,\"Alice, \"\"The Great\"\"\",98.5,true,2024-02-29\r\n\
2,\"Bob\r\nMultiline\",,FALSE,1970-01-01\r\n\
3,\"\",-12.25,true,\r\n";

        let (schema, batches) = read_csv_batches(
            input.as_bytes(),
            CsvOptions::default(),
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .expect("read csv");

        assert_eq!(schema.delimiter, b',');
        assert!(schema.has_header);
        assert_eq!(schema.columns.len(), 5);
        assert_eq!(schema.columns[0].name, "id");
        assert_eq!(schema.columns[0].logical_type, LogicalType::Int64);
        assert_eq!(schema.columns[1].logical_type, LogicalType::Utf8);
        assert_eq!(schema.columns[2].logical_type, LogicalType::Float64);
        assert_eq!(schema.columns[3].logical_type, LogicalType::Bool);
        assert_eq!(schema.columns[4].logical_type, LogicalType::Date32);

        let rows = collect_rows(&batches);
        assert_eq!(rows.len(), 3);
        assert_eq!(
            rows[0],
            vec![
                ScalarValue::Int64(1),
                ScalarValue::Utf8(String::from("Alice, \"The Great\"")),
                ScalarValue::Float64(98.5),
                ScalarValue::Bool(true),
                ScalarValue::Int32(19782),
            ]
        );
        assert_eq!(
            rows[1],
            vec![
                ScalarValue::Int64(2),
                ScalarValue::Utf8(String::from("Bob\r\nMultiline")),
                ScalarValue::Null,
                ScalarValue::Bool(false),
                ScalarValue::Int32(0),
            ]
        );
        assert_eq!(
            rows[2],
            vec![
                ScalarValue::Int64(3),
                ScalarValue::Utf8(String::new()),
                ScalarValue::Float64(-12.25),
                ScalarValue::Bool(true),
                ScalarValue::Null,
            ]
        );
    }

    #[test]
    fn sniff_delimiters_and_headerless_and_empty_and_single_col() {
        // TSV
        let tsv = b"a\tb\tc\n1\t2.5\tfoo\n3\t4.0\tbar\n";
        let s_tsv = sniff_csv(tsv, &CsvOptions::default()).unwrap();
        assert_eq!(s_tsv.delimiter, b'\t');
        assert!(s_tsv.has_header);
        assert_eq!(s_tsv.columns[0].logical_type, LogicalType::Int64);
        assert_eq!(s_tsv.columns[1].logical_type, LogicalType::Float64);
        assert_eq!(s_tsv.columns[2].logical_type, LogicalType::Utf8);

        // Semicolon headerless
        let semi = b"10;true;2020-01-01\n20;false;2020-01-02\n";
        let s_semi = sniff_csv(semi, &CsvOptions::default()).unwrap();
        assert_eq!(s_semi.delimiter, b';');
        assert!(!s_semi.has_header);
        assert_eq!(s_semi.data_start, 0);
        assert_eq!(s_semi.columns[0].name, "column0");

        // Pipe
        let pipe = b"k|v\nx|100\ny|200\n";
        let s_pipe = sniff_csv(pipe, &CsvOptions::default()).unwrap();
        assert_eq!(s_pipe.delimiter, b'|');
        assert!(s_pipe.has_header);

        // Empty + BOM-only
        let (s_empty, b_empty) = read_csv_batches(
            b"",
            CsvOptions::default(),
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert!(s_empty.columns.is_empty());
        assert!(b_empty.is_empty());

        let (s_bom, b_bom) = read_csv_batches(
            b"\xEF\xBB\xBF",
            CsvOptions::default(),
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert!(s_bom.columns.is_empty());
        assert_eq!(s_bom.data_start, 3);
        assert!(b_bom.is_empty());

        // Single column (no trailing newline)
        let single = b"num\n10\n\n30";
        let (s_one, b_one) = read_csv_batches(
            single,
            CsvOptions::default(),
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(s_one.columns.len(), 1);
        assert_eq!(s_one.columns[0].logical_type, LogicalType::Int64);
        assert_eq!(
            collect_rows(&b_one),
            vec![
                vec![ScalarValue::Int64(10)],
                vec![ScalarValue::Null],
                vec![ScalarValue::Int64(30)],
            ]
        );
    }

    #[test]
    fn projection_and_filter_before_parse_parity() {
        let mut csv = String::from("id,tag,amount,note\n");
        for i in 0..120i64 {
            let tag = if i % 3 == 0 {
                "\"alpha\"\"quoted\"\"long_payload\""
            } else if i % 3 == 1 {
                "beta"
            } else {
                "gamma_long_borrowed_string"
            };
            csv.push_str(&format!("{i},{tag},{}.5,row_{i}_payload_long\n", i * 10));
        }
        let bytes = csv.as_bytes();

        // Projection `[3, 0, 1]` with predicates on projected col 1 (`id >= 50`) and col 2 (`tag == ...`).
        let proj = [3usize, 0, 1];
        let preds = vec![
            ScanPredicate {
                col: 1,
                op: PredicateOp::Cmp(CmpOp::Ge, ScalarValue::Int64(50)),
            },
            ScanPredicate {
                col: 2,
                op: PredicateOp::Cmp(
                    CmpOp::Eq,
                    ScalarValue::Utf8(String::from("alpha\"quoted\"long_payload")),
                ),
            },
        ];

        let (_, filtered_batches) = read_csv_batches(
            bytes,
            CsvOptions::default(),
            Some(&proj),
            preds,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();

        let (_, full_batches) = read_csv_batches(
            bytes,
            CsvOptions::default(),
            Some(&proj),
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();

        let expected: Vec<Vec<ScalarValue>> = collect_rows(&full_batches)
            .into_iter()
            .filter(|row| {
                matches!(&row[1], ScalarValue::Int64(v) if *v >= 50)
                    && matches!(&row[2], ScalarValue::Utf8(s) if s == "alpha\"quoted\"long_payload")
            })
            .collect();
        assert_eq!(collect_rows(&filtered_batches), expected);
        assert!(!expected.is_empty());

        // Zero-column projection (`SELECT COUNT(*)`) still counts rows accurately.
        let (_, count_batches) = read_csv_batches(
            bytes,
            CsvOptions::default(),
            Some(&[]),
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let total_rows: usize = count_batches.iter().map(VectorBatch::len).sum();
        assert_eq!(total_rows, 120);
    }

    #[test]
    fn reject_errors_strict_vs_lenient_and_cancel() {
        // Explicit schema with Int64 column, row 2 has bad int + ragged row 3.
        let src = b"1,ok\nbad,row2\n3\n";
        let schema = CsvSchema {
            columns: vec![
                CsvColumn {
                    name: String::from("a"),
                    logical_type: LogicalType::Int64,
                },
                CsvColumn {
                    name: String::from("b"),
                    logical_type: LogicalType::Utf8,
                },
            ],
            delimiter: b',',
            quote: b'"',
            has_header: false,
            data_start: 0,
        };

        // Strict mode rejects type parse failure on row 2.
        let type_err = read_csv_batches_with_schema(
            b"1,ok\nbad,row2\n",
            schema.clone(),
            CsvOptions {
                reject_errors: true,
                ..CsvOptions::default()
            },
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap_err();
        assert!(matches!(
            type_err,
            CsvError::TypeParseError { column: 0, .. }
        ));

        // Strict mode rejects ragged row column-count mismatch.
        let col_err = read_csv_batches_with_schema(
            b"1,ok\n3\n",
            schema.clone(),
            CsvOptions {
                reject_errors: true,
                ..CsvOptions::default()
            },
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap_err();
        assert!(matches!(
            col_err,
            CsvError::ColumnCountMismatch {
                expected: 2,
                found: 1,
                ..
            }
        ));

        let lenient = read_csv_batches_with_schema(
            src,
            schema,
            CsvOptions {
                reject_errors: false,
                ..CsvOptions::default()
            },
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(
            collect_rows(&lenient),
            vec![
                vec![ScalarValue::Int64(1), ScalarValue::Utf8(String::from("ok"))],
                vec![ScalarValue::Null, ScalarValue::Utf8(String::from("row2"))],
                vec![ScalarValue::Int64(3), ScalarValue::Null],
            ]
        );

        // Unclosed quote rejected in strict mode.
        let unclosed = b"a,b\n1,\"unclosed\n";
        let err = read_csv_batches(
            unclosed,
            CsvOptions::default(),
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap_err();
        assert!(matches!(err, CsvError::UnclosedQuote { .. }));

        // Malformed trailing text after closing quote rejected in strict mode.
        let malformed = b"a,b\n1,\"hi\"oops\n";
        let err = read_csv_batches(
            malformed,
            CsvOptions::default(),
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap_err();
        assert!(matches!(err, CsvError::MalformedQuote { .. }));

        // Cancellation token returns Cancelled immediately.
        let cancel = AtomicCancelToken::new();
        cancel.cancel();
        let err = read_csv_batches(
            b"a,b\n1,2\n",
            CsvOptions::default(),
            None,
            Vec::new(),
            &InlineExecutor,
            &cancel,
        )
        .unwrap_err();
        assert_eq!(err, CsvError::Cancelled);
    }

    #[test]
    fn embedded_newlines_straddling_64b_and_chunk_boundaries_miri_safe() {
        // Place opening quote + embedded `\n` and `\r\n` right across 64 B and 128 B boundaries.
        let mut csv = String::from("id,body,val\n");
        for pad in 50..72usize {
            let prefix = "x".repeat(pad);
            csv.push_str(&format!(
                "{pad},\"{prefix}\nline2\r\n\"\"q\"\"end\",{pad}\n"
            ));
        }
        let bytes = csv.as_bytes();
        let (_, base) = read_csv_batches(
            bytes,
            CsvOptions::default(),
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let want = collect_rows(&base);
        assert_eq!(want.len(), 22);

        for chunk_size in [64usize, 128, 256] {
            let (_, got) = read_csv_batches(
                bytes,
                CsvOptions {
                    chunk_size,
                    ..CsvOptions::default()
                },
                None,
                Vec::new(),
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap();
            assert_eq!(collect_rows(&got), want, "chunk_size={chunk_size} mismatch");
        }
    }

    #[test]
    fn read_at_source_miri_safe_non_slice_and_budget() {
        use crate::host::{IoError, ReadAt};
        use crate::model::columnar::BudgetAccount;
        use alloc::sync::Arc;
        use core::sync::atomic::{AtomicUsize, Ordering};

        struct NonSliceReadAt {
            data: Vec<u8>,
            max_read: AtomicUsize,
        }
        impl ReadAt for NonSliceReadAt {
            fn len(&self) -> u64 {
                self.data.len() as u64
            }
            fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
                let start = usize::try_from(offset).map_err(|_| IoError::UnexpectedEof)?;
                let end = start.checked_add(buf.len()).ok_or(IoError::UnexpectedEof)?;
                let slice = self.data.get(start..end).ok_or(IoError::UnexpectedEof)?;
                buf.copy_from_slice(slice);
                self.max_read.fetch_max(buf.len(), Ordering::Relaxed);
                Ok(())
            }
        }

        struct TestBudget {
            limit: usize,
            used: AtomicUsize,
        }
        impl BudgetAccount for TestBudget {
            fn try_reserve(&self, bytes: usize) -> bool {
                let prev = self.used.fetch_add(bytes, Ordering::SeqCst);
                if prev + bytes > self.limit {
                    self.used.fetch_sub(bytes, Ordering::SeqCst);
                    false
                } else {
                    true
                }
            }
            fn release(&self, bytes: usize) {
                self.used.fetch_sub(bytes, Ordering::SeqCst);
            }
        }

        let mut csv = String::from("id,tag,long_note\n");
        for i in 0..24i64 {
            csv.push_str(&format!(
                "{i},t{i},\"row_{i}\n\"\"quoted\"\"_payload_exceeding_12_bytes\"\n"
            ));
        }
        let bytes = csv.as_bytes();
        let (schema_ref, base) = read_csv_batches(
            bytes,
            CsvOptions::default(),
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let want = collect_rows(&base);

        let reader_raw = Arc::new(NonSliceReadAt {
            data: bytes.to_vec(),
            max_read: AtomicUsize::new(0),
        });
        let reader: Arc<dyn ReadAt> = Arc::clone(&reader_raw) as Arc<dyn ReadAt>;
        let sniffed = sniff_csv_read_at(reader.as_ref(), &CsvOptions::default()).unwrap();
        assert_eq!(sniffed, schema_ref);

        for chunk_size in [64usize, 128, 256] {
            reader_raw.max_read.store(0, Ordering::Relaxed);
            let (_, got) = read_csv_read_at_batches(
                Arc::clone(&reader),
                CsvOptions {
                    chunk_size,
                    ..CsvOptions::default()
                },
                None,
                Vec::new(),
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap();
            assert_eq!(
                collect_rows(&got),
                want,
                "read_at chunk_size={chunk_size} mismatch"
            );
            assert!(
                reader_raw.max_read.load(Ordering::Relaxed) <= bytes.len().min(32 * 1024 + 3),
                "read size must stay bounded"
            );
        }

        // Verify budget tracking releases exact bytes on drop and enforces OOM on tiny cap.
        let budget = Arc::new(TestBudget {
            limit: 64 * 1024,
            used: AtomicUsize::new(0),
        });
        let src = CsvReadAtSource::new(
            Arc::clone(&reader),
            sniffed.clone(),
            CsvOptions {
                chunk_size: 128,
                ..CsvOptions::default()
            },
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap()
        .with_budget(Arc::clone(&budget) as Arc<dyn BudgetAccount>);
        let mut st = src.new_worker_state();
        let mut batch = src.new_batch();
        while let Some(mut m) = src.claim_morsel() {
            while src
                .next_batch(&mut m, &mut st, &mut batch, &NeverCancel)
                .unwrap()
            {
                assert!(
                    budget.used.load(Ordering::SeqCst) > 0,
                    "out-of-line >12B strings should reserve budget"
                );
            }
        }
        drop(batch);
        assert!(
            budget.used.load(Ordering::SeqCst) > 0,
            "pooled slabs should remain accounted until worker state and source drop"
        );
        drop(st);
        drop(src);
        assert_eq!(budget.used.load(Ordering::SeqCst), 0);

        // Inline-only projection (`[0, 1]`) allocates ZERO TrackedBufs; slab pool accounts only
        // for the chunk slab(s) and rejects zero-byte budgets.
        let slab_only_budget = Arc::new(TestBudget {
            limit: 128,
            used: AtomicUsize::new(0),
        });
        let src_inline = CsvReadAtSource::new(
            Arc::clone(&reader),
            sniffed.clone(),
            CsvOptions {
                chunk_size: 128,
                ..CsvOptions::default()
            },
            Some(&[0, 1]),
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap()
        .with_budget(Arc::clone(&slab_only_budget) as Arc<dyn BudgetAccount>);
        let mut st_in = src_inline.new_worker_state();
        let mut b_in = src_inline.new_batch();
        while let Some(mut m) = src_inline.claim_morsel() {
            while src_inline
                .next_batch(&mut m, &mut st_in, &mut b_in, &NeverCancel)
                .unwrap()
            {
                assert!(b_in.columns.iter().all(|c| match &c.data {
                    crate::model::columnar::ColumnData::StringView { buffers, .. } => {
                        buffers.is_empty()
                    }
                    _ => true,
                }));
            }
        }
        assert_eq!(slab_only_budget.used.load(Ordering::SeqCst), 128);
        drop((b_in, st_in, src_inline));
        assert_eq!(slab_only_budget.used.load(Ordering::SeqCst), 0);

        // Zero-byte budget rejects both slab acquisition and out-of-line >12B strings with OOM.
        let zero_budget = Arc::new(TestBudget {
            limit: 0,
            used: AtomicUsize::new(0),
        });
        let src_slab_oom = CsvReadAtSource::new(
            Arc::clone(&reader),
            sniffed.clone(),
            CsvOptions {
                chunk_size: 128,
                ..CsvOptions::default()
            },
            Some(&[0, 1]),
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap()
        .with_budget(Arc::clone(&zero_budget) as Arc<dyn BudgetAccount>);
        let mut st_so = src_slab_oom.new_worker_state();
        let mut b_so = src_slab_oom.new_batch();
        let mut m_so = src_slab_oom.claim_morsel().unwrap();
        assert_eq!(
            src_slab_oom.next_batch(&mut m_so, &mut st_so, &mut b_so, &NeverCancel),
            Err(CsvError::OutOfMemory)
        );
        drop((b_so, st_so, src_slab_oom));
        assert_eq!(zero_budget.used.load(Ordering::SeqCst), 0);

        let src_oom = CsvReadAtSource::new(
            reader,
            sniffed,
            CsvOptions::default(),
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap()
        .with_budget(zero_budget as Arc<dyn BudgetAccount>);
        let mut st_o = src_oom.new_worker_state();
        let mut b_o = src_oom.new_batch();
        let mut m_o = src_oom.claim_morsel().unwrap();
        assert_eq!(
            src_oom.next_batch(&mut m_o, &mut st_o, &mut b_o, &NeverCancel),
            Err(CsvError::OutOfMemory)
        );
    }

    #[cfg(not(miri))]
    #[test]
    fn sniff_csv_read_at_large_row0_and_bom_parity() {
        use crate::host::{IoError, ReadAt};

        struct PlainReadAt(Vec<u8>);
        impl ReadAt for PlainReadAt {
            fn len(&self) -> u64 {
                self.0.len() as u64
            }
            fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
                let start = usize::try_from(offset).map_err(|_| IoError::UnexpectedEof)?;
                let end = start.checked_add(buf.len()).ok_or(IoError::UnexpectedEof)?;
                let slice = self.0.get(start..end).ok_or(IoError::UnexpectedEof)?;
                buf.copy_from_slice(slice);
                Ok(())
            }
        }

        // Case 1: unquoted 40 KiB header row.
        let mut unquoted_40k = String::with_capacity(42 * 1024);
        for i in 0..4000usize {
            if i > 0 {
                unquoted_40k.push(',');
            }
            unquoted_40k.push_str(&format!("col_{i:06}"));
        }
        unquoted_40k.push('\n');
        for i in 0..4000usize {
            if i > 0 {
                unquoted_40k.push(',');
            }
            unquoted_40k.push('1');
        }
        unquoted_40k.push('\n');
        assert!(unquoted_40k.len() > 40 * 1024);
        let r1 = PlainReadAt(unquoted_40k.as_bytes().to_vec());
        assert_eq!(
            sniff_csv_read_at(&r1, &CsvOptions::default()).unwrap(),
            sniff_csv(unquoted_40k.as_bytes(), &CsvOptions::default()).unwrap()
        );

        // Case 2: quoted 40 KiB header field crossing 32 KiB with embedded newline and `""`.
        let mut quoted_40k = String::with_capacity(46 * 1024);
        quoted_40k.push_str("id,\"");
        for _ in 0..5000 {
            quoted_40k.push_str("abcd\"\"ef\n");
        }
        quoted_40k.push_str("\",val\n1,hello,2.5\n");
        assert!(quoted_40k.len() > 40 * 1024);
        let r2 = PlainReadAt(quoted_40k.as_bytes().to_vec());
        assert_eq!(
            sniff_csv_read_at(&r2, &CsvOptions::default()).unwrap(),
            sniff_csv(quoted_40k.as_bytes(), &CsvOptions::default()).unwrap()
        );

        // Case 3: UTF-8 BOM + >32 KiB file where the last byte of the 32 KiB post-BOM window
        // shifts type inference if BOM bytes were counted against SNIFF_SAMPLE_BYTES.
        let mut bom_csv = vec![0xEFu8, 0xBB, 0xBF];
        bom_csv.extend_from_slice(b"k,v\n");
        while bom_csv.len() < 32 * 1024 - 4 {
            bom_csv.extend_from_slice(b"1,2\n");
        }
        // Row right at the 32 KiB + 3 boundary contains a float that only falls inside the
        // 32 KiB post-BOM sample when BOM bytes are excluded from the 32 KiB cap.
        bom_csv.extend_from_slice(b"1,3.5\n1,4\n");
        assert!(bom_csv.len() > 32 * 1024 + 3);
        let r3 = PlainReadAt(bom_csv.clone());
        assert_eq!(
            sniff_csv_read_at(&r3, &CsvOptions::default()).unwrap(),
            sniff_csv(&bom_csv, &CsvOptions::default()).unwrap()
        );
    }

    #[test]
    fn read_at_streaming_single_mid_scan_cancellation() {
        use crate::host::{AtomicCancelToken, IoError, ReadAt};
        use alloc::sync::Arc;
        use core::sync::atomic::{AtomicUsize, Ordering};

        struct CancelAfterReads {
            data: Vec<u8>,
            reads: AtomicUsize,
            cancel_on_read: usize,
            token: Arc<AtomicCancelToken>,
        }
        impl ReadAt for CancelAfterReads {
            fn len(&self) -> u64 {
                self.data.len() as u64
            }
            fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
                let n = self.reads.fetch_add(1, Ordering::SeqCst) + 1;
                if n >= self.cancel_on_read {
                    self.token.cancel();
                }
                let start = usize::try_from(offset).map_err(|_| IoError::UnexpectedEof)?;
                let end = start.checked_add(buf.len()).ok_or(IoError::UnexpectedEof)?;
                let slice = self.data.get(start..end).ok_or(IoError::UnexpectedEof)?;
                buf.copy_from_slice(slice);
                Ok(())
            }
        }

        // Build a >300 KiB CSV so `chunk_size = 256 KiB` with `InlineExecutor` enters
        // `ReadAtMode::StreamingSingle` and needs multiple streaming windows.
        let mut csv = String::with_capacity(320 * 1024);
        csv.push_str("a,b\n");
        let row_target = if cfg!(miri) { 100usize } else { 20_000usize };
        for i in 0..row_target {
            csv.push_str(&format!("{i},payload_{i:06}\n"));
        }
        if !cfg!(miri) {
            assert!(csv.len() > 300 * 1024);
        }

        let token = Arc::new(AtomicCancelToken::new());
        let reader_raw = Arc::new(CancelAfterReads {
            data: csv.into_bytes(),
            reads: AtomicUsize::new(0),
            cancel_on_read: 2,
            token: Arc::clone(&token),
        });
        let reader: Arc<dyn ReadAt> = Arc::clone(&reader_raw) as Arc<dyn ReadAt>;
        let opts = CsvOptions {
            chunk_size: if cfg!(miri) { 256 } else { 256 * 1024 },
            ..CsvOptions::default()
        };
        let err = read_csv_read_at_batches(
            reader,
            opts,
            None,
            Vec::new(),
            &InlineExecutor,
            token.as_ref(),
        )
        .unwrap_err();
        assert_eq!(err, CsvError::Cancelled);
    }

    #[test]
    fn sniffer_skips_leading_blanks_and_fixes_single_row_and_text_headers() {
        // Leading blank lines before header row should not anchor schema width to 1 column.
        let blanks = b"\n\r\n\nid,val\n1,10\n2,20\n";
        let (schema, batches) = read_csv_batches(
            blanks,
            CsvOptions::default(),
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert!(schema.has_header);
        assert_eq!(schema.columns.len(), 2);
        assert_eq!(schema.columns[0].name, "id");
        assert_eq!(schema.columns[1].name, "val");
        assert_eq!(collect_rows(&batches).len(), 2);

        // Single-row all-text CSV defaults to `has_header = false` (never drops the only row).
        let single = b"alice,bob\n";
        let (s_single, b_single) = read_csv_batches(
            single,
            CsvOptions::default(),
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert!(!s_single.has_header);
        assert_eq!(collect_rows(&b_single).len(), 1);

        // Multi-row all-text CSV with non-identifier / duplicate row0 does not drop row0.
        let dup_text = b"foo,foo\nbar,baz\n";
        let s_dup = sniff_csv(dup_text, &CsvOptions::default()).unwrap();
        assert!(!s_dup.has_header);

        let punct_text = b"123abc,hello!\nbar,baz\n";
        let s_punct = sniff_csv(punct_text, &CsvOptions::default()).unwrap();
        assert!(!s_punct.has_header);

        // Multi-row all-text CSV with clean distinct identifiers still detects a header.
        let clean_hdr = b"first_name,last_name\nalice,smith\nbob,jones\n";
        let s_hdr = sniff_csv(clean_hdr, &CsvOptions::default()).unwrap();
        assert!(s_hdr.has_header);
        assert_eq!(s_hdr.columns[0].name, "first_name");
    }

    #[test]
    fn streaming_read_at_unclosed_quote_respects_budget_cap() {
        use crate::host::ReadAt;
        use crate::model::columnar::BudgetAccount;
        use alloc::sync::Arc;
        use core::sync::atomic::{AtomicUsize, Ordering};

        struct TightBudget {
            limit: usize,
            used: AtomicUsize,
        }
        impl BudgetAccount for TightBudget {
            fn try_reserve(&self, bytes: usize) -> bool {
                let mut cur = self.used.load(Ordering::Relaxed);
                loop {
                    let next = cur.saturating_add(bytes);
                    if next > self.limit {
                        return false;
                    }
                    match self.used.compare_exchange_weak(
                        cur,
                        next,
                        Ordering::AcqRel,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => return true,
                        Err(actual) => cur = actual,
                    }
                }
            }
            fn release(&self, bytes: usize) {
                self.used.fetch_sub(bytes, Ordering::AcqRel);
            }
        }

        // Non-slice ReadAt with > 256 KiB payload and an unclosed quote inside the first chunk.
        struct NonSliceReader(Vec<u8>);
        impl ReadAt for NonSliceReader {
            fn len(&self) -> u64 {
                self.0.len() as u64
            }
            fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
                let s = usize::try_from(offset).map_err(|_| IoError::UnexpectedEof)?;
                let e = s.checked_add(buf.len()).ok_or(IoError::UnexpectedEof)?;
                buf.copy_from_slice(self.0.get(s..e).ok_or(IoError::UnexpectedEof)?);
                Ok(())
            }
        }

        let mut raw = Vec::with_capacity(300 * 1024);
        raw.extend_from_slice(b"a,b\n");
        raw.extend_from_slice(b"1,\"unclosed_stray_quote");
        raw.resize(300 * 1024, b'x');
        let reader: Arc<dyn ReadAt> = Arc::new(NonSliceReader(raw));
        let budget = Arc::new(TightBudget {
            limit: 256 * 1024 + 8 * 1024,
            used: AtomicUsize::new(0),
        });
        let opts = CsvOptions {
            chunk_size: 256 * 1024,
            ..CsvOptions::default()
        };
        let schema = sniff_csv_read_at(reader.as_ref(), &opts).unwrap();
        let src = CsvReadAtSource::new(
            reader,
            schema,
            opts.clone(),
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap()
        .with_budget(Arc::clone(&budget) as Arc<dyn BudgetAccount>);
        let mut st = src.new_worker_state();
        let mut batch = src.new_batch();
        let mut m = src.claim_morsel().unwrap();
        let err = src
            .next_batch(&mut m, &mut st, &mut batch, &NeverCancel)
            .unwrap_err();
        assert_eq!(err, CsvError::OutOfMemory);
        assert_eq!(budget.used.load(Ordering::Acquire), 0);

        // Successful window + tail extension keeps its budget reservation alive on
        // `CsvReadAtWorkerState` while `chunk_buf` holds the window, and releases it on drop.
        let mut big_row = Vec::with_capacity(280 * 1024);
        big_row.extend_from_slice(b"a,b\n");
        big_row.extend_from_slice(b"1,\"");
        big_row.resize(272 * 1024, b'y');
        big_row.extend_from_slice(b"\"\n");
        let ext_reader: Arc<dyn ReadAt> = Arc::new(NonSliceReader(big_row));
        let ext_budget = Arc::new(TightBudget {
            limit: 256 * 1024 + 64 * 1024,
            used: AtomicUsize::new(0),
        });
        let ext_schema = sniff_csv_read_at(ext_reader.as_ref(), &opts).unwrap();
        let ext_src = CsvReadAtSource::new(
            ext_reader,
            ext_schema,
            opts,
            Some(&[0]),
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap()
        .with_budget(Arc::clone(&ext_budget) as Arc<dyn BudgetAccount>);
        let mut ext_st = ext_src.new_worker_state();
        let mut ext_batch = ext_src.new_batch();
        let mut ext_m = ext_src.claim_morsel().unwrap();
        assert!(
            ext_src
                .next_batch(&mut ext_m, &mut ext_st, &mut ext_batch, &NeverCancel)
                .unwrap()
        );
        assert!(
            ext_budget.used.load(Ordering::Acquire) >= 256 * 1024 + 12 * 1024,
            "window and tail extension budget must remain reserved while chunk_buf holds bytes"
        );
        drop(ext_batch);
        assert!(
            ext_budget.used.load(Ordering::Acquire) >= 256 * 1024 + 12 * 1024,
            "window and tail extension budget must stay alive on worker state until next chunk or drop"
        );
        drop(ext_st);
        drop(ext_src);
        assert_eq!(ext_budget.used.load(Ordering::Acquire), 0);
    }

    #[test]
    fn csv_error_source_and_type_parse_display() {
        let io_err = CsvError::Io(IoError::UnexpectedEof);
        assert!(core::error::Error::source(&io_err).is_some());
        assert!(core::error::Error::source(&CsvError::Cancelled).is_none());

        let int_err = CsvError::TypeParseError {
            offset: 10,
            column: 1,
            expected: LogicalType::Int64,
        };
        assert_eq!(
            format!("{int_err}"),
            "CSV cell at byte offset 10 (column 1) failed to parse as integer"
        );
        let ts_err = CsvError::TypeParseError {
            offset: 20,
            column: 2,
            expected: LogicalType::Timestamp64 {
                unit: crate::model::columnar::TimeUnit::Microsecond,
                tz_id: 0,
            },
        };
        assert_eq!(
            format!("{ts_err}"),
            "CSV cell at byte offset 20 (column 2) failed to parse as timestamp"
        );
        let float_err = CsvError::TypeParseError {
            offset: 30,
            column: 3,
            expected: LogicalType::Float64,
        };
        assert_eq!(
            format!("{float_err}"),
            "CSV cell at byte offset 30 (column 3) failed to parse as float"
        );
        let bool_err = CsvError::TypeParseError {
            offset: 40,
            column: 4,
            expected: LogicalType::Bool,
        };
        assert_eq!(
            format!("{bool_err}"),
            "CSV cell at byte offset 40 (column 4) failed to parse as boolean"
        );
        let date_err = CsvError::TypeParseError {
            offset: 50,
            column: 5,
            expected: LogicalType::Date32,
        };
        assert_eq!(
            format!("{date_err}"),
            "CSV cell at byte offset 50 (column 5) failed to parse as date"
        );
    }

    #[test]
    fn wide_schema_scales_batch_rows_and_caps_worker_spans() {
        let mk_schema = |ncols: usize| CsvSchema {
            columns: (0..ncols)
                .map(|i| CsvColumn {
                    name: format!("c{i}"),
                    logical_type: LogicalType::Int64,
                })
                .collect(),
            delimiter: b',',
            quote: b'"',
            has_header: false,
            data_start: 0,
        };

        // Normal <= 32-column schemas keep the full 2048-row batch capacity.
        let normal_plan =
            decode::CsvScanPlan::new(mk_schema(32), CsvOptions::default(), None, Vec::new())
                .unwrap();
        assert_eq!(normal_plan.batch_rows, crate::model::columnar::BATCH_SIZE);
        assert_eq!(normal_plan.new_worker_state().spans.len(), 32 * 2048);

        // Max-width 16,384-column schemas scale down to 4 rows/batch (~1 MiB spans).
        // Under Miri, use 256 columns (256 rows/batch, 65,536 spans) so the scaling formula,
        // worker-span cap, and batch allocation are verified in <3s instead of ~190s.
        let wide_cols = if cfg!(miri) { 256 } else { MAX_CSV_COLUMNS };
        let expected_rows = (65_536 / wide_cols).clamp(1, crate::model::columnar::BATCH_SIZE);
        let wide_plan = decode::CsvScanPlan::new(
            mk_schema(wide_cols),
            CsvOptions::default(),
            None,
            Vec::new(),
        )
        .unwrap();
        assert_eq!(wide_plan.batch_rows, expected_rows);
        assert_eq!(
            wide_plan.new_worker_state().spans.len(),
            expected_rows * wide_cols
        );
        let batch = wide_plan.new_batch();
        assert_eq!(batch.columns.len(), wide_cols);
    }
}
