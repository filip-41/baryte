//! Parallel SIMD RFC 4180 CSV/TSV reader with schema sniffing, projection, and filter pushdown.
//!
//! Built on stateless 64-byte SIMD structural kernels (`crate::kern::csv`) and Arrow-compatible
//! [`crate::model::columnar::VectorBatch`]es, with zero external dependencies and full
//! `no_std + alloc` / WebAssembly / Miri compatibility.

mod parse_num;
mod reader;
mod sniffer;

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::model::columnar::LogicalType;

pub use reader::{
    CsvMorsel, CsvSource, CsvWorkerState, read_csv_batches, read_csv_batches_with_schema,
};
pub use sniffer::sniff_csv;

/// Default parallel morsel chunk size (`2 MiB`).
pub const DEFAULT_CHUNK_SIZE: usize = 2 << 20;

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
    /// Scan was cancelled via [`crate::host::CancelToken`].
    Cancelled,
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
            } => write!(
                f,
                "CSV cell at byte offset {offset} (column {column}) failed to parse as {expected:?}"
            ),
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
            Self::Cancelled => f.write_str("CSV scan cancelled"),
        }
    }
}

impl core::error::Error for CsvError {}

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
                    row.push(c.slice_row_scalar(phys, &b.buffers));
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
}
