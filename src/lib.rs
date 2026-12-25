//! High-performance multi-format data engine, lossless CST editor, and vectorized query library.
//!
//! `stury` provides:
//! - **JSON / NDJSON / JSONC / JSON5** (`formats::json`): strict RFC 8259 validation, zero-copy
//!   flat-tape building ([`model::TreeTape`]), parallel single-document & NDJSON / RFC 7464
//!   stream scanning, custom [`model::DemandSink`] callbacks, and streaming JSON writers.
//! - **CSV / TSV** (`formats::csv`): parallel SIMD RFC 4180 sniffing, scanning with projection
//!   and filter-before-parse pushdown, and streaming batch writing.
//! - **Apache Parquet** (`formats::parquet`): native parallel reading with RowGroup + Page Index +
//!   Bloom-filter pruning, coalesced [`host::ReadAt`] fetches, VARIANT v1 support, and zero-copy
//!   string pages.
//! - **YAML & XML** (`formats::yaml`, `formats::xml`) and **lossless CST editing** (`ops::edit`):
//!   byte-preserving comment/style-aware edits across JSON, JSONC, JSON5, YAML, and XML.
//! - **Unified Query & Execution Engine** (`ir`, `engine`, `lang`, `ops::query`): SQL, `jq`, `sq`
//!   (with declarative `check` validation and lossless `doc update`), JSONPath, XPath, CSS, and
//!   `~peg` grammars over Arrow-compatible [`model::columnar::VectorBatch`]es.
//!
//! The crate is `no_std + alloc` compatible (disable default features and enable only the desired
//! format/language/engine features), contains no global mutable state, and accepts concurrency,
//! I/O, clock, and cancellation capabilities explicitly via [`host`].
//!
//! # Quick Start
//!
//! ## JSON validation & zero-copy tape building
//!
//! ```
//! # #[cfg(feature = "fmt-json")]
//! # {
//! use stury::formats::json;
//!
//! let src = br#"{"name": "stury", "values": [1, 2, 3]}"#;
//! json::validate(src).expect("valid JSON");
//!
//! let tape = json::build(src).expect("build tape");
//! assert_eq!(tape.container_len(0), Some(2));
//! assert_eq!(tape.src_bytes(tape.nodes()[1]), Some(b"name".as_slice()));
//! # }
//! ```
//!
//! ## CSV sniffing & scanning
//!
//! ```
//! # #[cfg(feature = "fmt-csv")]
//! # {
//! use stury::formats::csv::{CsvOptions, read_csv_batches};
//! use stury::host::{InlineExecutor, NeverCancel};
//!
//! let data = b"name,score\nalice,95\nbob,80\n";
//! let (schema, batches) =
//!     read_csv_batches(data, CsvOptions::default(), None, Vec::new(), &InlineExecutor, &NeverCancel)
//!         .expect("scan CSV");
//! assert_eq!(schema.columns.len(), 2);
//! assert_eq!(batches.iter().map(|b| b.len()).sum::<usize>(), 2);
//! # }
//! ```
//!
//! ## SQL queries over CSV
//!
//! ```
//! # #[cfg(all(feature = "ops-query", feature = "fmt-csv"))]
//! # {
//! use std::sync::Arc;
//! use stury::model::columnar::ScalarValue;
//! use stury::ops::query::{CsvTableSource, QueryEngine};
//!
//! let src = CsvTableSource::from_bytes(b"team,pts\na,10\nb,25\na,15\n".to_vec()).unwrap();
//! let res = QueryEngine::new()
//!     .with_primary(Arc::new(src))
//!     .query_sql_serial("SELECT team, MAX(pts) FROM input GROUP BY team ORDER BY team")
//!     .expect("SQL query");
//! assert_eq!(
//!     res.rows(),
//!     vec![
//!         vec![ScalarValue::Utf8("a".into()), ScalarValue::Int64(15)],
//!         vec![ScalarValue::Utf8("b".into()), ScalarValue::Int64(25)],
//!     ]
//! );
//! # }
//! ```
//!
//! ## `jq` filters over JSON
//!
//! ```
//! # #[cfg(all(feature = "ops-query", feature = "fmt-json", feature = "lang-jq"))]
//! # {
//! use stury::model::columnar::ScalarValue;
//! use stury::ops::query::QueryEngine;
//!
//! let out = QueryEngine::new()
//!     .query_jq_json(".items | map(. * 2)", br#"{"items":[1,2,3]}"#)
//!     .expect("jq query");
//! assert!(out.error.is_none());
//! assert_eq!(
//!     out.values,
//!     vec![ScalarValue::List(vec![
//!         ScalarValue::Int64(2),
//!         ScalarValue::Int64(4),
//!         ScalarValue::Int64(6),
//!     ])]
//! );
//! # }
//! ```
//!
//! ## `sq` queries over structured values
//!
//! ```
//! # #[cfg(all(feature = "ops-query", feature = "lang-sq"))]
//! # {
//! use stury::model::columnar::ScalarValue;
//! use stury::ops::query::{QueryEngine, SqRunOptions};
//!
//! let input = ScalarValue::Struct(vec![
//!     ("user".into(), ScalarValue::Utf8("ada".into())),
//!     ("active".into(), ScalarValue::Bool(true)),
//! ]);
//! let out = QueryEngine::new()
//!     .query_sq_value("if input.active then input.user else \"guest\"", input, &SqRunOptions::default())
//!     .expect("sq query");
//! assert_eq!(out.values, vec![ScalarValue::Utf8("ada".into())]);
//! # }
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]

#[cfg(not(target_endian = "little"))]
compile_error!("stury requires a little-endian target");

extern crate alloc;

pub mod api;
#[cfg(any(feature = "engine-vec", feature = "engine-nav", feature = "engine-peg"))]
pub mod engine;
pub mod formats;
pub mod host;
pub mod io;
pub mod ir;
pub mod kern;
#[cfg(any(
    feature = "lang-nav",
    feature = "lang-sql",
    feature = "lang-peg",
    feature = "lang-jq",
    feature = "lang-sq"
))]
pub mod lang;
pub mod model;
#[cfg(any(feature = "cst", feature = "ops-query"))]
pub mod ops;

pub use api::*;

/// Crate version string (`CARGO_PKG_VERSION`).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
