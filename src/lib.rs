//! High-performance multi-format data engine, lossless CST editor, and vectorized query library.
//!
//! `stury` provides:
//! - **Unified top-level facade** (`stury::*`, re-exported from [`api`]): `sniff`, `validate`,
//!   `convert`, `edit`, and `diff` across all enabled formats.
//! - **Core data formats**: **JSON / NDJSON / JSONC / JSON5 / RFC 7464** (`formats::json`),
//!   **CSV / TSV** (`formats::csv`), **Apache Parquet** (`formats::parquet`, with Page Index,
//!   Bloom-filter pruning, coalesced [`host::ReadAt`] fetches, and VARIANT v1), **Apache Arrow
//!   IPC** (`formats::arrow`), **CBOR** (`formats::cbor`), **MessagePack** (`formats::msgpack`),
//!   and non-draining format/encoding sniffer (`formats::detect`).
//! - **Markup, config & spreadsheet formats**: **YAML** (`formats::yaml`), **XML**
//!   (`formats::xml`), **HTML5** (`formats::html`, including streaming rewriter), **TOML 1.0/1.1**
//!   (`formats::toml`), **HCL** (`formats::hcl`), **INI** (`formats::ini`), **Dotenv**
//!   (`formats::dotenv`), **Java `.properties`** (`formats::properties`), **Lua tables**
//!   (`formats::lua`), and **Excel/ODS workbooks** (`formats::sheet`, streaming reader, formula
//!   engine, and surgical OOXML/ODS writeback).
//! - **Lossless CST editing & semantic diff/merge** (`ops::edit`, `ops::diff`): byte-preserving
//!   comment/style-aware edits across JSON, JSONC, JSON5, YAML, XML, TOML, HCL, INI, Dotenv,
//!   `.properties`, and Lua, plus primary-key columnar & cross-format semantic `diff` and guarded
//!   3-way `merge`.
//! - **Native storage & schemas** (`formats::sty`, `ops::store`, `ops::schema`): `.sty`
//!   (`STYF v1.0`) Vortex-encoded columnar container with VARIANT auto-shredding and optional
//!   lossless CST slabs; `.dbsty/` single-writer VLog/WAL/MVCC indexed filestore with CoW B+Tree
//!   primary/secondary indexes and `.sidx` BM25F/trigram search indexes; and the 3-tier Schema
//!   Engine (JSON Schema Draft-04/07/2019-09/2020-12, XSD 1.0, SQL DDL, 0%-FP subsumption,
//!   structural impact/migration planning, 2-pass MDL inference, and 5-target codegen).
//! - **Typed Rust codecs** (opt-in `derive` & `serde` features): zero-`syn`
//!   `#[derive(SturyDecode, SturyEncode)]` over [`formats::json::cursor::JsonCursor`] and an
//!   opt-in zero-DOM `serde` bridge (`serde_bridge`, zero `serde` dependency in default builds).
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
//! # #[cfg(all(feature = "query-core", feature = "fmt-csv"))]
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
//! # #[cfg(all(feature = "query-core", feature = "fmt-json"))]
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
//! # #[cfg(feature = "query-core")]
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
#[cfg(any(
    feature = "query-core",
    feature = "query-nav",
    feature = "query-peg",
    feature = "__regex"
))]
#[doc(hidden)]
pub mod engine;
pub mod formats;
pub mod host;
#[doc(hidden)]
pub mod io;
#[doc(hidden)]
pub mod ir;
#[doc(hidden)]
pub mod kern;
#[cfg(any(feature = "query-core", feature = "query-nav", feature = "query-peg"))]
#[doc(hidden)]
pub mod lang;
pub mod model;
#[cfg(any(
    feature = "cst",
    feature = "query-core",
    feature = "dbsty",
    feature = "schema-validate"
))]
pub mod ops;
#[cfg(feature = "serde")]
pub mod serde_bridge;

pub use api::*;
#[cfg(feature = "fmt-json")]
pub use formats::json::{
    SturyDecode, SturyEncode, from_json_slice, from_json_slice_with_options, to_json_vec,
};
#[cfg(feature = "derive")]
pub use stury_derive::{SturyDecode, SturyEncode};

/// Crate version string (`CARGO_PKG_VERSION`).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
