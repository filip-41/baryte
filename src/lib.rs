//! High-performance multi-format data parsing, columnar representation, and vectorized execution.
//!
//! `stury` provides:
//! - Strict RFC 8259 JSON validation, zero-copy flat-tape document building
//!   ([`model::TreeTape`]), parallel single-document JSON parsing, custom streaming sinks
//!   ([`model::DemandSink`]), and parallel NDJSON / RFC 7464 / concatenated stream processing.
//! - Parallel SIMD RFC 4180 CSV/TSV sniffing and scanning with projection and filter-before-parse
//!   pushdown (`formats::csv`).
//! - Native parallel Apache Parquet reading with RowGroup + Page Index pruning, dictionary
//!   predicate pushdown, coalesced [`host::ReadAt`] range fetches, and zero-copy string pages
//!   (`formats::parquet`).
//! - Arrow-compatible columnar [`model::columnar::VectorBatch`] chunks with 16-byte
//!   [`model::columnar::StringView`]s and budget-tracked buffers (`model::columnar`).
//! - Dialect-neutral query IR (`ir`) and a push-based morsel vectorized execution engine
//!   (`engine`) with filtering, projection, adaptive hash aggregation with external spill,
//!   bit-skipping radix sort / TopK, and O(1)-amortized sliding windows.
//!
//! The crate is `no_std + alloc` compatible (disable default features and enable the desired
//! format/engine features), contains no global mutable state, and accepts concurrency, I/O,
//! clock, and cancellation capabilities explicitly via [`host`].
//!
//! # Quick Start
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

#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]

#[cfg(not(target_endian = "little"))]
compile_error!("stury requires a little-endian target");

extern crate alloc;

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

/// Crate version string (`CARGO_PKG_VERSION`).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
