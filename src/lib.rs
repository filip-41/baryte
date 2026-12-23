//! High-performance structured data parsing and streaming library.
//!
//! `baryte` provides strict RFC 8259 JSON validation, zero-copy flat-tape document building
//! ([`model::TreeTape`]), parallel single-document JSON validation and tape building, custom
//! streaming sinks ([`model::DemandSink`]), and parallel NDJSON / RFC 7464 / concatenated stream
//! processing.
//!
//! The crate is `no_std + alloc` compatible (disable default features and enable `fmt-json` as
//! needed), contains no global mutable state, and takes concurrency and cancellation capabilities
//! explicitly via [`host::Executor`] and [`host::CancelToken`].
//!
//! # Quick Start
//!
//! ```
//! # #[cfg(feature = "fmt-json")]
//! # {
//! use baryte::formats::json;
//!
//! let src = br#"{"name": "baryte", "values": [1, 2, 3]}"#;
//! json::validate(src).expect("valid JSON");
//!
//! let tape = json::build(src).expect("build tape");
//! assert_eq!(tape.container_len(0), Some(2));
//! assert_eq!(tape.src_bytes(tape.nodes()[1]), Some(b"name".as_slice()));
//! # }
//! ```

#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(not(target_endian = "little"))]
compile_error!("baryte requires a little-endian target");

extern crate alloc;

pub mod formats;
pub mod host;
pub mod kern;
pub mod model;

/// Crate version string (`CARGO_PKG_VERSION`).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
