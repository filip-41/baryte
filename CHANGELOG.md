# Changelog

All notable changes to `stury` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and starting with `1.0.0` this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) (see [STABILITY.md](STABILITY.md)).

## [1.0.0] - Unreleased

Complete Rust (`edition = "2024"`, MSRV `1.89.0`) rewrite of `stury` replacing the pre-1.0 `0.x` Odin implementation with a `#![no_std]` + `alloc` layered architecture, runtime-dispatched SIMD kernels, a push-based vectorized columnar execution engine, unified lossless CST editing, native `.sty` / `.dbsty/` storage, a 3-tier schema engine, and versioned Rust/C/Python/Wasm bindings.

### Added

- **Layered `no_std + alloc` Rust library (`stury`):**
  - Unified `stury::*` public facade (`sniff`, `validate`, `validate_with_options`, `format`, `convert`, `convert_with_read_options`, `edit`, `diff`, `diff_formats`, `patch`, `merge`) with unified `stury::Error` and `core::error::Error::source()` chaining.
  - Explicit capability injection via `stury::host` (`Executor`, `ThreadPoolExecutor`, `CancelToken`, `ReadAt`, `StoreVfs`, `SpillIo`, `Clock`, `Rng`) with zero global mutable state and `#![forbid(unsafe_code)]` across all core parsing, writing, editing, query, schema, and storage modules.
  - Modular Cargo feature slices (`fmt-*`, `cst`, `query-*`, `schema*`, `dbsty`, `io-gzip`, `io-zstd`, `derive`, `serde`) building cleanly for `wasm32-unknown-unknown` (`+simd128`) and `wasm32-wasip1`.
- **SIMD Kernels (`src/kern`):**
  - Runtime-dispatched `IsaTier` kernels across ARM64 NEON, x86-64-v2, x86-64-v3 (AVX2), x86-64-v4 (AVX-512), WebAssembly SIMD128, and Portable SWAR.
- **23 Format IDs across 20 Format Families (`src/formats`):**
  - JSON, JSONC, JSON5, NDJSON, RFC 7464 (`json-seq`), CSV, TSV, Apache Parquet (Page Index, Bloom filters, logical-type pruning, coalesced `ReadAt`, VARIANT v1), Apache Arrow IPC (file & stream), native `.sty`, Excel (`.xlsx`/`.xlsm`), OpenDocument (`.ods`) with formula evaluation and surgical writeback, YAML 1.2, XML 1.0/1.1, HTML5 (with streaming serializer), TOML 1.0/1.1, HCL, INI, Dotenv, Java `.properties`, Lua tables, CBOR (RFC 8949), and MessagePack.
- **Push-Based Vectorized Query Engine & 7 Languages (`src/ir`, `src/lang`, `src/engine`, `src/ops/query`):**
  - `sq` (Stury Query) as the default query, validation (`shape` + `check`), and lossless document-update (`update { ... }`, `doc update { ... }`) language, with namespaced `import`, `std/*` modules, bounded recursion, closures, structural/union types, declarative `over (...)` windows, `rollup`/`cube`/`grouping_sets`, `right_join`/`full_join`, and `~lang{...}` embeds.
  - Full `SQL` analytical engine with 3-stage optimizer, decorrelation, build-side dynamic filters, `O(P log P)` segment-tree windows, radix sort, dynamic TopK pushdown, exact `Decimal128` / `Date32` / `Timestamp64`, approximate `UltraLogLog`/`KLL` sketches, `SUMMARIZE`, dynamic `BudgetPool`, and serialization-free row-page disk spill.
  - Iterative `JqVm` executing `jq 1.8.2` filters and zero-DOM JSON `--stream` / `fromstream`, plus `JSONPath`, `XPath`, `CSS`, and cut-bounded typed `~peg` grammars.
- **Lossless CST Editing, Diff & 3-Way Merge (`src/model/cst`, `src/ops/edit`, `src/ops/diff`):**
  - Shared contiguous `CstTree` preserving comments, formatting, quote styles, CRLF, and UTF-8 BOM / UTF-16 LE/BE encodings across JSON, JSONC, JSON5, YAML, XML, TOML, HCL, INI, Dotenv, `.properties`, and Lua.
  - Primary-key columnar and cross-format semantic `diff`, RFC 6902 `patch`, and guarded semistructured 3-way `merge`.
- **Native `.sty` Container & `.dbsty/` ACID/MVCC Filestore (`src/formats/sty`, `src/ops/store`):**
  - `.sty` (`STYF v1.0`) 64-byte-aligned columnar container with two-stage encoding cascades (`BitPackFoR`, `DeltaBitPackFoR`, `Alp`, `AlpRd`, `Dictionary`, `RunEnd`, `Constant`, `VariantShredded` + `Snappy`/`Lz4Raw`/`Zstd`/`Gzip`), Parquet VARIANT auto-shredding, zone maps, Split Block Bloom Filters (`Sbbf256`), sketches, and optional lossless CST slabs (`STYC`).
  - `.dbsty/` single-writer VLog/WAL/MVCC directory database with 8 KiB dual-slot ping-pong `CURRENT` superblock, 16 KiB CoW B+Tree primary & secondary indexes, immutable `.sidx` (`STYS`) BM25F full-text & trigram search indexes, SQL pushdown, and seeded VOPR Deterministic Simulation Testing.
- **3-Tier Schema Engine (`src/ops/schema`):**
  - JSON Schema (Draft-04, Draft-07, Draft 2019-09, Draft 2020-12), W3C XSD 1.0 (Counting Glushkov automata & compile-time UPA), SQL DDL, and `.sty` metadata lowered to one frozen `SchemaDoc` IR.
  - Zero-DOM Tier 1 streaming JSON validation, Tier 2 `TreeTape`/XSD/`VectorBatch` pushdown, Tier 3 `$dynamicRef` + `unevaluated*`, 0%-FP refutational bounded-DNF subsumption with dual-sided witness verification, structural `impact`, 3-phase `migrate` plans, 1/2-pass MDL `infer`, and 5-target `codegen` (Rust, TypeScript, Python, SQL DDL, JSON Schema 2020-12).
- **Typed Rust Codecs & Language Bindings:**
  - Zero-`syn` `#[derive(SturyDecode, SturyEncode)]` (`crates/stury-derive`, feature `derive`) and opt-in zero-DOM `serde` bridge (`src/serde_bridge.rs`, feature `serde`).
  - Versioned C99/C11 ABI (`bindings/c`, `STURY_ABI_VERSION == 1`, 52 symbols) with `StuCursorV1`, `ffi_guard!` panic/poison isolation, and zero-copy Apache Arrow C Data & C Stream interfaces.
  - Free-threaded Python bindings (`bindings/python`) with zero-copy Arrow PyCapsule interop.

### Migration Highlights (`0.x` Odin -> `1.0` Rust)

- **Native binary container renamed:** `.bstury` (`0.x`) is replaced by `.sty` (`STYF v1.0`, Vortex-compatible encoding cascades, VARIANT shredding, and optional CST slabs).
- **Embedded filestore:** `stury db` now uses the `.dbsty/` v1.0 VLog/WAL/MVCC + CoW B+Tree + `.sidx` storage format instead of the `0.x` full-manifest-rewrite store.
- **Library embedding:** The Odin library packages (`stury:*`) are replaced by the Rust `stury` crate on `crates.io` (`stury::*`).
- **C ABI:** `src/capi/stury.h` (`0.x`, unversioned) is replaced by `bindings/c/include/stury.h` (`STURY_ABI_VERSION == 1`), introducing `StuCursorV1`, `stury_bytes_t`, explicit panic/poison codes (`STURY_ERR_PANIC`, `STURY_ERR_POISONED`), `stury_db_*` with non-blocking `stury_db_try_begin_write`, and Arrow C Data/Stream helpers.
- **`sq` language:** Default query language remains `sq`, expanded with namespaced `import` (`std/encode`, `std/crypto`, `std/stats`, `std/net`), bounded recursion, arrow closures (`x -> ...`), structural/union types, declarative `over (...)` windows, `rollup`/`cube`/`grouping_sets`, `right_join`/`full_join`, `doc update { ... }`, and plain `==`/`!=` never forcing semantic-fact loading.
- **CLI parity:** `jq 1.8.2` mode (`--jq`), exit codes (`0–5`, `141`, `halt_error(N)`), `stury.toml` (`version = 1`), root-jailed `--xinclude`, and CI report formats (`json`, `sarif`, `github`, `gitlab`, `junit`) carry forward into `1.0`.
