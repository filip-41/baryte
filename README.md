# baryte

A multi-format data engine, library, and CLI for querying, editing, validating, and converting structured data. Successor to [stury](https://github.com/filip-41/stury), rebuilt in Rust with SIMD kernels, a push-based vectorized columnar engine, and lossless CST editing.

*Early development — not yet released.*

## Current Status & Building

Currently implemented:
- Strict RFC 8259 JSON validation (`formats::json::validate`), zero-copy preorder tape building (`formats::json::build`), custom streaming sinks (`model::DemandSink`), and parallel single-document JSON validation and tape building (`formats::json::{validate_parallel, build_parallel}`).
- Parallel NDJSON and RFC 7464 JSON-seq streaming plus serial concatenated JSON (`formats::json::{validate_stream, process_stream}`) backed by caller-owned scoped thread pools (`host::ThreadPoolExecutor`).
- `no_std + alloc` core (features: `std`, `fmt-json`), ARM64 NEON / x86-64 SSE4.2–AVX-512 / Wasm SIMD128 kernels, and a `--help`/`--version` CLI stub.

```sh
make check                                      # tests, clippy, no_std & wasm checks
cargo run --example find_first_key              # custom early-stopping DemandSink example
cargo run --release --example bench_json -- a.json
```

## Planned Features

- **Querying:** `bq` (Baryte Query, `.bq` scripts, namespaced modules, recursion, closures, structural/union types) as the default language, alongside pure `jq 1.8.2`, `SQL`, `JSONPath`, `XPath`, `CSS`, and cut-bounded `~peg` grammars, composable via `~lang{...}` embeds.
- **Formats:** JSON (JSONC, JSON5, NDJSON, JSON-seq with parallel multi-core delimiter slicing), CSV/TSV/DSV, Parquet (with Page Index, Bloom filters, logical-type pruning, and byte-range reads), Arrow, CBOR, MessagePack, XML, HTML (including streaming rewriter), YAML, TOML, HCL, Excel/ODS workbooks, INI, Dotenv, `.properties`, and Lua tables.
- **Streaming I/O:** End-to-end streaming decompression (`zlib-rs`, Brotli, Zstd/LZ4), SIMD chunked UTF-8/16/32 and CP1252 transcoding, unified zero-DOM `--stream` across all formats, streaming Parquet/Arrow/`.bry`/table output, and multi-offset / non-draining stdin auto-detection.
- **Native storage:** `.bry` binary container (Vortex-compatible columnar encodings and Parquet VARIANT auto-shredding plus optional lossless CST/trivia sections) and `.brydb/` single-writer VLog/WAL/MVCC indexed filestore (`.bryt` reserved for a future text format).
- **Editing & diffing:** Byte-preserving surgical edits across text formats via one contiguous CST and Retentive Lenses (including UTF-16/BOM/CRLF round-trips), streaming formula-aware Excel/ODS editing, sub-quadratic patch application, and semistructured 3-way merge.
- **Schemas & typed codecs:** Tiered bytecode JSON Schema, XSD 1.0/1.1, SQL DDL, structural schema `impact` checks, portability lints, zero-`syn` compile-time `#[derive]` codecs, and multi-target `schema gen` (Rust, TypeScript, Python).
- **Distribution:** One core Rust library and CLI crate (plus thin `baryte-derive`, `bindings/c/` Arrow C Data/Stream + cursor ABI, and free-threaded `bindings/python/` Arrow PyCapsule wheels) and WebAssembly (`wasm32-unknown-unknown` / WASI) targets.

## Planned Architecture vs `stury`

| Area | `stury` | `baryte` (planned) | Why |
|---|---|---|---|
| **Data model** | One tape carrying tree, table, and sheet data | Streaming reader + tree tape (`TreeFacts`) + Arrow `StringView` batches + opt-in CST | Avoids cross-format conflicts and unlocks columnar speed |
| **Query engine** | Separate AST interpreters + narrow fast paths | Layered IR (`plan`, shared `expr`/`nav`, `auto`) + push-based morsel vectorized engine + iterative `JqVm` | Eliminates performance cliffs and unifies cross-language embeds without JIT compile drag |
| **Large analytics** | Row-at-a-time; `O(P·W)` windows; no Parquet page/logical pruning; no spill | Vectorized morsels, chunk compaction, dynamic filters, segment-tree windows, radix sort, Parquet pruning, row-page spill | Targets DuckDB-class speed on 1M+ rows and cuts selective I/O 10–100× |
| **Streaming I/O** | Slurps compressed/UTF-16 streams; buffers Parquet/table output; JSON-only `--stream` | Pull streaming decompress/transcode, cursor-sliced parallel NDJSON, `O(row_group)` columnar output, universal `--stream` | Handles multi-GB pipes and streams in constant RAM at full core width |
| **Budgets & safety** | Per-worker memory caps that drop parallelism; input-scaled YAML limits | Dynamic TMM `BudgetPool` with skew fallback, cumulative YAML/XML/ZIP caps, iterative jq hardening, cut-bounded `~peg` | Keeps multi-core speed under `--max-memory` and closes exponential/stack DoS holes |
| **Numerics & types** | No native `Decimal`/temporal types; silent 0-row type mismatches | Narrow-backed `Decimal128` + `BigInt` + `Date32`/`Timestamp64` + checked arithmetic + exact rational hashing + loud mismatches | Fixes Parquet/JSON precision drift and silent empty-result traps |
| **Hot kernels** | Odin/LLVM 1-pass SIMD with no AVX-512 tier | Miri-checked unsafe pointer/concurrency core + cross-tier differential-tested `std::arch` SIMD (ARM64 NEON, x86-64 `.V2`/`.V3`/`.V4`) | Scales across x86-64 and ARM64 while keeping unsafe code verified |
| **Language & safety** | Pinned Odin dev build; manual lifetimes and refcounting | Stable Rust with arena-scoped values, injected host capabilities, and seeded DST | Stops UAF/lifetime bugs and catches storage/WAL corruption deterministically |
| **`bq` ergonomics** | Flat `include`, no recursion/closures, `==` forces facts, `group` cliffs | Namespaced `import`, bounded recursion/closures, structural/union types, streaming `group`, byte-preserving `bq update` | Makes `bq` a complete daily-driver language without `~jq` workarounds |
| **C ABI & ecosystem** | CLI-heavy; unversioned C ABI with no doc cursor or arena-less details | Rust crate, lightweight Python PyCapsule wheel (no `pyarrow` dep), versioned cursor + Arrow C ABI, Wasm SIMD | Makes zero-copy embedding practical across Rust, Python, C, and browsers |
| **Filestore & merge** | Full manifest rewrite per op; all-or-nothing 3-way merge fallback | VLog + group-commit WAL + lock-free snapshot `.brydb/`, guarded semistructured CST 3-way merge | Scales storage ops to `O(1)` and eliminates silent duplicate-key merge bugs |
| **Excel/ODS & XSD** | Raw XML patching; XSD fields inside `448 B` schema nodes | Streaming SheetReader + Arrow formula families + surgical OOXML writeback; tiered Blaze schema VM | Makes both fast, reliable, first-class features |
| **Diagnostics & CLI** | Basic `--explain`; thin errors; overloaded exit codes; stdin probing bugs | Cold two-pass spans, `--explain-analyze`, quarantine breakers, pipe-safe stdout/exit codes, PGO releases | Clear errors across CLI/libs and reliable pipe/ETL/agent workflows |

## Roadmap & Milestones

### Milestone 1 — Core Proof Points
- [ ] Validate and parse large JSON and NDJSON streams (including early-key `stop_early`, strict UTF-8/number checks, and cursor-sliced multi-core NDJSON) faster than `stury` on ARM64 and x86-64 (including 64 B AVX-512)
- [ ] Run filtered aggregations, high-cardinality `GROUP BY`, and sliding windows on multi-million-row CSV and Parquet at or above DuckDB speed using a push-based morsel vectorized engine (`StringView` + `Dict` + adaptive chunk compaction, `< 1–2 ms` small-file CLI latency)
- [ ] Perform byte-preserving edits on JSONC, YAML (anchors/merge/flow↔block), and XML (repeated-element virtual arrays + namespaces) through one shared contiguous lossless CST without corrupting formatting

### Milestone 2 — Querying & Analysis
- [ ] Query and reshape any supported format using `bq` by default (`.bq` scripts, namespaced `import`, bounded recursion/closures, structural/union types, streaming `group`, byte-preserving `bq update`)
- [ ] Run analytical `SQL` queries with joins (build-side dynamic filters, general decorrelation), CTEs, `O(P log P)` coalesced windows, radix `ORDER BY`, late materialization, dynamic TopK pushdown, exact `Decimal128`/date types, and loud type-mismatch diagnostics
- [ ] Run existing `jq 1.8.2` filters with full compatibility and CVE hardening (`--jq`, preserving `jq` `0–5` exit codes) and universal zero-DOM `--stream` / native `fromstream`
- [ ] Select and extract data with `JSONPath`, `XPath`, and `CSS` selectors
- [ ] Parse and query unstructured logs directly with cut-bounded typed `~peg` grammars from `bq`, `SQL`, or `jq`
- [ ] Mix query languages inline with `~lang{...}` embeds
- [ ] Process datasets larger than RAM without losing parallelism (dynamic TMM `BudgetPool` with skew fallback, serialization-free row-page disk spill, streaming decompress/transcode/columnar output)
- [ ] Inspect query plans, execution stats, and per-operator CPU/memory profiles with `--explain` and `--explain-analyze`

### Milestone 3 — Formats & Lossless Editing
- [ ] Read, write, and convert core data formats (JSON/JSONC/JSON5/NDJSON, CSV/TSV with multi-offset sniffing and explicit type/quarantine policy, Parquet with Page Index/Bloom/`ReadAt` range-reads, Arrow, CBOR, MessagePack) with non-draining stdin auto-detection and uniform multi-doc framing
- [ ] Read, write, and edit markup and config formats (XML with uncapped parallelism, HTML with streaming rewriter, YAML with cumulative expansion budgets, TOML 1.0/1.1, HCL, INI, Dotenv, `.properties`, Lua) with explicit `--facts-policy` and UTF-16/BOM/CRLF preservation
- [ ] Stream-read, edit, rewrite formulas, and recalculate cached values in Excel (`.xlsx`/`.xlsm`) and OpenDocument (`.ods`) workbooks with surgical OOXML writeback and `calcChain.xml` sanitization
- [ ] Compare, apply sub-quadratic patches, and perform guarded semistructured 3-way merges across formats (`diff`, `merge`)

### Milestone 4 — Native Format, Storage & Schemas
- [ ] Save, load, stream-write, and selectively query `.bry` binary files built on Vortex-compatible encodings and Parquet VARIANT auto-shredding with optional compressed lossless CST/trivia sections
- [ ] Create, stream-ingest, sync, edit, index, and fuzzy-search VLog/WAL/MVCC `.brydb/` filestores (`db`), verified with seeded Deterministic Simulation Testing
- [ ] Validate, infer, diff (structural `impact`), lint (`--portable`, unknown keywords), generate models (`Rust`, `TypeScript`, `Python`), and sample data with tiered bytecode JSON Schema, XSD 1.0/1.1, and SQL DDL
- [ ] Decode and encode typed Rust structs directly via zero-`syn` `#[derive(BaryteDecode, BaryteEncode)]` with zero runtime reflection

### Milestone 5 — CLI, Bindings & Parity Release
- [ ] Ship the PGO-built standalone `baryte` CLI (query, `edit`, `fmt`, `check`, `diff`, `merge`, `inspect`, `schema`, `db`, quarantine circuit breakers, clean pipe/exit codes, cancellable `--repl`, budget-bound `--follow`, tiered `--help`, completions, optional `--mcp` server mode)
- [ ] Ship the Rust library crate (`crates.io`) and `baryte-derive`
- [ ] Ship the free-threaded Python package (`bindings/python/`) with zero-copy Arrow PyCapsule interop (Polars, PyArrow, DuckDB, Pandas) and Pyodide wheel
- [ ] Ship the versioned cursor + Arrow C Data/Stream library (`bindings/c/`, `baryte.h`) and Wasm SIMD / WASI builds
- [ ] Pass full parity checks against `stury`, `jq 1.8.2`, and DuckDB across both small CLI and multi-GB analytical benchmarks

## License

MIT — see [LICENSE](LICENSE).
