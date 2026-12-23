# baryte

A multi-format data engine, library, and CLI for querying, editing, validating, and converting structured data. Successor to [stury](https://github.com/filip-41/stury), rebuilt in Rust with SIMD/assembly kernels, a vectorized columnar engine, and compiled query execution.

*Early development — not yet released.*

## Planned Features

- **Querying:** `bq` (Baryte Query, `.bq` scripts, namespaced modules, recursion, closures, structural/union types) as the default language, alongside pure `jq 1.8.2`, `SQL`, `JSONPath`, `XPath`, `CSS`, and universal `~peg` grammars, composable via `~lang{...}` embeds.
- **Formats:** JSON (JSONC, JSON5, NDJSON, JSON-seq), CSV/TSV/DSV, Parquet (with Page Index, Bloom filters, logical-type pruning, and byte-range reads), Arrow, CBOR, MessagePack, XML, HTML (including streaming rewriter), YAML, TOML, HCL, Excel/ODS workbooks, INI, Dotenv, `.properties`, and Lua tables.
- **Streaming I/O:** End-to-end streaming decompression (including Brotli and single-member gzip writes), chunked UTF-16/UTF-32/CP1252 transcoding, unified zero-DOM `--stream` across all formats, streaming Parquet/Arrow/`.bry`/table output, and non-draining stdin auto-detection.
- **Native storage:** `.bry` binary container (Arrow-compatible columnar pages with optional ALP/FSST plus lossless tree/trivia sections) and `.brydb/` single-writer WAL/MVCC indexed filestore (`.bryt` reserved for a future text format).
- **Editing & diffing:** Byte-preserving surgical edits across text formats (including UTF-16/BOM/CRLF round-trips), formula-aware Excel/ODS editing, sub-quadratic patch application, and partial-structural 3-way merge.
- **Schemas & typed codecs:** JSON Schema, XSD 1.0/1.1, SQL DDL, portability/impact lints, compile-time `#[derive]` codecs, and multi-target `schema gen` (Rust, TypeScript, Python).
- **Distribution:** One core Rust library and CLI crate (plus thin `baryte-derive`, `bindings/c/`, and `bindings/python/` `PyO3`+Arrow wrappers) and WebAssembly targets.

## What It Improves Over `stury`

| Area | `stury` | `baryte` | Why |
|---|---|---|---|
| **Data model** | One tape carrying tree, table, and sheet data | Streaming reader + tree tape + Arrow `Utf8View` batches + edit CST | Removes cross-format conflicts and unlocks true columnar speed |
| **Query engine** | Separate AST interpreters + narrow fast paths | Layered IR (`plan`, shared `expr`/`nav`, `auto`) + vectorized & compiled execution | Eliminates performance cliffs and unifies cross-language embeds |
| **Large analytics** | Row-at-a-time; `O(P·W)` windows; no Parquet page/logical pruning; no spill | Vectorized chunks, segment-tree windows, radix sort, SIP, Parquet page/Bloom pruning, disk spill | Closes the 1M+ row gap to DuckDB and cuts selective I/O 10–100× |
| **Streaming I/O** | Slurps compressed/UTF-16 streams; buffers Parquet/table output; JSON-only `--stream` | Pull streaming decompress/transcode, `O(row_group)` columnar output, universal `--stream` | Handles multi-GB pipes and non-JSON streams in constant RAM |
| **Budgets & safety** | Per-worker memory caps that drop parallelism; input-scaled YAML limits | Global credit-leased `BudgetPool`, fixed bomb caps, uniform `CancelToken` | Keeps multi-core speed under `--max-memory` and closes DoS holes |
| **Numerics & types** | No native `Decimal`/temporal types; silent 0-row type mismatches | Exact `Decimal128` + `BigInt` + `Date32`/`Timestamp64` + canonical hashing + loud mismatches | Fixes Parquet/JSON precision drift and silent empty-result traps |
| **Hot kernels** | Odin/LLVM 1-pass SIMD with no AVX-512 tier | 64 B register-bitmask SIMD (`std::arch` + surgical ASM leaves, up to AVX-512) | Scales across 512-bit lanes on short tokens while keeping walkers safe |
| **Language & safety** | Pinned Odin dev build; manual lifetimes and refcounting | Stable Rust with arena-scoped values and injected host capabilities | Stops UAF/lifetime bugs and enables deterministic testing |
| **`bq` ergonomics** | Flat `include`, no recursion/closures, `==` forces facts, `group` cliffs | Namespaced `import`, bounded recursion/closures, structural types, streaming `group` | Makes `bq` a complete daily-driver language without `~jq` workarounds |
| **C ABI & ecosystem** | CLI-heavy; unversioned C ABI with no doc cursor or arena-less details | Rust crate, Python wheel (Arrow), versioned cursor C ABI + stack errors | Makes embedding practical across Rust, Python, and C |
| **Filestore & merge** | Full manifest rewrite per op; all-or-nothing 3-way merge fallback | Single-writer WAL + lock-free snapshot `.brydb/`, streaming ingest, partial merge | Scales storage ops to `O(1)` and keeps clean merges intact |
| **Excel/ODS & XSD** | Raw XML patching; XSD fields inside `448 B` schema nodes | Real workbook/formula engine; compact hot/cold schema IR | Turns both into reliable, first-class features |
| **Diagnostics & CLI** | Basic `--explain`; thin errors; overloaded exit codes; stdin probing bugs | Cold two-pass spans, `--explain-analyze`, quarantine breakers, clean exit codes | Clear errors across CLI/libs and reliable pipe/ETL workflows |

## Roadmap & Milestones

### Milestone 1 — Core Proof Points
- [ ] Validate and parse large JSON files (including early-key `stop_early` and strict UTF-8/number checks) faster than `stury` on ARM64 and x86-64 (including 64 B AVX-512 register-bitmask)
- [ ] Run filtered aggregations, high-cardinality `GROUP BY`, and sliding windows on multi-million-row CSV and Parquet at or above DuckDB speed (benchmarking vectorized-only vs. JIT/Cranelift options, with `< 1–2 ms` small-file CLI latency)
- [ ] Perform byte-preserving edits on YAML (anchors/merge/flow↔block), INI, and XML (repeated-element virtual arrays) through one shared lossless CST editor without corrupting formatting

### Milestone 2 — Querying & Analysis
- [ ] Query and reshape any supported format using `bq` by default (`.bq` scripts, namespaced `import`, bounded recursion/closures, structural/union types, streaming `group`)
- [ ] Run analytical `SQL` queries with joins (SIP pushdown, general decorrelation), CTEs, `O(P log P)` coalesced windows, radix `ORDER BY`, exact `Decimal128`/date types, and loud type-mismatch diagnostics
- [ ] Run existing `jq 1.8.2` filters with full compatibility (`--jq`, preserving `jq` `0–5` exit codes) and universal zero-DOM `--stream` / native `fromstream`
- [ ] Select and extract data with `JSONPath`, `XPath`, and `CSS` selectors
- [ ] Parse and query unstructured logs directly with typed `~peg` grammars from `bq`, `SQL`, or `jq`
- [ ] Mix query languages inline with `~lang{...}` embeds
- [ ] Process datasets larger than RAM without losing parallelism (global `BudgetPool`, disk spill, streaming decompress/transcode/columnar output)
- [ ] Inspect query plans, execution stats, and compiled output with `--explain` and `--explain-analyze`

### Milestone 3 — Formats & Lossless Editing
- [ ] Read, write, and convert core data formats (JSON/JSONC/JSON5/NDJSON, CSV/TSV with explicit type inference policy, Parquet with Page Index/Bloom/`ReadAt` range-reads, Arrow, CBOR, MessagePack) with non-draining stdin auto-detection and uniform multi-doc framing
- [ ] Read, write, and edit markup and config formats (XML with uncapped parallelism, HTML with streaming rewriter, YAML, TOML, HCL, INI, Dotenv, `.properties`, Lua) with explicit `--facts-policy` and UTF-16/BOM/CRLF preservation
- [ ] Read, edit, rewrite formulas, and recalculate cached values in Excel (`.xlsx`/`.xlsm`) and OpenDocument (`.ods`) workbooks
- [ ] Compare, apply sub-quadratic patches, and perform partial-structural 3-way merges across formats (`diff`, `merge`)

### Milestone 4 — Native Format, Storage & Schemas
- [ ] Save, load, stream-write, and selectively query `.bry` binary files with zero-copy Arrow-compatible columnar reads (optional ALP/FSST) and lossless round-trips
- [ ] Create, stream-ingest, sync, edit, index, and fuzzy-search WAL/MVCC `.brydb/` filestores (`db`)
- [ ] Validate, infer, diff, lint (`--portable`, `impact`, unknown keywords), generate models (`Rust`, `TypeScript`, `Python`), and sample data with JSON Schema, XSD 1.0/1.1, and SQL DDL
- [ ] Decode and encode typed Rust structs directly via `#[derive(BaryteDecode, BaryteEncode)]` with zero runtime reflection

### Milestone 5 — CLI, Bindings & Parity Release
- [ ] Ship the standalone `baryte` CLI (query, `edit`, `fmt`, `check`, `diff`, `merge`, `inspect`, `schema`, `db`, quarantine circuit breakers, clean exit codes, cancellable `--repl`, native-watcher `--follow` with streaming windows, tiered `--help`, completions)
- [ ] Ship the Rust library crate (`crates.io`) and `baryte-derive`
- [ ] Ship the Python package (`bindings/python/`) with zero-copy Arrow interop (Polars, PyArrow, DuckDB, Pandas)
- [ ] Ship the versioned, cursor-based C library (`bindings/c/`, `baryte.h`) and WebAssembly builds
- [ ] Pass full parity checks against `stury`, `jq 1.8.2`, and DuckDB across both small CLI and multi-GB analytical benchmarks

## License

MIT — see [LICENSE](LICENSE).
