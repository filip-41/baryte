# stury-rs

A multi-format data engine, library, and CLI for querying, editing, validating, and converting structured data. Rust rewrite of [stury](https://github.com/filip-41/stury) `0.x` with SIMD kernels, a push-based vectorized columnar engine, and lossless CST editing, destined to become `stury` 1.0 at parity.

*Early development — not yet released.*

## Features

- **Querying:** `sq` (Stury Query, `.sq` scripts, namespaced `import`, bounded recursion, closures, structural/union types, declarative `over (...)` windows, `rollup`/`cube`/`grouping_sets`, `right_join`/`full_join`, auto-streaming `inputs`) as the default language, alongside pure `jq 1.8.2`, `SQL` (with approximate `UltraLogLog`/`KLL` sketches and `SUMMARIZE`), `JSONPath`, `XPath`, `CSS`, and cut-bounded `~peg` grammars, composable via `~lang(expr){...}` embeds and heterogeneous cross-format joins.
- **Formats (23 format IDs across 20 format families enabled in default builds):** JSON (JSONC, JSON5, NDJSON, JSON-seq with parallel multi-core delimiter slicing), native `.sty` binary container, CSV/TSV/DSV, Parquet (with Page Index, Bloom filters, logical-type pruning, and byte-range reads), Arrow IPC, CBOR, MessagePack, XML, HTML (with streaming serializer), YAML, TOML, HCL, Excel/ODS workbooks, INI, Dotenv, `.properties`, and Lua tables — exposed via the unified `stury::*` public facade (`sniff`, `validate`, `convert`, `edit`, `diff`) and streaming writers.
- **Streaming I/O:** Pure-Rust chunked UTF-8/16/32 transcoding (`io::stream`), block compression codecs (`io::compress`: `zlib-rs`/`miniz_oxide`, `zstd`/`ruzstd`, LZ4/Snappy), zero-DOM JSON `--stream`, streaming Parquet/Arrow/tree/table output, and non-draining stdin auto-detection.
- **Editing & diffing:** Byte-preserving surgical edits across text formats via one contiguous CST and Retentive Lenses (including UTF-16/BOM/CRLF round-trips), streaming formula-aware Excel/ODS editing, primary-key columnar & cross-format semantic `diff`, and guarded semistructured 3-way `merge`.
- **Native storage (`.sty` & `.dbsty/`):** `.sty` (`STYF v1.0`) binary container built on Vortex-compatible encodings (ALP, BitPack, Dictionary, FSST, RunEnd, Frame-of-Reference) and Parquet VARIANT auto-shredding plus optional lossless CST/trivia sections, and `.dbsty/` single-writer VLog/WAL/MVCC indexed filestore (`stury db`) with Copy-on-Write B+Tree primary & secondary indexes, `.sidx` BM25F full-text & trigram search indexes, SQL pushdown, and seeded VOPR Deterministic Simulation Testing.
- **Schemas & typed codecs:** 3-tier schema engine (`ops::schema`, `stury check --schema`, `stury schema <infer|impact|migrate|codegen>`) supporting JSON Schema (Draft-04, Draft-07, Draft 2019-09, Draft 2020-12), W3C XSD 1.0 (with Counting Glushkov automata & UPA checking), SQL DDL, and `.sty` metadata — featuring zero-DOM Tier 1 streaming validation, columnar `VectorBatch` pushdown, 0%-FP refutational subsumption with witness verification, structural `impact` & phased `migrate` plans, 1-pass & 2-pass MDL inference, and multi-target codegen (Rust, TypeScript, Python, SQL DDL, JSON Schema 2020-12). Plus zero-`syn` `#[derive(SturyDecode, SturyEncode)]` (`crates/stury-derive`, feature `derive`) and opt-in zero-DOM `serde` bridge (feature `serde`, zero `serde` dependency in default builds).
- **Distribution:** One core Rust library and complete `stury` CLI binary (`default` enables all 23 format IDs across 20 format families, `.dbsty/`, schema engine, CST editing/diffing, and all query engines), modular `no_std + alloc` / WebAssembly (`wasm32-unknown-unknown` / WASI) feature slices (`fmt-json`, `fmt-sty`, `dbsty`, `schema-validate`, `schema`, `derive`, `serde`), and upcoming C ABI (`bindings/c/`) & free-threaded Python Arrow PyCapsule wheels (`bindings/python/`) in Milestone 5.

## Planned Architecture vs `stury` 0.x (Odin)

| Area | `stury` 0.x (Odin) | `stury-rs` (planned) | Why |
|---|---|---|---|
| **Data model** | One tape carrying tree, table, and sheet data | Streaming reader + tree tape (`TreeFacts`) + Arrow `StringView` batches + opt-in CST | Avoids cross-format conflicts and unlocks columnar speed |
| **Query engine** | Separate AST interpreters + narrow fast paths | Layered IR (`plan`, shared `expr`/`nav`, `auto`) + push-based morsel vectorized engine + iterative `JqVm` | Eliminates performance cliffs and unifies cross-language embeds without JIT compile drag |
| **Large analytics** | Row-at-a-time; `O(P·W)` windows; no Parquet page/logical pruning; no spill | Vectorized morsels, chunk compaction, dynamic filters, segment-tree windows, radix sort, Parquet pruning, row-page spill | Targets DuckDB-class speed on 1M+ rows and cuts selective I/O 10–100× |
| **Streaming I/O** | Slurps compressed/UTF-16 streams; buffers Parquet/table output; JSON-only `--stream` | Pull streaming decompress/transcode, cursor-sliced parallel NDJSON, `O(row_group)` columnar output, universal `--stream` | Handles multi-GB pipes and streams in constant RAM at full core width |
| **Budgets & safety** | Per-worker memory caps that drop parallelism; input-scaled YAML limits | Dynamic TMM `BudgetPool` with skew fallback, cumulative YAML/XML/ZIP caps, iterative jq hardening, cut-bounded `~peg` | Keeps multi-core speed under `--max-memory` and closes exponential/stack DoS holes |
| **Numerics & types** | No native `Decimal`/temporal types; silent 0-row type mismatches | Narrow-backed `Decimal128` + `BigInt` + `Date32`/`Timestamp64` + checked arithmetic + exact rational hashing + loud mismatches | Fixes Parquet/JSON precision drift and silent empty-result traps |
| **Hot kernels** | Odin/LLVM 1-pass SIMD with no AVX-512 tier | Miri-checked unsafe pointer/concurrency core + cross-tier differential-tested `std::arch` SIMD (ARM64 NEON, x86-64 `.V2`/`.V3`/`.V4`) | Scales across x86-64 and ARM64 while keeping unsafe code verified |
| **Language & safety** | Pinned Odin dev build; manual lifetimes and refcounting | Stable Rust with arena-scoped values, injected host capabilities, and seeded DST | Stops UAF/lifetime bugs and catches storage/WAL corruption deterministically |
| **`sq` ergonomics** | Flat `include`, no recursion/closures, `==` forces facts, `group` cliffs | Namespaced `import`, bounded recursion/closures, structural/union types, streaming `group`, byte-preserving `sq update` | Makes `sq` a complete daily-driver language without `~jq` workarounds |
| **C ABI & ecosystem** | CLI-heavy; unversioned C ABI with no doc cursor or arena-less details | Rust crate, lightweight Python PyCapsule wheel (no `pyarrow` dep), versioned cursor + Arrow C ABI, Wasm SIMD | Makes zero-copy embedding practical across Rust, Python, C, and browsers |
| **Filestore & merge** | Full manifest rewrite per op; all-or-nothing 3-way merge fallback | VLog + group-commit WAL + lock-free snapshot `.dbsty/`, guarded semistructured CST 3-way merge | Scales storage ops to `O(1)` and eliminates silent duplicate-key merge bugs |
| **Excel/ODS & XSD** | Raw XML patching; XSD fields inside `448 B` schema nodes | Streaming SheetReader + Arrow formula families + surgical OOXML writeback; tiered Blaze schema VM | Makes both fast, reliable, first-class features |
| **Diagnostics & CLI** | Basic `--explain`; thin errors; overloaded exit codes; stdin probing bugs | Cold two-pass spans, `--explain-analyze`, quarantine breakers, pipe-safe stdout/exit codes, PGO releases | Clear errors across CLI/libs and reliable pipe/ETL/agent workflows |

## Roadmap & Milestones

### Milestone 1 — Core Proof Points
- [x] Validate and parse large JSON (single-thread and multi-core single-document) and NDJSON / RFC 7464 / concatenated streams (including early-key `stop_early`, strict UTF-8/number checks, and cursor-sliced multi-core NDJSON) faster than `stury` 0.x
- [x] Run filtered aggregations, high-cardinality `GROUP BY`, and sliding windows on multi-million-row CSV and Parquet at or above DuckDB speed using a push-based morsel vectorized engine (`StringView` + `Dict` + adaptive chunk compaction, `< 1–2 ms` small-file CLI latency)
- [x] Perform byte-preserving edits on JSONC, YAML (anchors/merge/flow↔block), and XML (repeated-element virtual arrays + namespaces) through one shared contiguous lossless CST without corrupting formatting

### Milestone 2 — Querying & Analysis
- [x] Query and reshape any supported format using `sq` by default (`.sq` scripts, namespaced `import`, bounded recursion/closures, structural/union types, streaming `group`, byte-preserving `sq update`)
- [x] Run analytical `SQL` queries with joins (build-side dynamic filters, general decorrelation), CTEs, `O(P log P)` coalesced windows, radix `ORDER BY`, late materialization, dynamic TopK pushdown, exact `Decimal128`/date types, and loud type-mismatch diagnostics
- [x] Run existing `jq 1.8.2` filters with full compatibility and CVE hardening (`--jq`, preserving `jq` `0–5` exit codes) and zero-DOM JSON `--stream` / native `fromstream`
- [x] Select and extract data with `JSONPath`, `XPath`, and `CSS` selectors
- [x] Parse and query unstructured logs directly with cut-bounded typed `~peg` grammars from `SQL`, `jq`, or `sq`
- [x] Mix query languages inline with `~lang{...}` embeds
- [x] Process datasets larger than RAM without losing parallelism (dynamic TMM `BudgetPool` with skew fallback, serialization-free row-page disk spill, pure-Rust chunked UTF-8/16/32 transcode in `io::stream`, block codecs in `io::compress`, and streaming JSON & CSV output)
- [x] Inspect query plans, execution stats, and per-operator CPU/memory profiles with `--explain` and `--explain-analyze`

### Milestone 3 — Formats & Lossless Editing
- [x] Read, write, and convert core data formats (parallel JSON/JSONC/JSON5/NDJSON, parallel CSV/TSV with multi-offset sniffing and explicit type/quarantine policy, parallel Parquet with Page Index/Bloom/`ReadAt` range-reads, parallel Arrow IPC, CBOR, MessagePack) with non-draining stdin auto-detection and uniform multi-doc framing
- [x] Read, write, and edit markup and config formats (iterative XML, HTML with streaming serializer, YAML with cumulative expansion budgets, TOML 1.0/1.1, HCL, INI, Dotenv, `.properties`, Lua) with explicit `--facts-policy` and UTF-16/BOM/CRLF preservation
- [x] Stream-read, edit, rewrite formulas, and recalculate cached values in Excel (`.xlsx`/`.xlsm`) and OpenDocument (`.ods`) workbooks with surgical OOXML writeback and `calcChain.xml` sanitization
- [x] Compare, apply sub-quadratic patches, and perform guarded semistructured 3-way merges across formats (`diff`, `merge`)
- [x] Expose the unified `stury::*` public facade (`sniff`, `validate`, `convert`, `edit`, `diff`) and ship all 22 format IDs (19 format families), lossless editing, diff/merge, and query engines in the default `stury` CLI binary

### Milestone 4 — Native Format, Storage & Schemas
- [x] Save, load, stream-write, and selectively query `.sty` binary files built on Vortex-compatible encodings and Parquet VARIANT auto-shredding with optional compressed lossless CST/trivia sections
- [x] Create, stream-ingest, sync, edit, index (CoW B+Tree PK/secondary), and search (`.sidx` BM25F full-text & trigram SQL pushdown) VLog/WAL/MVCC `.dbsty/` filestores (`stury db`), verified with seeded VOPR Deterministic Simulation Testing
- [x] Validate, infer (1-pass & 2-pass MDL), check subsumption (0%-FP witness verification), analyze structural `impact`, plan phased `migrate` steps, and generate models (`Rust`, `TypeScript`, `Python`, `SQL DDL`, `JSON Schema 2020-12`) across JSON Schema (Draft-04/07/2019-09/2020-12), XSD 1.0, SQL DDL, and `.sty` metadata (`stury check --schema`, `stury schema`)
- [x] Decode and encode typed Rust structs directly via zero-`syn` `#[derive(SturyDecode, SturyEncode)]` (`crates/stury-derive`, feature `derive`) and opt-in zero-DOM `serde` bridge (feature `serde`) with zero runtime reflection

### Milestone 5 — Full Parity, Bindings, Docs & 1.0 Swap
- [x] Ship full CLI parity with `stury` 0.x and 1.0 UX in the PGO-built standalone `stury` binary (`walk`/globs/`.gitignore`, `stury.toml` config & policies, SARIF/JUnit/annotations/`--baseline`, `stury serve`, Windows manifest, XInclude, SIGINT cancellation, `--repl`, budget-bound `--follow`, quarantine circuit breakers, tiered `--help`, shell completions, optional `--mcp` server mode)
- [x] Ship the Rust library crate (`crates.io`) and `stury-derive`
- [x] Ship the free-threaded Python package (`bindings/python/`) with zero-copy Arrow PyCapsule interop (Polars, PyArrow, DuckDB, Pandas) and Pyodide wheel
- [x] Ship the versioned cursor + Arrow C Data/Stream library (`bindings/c/`, `stury.h`), Wasm SIMD / WASI builds, and the browser WASI `playground/`
- [x] Ship complete packaging, workflows (`Dockerfile`, `flake.nix`, `action.yml`, `.pre-commit-hooks.yaml`, release/publish/pages/fuzz/sanitizer CI), rewritten `docs/` (`cli.md`, `stury.1`, `capi.md`, `guide.md`, `docs/sq/`), and full `jq 1.8.2` / DuckDB / C99 / Python / WASI parity

### Milestone 6 — Reproducible Benchmark Harness & Peer Scorecard
- [x] Replace ad-hoc `lab/bench_*` crates with a tracked, reproducible `bench/` harness (`stury-bench` with instruction/cycle/RSS/wall counters, A/B verdicts, and deterministic `fixtures.toml`) covering every supported format and workflow
- [x] Run and publish full peer scorecards (`docs/benchmarks.md` + `bench-peer.yml`) against real external peers across every format and lane (`jq`, `jaq`, `yq`, `dasel`, `mlr`/`qsv`, DuckDB, Polars, PyArrow, `sonic-rs`, `serde_json`, `quick-xml`/`roxmltree`, `calamine`, `jsonschema`/`boon`, SQLite, `rg`, etc.) across CLI, library, lossless edit/diff, `.sty`/`.dbsty/`, schema, and C/Python Arrow PyCapsule lanes — beating every peer across all 69 measured cases

## License

MIT — see [LICENSE](LICENSE).
