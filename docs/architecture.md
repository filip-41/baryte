# Architecture

`stury` 1.0 is a layered, `#![no_std]` + `alloc` Rust data engine, library, and CLI with zero global mutable state in library layers. Concurrency (`Executor`), I/O (`ReadAt`, `ByteRead`, `ByteWrite`, `StoreVfs`, `SpillIo`), clocks (`Clock`), random seeds (`Rng`), and cooperative cancellation (`CancelToken`) are passed explicitly through `stury::host`.

## Module DAG

The core crate (`src/`) enforces a strict 12-layer acyclic dependency graph verified on every build by [`tests/it/layers.rs`](../tests/it/layers.rs):

```text
   CLI (`src/cli`, `src/main.rs`) · C ABI (`bindings/c`) · Python (`bindings/python`)
                                      │
                  Public Facade (`src/api.rs`, `src/lib.rs`)
                                      │
          ┌───────────────────────────┴───────────────────────────┐
   Operations (`src/ops/*`)                             Typed Codecs
   (edit, diff, query, schema, store)         (`crates/stury-derive`, `src/serde_bridge.rs`)
          │
          ├───────────────────────────┬───────────────────────────┐
   Query Languages (`src/lang/*`)  Execution Engine (`src/engine/*`)  Formats (`src/formats/*`)
   (sq, jq, sql, jsonpath,         (push morsel pipeline, hash        (23 FormatIds / 20 families,
    xpath, css, peg)                agg/join, window, sort, JqVm)      single `dispatch` gateway)
          │                           │                           │
          └──────────────┬────────────┘                           │
              Unified IR (`src/ir/*`)                        I/O (`src/io/*`)
              (plan, expr, nav, auto, bytecode)              (stream, compress, zip, checksum)
                         │                                        │
                         └───────────────────┬────────────────────┘
                                    Data Model (`src/model/*`)
                       (TreeTape, TreeFacts, CstTree, VectorBatch, StringView, Variant)
                                             │
                       ┌─────────────────────┴─────────────────────┐
               SIMD Kernels (`src/kern/*`)                Host Capabilities (`src/host/*`)
               (NEON, x86-64 v2/v3/v4, Wasm128, Portable) (Executor, CancelToken, ReadAt, StoreVfs)
```

### Layer Rules Enforced by CI

`tests/it/layers.rs` parses every `.rs` file in `src/` and rejects:

- Any upward or cross-layer import violating the bottom-up DAG (`kern`, `host` -> `model` -> `io` -> `formats` / `ir` -> `engine` / `lang` -> `ops` -> `api` -> `cli`).
- Sibling format imports under `src/formats/*` (only `formats::dispatch` and `yaml -> json` flow fast-path may cross format boundaries).
- Ambient OS access (`std::fs`, `std::net`, `std::env`, `std::process`, `std::thread`, `std::os`, `std::time`, `std::io::{stdin,stdout,stderr}`, `println!`, `eprintln!`) outside `host`, `cli`, and `main.rs`.
- Mutable package-level or thread-local state (`static mut`, `thread_local!`, `OnceLock`, `LazyLock`, `Mutex`, `RwLock`, `Atomic*`, `RefCell`, `UnsafeCell`) anywhere in library modules (`src/lib.rs` and layers 1–11).
- Downward Cargo feature gates (`cfg(feature = "cli")` or `cfg(feature = "ops-*")` inside lower layers).

## Layer Breakdown

### 1. SIMD Kernels (`src/kern`)

Runtime-dispatched, cross-tier differential-tested byte primitives (`IsaTier`):

- **`Arm64Neon`**: 64-bit ARM NEON.
- **`X86V2`**: x86-64-v2 baseline (`SSSE3`, `SSE4.1`, `SSE4.2`, `POPCNT`).
- **`X86V3`**: x86-64-v3 (`AVX2`, `BMI1`, `BMI2`, `LZCNT`, `PCLMULQDQ`).
- **`X86V4`**: x86-64-v4 (`AVX-512 F/CD/BW/VL/DQ/VBMI`, `VPCLMULQDQ`).
- **`WasmSimd128`**: WebAssembly 128-bit SIMD (`+simd128`).
- **`Portable`**: Scalar / 6-shift SWAR baseline available on every little-endian target.

Provides structural JSON scanning and parallel delimiter slicing (`kern::json`), CSV structural scanning (`kern::csv`), UTF-8 validation (`kern::utf8`), hardware/table CRC32C (`kern::crc32c`), and fast JSON string escaping (`kern::write`).

### 2. Host Capabilities (`src/host`)

Defines capability traits with zero ambient runtime:

- **Execution & cancellation:** `Executor` (`InlineExecutor`, `ThreadPoolExecutor` where `parallelism()` counts the calling thread), `CancelToken` (`NeverCancel`, `AtomicCancelToken`).
- **I/O & storage:** `ByteRead`, `ByteWrite`, `ReadAt`, `WriteAt`, `SliceReadAt`, `OwnedReadAt`, `SpillIo` (`MemSpillIo`, `TempSpillIo`), `StoreVfs` / `StoreFile` / `StoreLock` (`OsStoreVfs` under `std`).
- **Time & determinism:** `Clock` (`NoopClock`, `MonotonicClock`, `SystemClock`) and `Rng` (`SplitMix64`).

### 3. Data Model (`src/model`)

Four specialized representations instead of forcing every workload onto one structure:

- **Streaming & tree tape (`model::tape`, `model::sink`, `model::facts`):** Zero-allocation `DemandSink` walk protocol (supporting `SkipSubtree`, `SkipRestOfContainer`, and `Abort`), contiguous `TreeTape` (`Node`, `NodeKind`), and sparse `TreeFacts` overlay for format-native semantic facts (comments, YAML tags/anchors/aliases, XML attributes/namespaces/PI/CDATA/DOCTYPE, CBOR tags, MessagePack extensions, HCL templates, styles).
- **Lossless CST (`model::cst`, feature `cst`):** Shared contiguous `CstTree` with `SourceBuf` (UTF-8, UTF-8 BOM, UTF-16 LE/BE, CRLF preservation), `TriviaPiece` attachments, and retentive edit primitives.
- **Columnar vectors (`model::columnar`, feature `__columnar`):** Arrow-compatible `VectorBatch` / `OwnedBatch` with `ColumnVector`, `ValidityBitmap`, 16-byte `StringView` (inline <= 12 bytes, outline buffer references), dictionary encoding, `LogicalType` (`Decimal128`, `Date32`, `Timestamp64`, `Variant`, `Struct`, `List`), Parquet `Variant` v1 framing, and sketches (`UltraLogLog`, `FlatKll`, `DdSketch`, `Sbbf256`).
- **Static capability matrix (`model::format`):** `FormatId` (23 variants), `FormatCaps`, `CapFlags`, `Duplicates`, and `RecordFraming`.

### 4. Streaming I/O (`src/io`)

Pure-Rust chunked UTF-8/UTF-16/UTF-32 transcoding (`io::stream`), block compression codecs (`io::compress`: gzip/zlib via `zlib-rs`/`miniz_oxide`, zstd via `zstd`/`ruzstd`, raw LZ4, Snappy), ZIP archive reader/writer (`io::zip`), deterministic ordered fan-in (`io::ordered`), and Castagnoli CRC32C / XXH64 checksums (`io::checksum`).

### 5. Formats (`src/formats`)

23 `FormatId` values across 20 format families behind one gateway (`formats::dispatch`) and a non-draining sniffer (`formats::detect`):

| Family | `FormatId` variants | Feature | Capabilities |
| --- | --- | --- | --- |
| JSON | `Json`, `Jsonc`, `Json5`, `Ndjson`, `Rfc7464` | `fmt-json` | Parallel scan, streaming, CST (`Json`/`Jsonc`/`Json5`), tabular (`Ndjson`) |
| CSV / TSV | `Csv`, `Tsv` | `fmt-csv` | Parallel scan, multi-offset sniffer, tabular batches |
| Apache Parquet | `Parquet` | `fmt-parquet` | Parallel `ReadAt`, Page Index, Bloom filters, VARIANT v1 |
| Apache Arrow IPC | `ArrowIpc` | `fmt-arrow` | Parallel `ReadAt`, file & stream IPC, zero-copy C Data/Stream |
| Native `.sty` | `Sty` | `fmt-sty` | `STYF v1.0` Vortex-compatible cascades, VARIANT shredding, CST slab |
| Spreadsheets | `Xlsx`, `Ods` | `fmt-sheet` | Streaming sheet reader, formula engine, surgical writeback |
| YAML | `Yaml` | `fmt-yaml` | YAML 1.2 multi-doc, anchors/aliases, CST, expansion budgets |
| XML | `Xml` | `fmt-xml` | Iterative XML 1.0/1.1, namespaces, CST, virtual arrays |
| HTML5 | `Html` | `fmt-html` | HTML5 tokenizer & tree builder, streaming serializer |
| TOML | `Toml` | `fmt-config` | TOML 1.0/1.1, native temporals, CST |
| HCL | `Hcl` | `fmt-config` | HCL2 blocks/attributes/templates, CST |
| INI | `Ini` | `fmt-config` | Sections, key-value, CST |
| Dotenv | `Dotenv` | `fmt-config` | `.env` with optional expansion, CST |
| Properties | `Properties` | `fmt-config` | Java `.properties`, CST |
| Lua | `Lua` | `fmt-config` | Lua data tables, CST |
| CBOR | `Cbor` | `fmt-binary` | RFC 8949 streaming multi-doc, tags, raw numerics |
| MessagePack | `MsgPack` | `fmt-binary` | Streaming multi-doc, ext types, timestamps |

*(The 20 families correspond to the 17 rows above with CSV/TSV, XLSX/ODS, and JSON/NDJSON/RFC7464/JSONC/JSON5 grouped into 23 `FormatId` discriminants.)*

### 6. Unified IR & Query Languages (`src/ir`, `src/lang`, `src/engine`)

- **`src/ir`:** Shared relational `PlanArena`, `Expr`, navigation `NavPlan`, `PegProgram`, and `JqProgram` bytecode.
- **`src/lang`:** Frontends for `sq` (Stury Query), `jq` (jq 1.8.2 compatible), `sql`, `jsonpath`, `xpath`, `css`, and cut-bounded `~peg` grammars.
- **`src/engine`:**
  - **Vectorized push morsel engine (`engine::pipeline`):** 3-stage multi-dialect optimizer (`engine::opt`, including decorrelation and AEGraph rewrites), `HashAggregate` (with `ROLLUP`/`CUBE`/`GROUPING SETS` and spill), `HashJoin` / `MergeJoin` (with dynamic build-side filters and spill), coalesced `O(P log P)` segment-tree `Window` operators, radix `Sort` and dynamic `TopK`, and dynamic `BudgetPool` with row-page disk spill (`engine::row_store`, `engine::spill`).
  - **Iterative `JqVm` (`engine::vm`):** Shared bytecode VM executing both `jq` and dynamic `sq` expressions without Rust stack recursion, bounded by `max_steps`, `max_call_depth`, and `max_mem_bytes`.
  - **Navigation & automata (`engine::nav`, `engine::auto`):** Unified JSONPath/XPath/CSS evaluator, I-Regexp / DFA regex cache, and cut-bounded `~peg` engine.

### 7. Operations (`src/ops`)

- **`ops::edit`:** Unified `EditSession` over `CstTree`, plus fast surgical JSON path updates (`ops::edit::fast_json`) and post-commit verification.
- **`ops::diff`:** Structural tape diff, primary-key columnar diff, RFC 6902 patch application, and guarded 3-way CST merge.
- **`ops::query`:** `QueryEngine`, `TableSource` adapters for every tabular/tree format, `UnionTableSource`, cross-language `~lang{...}` embed registry, `sq` execution/check/update wiring, and zero-DOM JSON `--stream` / `fromstream`.
- **`ops::schema`:** 3-tier schema validator, 0%-FP bounded-DNF subsumption, structural `impact` & phased `migrate` planner, 1/2-pass MDL `infer`, and 5-target `codegen` (see [Schema Conformance](schema-conformance.md)).
- **`ops::store`:** Embedded `.dbsty/` ACID/MVCC directory database with VLog, group-commit WAL, CoW B+Tree primary & secondary indexes, `.sidx` BM25F/trigram search indexes, and SQL pushdown (see [Native Formats & Storage](native.md)).

### 8. Facade, Typed Codecs & Bindings

- **Public facade (`src/api.rs`, `src/lib.rs`):** `stury::sniff`, `validate`, `format`, `convert`, `edit`, `diff`, `diff_formats`, `patch`, `merge`, and unified `stury::Error`.
- **Typed Rust codecs (`crates/stury-derive`, `src/serde_bridge.rs`):** Zero-`syn` `#[derive(SturyDecode, SturyEncode)]` (feature `derive`) over `JsonCursor`, plus an opt-in zero-DOM `serde` bridge (feature `serde`; zero `serde` dependency in default builds).
- **C99/C11 ABI (`bindings/c`):** `libstury_c` (`cdylib`/`staticlib`/`rlib`) exposing 52 versioned symbols and zero-copy Apache Arrow C Data & C Stream interfaces (see [C API Reference](capi.md)).
- **Python bindings (`bindings/python`):** Free-threaded Python extension with zero-copy Arrow PyCapsule interop (Polars, PyArrow, DuckDB, Pandas).

## Feature Matrix (`no_std + alloc` & WebAssembly)

Disable default features (`default-features = false`) for `no_std + alloc` and `wasm32-unknown-unknown` builds, then select only the features needed:

| Feature | Enables | `no_std` | `wasm32` |
| --- | --- | :---: | :---: |
| `std` | OS I/O (`OsStoreVfs`, `FileReadAt`), `ThreadPoolExecutor`, `SystemClock` | No | WASI |
| `cli` | `stury` binary (`lexopt` + all formats, query, schema, `dbsty`) | No | WASI |
| `cst` | Lossless `CstTree`, `ops::edit`, `ops::diff`, `merge`, `patch` | Yes | Yes |
| `fmt-json` | JSON, JSONC, JSON5, NDJSON, RFC 7464, `SturyDecode`/`SturyEncode` traits | Yes | Yes |
| `fmt-csv` | CSV / TSV streaming & parallel scanners + sniffer | Yes | Yes |
| `fmt-parquet` | Apache Parquet reader/writer + Page Index + Bloom + VARIANT | Yes | Yes |
| `fmt-arrow` | Apache Arrow IPC file & stream reader/writer | Yes | Yes |
| `fmt-sty` | Native `.sty` (`STYF v1.0`) container reader/writer | Yes | Yes |
| `dbsty` | Embedded `.dbsty/` ACID/MVCC database (implies `fmt-sty`) | Yes | Yes |
| `fmt-sheet` | Excel (`.xlsx`/`.xlsm`) and OpenDocument (`.ods`) | Yes | Yes |
| `fmt-yaml`, `fmt-xml`, `fmt-html`, `fmt-config` | YAML, XML, HTML5, TOML/HCL/INI/Dotenv/Properties/Lua (imply `cst`) | Yes | Yes |
| `fmt-binary` | CBOR (RFC 8949) and MessagePack | Yes | Yes |
| `query-nav`, `query-peg`, `query-core` | JSONPath/XPath/CSS, `~peg`, and full `sq`/`jq`/`SQL` engine | Yes | Yes |
| `schema-validate`, `schema-tools`, `schema` | 3-tier validator, subsumption/impact/migrate/infer/codegen | Yes | Yes |
| `io-gzip`, `io-zstd`, `io-zstd-c` | Pure-Rust gzip/zstd (`miniz_oxide`/`ruzstd`); `zlib-rs`/`zstd` on non-Wasm | Yes (`io-zstd-c` needs `std`) | Pure-Rust |
| `derive` | Zero-`syn` `#[derive(SturyDecode, SturyEncode)]` proc macros | Yes | Yes |
| `serde` | Opt-in zero-DOM `serde_bridge` | Yes | Yes |

## See Also

- [Rust Library Guide](guide.md)
- [C API Reference](capi.md)
- [Native Formats & Storage (`.sty` & `.dbsty/`)](native.md)
- [Schema Engine & Conformance](schema-conformance.md)
- [Stury Query (`sq`) Reference](sq/README.md)
