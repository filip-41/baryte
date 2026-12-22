# baryte

A multi-format data engine, library, and CLI for querying, editing, validating, and converting structured data. Successor to [stury](https://github.com/filip-41/stury), rebuilt in Rust with hand-written assembly kernels and a native JIT compiler.

*Early development — not yet released.*

## Planned Features

- **Querying:** `bq` (Baryte Query, `.bq` scripts) as the default language, alongside pure `jq 1.8.2`, `SQL`, `JSONPath`, `XPath`, `CSS`, and `~peg` grammars, composable via `~lang{...}` embeds.
- **Formats:** JSON (JSONC, JSON5, NDJSON, JSON-seq), CSV/TSV/DSV, Parquet, Arrow, CBOR, MessagePack, XML, HTML, YAML, TOML, HCL, Excel/ODS workbooks, INI, Dotenv, `.properties`, and Lua tables.
- **Native storage:** `.bry` binary container format and `.brydb/` indexed multi-format filestore (`.bryt` reserved for a future text format).
- **Editing & diffing:** Byte-preserving surgical edits across text formats, formula-aware Excel/ODS editing, structural diff/patch, and 3-way merge.
- **Schemas & typed codecs:** JSON Schema, XSD 1.0/1.1, SQL DDL, and compile-time typed unmarshal/marshal.
- **Distribution:** One Rust library and one CLI binary, plus Python (`PyO3` + Arrow), C ABI, and WebAssembly targets.

## What It Improves Over `stury`

| Area | `stury` | `baryte` | Why |
|---|---|---|---|
| **Data model** | One tape format carrying tree, table, and sheet data | Separate tree tape, columnar batches, and edit CST | Removes cross-format conflicts and unlocks true columnar speed |
| **Query execution** | Separate AST interpreters per language + narrow fast paths | One shared IR with vectorized engine, JIT, and VM | Eliminates performance cliffs and unifies cross-language embeds |
| **Large analytics** | Row-at-a-time execution, in-memory only | Vectorized parallel chunks with disk spill | Closes the 1M+ row gap to DuckDB and prevents OOM |
| **Hot kernels** | Odin/LLVM SIMD with no AVX-512 tier | Hand-written ARM64 and x86-64 (up to AVX-512) kernels | Direct register/ISA control and fewer compiler workarounds |
| **Language & safety** | Pinned Odin dev build; manual lifetimes and refcounting | Stable Rust with arena-scoped query values | Stops recurring UAF/lifetime bugs and removes toolchain pinning |
| **Ecosystem** | Mostly CLI + hand-maintained C header | Native Rust crate, Python wheel (Arrow), auto C header | Makes library adoption practical outside the CLI |
| **Excel/ODS & XSD** | Raw XML patching; XSD fields inside core schema nodes | Real workbook/formula engine; XSD in shared schema IR | Turns both into reliable, first-class features |
| **Query inspection** | Basic `--explain` added late | Built-in `--explain`, `--explain-analyze`, `--dump-jit` | Makes plans, timings, and generated code transparent |

## Roadmap & Milestones

### Milestone 1 — Core Proof Points
- [ ] Validate and parse large JSON files faster than `stury` on both ARM64 and x86-64 (including AVX-512)
- [ ] Run filtered aggregations and window queries on multi-million-row CSV and Parquet at or above DuckDB speed
- [ ] Perform byte-preserving edits on YAML, INI, and XML through one shared lossless editor without corrupting formatting

### Milestone 2 — Querying & Analysis
- [ ] Query and reshape any supported format using `bq` by default (inline or via `.bq` files)
- [ ] Run analytical `SQL` queries with joins, CTEs, windows, and exact decimal/date types
- [ ] Run existing `jq 1.8.2` filters with full compatibility (`--jq`)
- [ ] Select and extract data with `JSONPath`, `XPath`, and `CSS` selectors
- [ ] Parse and query unstructured logs directly with `~peg` grammars
- [ ] Mix query languages inline with `~lang{...}` embeds
- [ ] Process datasets larger than RAM without running out of memory (disk spill + low-RSS streaming)
- [ ] Inspect query plans, execution stats, and JIT output with `--explain`, `--explain-analyze`, and `--dump-jit`

### Milestone 3 — Formats & Lossless Editing
- [ ] Read, write, and convert core data formats (JSON/JSONC/JSON5/NDJSON, CSV/TSV, Parquet, Arrow, CBOR, MessagePack)
- [ ] Read, write, and edit markup and config formats (XML, HTML, YAML, TOML, HCL, INI, Dotenv, `.properties`, Lua) while preserving comments and layout
- [ ] Read, edit, rewrite formulas, and recalculate cached values in Excel (`.xlsx`/`.xlsm`) and OpenDocument (`.ods`) workbooks
- [ ] Compare, patch, and 3-way merge structured files across formats (`diff`, `merge`)

### Milestone 4 — Native Format, Storage & Schemas
- [ ] Save, load, and selectively query `.bry` binary files with zero-copy columnar reads and lossless round-trips
- [ ] Create, sync, edit, index, and fuzzy-search multi-format `.brydb/` filestores (`db`)
- [ ] Validate, infer, diff, and generate sample data with JSON Schema, XSD 1.0/1.1, and SQL DDL
- [ ] Decode and encode typed Rust structs directly via `#[derive]` with no runtime reflection overhead

### Milestone 5 — CLI, Bindings & Parity Release
- [ ] Ship the standalone `baryte` CLI (query, `edit`, `fmt`, `check`, `diff`, `merge`, `inspect`, `schema`, `db`, `--repl`, `--follow`, shell completions)
- [ ] Ship the Rust library crate (`crates.io`)
- [ ] Ship the Python package (`bindings/python/`) with zero-copy Arrow interop (Polars, PyArrow, DuckDB, Pandas)
- [ ] Ship the C library (`baryte.h`) and WebAssembly builds
- [ ] Pass full parity checks against `stury`, `jq 1.8.2`, and DuckDB across both small CLI and multi-GB analytical benchmarks

## License

MIT — see [LICENSE](LICENSE).
