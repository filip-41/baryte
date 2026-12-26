# Changelog

## 0.6.0 (2026-12-26)

Rewritten everything.

### What changed from 0.5.x to 0.6.0

- **Implementation language & library:** Complete rewrite from Odin to Rust (`edition = "2024"`, MSRV `1.89.0`, `#![no_std]` + `alloc` core). Odin packages (`stury:*`) are replaced by the Rust `stury` crate (`stury::*`, optional `derive` and zero-DOM `serde` features) with zero global mutable state and `#![forbid(unsafe_code)]` across core parsing, writing, editing, query, schema, and storage modules.
- **Native container & filestore:** `.bstury` is replaced by **`.sty`** (`STYF v1.0`, 64-byte-aligned columnar container with cascading encodings, Parquet VARIANT auto-shredding, zone maps, Split Block Bloom Filters, and optional lossless CST slabs). `stury db` now uses **`.dbsty/`** (ACID/MVCC VLog + WAL, 16 KiB CoW B+Tree indexes, and `.sidx` BM25F/trigram search) instead of `.stdb/`.
- **Execution engine & `sq`:** Push-based vectorized columnar execution with runtime-dispatched SIMD kernels (NEON, x86-64-v2/v3/v4, Wasm SIMD128, SWAR), 3-stage SQL optimizer with dynamic filters and disk spill, and expanded `sq` (namespaced `import` / `std/*`, arrow closures, bounded recursion, structural/union types, `over (...)` windows, `rollup`/`cube`/`grouping_sets`, `right_join`/`full_join`, and `doc update { ... }`).
- **C ABI & Python bindings:** `src/capi/stury.h` is replaced by `bindings/c/include/stury.h` (`STURY_ABI_VERSION == 1`, 52 symbols) adding `StuCursorV1`, panic/poison isolation (`STURY_ERR_PANIC`, `STURY_ERR_POISONED`), `stury_db_*`, and zero-copy Apache Arrow C Data/Stream interop. Added free-threaded native Python bindings (`bindings/python`) with zero-copy Arrow PyCapsule interop and pure-Rust Pyodide support.
- **CLI & formats:** Added `stury --mcp` (JSON-RPC 2.0 MCP server) while carrying forward all 20 format families, 7 query languages (`sq`, `jq 1.8.2`, `SQL`, `JSONPath`, `XPath`, `CSS`, `~peg`), lossless CST editing, 3-tier schema engine, `stury.toml`, CI reporters, and Wasm playground. Streaming HTML rewriting (`HtmlRewriter`) is deferred; HTML5 parsing and streaming serialization remain included.

## 0.5.1 (2026-12-22)

### Formats & Filestore (`stury db`)

- Added **`stury db`**, a directory-backed indexed multi-format filestore (`.stdb/`) storing documents from all supported formats as canonical `.bstury` blobs with optional Zstd raw-source sidecars (`--keep-raw`/`--no-keep-raw`) for byte-verbatim `jq`/`sq` surgical edits, documented with its full binary wire format in `docs/native.md`.
- Added file CRUD (`init`, `put`, `get`, `edit`, `rm`, `mv`, `ls`, `stat`, `compact`), incremental directory `sync` (with conflict guards and `-g`/`--glob` filtering) and `export --changed`, persistent incremental equality hash indexes (`index add|rm|ls`) accelerating cross-file SQL and `sq` joins in `db query`, and store-wide UTF-8 trigram fuzzy search (`db search`).
- Added native Java `.properties` (`properties` / `props` / `java-properties`, `STURY_FORMAT_PROPERTIES = 28`) and data-only Lua 5.4 config tables (`lua` / `lua5.4` / `lua-config`, `STURY_FORMAT_LUA = 29`) across parsing, validation, formatting, querying, `typed`, `model`, `.bstury`, C API, CLI, Wasm probes, and lossless editing.
- Added Arrow IPC `DictionaryBatch` reading and lossless `Decimal128`/`Decimal256` Arrow writing, lossless `u64` integer round-trips above `max(i64)` in XLSX/ODS, stdin auto-detection for INI and HCL, and strict YAML collection-key validation parity across `check`, `records`, and `build`.

### `sq`, `~peg` & SQL

- Added **`sq` `include "path"`** for reusable `def`, `shape`, `let`, and `source` libraries (sandboxed resolution with `-L`/`--library-path`, relative `source` path resolution inside included files, diamond deduplication, cycle detection, and `serve` support under `--allow-files` with cache invalidation).
- Improved `sq` aggregates (`sum`/`avg` preserve exact `i128`/BigInt precision; `min`/`max` follow total value order across arrays, streams, and grouped queries) and diagnostics with multi-file `line:col` spans and `^~~~` source snippets, `-f` file locations on runtime errors, unclosed `{` errors before non-EOF delimiters, `match` exhaustiveness warnings, undefined `sources.*` warnings, and clearer `def`-shadows-builtin messages.
- Improved inline `~peg` with `{scope: 'tree', rule: 'name'}` support, field-capture truncation warnings, `: expected ...` parse-failure details, faster negated-class matching, updated nginx and git-diff cookbook grammars, and default 10M step/retry safeguards across both matching and `search()` (overridable via `--max-steps`).
- Expanded SQL date and decimal support: `DATE`/`TIME`/`TIMESTAMP`/`TIMESTAMPTZ` typed literals, `INTERVAL` literals, `DATE_ADD`/`DATE_SUB`, date/timestamp arithmetic, timezone-aware civil `DATE_DIFF`, `%z` `±HHMM` consistency in `STRFTIME`, temporal comparisons on date-typed strings, `FILTER (WHERE ...)` with bare columns and `PIVOT`, exact decimal `SUM()`, `CAST(... AS DECIMAL(p[, s]))`, and zero-row output headers across CSV/TSV/DSV, `table`, `markdown`, and schema-less Parquet/Arrow.

### Editing, markup, schemas & `.bstury`

- Switched `edit --diff` to unified diffs with full frontmatter context; inferred sibling quotes/indent/alignment on JSON5, YAML, and TOML insertions; preserved blank-line-fenced header comments on delete in JSONC/JSON5 and INI; narrowed TOML `--reflow` with disjoint foreign-section/key reorders; relaxed safe YAML alias crossings and flow-collection comments; and preserved numeric/named XML entities in edited text nodes.
- Added CSS `:checked`, `:disabled`, and `:contains(...)`; added `stury check --warn` for non-fatal HTML5 parse warnings (default `check` stays strict); enabled internal `<!DOCTYPE ... [...]>` validation in plain `stury check file.xml`; refined XSD sequence wording and attribute namespace qualification; fixed `--xpath-ns` hints, compile-time unbound `~xpath` checks, `--to xml` repeated-root hints, XML/HTML `diff --emit-patch` attribute refusal, `--path-out xpath`/`css`, and `--where` provenance across `--xinclude`.
- Raised `schema sample` default depth from `4` to `8` (cap `32`) with `--depth <N>`, preferred domain-level non-null violations in `schema sample --invalid`, and fixed `false` tuple entries in `check --filter`.
- Added demand-driven `.bstury` scanning (column/row pruning and tree subtree skipping) and updated `docs/native.md` to match the wire format.

### CLI, C API & reliability

- Added `stury help formats`, expanded `help jq` and `help sq`, split `check --help` examples, unified unknown-format error lists, auto-detected piped CSV, improved `--records` on JSON/YAML arrays (including `stury --sq 'check { ... }' --records` and `--quarantine` pass-through), detected macro-enabled `.xlsm` workbooks in `inspect`, and widened `check --canonical-jcs` trailing-whitespace hints (including `--report`).
- Updated pretty-output amplification guards to emit 0 bytes to stdout when a single value or document exceeds the cap, added `sq` support to `stury serve`, tightened the C API `(NULL, 0)` contract (SQL empty input requires `STURY_FORMAT_UNKNOWN`), added zero-copy **Arrow C Data & Stream Interface** export/import (`ArrowSchema`, `ArrowArray`, `ArrowArrayStream`, including `Utf8View` / `BinaryView`), incremental **`stury_partial_*`** chunked streaming with optional schema validation, **`stury_store_*`** filestore handles (in-memory and custom VFS callbacks), and refreshed `docs/capi.md` with release layout and linking details.
- Fixed ownership, cancellation, thread-pool synchronization, 3-way `merge` (multi-doc YAML, unkeyed array move/container conflicts, `--facts`, `--dups refuse`), `.properties` space-separator escaping, JSONC `--reflow` trailing comments, HTML streaming whitespace-only text nodes, CLI `--follow FILE` and `-o`/`--quarantine` validation, browser playground WASI directory support, third-party license notices, and cross-format round-trip edge cases across YAML, MsgPack, ODS, HTML, XML, Arrow, and Parquet.
- Accelerated Parquet reading and writing with zero-copy selective footer parsing, zero-copy `validate`, reusable page decode scratch, single-run definition-level shortcuts, SIMD bit-unpacking, vectorized `DELTA_BINARY_PACKED` and `BYTE_STREAM_SPLIT` decoding, direct numeric predicate pushdown, single-pass UTF-8 plain byte-array decoding, and faster Snappy compression and decompression.

## 0.5.0 (2026-12-18)

### `sq` (Stury Query) & inline `~peg` grammars

- Added **`sq` (Stury Query)** (`stury --sq`, `stury edit --sq`, `stury check --sq`, `.sq` files via `-f`, and `~sq{...}` cross-language embedding inside `jq` and SQL): a statically checked expression language with `for`/`group`/`join`/`match`, snapshot lossless `update { ... }` blocks (`set`, `drop`, `rename`, `insert`, `move`, `append`, `prepend`, `merge`), `shape` and declarative `check { ... }` (`assert`/`warn`) rules with source provenance, universal pattern search (`~p{}`, `~r//`, `~g//`), and direct format fact access (`.@comment*`, `.&attr`, `.@tag`).
- Added inline **`~peg{ ... }`** / **`~peg#{ ... }#`** Parsing Expression Grammars inside `sq` for parsing custom configs, diffs, and multi-line logs into typed values with `%skip`, typed coercions (`:int`, `:float`, `:bool`, `:null`, `:str`), backtracking, and `loc()` line/column provenance.

### Native `.bstury` binary container

- Added **`.bstury`**, a canonical lossless binary container format across CLI (`fmt`, `check`, `edit`, `diff`, `inspect`, queries, and stdin magic sniffing), Odin (`stury:lib/core/bstury`, `stury:stury`), and C API (`STURY_FORMAT_BSTURY`).
- Supports adaptive tree and columnar tabular streams, optional per-stream Zstandard compression (`--compress zstd`), hardware-accelerated CRC-32C checksums, an O(1) multi-document directory, zero-copy borrow loading, resource bounds, and full cross-format metadata/provenance round-trips.

### C API (`libstury`) consolidation & `sq` parity (breaking pre-1.0)

- Consolidated per-language query APIs (`stury_jq_*`, `stury_sql_*`, `stury_jsonpath_*`, `stury_xpath_*`) into unified `stury_query_compile` / `stury_query_eval` / `stury_query_free` with `STURY_QUERY_JQ`, `STURY_QUERY_JSONPATH`, `STURY_QUERY_SQL`, `STURY_QUERY_XPATH`, and new **`STURY_QUERY_SQ`** (including `STURY_EVAL_WHERE` provenance and `opts->resolve` external source loading).
- Added **`stury_overlay_apply_sq`** for lossless `sq` `update { ... }` overlays alongside `stury_overlay_apply_jq`.
- Unified `_ex` and HTML insertion variants (`stury_build`, `stury_write`, `stury_overlay_commit`, `stury_schema_compile`, `stury_schema_check`, `stury_html_*_insert`), and removed `stury_convert` (use `stury_build` + `stury_write`), `stury_abi_version`, `stury_doc_page_json`, and typed overlay setters (use `stury_overlay_set_json`).

### Engine, performance, playground & fixes

- Shared the query planner across languages, reworked the `host` worker pool, deduplicated engine, format, and CLI internals, and renamed `edit --edit-docs` to `--doc-where`.
- Optimized Zstandard, Parquet, regex, CSV, binary formats, and SQL execution, and fixed edge cases across markup, binary, config, CSV, YAML, streaming, XSD, and schema compatibility.
- Rebuilt `README.md` with a refreshed colorized hero demo, and added `sq`, `~peg`, and `.bstury` walkthroughs to the browser playground.

## 0.4.5 (2026-12-15)

### Breaking & behavior changes

- Removed `--permissive` in SQL (and unused `strict_from` SQL option); use `--null-missing-columns` with `--sql` for missing columns, while unknown `FROM`/`JOIN` tables always error.
- Same-format YAML `fmt` now refuses rewrites that would drop comments, tags, anchors, or aliases (use `edit` or an explicit `--to` target instead), and plain-JSON to XML conversion refuses lossy mixed content unless `--xml-mixed allow` is passed.
- Output writers now refuse duplicate XML attribute names (`@x` or attribute facts), reject non-string `@template_syntax` fact writes, and reject `--dups all` in `check --filter`.
- `--stream-errors` now exits `5` when error events were emitted without any valid stream event (empty input and streams with valid events still exit `0`).
- Multi-document `diff --emit-patch` now emits one RFC 6902 patch array per line applied positionally by `edit --patch` (exit `2` on document-count mismatch).
- `schema_compile_ddl_with_meta` no longer repeats `primary_key` inside `Table_Meta.unique_columns`, and `diff --compat` keeps the provable direction when adding or removing SQL DDL key groups.

### CLI & interactive workflows

- Added `-o`/`--output`, generic `inspect` across all supported formats, and `stury config schema` / `stury config init`.
- Added colorized `diff`/`--diff`, `diff --ignore-path`, and terminal-width-aware colorized `table`/`markdown` output.
- Expanded `--repl` with raw-mode line editing, history, `:mode`, `:raw`, `:compact`, `:history`, `:save`, `:more`, `:explain`, and `:analyze`.
- Matured `stury serve` with `--stdio`, compiled `key` handles, SQL variables, `inspect`/`diff`/`edit` operations, and cached parsed documents alongside `doc_cache` stats.
- Added `--each` and piped stdin streaming for `--sql` and `--jsonpath`, atomic multi-file `fmt -i`/`edit -i` rewrites, and `--xinclude` refusal under `edit`.

### Formats, canonical JSON & lossless edits

- Added strict RFC 8785 Canonical JSON output (`--to json:jcs`) and strict validation (`stury check --canonical-jcs`).
- Expanded XLSX/XLSM/ODS support with native dates/times/durations, hidden sheets/rows/columns (`--skip-hidden-*`), `--header-row`, `--table`, `--range`, `--defined-name`, `--out-sheet`, `--fill-merged`, `path#Sheet` selectors, surgical `edit` (row deletes, new columns, `--overwrite-formulas`, `--all-sheets`), formula/comment/link round-trips, value-only drop warnings, and `--xlsx-*` formatting flags.
- Preserved Parquet `key_value_metadata` across reads, conversions, and `inspect`, and added bounded-memory streaming `fmt --to parquet|arrow`.
- Added RFC 6902 `move` generation in `diff --emit-patch`/`serve`, faster large-array diffs, and sibling-inferred indentation in `fmt --range` and `edit`.
- Fixed XML `@xmlns:*` prefix binding, whole-document HTML `<!DOCTYPE html>` and `@attr` round-trips, JSONC `//` comment handling on reorders, `--records` handling, and lossless edit edge cases across YAML, TOML, INI, dotenv, HCL, XML, and HTML.

### Query engine, C API & hardening

- Improved SQL correlated subqueries, `WHERE` pushdown, join execution, `ORDER BY ... LIMIT`, `UNNEST` ordinality, and native jq joins (`hash_join`, `left_join`, `semi_join`, `anti_join`).
- Added HashDoS-resistant keyed hashing, output amplification limits in queries/`--repl`/`serve`, streaming piped `--sample`, `--schema-ref` budget diagnostics, and a `--with-attrs` buffer growth fix.
- Expanded `libstury` (`stury_write_ex`, `stury_overlay_commit_ex`, `stury_overlay_apply_jq`, `stury_diff`, `stury_sql_eval_ex`, `stury_jq_eval_ex`, `STURY_FACT_*` constants, and `STURY_API` / `.def` exports).
- Accelerated Parquet/Arrow SQL `GROUP BY` aggregation, parallel XML validation, JSON Schema comparisons, binary size, and CLI startup.

## 0.4.4 (2026-12-11)

- Added native `dotenv`, `ini`, and `hcl` formats across parsing, validation, formatting, querying, and lossless editing.
- Added `--repl`, multi-target `--follow`, `--explain-analyze`, bounded stdin content probing, standalone `--stream-errors`, Windows named pipes in `serve`, `--with-attrs` query support, and `stury fmt --range`.
- Added `--where` and `--path-out` across all five query languages (`jq`, `--jsonpath`, `--sql`, `--xpath`, `--css`), built-in `$DOCINDEX`/`$FILEINDEX`/`$FILENAME` variables, and `date(...)`.
- Added Markdown YAML/TOML frontmatter lossless edits, `.@comment*` and `.@style` edit parity across config formats, YAML `--edit-anchors`, multi-document edit guards (`--edit-docs`), and cleaner diff/YAML flags (`--from yaml:merge`, `diff --emit-patch`).
- Added directory-wide `$id`/`$anchor` `--schema-ref` resolution, `anyOf`/`oneOf` `best_match` errors, `--no-format`, and faster parallel JSON5 scanning.

## 0.4.3 (2026-12-09)

- Added Zstd and Snappy Parquet page compression, Arrow IPC Zstd compression, and compressed Parquet/Arrow output defaults with DuckDB-compatible statistics.
- Added bounded-memory streaming stdin for `check` and `fmt`, pipelined parallel NDJSON execution, and faster JSON/NDJSON filtering.

## 0.4.2 (2026-12-09)

- Improved lossless YAML sequence reorders/deletions, cross-format key renames, multi-document YAML patching, and TOML table insertions.
- Added SQL `PERCENT_RANK()`, `CUME_DIST()`, `INTERSECT`, and `EXCEPT`, and fixed `uniqueItems` schema checks and jq pre-1000/negative year formatting.
- Improved `--redact`, `--report`, `--no-ignore`, and `serve` duplicate-field validation.

## 0.4.1 (2026-12-08)

- Added W3C XPath 1.0 (`--xpath`), `pup`-style CSS display specifiers (`--css`), SQL window functions/`PIVOT`/`UNPIVOT`/`DESCRIBE`/`SUMMARIZE`/subqueries/`WITH RECURSIVE`, and `stury inspect`.
- Added streaming HTML rewriting, XInclude 1.0 (`--xinclude`), nested Parquet writing, native Zstandard compression, Bzip2/XZ decompression, non-UTF-8 input transcoding, and output compression.
- Added static Linux `musl` binaries, `musllinux` PyPI wheels, `.deb`/`.rpm`/`.apk` packages, multi-arch container images, Nix flake, and `mise`/`asdf` integration.

## 0.4.0 (2026-12-07)

- Added Apache Arrow IPC, Apache Parquet, Excel (`.xlsx`), OpenDocument (`.ods`), YAML 1.1 (`--yaml-schema 1.1`), transparent `.zst`/`.gz` decompression, and streaming HTML parsing.
- Added stateless SQL queries (`--sql`) with cross-language embeds (`~jq`, `~jsonpath`, `~css`), XML Schema / DTD validation (`check`, `schema`, `diff`), and jq window/delta builtins.
- Added `stury.toml` config, `stury serve --socket`, `--sample`/`--seed`, `--non-finite`, `--no-file-refs`, shell completions, CI reports (`github`, `sarif`, `gitlab`, `junit`), GitHub Action, pre-commit hooks, WebAssembly CLI/playground, and `stury_sql_*` C API.

## 0.3.0 (2026-12-02)

- Unified all formats on a concrete flat tape architecture (`stury:lib/core/tape`), `stury:stury` facade, `stury:engine` registry, resource budgets, exact big integers, and freestanding `wasm32`.
- Added MessagePack (`msgpack`), plain DSV (`plain`), RFC 9535 `--jsonpath`, `--sql`/`ddl` schema compilation, `stury:render` (`--to table`/`markdown`), `diff --shape`/`--patch`/`--merge-patch`/`--key`, and versioned model migrations.
- Added the `libstury` C99/C11/C++11 ABI (`capi/stury.h`), `--with` multi-source joins, `--where`, `--redact`, and `--plan-out`/`--plan-file`.

## 0.2.1 (2026-11-18)

- Added Windows amd64 builds (with file mapping), PyPI wheels, and Homebrew tap distribution with manpage installation.

## 0.2.0 (2026-11-18)

- Added TOML 1.0/1.1, YAML 1.2, XML 1.0, HTML5, CBOR, and JSON5 support with cross-format fact preservation (`--attributes`, `.@*`, `.&*`), `model`/`schema`/`diff`/`css`/`regex` packages, `schema` subcommands, `edit`, `fmt`, and `check --schema`/`--filter`.

## 0.1.1 (2026-11-05)

- Rebuilt the library and CLI on a unified multi-format core (`stury:dsv`, `core`, `records`, `host.Pool`), adding `--explain`, `--follow`, `--from json5`, and `--stream`.

## 0.0.3 (2026-10-26)

- Added `stury fmt` (`--check`, `--in-place`), unified `--from`/`--to`, streaming CSV records, and capability-checked writers.

## 0.0.2 (2026-10-24)

- Added CSV and TSV support, shared `core` types, `--to csv`, and `--grow-header`.

## 0.0.1 (2026-10-22)

- Initial release featuring RFC 8259 JSON, JSONC, NDJSON, RFC 7464 sequences, Oniguruma regexes, thread-pool parallelism, and jq 1.8.2 compatibility.
