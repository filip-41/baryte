<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="playground/header.png">
    <source media="(prefers-color-scheme: light)" srcset="playground/header-light.png">
    <img alt="stury" src="playground/header-light.png" height="60">
  </picture>
</h1>

[![CI](https://github.com/filip-41/stury-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/filip-41/stury-rs/actions/workflows/ci.yml)
[![Benchmarks](https://github.com/filip-41/stury-rs/actions/workflows/bench-peer.yml/badge.svg)](https://github.com/filip-41/stury-rs/actions/workflows/bench-peer.yml)
[![Release](https://img.shields.io/github/v/release/filip-41/stury-rs)](https://github.com/filip-41/stury-rs/releases)
[![Playground](https://img.shields.io/badge/playground-try%20in%20browser-3a56d4)](https://filip-41.github.io/stury/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**One fast native CLI and library for all your structured data.**
Query, losslessly edit, validate, diff, merge, and convert JSON, YAML, TOML, XML, HTML, CSV, Parquet, Arrow, Excel, and more — using [`sq`](docs/sq/README.md), `jq`, SQL, JSONPath, XPath, CSS, or inline `~peg` grammars, mixed in a single query.

Try it in the [browser playground](https://filip-41.github.io/stury/) (the real CLI compiled to WebAssembly, running locally in your tab). Sample inputs below live in [playground/files](playground/files).

<details>
<summary>Quick tour: validate YAML against a schema, fix it losslessly keeping comments, and join it with CSV in SQL</summary>

```console
$ cat services.yaml
# production services
services:
  - name: api
    team: core
    replicas: 3
  - name: web          # behind the CDN
    team: core
    replicas: 2
  - name: worker
    team: data
    replicas: "4"      # scaled by hand
$ cat owners.csv
team,owner
core,ada
data,grace
$ cat service.schema.json
{"properties": {"services": {"items": {"properties": {"replicas": {"type": "integer"}}}}}}
$ stury check --schema service.schema.json services.yaml
services.yaml:11:15: error: type: expected integer (at /services/2/replicas)
$ stury edit --jq '.services[].replicas |= tonumber' services.yaml > fixed.yaml
$ diff -U 1 services.yaml fixed.yaml
--- services.yaml
+++ fixed.yaml
@@ -10,2 +10,2 @@
     team: data
-    replicas: "4"      # scaled by hand
+    replicas: 4      # scaled by hand
$ stury --sql --to table "SELECT o.owner, COUNT(*) AS services, SUM(s.replicas) AS replicas
    FROM ~jq('.services[]') AS s JOIN 'owners.csv' AS o ON o.team = s.team
    GROUP BY o.owner ORDER BY replicas DESC" fixed.yaml
owner  services  replicas
-----  --------  --------
ada           2         5
grace         1         4
```

</details>

## At a glance

| Capability | Summary | Jump to |
| --- | --- | --- |
| **20 format families (23 IDs) + `.sty`** | JSON/JSONC/JSON5/NDJSON/JSON-seq, YAML, TOML, HCL, INI, dotenv, `.properties`, Lua, XML, HTML, CSV/TSV, CBOR, MessagePack, Arrow IPC, Parquet, XLSX/ODS, and `.sty` | [Formats](#formats) |
| **7 composable query grammars** | [`sq`](docs/sq/README.md) by default alongside `jq 1.8.2`, SQL (joins, windows, `SUMMARIZE`), JSONPath, XPath, CSS, and cut-bounded `~peg` grammars — mixable via `~lang{...}` embeds | [Query & mix](#query-across-formats-and-mix-languages-in-one-query) |
| **Lossless editing & 3-way merge** | Contiguous CST splices only changed bytes — comments, indentation, key order, UTF-16/BOM/CRLF, and untouched Excel/ODS formulas stay intact; structural 3-way `stury merge` | [Edit & merge](#edit-configs-and-spreadsheets-without-wrecking-formatting) |
| **3-tier schemas, diff & CI** | JSON Schema (Draft-04 to 2020-12), W3C XSD 1.0, SQL DDL, `.sty` metadata, 0%-FP subsumption, `impact`/`migrate`/`infer`/`codegen`, `stury.toml`, baselines, and SARIF/JUnit | [CI & schemas](#catch-bad-configs-and-breaking-schema-changes-in-ci) |
| **Streams, `.dbsty/` & scale** | Vectorized morsel engine with spill, quarantine circuit breakers, `--repl`, `--follow`, `stury serve`, `--mcp`, and ACID MVCC/B+Tree/BM25F `stury db` filestores | [Logs, streams & db](#triage-broken-logs-stream-and-store-at-scale) |
| **Embeddable everywhere** | Safe `no_std + alloc` Rust crate (`#[derive(SturyDecode, SturyEncode)]`, opt-in `serde`), free-threaded Python Arrow PyCapsule wheel, versioned C99/C++11 ABI, and Wasm SIMD / WASI | [Library, Python, C & Wasm](#library-python-c-abi-and-webassembly) |

## Install

Prebuilt binaries for macOS, Linux (glibc and static `musl`), and Windows:

```sh
brew install filip-41/tap/stury     # macOS and Linux (includes man page)
cargo install stury                 # Rust CLI from source
uv pip install stury                # Python library (zero-copy Arrow PyCapsule, no pyarrow dep)
```

Containers (`docker run --rm -i ghcr.io/filip-41/stury`), Nix (`nix run github:filip-41/stury`), C library archives (`libstury` + `stury.h`), GitHub Action ([action.yml](action.yml)), and pre-commit hooks ([.pre-commit-hooks.yaml](.pre-commit-hooks.yaml)) are also supported. See [docs/install.md](docs/install.md) for all install options.

By default, `stury` runs [`sq`](docs/sq/README.md) across every format (pass `--jq` for `jq 1.8.2` mode with strict RFC 8259 JSON parsing and exact 64-bit integers).

---

## Use cases

### Query across formats and mix languages in one query

Reach for the query language that fits the data — [`sq`](docs/sq/README.md) (pipes, `import`, closures, structural types, `over (...)` windows, `rollup`/`cube`/`grouping_sets`, joins), `jq 1.8.2`, analytical SQL (hash/range joins, CTEs, coalesced windows, `UltraLogLog`/`KLL` sketches, `SUMMARIZE`), RFC 9535 JSONPath, W3C XPath 1.0, or CSS selectors — or mix them inline with `~jq(...)`, `~sql(...)`, `~jsonpath(...)`, `~xpath(...)`, `~css(...)`, `~sq{...}`, and cut-bounded `~peg{...}` grammars.

<details>
<summary>Examples: SQL over CSV, CSS selectors on HTML, <code>sq</code> with YAML comments, and inline <code>~peg</code></summary>

Aggregate CSV with SQL, extract HTML attributes with CSS selectors, or query YAML alongside inline comments in [`sq`](docs/sq/README.md):

```console
$ stury --sql --to table "SELECT country, SUM(population) AS pop FROM input GROUP BY country ORDER BY pop DESC" cities.csv
country  pop
-------  ------
NO       995000
SE       984000
$ stury --css 'a.story attr{href}' page.html
"/a"
"/b"
$ stury -c 'for s in input.services where s.team == "core" { yield { s.name, replicas: s.replicas } }' services.yaml
{"name":"api","replicas":3}
{"name":"web","replicas":2}
```

Parse unstructured logs directly into typed columnar records with `~peg`:

```console
$ stury --peg 'line <- { ip: [0-9.]+, " ", method: [A-Z]+, " ", status: [0-9]+ :int }' access.log
```

</details>

### Edit configs and spreadsheets without wrecking formatting

Update values in JSONC, JSON5, YAML, TOML, XML, HCL, INI, dotenv, `.properties`, or Lua while preserving every untouched byte — comments, indentation, key order, quote styles, BOM, and CRLF stay intact. On `.xlsx`/`.xlsm` and `.ods` spreadsheets, surgical edits keep untouched formulas and styles intact and sanitize `calcChain.xml`. `stury merge` performs syntax- and key-aware 3-way merges across formats.

<details>
<summary>Examples: lossless TOML update, RFC 6902 patch, and 3-way <code>stury merge</code></summary>

```console
$ stury edit 'set input.server.port = 9090; insert tls = true after input.server.port' server.toml
[server]
host = "a.example" # primary
port = 9090
tls = true
started = 2026-11-12T09:00:00Z
$ stury diff --emit-patch old.json new.json | stury patch - old.json
$ stury merge --key id --strategy strict base.yaml ours.yaml theirs.yaml
```

Pass `-i` for atomic in-place writes, `--diff` to preview unified diffs, `--verify` to run the post-commit CST verifier, or `--check` in CI.

</details>

### Catch bad configs and breaking schema changes in CI

Validate any format against JSON Schema (Draft-04, Draft-07, Draft 2019-09, Draft 2020-12), W3C XSD 1.0 (Counting Glushkov automata + UPA), SQL `CREATE TABLE` DDL, `.sty` metadata, or declarative `sq` rules — and analyze schema evolution before breaking changes land.

<details>
<summary>Examples: declarative <code>sq</code> rules, schema impact/migrate/codegen, <code>stury.toml</code>, and SARIF</summary>

```console
$ stury check --sq '
    assert on input.server.port: input.server.port < 1024 else "privileged port expected"
    warn on input.server.host: not ends_with(input.server.host, ".example") else "placeholder host"
  ' server.toml
$ stury schema impact v1.schema.json v2.schema.json
$ stury schema migrate v1.schema.json v2.schema.json
$ stury schema infer data.ndjson
$ stury schema codegen --target rust user.schema.json
```

Walk whole repositories with `.gitignore`/`.sturyignore` + globs, enforce root-jailed `stury.toml` policies (`stury config show|validate|schema`), track drift with `--baseline` / `--update-baseline`, and emit `--report sarif|junit|github|gitlab|json` (or wire in [action.yml](action.yml) and [.pre-commit-hooks.yaml](.pre-commit-hooks.yaml)):

```toml
# stury.toml
[check]
baseline = ".stury-baseline.json"
report = "sarif"

[[rules]]
files = ["deploy/*.yaml"]
schema = "schemas/deploy.schema.json"
```

</details>

### Convert formats and pack `.sty` containers

Convert across text, markup, binary, and columnar formats while preserving comments, tags, attributes, namespaces, and temporal/decimal types wherever supported (`--facts-policy preserve|drop|strict|warn`) — or store data in native [`.sty`](docs/native.md) (`STYF v1.0`) with Vortex-compatible encodings (ALP, BitPack, Dictionary, FSST, RunEnd, FoR), Parquet VARIANT auto-shredding, zone-map/SBBF stripe pruning, and optional lossless CST/trivia sections.

<details>
<summary>Examples: TOML to YAML, CSV to Parquet, and <code>.sty</code> + <code>inspect</code></summary>

```console
$ stury --to yaml '.' server.toml
$ stury --from csv --to parquet '.' cities.csv > cities.parquet
$ stury --to sty '.' events.ndjson > events.sty
$ stury inspect events.sty
```

</details>

### Triage broken logs, stream, and store at scale

Keep ETL pipelines running past malformed records with `--quarantine`, `--skip-bad`, `--max-bad-rows`, and `--max-bad-ratio` circuit breakers; scale multi-record and multi-file workloads across CPU cores automatically with bounded `--max-memory` spill and transparent `.gz`/`.zst`/`.lz4` streaming decompression.

<details>
<summary>Examples: quarantine breakers, <code>--explain-analyze</code>, <code>--repl</code>, <code>--follow</code>, <code>serve</code>, <code>--mcp</code>, and <code>stury db</code></summary>

```console
$ stury --skip-bad --quarantine bad.ndjson --max-bad-ratio 0.05 --jq '.id' events.ndjson
$ stury --explain-analyze --sql "SELECT region, SUM(amount) FROM input GROUP BY region" sales.parquet
$ stury --repl data.json                       # interactive cancellable REPL (:lang, :to, :load, :schema)
$ stury --follow --jq 'select(.level == "ERR")' app.ndjson
$ stury serve --socket /tmp/stury.sock         # warm RPC daemon (or --stdio)
$ stury --mcp                                  # JSON-RPC 2.0 MCP server over stdio
$ stury db init store.dbsty && stury db import store.dbsty events events.parquet
$ stury db index create store.dbsty events idx_msg --search --cols message
$ stury --sql "SELECT id FROM events WHERE search(message, 'timeout')" store.dbsty
```

</details>

---

## Formats

All 20 format families (23 format IDs) support strict validation, parsing, writing, inspection, and cross-format conversion. Output-only renderers: `--to table` and `--to raw`.

<details>
<summary>Full format matrix (20 format families / 23 format IDs)</summary>

| Format family | `--from` / `--to` IDs | Lossless CST Edit | Columnar / Parallel |
| --- | --- | --- | --- |
| JSON | `json`, `jsonc`, `json5`, `ndjson`, `json-seq` | Lossless (JSON/JSONC/JSON5) | Parallel single-doc & cursor-sliced NDJSON |
| Native `.sty` | `sty` | Optional compressed CST slab | Vortex encodings + VARIANT auto-shred + stripe pruning |
| DSV | `csv`, `tsv` | Rewrite | Multi-offset sniffing + parallel morsel scan |
| Parquet | `parquet` | Rewrite | Page Index, Bloom filters, `ReadAt` range-reads, parallel RowGroups |
| Arrow IPC | `arrow`, `arrow:stream` | Rewrite | Zero-copy `StringView` + `arrow.parquet.variant` + parallel batches |
| YAML | `yaml` (1.2) | Lossless (anchors/aliases/merge/flow↔block) | Cumulative expansion budgets + multi-doc stream |
| TOML | `toml` (1.1), `toml:1.0` | Lossless | Native temporal types |
| HCL | `hcl` | Lossless | Full block/attribute/template support |
| XML | `xml` (1.0) | Lossless (namespaces + repeated elements) | Iterative stack-safe + sandboxed `--xinclude` |
| HTML | `html` (HTML5) | Streaming serializer | Tree + CSS/XPath query |
| Spreadsheets | `xlsx`, `ods` | Surgical OOXML/ODS writeback + formula recalc | Streaming `SheetReader` + Arrow formula families |
| CBOR | `cbor` | Rewrite | Deterministic writer, semantic tags, multi-doc |
| MessagePack | `msgpack` | Rewrite | Ext/timestamp support, multi-doc |
| INI / Dotenv / Properties / Lua | `ini`, `dotenv`, `properties`, `lua` | Lossless | `--expand-env` for dotenv |

</details>

---

## Performance

`stury` avoids work your command does not need: validation allocates no DOM, selective queries prune Parquet RowGroups / `.sty` stripes / JSON keys before materializing, vectorized morsel pipelines process 2,048-row `StringView` + dictionary batches across cores, and `stury edit` copies untouched byte ranges verbatim.

Measured highlights from the tracked 69-case [`bench/`](bench/README.md) peer suite (`Apple M5 Max`, `aarch64`, 100% output parity verified per case — **0 external peer losses across all 19 CLI cases and 50 library cases**):

### CLI Highlights (`stury-bench cli`, fresh process per run)

| Workload | `stury` | Peer tools | Speedup |
| --- | ---: | --- | --- |
| JSON filter & count (`logs.json`) | **3.17 ms** | `jaq` 13.75 ms · `jq` 18.86 ms · `yq` 47.92 ms | **4.3×–15.1×** |
| NDJSON filter & sum (20k rows) | **3.24 ms** | `jaq -n` 20.91 ms · `jq -n` 29.94 ms · `duckdb` 38.47 ms · `mlr` 81.40 ms | **6.5×–25.1×** |
| CSV `GROUP BY` sum (50k rows) | **3.99 ms** | `mlr` 33.16 ms · `duckdb` 42.28 ms | **8.3×–10.6×** |
| Parquet `GROUP BY` / Join / Window (50k rows) | **2.38–5.06 ms** | `duckdb` 19.88–22.07 ms | **4.4×–8.4×** |
| YAML query (`yq`) / TOML validate (`taplo`) | **3.45 / 1.91 ms** | `yq` 14.48 ms · `taplo` 19.11 ms | **4.2× / 10.0×** |
| XML XPath / HTML CSS | **2.39 / 3.38 ms** | `xmllint` 5.13 ms · `xmlstarlet` 6.16 ms · `htmlq` 14.02 ms | **2.2×–4.2×** |
| Regex 5xx log filter (35k lines) | **2.39 ms** (`1.39 GB/s`) | `rg` (`ripgrep 15.2.0`) 3.19 ms | **1.34×** |
| Lossless edit (YAML / JSON) | **2.13 / 1.49 ms** | `yq` 10.69 ms · `jq` 3.53 ms | **5.0× / 2.4×** |
| Embedded DB SQL sum (5k rows) | **2.01 ms** | `sqlite3` 3.41 ms | **1.69×** |

### Library Highlights (`stury-bench lib`, in-process with hardware instruction counters)

| Workload | `stury` | Peer crates / engines | Speedup |
| --- | ---: | --- | --- |
| JSON validate (`twitter`, `citm`, `canada`) | **7.11–10.98 GB/s** | `serde_json` 2.37–2.55 GB/s · `sonic-rs` 1.81–2.74 GB/s | **2.8×–6.1×** |
| JSON DOM build (`logs`, `twitter`, `citm`, `canada`) | **3.62–8.77 GB/s** | `sonic-rs` 1.97–3.55 GB/s · `serde_json` 0.33–1.00 GB/s | **1.5×–11.5×** |
| Typed struct decode (`#[derive(SturyDecode)]`) | **1.30 ms** (`1.13 GB/s`) | `sonic-rs` 1.69 ms · `serde_json` 2.38 ms | **1.30× / 1.83×** |
| CSV / TSV 50k scan (1-col projection) | **1.01 ms** (`3.60 GB/s`) | `csv` crate 3.30 / 3.23 ms | **3.2×–3.3×** |
| Arrow IPC / Parquet 50k read | **299 µs (`13.68 GB/s`) / 1.13 ms** | `arrow-ipc` 311 µs · `parquet-rs` 2.79 ms | **1.04× / 2.47×** |
| `.sty` selective predicate prune (50k rows) | **43.3 µs** | `parquet-rs` (`ProjectionMask` + stats) 463.5 µs | **10.7×** |
| TOML / XML / YAML / CBOR / MsgPack | **166 µs – 2.12 ms** | `toml` 15.8× · `roxmltree` 2.9× · `saphyr` 1.3× · `ciborium` 6.2× · `rmp-serde` 6.4× | **1.3×–15.8×** |
| Excel XLSX / ODS 4,000-row read | **1.56 / 3.89 ms** | `calamine` 7.31 / 7.24 ms | **4.67× / 1.86×** |
| `~peg` log extraction / JSON Schema Tier 1 & 2 | **2.78 / 0.95 / 1.06 ms** | `regex` 7.99 ms · `jsonschema` 1.67–1.79 ms · `boon` 2.64–2.96 ms | **1.68×–2.87×** |
| `.dbsty/` batch insert / point lookup / SQL / BM25F | **2.27 ms / 473 µs / 50.3 µs / 30.1 µs** | `sqlite3-wal` 3.30 ms / 802 µs / 92.8 µs · `sqlite3-fts5` 80.1 µs | **1.46×–2.66×** |

Full 69-case tables, instruction counts, RSS, and reproduction commands live in [docs/benchmarks.md](docs/benchmarks.md). Multi-platform peer benchmarks (`linux-x86_64`, `linux-aarch64`, `macos-aarch64`, `windows-x86_64`) run via [bench-peer.yml](.github/workflows/bench-peer.yml).

**Verification:** Core Rust is `#![forbid(unsafe_code)]` (except isolated audited SIMD kernels & FFI crates) and gated in CI across Linux, Windows, MSRV `1.89.0`, 14 WebAssembly/WASI targets (`wasmtime`), AddressSanitizer, ThreadSanitizer, 22 Miri shards (Stacked Borrows + Tree Borrows with `-Zmiri-strict-provenance`), 24 libFuzzer targets, seeded VOPR Deterministic Simulation Testing for `.dbsty/`, and differential conformance suites against `jq 1.8.2`, DuckDB, and the JSON-Schema-Test-Suite.

---

## Library, Python, C ABI, and WebAssembly

All public handles (`QueryEngine`, `EditSession`, `CstTree`, `SchemaDoc`, `DbEngine`, `ReadTx`, `WriteTx`, `OptimisticTx`, `Error`) are `'static + Send + Sync` with zero mutable global state. Modular Cargo feature flags (`fmt-json`, `fmt-sty`, `dbsty`, `schema-validate`, `schema`, `derive`, `serde`, etc.) support `no_std + alloc` and freestanding `wasm32-unknown-unknown`.

<details>
<summary><b>Rust (<code>stury</code> + zero-<code>syn</code> <code>#[derive(SturyDecode, SturyEncode)]</code>)</b></summary>

```rust
use stury::{validate, FormatId, SturyDecode, SturyEncode};
use stury::formats::json::from_json_slice;

#[derive(SturyDecode, SturyEncode)]
struct Service {
    name: String,
    replicas: i64,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let raw = br#"{"name":"api","replicas":3}"#;
    validate(raw, FormatId::Json)?;                     // streaming, zero DOM
    let mut svc: Service = from_json_slice(raw)?;       // single-pass typed decode
    svc.replicas += 1;
    println!("{}", String::from_utf8(svc.to_json_vec())?);
    Ok(())
}
```

See [docs/guide.md](docs/guide.md) for cross-format `convert`/`edit`/`diff`, `QueryEngine`, `SchemaDoc`, `.dbsty/`, and opt-in `serde` bridge.

</details>

<details>
<summary><b>Python (free-threaded PyO3 + zero-copy Arrow PyCapsule, zero <code>pyarrow</code> dep)</b></summary>

```python
import stury
import polars as pl
import duckdb

# Zero-copy Arrow PyCapsule stream directly into Polars, DuckDB, PyArrow, or Pandas:
stream = stury.query_arrow(b"a,b\n1,10\n2,20\n", "SELECT a, b * 2 AS b2 FROM input", format="csv")
df = pl.from_arrow(stream)

# Lossless CST editing (comments & formatting preserved):
with stury.open_edit(b"[server]\nport = 8080 # default\n", format="toml") as ed:
    ed.set("/server/port", 9090)
    updated = ed.commit()
```

</details>

<details>
<summary><b>C99 / C++11 (<code>bindings/c/include/stury.h</code>) and WebAssembly</b></summary>

`bindings/c/` exposes a versioned C99/C11/C++11 ABI (`STURY_ABI_VERSION == 1`, 52 symbols) with unified panic-catching `ffi_guard!`, opaque versioned cursor (`StuCursorV1`), lossless CST edit, schema, `.dbsty/` (`stury_db_try_begin_write`), and zero-copy Apache Arrow C Data (`ArrowSchema`/`ArrowArray`) and C Stream (`ArrowArrayStream`) interfaces ([docs/capi.md](docs/capi.md)):

```sh
cargo build -p stury-c --release
cc -std=c99 -Ibindings/c/include main.c target/release/libstury_c.a -lpthread -ldl -lm -o demo
```

Core and format slices compile cleanly to freestanding `wasm32-unknown-unknown` with `+simd128` (`make wasm`), and `playground/` ships the full CLI compiled to `wasm32-wasip1` running locally in the browser.

</details>

---

## Differences from jq 1.8.2

When invoked with `--jq`, `stury` tracks jq 1.8.2 answers, messages, and exit codes (`0`–`5`):

<details>
<summary>Summary of intentional differences</summary>

- **Strict RFC 8259 JSON by default:** leading zeros (`01`), `NaN`/`Infinity`, lone UTF-16 surrogates, and invalid UTF-8 fail. Pass `--from jsonc` for comments/trailing commas or `--from json5` for JSON5 1.0.0.
- **Exact 64-bit integers and native `Decimal128`:** integers above `2^53` stay exact; SQL/Parquet/Arrow decimals preserve fixed-point precision.
- **Native byte strings** from CBOR, MessagePack, and Arrow print as base64 (or `--binary-format hex`) in JSON.
- **Hardened iterative VM:** linear-time regex (no ReDoS), explicit `--max-depth`/`--max-steps`/`--max-memory` caps, and zero recursive stack overflows.

</details>

---

## Documentation

| Page | Covers |
| --- | --- |
| [docs/install.md](docs/install.md) | Package managers, containers, Nix, GitHub Action, pre-commit, shell completions |
| [docs/cli.md](docs/cli.md) | All 16 subcommands, 129 flags, formats, `stury.toml`, CI reporters, `repl`, `follow`, `serve`, `--mcp` |
| [docs/stury.1](docs/stury.1) | Unix manual page (`man ./docs/stury.1`) |
| [docs/sq/README.md](docs/sq/README.md) | `sq` language guide, expressions, joins/windows, `shape`/`check`, `update`, and all 170 builtins |
| [docs/native.md](docs/native.md) | Native `.sty` (`STYF v1.0`) container and `.dbsty/` ACID MVCC/B+Tree/BM25F filestore spec |
| [docs/schema-conformance.md](docs/schema-conformance.md) | 3-tier schema engine (JSON Schema, XSD 1.0, SQL DDL, subsumption, `impact`/`migrate`/`infer`/`codegen`) |
| [docs/guide.md](docs/guide.md) | Rust library APIs, `#[derive(SturyDecode, SturyEncode)]`, feature slices, and `no_std` |
| [docs/capi.md](docs/capi.md) | `stury-c` C99/C++11 ABI (`STURY_ABI_VERSION == 1`) and zero-copy Arrow C Data/Stream |
| [docs/architecture.md](docs/architecture.md) | Layered architecture, SIMD tiers, columnar engine, and module DAG |
| [docs/benchmarks.md](docs/benchmarks.md) | Full 69-case CLI & library peer scorecards and reproduction steps |
| [STABILITY.md](STABILITY.md) | Stability policy for CLI, Rust facade, C ABI, and `.sty`/`.dbsty/` wire formats |
| [CHANGELOG.md](CHANGELOG.md) | Release notes and `0.5.x -> 0.6.0` rewrite summary |

## Development

Building from source requires Rust `1.89.0+` (edition 2024). See [CONTRIBUTING.md](CONTRIBUTING.md) for workflow details.

```sh
make check           # fmt + workspace tests + clippy -D warnings
make gate            # full gate: fmt, all tests, 15 clippy slices, rustdoc, fuzz clippy, 14 Wasm targets, MSRV 1.89
cargo build --profile release-cli --bin stury   # optimized standalone CLI binary
```

<details>
<summary>More development targets</summary>

```sh
make wasm            # 14 wasm32-unknown-unknown / +simd128 / wasm32-wasip1 checks + wasmtime
make msrv            # 7 Rust 1.89.0 MSRV compilation slices
make miri            # Miri Stacked Borrows + Tree Borrows strict-provenance checks
make asan            # AddressSanitizer suite
make fuzz-smoke      # 24 libFuzzer targets smoke sweep
cargo run --release --manifest-path bench/Cargo.toml -- lib --quick   # peer library benchmarks
```

</details>

## License

MIT. See [LICENSE](LICENSE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and [SECURITY.md](SECURITY.md).
