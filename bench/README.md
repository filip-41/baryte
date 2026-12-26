# stury Benchmark Harness (`stury-bench`)

Standalone, reproducible multi-format library and CLI benchmark harness comparing `stury` against real external libraries and CLI tools across all 20 format families, embedded storage, schemas, regex/PEG extraction, and lossless CST editing.

`bench/Cargo.toml` defines an isolated `[workspace]` so peer benchmark dependencies never affect the root `stury` workspace or `Cargo.lock`.

## Quick Start

```sh
# 1. Build the stury CLI binary and stury-bench runner
cargo build --profile release-cli
cargo build --release --manifest-path bench/Cargo.toml

# 2. Generate & SHA-256-verify all 20-format synthetic fixtures (+ simdjson-data corpus)
bench/target/release/stury-bench fixtures
bench/target/release/stury-bench fixtures --check

# 3. Run in-process Rust library benchmarks vs external crates
bench/target/release/stury-bench lib --json bench/results/lib.json --md bench/results/lib.md

# 4. Run end-to-end CLI benchmarks vs installed external peers
bench/target/release/stury-bench cli --stury target/release-cli/stury --json bench/results/cli.json --md bench/results/cli.md

# 5. Statistical A/B comparison between two runs (exits 2 on parity mismatch, 3 on slower/insn+)
bench/target/release/stury-bench ab --base bench/results/base.json --cand bench/results/cand.json

# 6. Render Markdown tables directly from measured JSON
bench/target/release/stury-bench report --in bench/results/lib.json --md bench/results/lib.md
```

## Coverage

### Library Suites (`stury-bench lib`)

| Suite | Workloads | External Peers |
| --- | --- | --- |
| `json` | Strict validate, tape/DOM build, `#[derive(SturyDecode)]`, zero-DOM serde bridge, NDJSON stream validate (1t & mt), columnar NDJSON aggregation | `sonic-rs`, `serde_json` |
| `tabular` | CSV/TSV scan (1t & mt), Parquet decode (1t & mt), Arrow IPC decode, SQL Group-By, Hash Join, Window `ROW_NUMBER()` | `csv`, `parquet`, `arrow-ipc` (+ `bench/py_bench.py` for Polars/PyArrow) |
| `markup_config` | YAML, TOML, XML, HTML5, HCL, INI, Dotenv, `.properties`, Lua, JSONC, JSON5 | `saphyr`, `serde_yaml_ng`, `toml`, `roxmltree`, `quick-xml` |
| `binary_sheet` | CBOR, MessagePack, OOXML `.xlsx`, OpenDocument `.ods` | `ciborium`, `rmp-serde`, `calamine` |
| `regex_schema` | Log extraction (`~peg` vs regex), JSON Schema Draft 2020-12 Tier 1 & Tier 2 validation | `regex`, `boon`, `jsonschema` |
| `storage` | `.dbsty/` batch insert, PK point lookups, SQL scan, `.sidx` BM25F search; `.sty` vs Parquet vs Arrow IPC write, size, scan, and selective predicate pruning | `rusqlite` (SQLite WAL + FTS5), `parquet` |
| `edit_diff` | Lossless CST edits (JSON, JSONC, YAML, TOML, XML), semantic diff, RFC 6902 patch | — |

### CLI Suites (`stury-bench cli`)

- `cli_json`: JSON filter count, field extract, NDJSON filtered sum vs `jq`, `jaq`, `duckdb`, `dasel`, `mlr`, `yq`
- `cli_tabular`: CSV count/Group-By, Parquet Group-By/Join/Window, TSV filter count (1t & multi-thread) vs `duckdb`, `qsv`, `mlr`
- `cli_markup_config`: YAML query, TOML validate/extract, XML XPath count, HTML CSS selector vs `yq`, `dasel`, `taplo`, `xmlstarlet`, `xmllint`, `htmlq`
- `cli_regex_log`: Access log 5xx count vs `rg` (ripgrep)
- `cli_edit_diff`: Lossless YAML/JSON scalar edit vs `yq`, `jq`
- `cli_db`: Embedded `.dbsty/` SQL aggregation vs `sqlite3`

## Methodology

- **Output Parity**: Every multi-tool case computes a canonical parity digest (row count, sum, canonical table hash, or scalar answer). Mismatches fail the run with exit code `2`.
- **Hardware Counters & RSS**: Library runs read retired instructions and CPU cycles via macOS `proc_pid_rusage(..., RUSAGE_INFO_V4)` or Linux `perf_event_open` (when permitted) and process RSS via `getrusage`. CLI runs record exact per-child peak RSS via `wait4`.
- **A/B Verdicts**: `stury-bench ab` classifies paired rounds into `faster`, `slower` (±3% wall across all rounds), `layout` (wall moved while retired instructions stayed within `max(0.2%, spread)`), and `noise` (attaching `insn+` if instructions rose past `max(0.5%, 2 * spread)`).
