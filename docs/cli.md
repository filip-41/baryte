# stury Command-Line Reference

`stury` is a single-binary multi-format CLI for querying, validating, formatting, converting, diffing, merging, inspecting, and losslessly editing structured data across 23 text, tabular, columnar, spreadsheet, and binary formats using 7 query languages.

**Contents:** [Synopsis](#synopsis) · [Quick examples](#quick-examples) · [Subcommands](#subcommands) · [Query languages](#query-languages) · [Supported formats](#supported-formats) · [Options](#options) · [Directory walk & ignore rules](#directory-walk--ignore-rules) · [Project configuration (`stury.toml`)](#project-configuration-sturytoml) · [CI reporting, baselines & quarantine](#ci-reporting-baselines--quarantine) · [Interactive REPL & follow mode](#interactive-repl--follow-mode) · [Persistent daemon (`serve`) & MCP server (`mcp`)](#persistent-daemon-serve--mcp-server-mcp) · [Resource limits](#resource-limits) · [Exit codes & environment](#exit-codes--environment) · [Shell completions](#shell-completions)

## Synopsis

<details open>
<summary>Command synopsis</summary>

```sh
stury [OPTIONS] [FILTER] [FILE...] [--args STRING... | --jsonargs JSON...]

stury validate [OPTIONS] [FILE...]
stury check [OPTIONS] [FILE...]
stury check --schema SCHEMA [OPTIONS] [FILE...]
stury check --sq [OPTIONS] FILTER [FILE...]

stury schema infer [INPUT...] [--dialect json-schema|sql-ddl] [--two-pass] [--table NAME] [--name NAME] [--out PATH]
stury schema impact <OLD> <NEW> [--mode backward|forward|full] [--format text|json] [--out PATH]
stury schema migrate <OLD> <NEW> [--table NAME] [--format text|json] [--out PATH]
stury schema codegen <SCHEMA> --target rust|ts|typescript|python|sql|json-schema [--name NAME] [--table NAME] [--serde|--no-serde] [--python-style dataclass|typeddict] [--out PATH]

stury fmt [OPTIONS] [FILE...]
stury edit [OPTIONS] [FILTER] [FILE...]
stury patch [OPTIONS] PATCH [FILE...]
stury diff [OPTIONS] OLD NEW
stury merge [OPTIONS] BASE OURS THEIRS
stury inspect [OPTIONS] [FILE...]

stury db init <DB_DIR>
stury db import <DB_DIR> <TABLE> <FILE> [--key COL[,COL...]] [--from FORMAT]
stury db export <DB_DIR> <TABLE> [-o FILE] [--to FORMAT]
stury db compact <DB_DIR> [--budget-bytes N]
stury db verify <DB_DIR>
stury db status <DB_DIR>
stury db index create <DB_DIR> <TABLE> <NAME> --cols COL[,COL...] [--unique|--secondary|--search] [--weights W[,W...]]
stury db index list <DB_DIR> [TABLE]
stury db index drop <DB_DIR> <NAME>

stury config [show|validate|schema] [OPTIONS]
stury repl [OPTIONS] [FILE]
stury serve <--stdio|--socket PATH> [OPTIONS]
stury mcp [OPTIONS]
stury completions <bash|zsh|fish|powershell|elvish> [-o FILE]
stury help [SUBCOMMAND|formats|languages|config|exit-codes|all]
stury -h | --help | -V | --version
```

</details>

Long options taking a value accept both `--opt VALUE` and `--opt=VALUE`. Subcommands are recognized when one appears as the first non-option positional argument (unless `-f`/`--from-file` or an explicit language flag such as `--jq` was given earlier). When no `FILE` is provided (or `-` is given), `stury` reads standard input. When no `FILTER` is given in query mode, each language runs its identity query (`input` for `sq`, `.` for `jq`, `SELECT * FROM _` for `sql`, `$` for `jsonpath`, `/*` for `xpath`, `*` for `css`; `--peg` requires an explicit grammar).

## Quick examples

```sh
# Query JSON with Stury Query (sq, default)
echo '{"items":[{"name":"a","n":2},{"name":"b","n":8}]}' \
  | stury 'for x in input.items where x.n > 5 { yield x.name }'

# Query with jq 1.8.2 compatibility
echo '{"a":{"b":[1,2,3]}}' | stury --jq '.a.b[]'

# Query CSV/Parquet/JSON with stateless SQL and render an aligned table
stury --sql 'SELECT team, COUNT(*) AS n FROM _ GROUP BY team ORDER BY n DESC' --table metrics.csv

# Query JSON with RFC 9535 JSONPath, XML with XPath 1.0, or HTML with CSS selectors
stury --jsonpath '$.items[?@.n > 5].name' data.json
stury --xpath --xpath-ns a=http://www.w3.org/2005/Atom '//a:entry/a:title/text()' feed.xml
stury --css 'a[href] attr{href}' page.html

# Validate syntax or schemas across a repository with SARIF output for CI
stury check --schema schemas/deploy.schema.json --report sarif deploy/ > results.sarif

# Lossless byte-preserving edit keeping comments and formatting intact
stury edit -i '.server.port = 9090' config.jsonc

# Convert YAML to TOML or CSV to Parquet
stury fmt --from yaml --to toml config.yaml -o config.toml
stury fmt --to parquet events.csv -o events.parquet

# Zero-scan O(1) metadata and schema inspection
stury inspect --table warehouse.parquet
```

## Subcommands

| Subcommand | Purpose |
| --- | --- |
| *(default / query)* | Evaluate a query (`--sq` default, `--jq`, `--sql`, `--jsonpath`, `--xpath`, `--css`, `--peg`) over files, directories, or stdin. Also supports `-F`/`--follow`, `--repl`, and `--mcp`. |
| `validate` \| `check` | Validate syntax (`stury validate`), validate against JSON Schema / SQL DDL / XSD 1.0 (`stury check --schema`), or run declarative `sq` assertions (`stury check --sq`). |
| `schema` | Infer schemas (`infer`), analyze backward/forward/full evolution (`impact`), generate migration plans (`migrate`), or generate Rust/TypeScript/Python/SQL/JSON Schema code (`codegen`). |
| `fmt` | Reformat or transcode between any readable and writable formats (`--from` / `--to`), with `-i`/`--in-place`, `--check`, and `--diff`. |
| `edit` | Lossless byte-preserving CST editing via edit grammar (`--jq`/default) or `sq` update blocks (`--sq`), preserving untouched bytes and comments. |
| `patch` | Apply an RFC 6902 JSON Patch (inline array or file) losslessly via CST. |
| `diff` | Semantic tree diff (with optional move detection and `--emit-patch`) or keyed columnar diff (`--key`, `--table`, `--stat`). |
| `merge` | Guarded 3-way semantic CST merge (`BASE OURS THEIRS`) with `--strategy strict|ours|theirs|conflict-markers` and optional `--key`. |
| `inspect` | Zero-scan O(1) metadata and schema inspection (reads footers/headers for Parquet, Arrow IPC, `.sty`, `.dbsty/`, XLSX/ODS, CSV/TSV, and sniffed files). |
| `db` | Manage embedded ACID/MVCC `.dbsty/` directory databases (`init`, `import`, `export`, `compact`, `verify`, `status`, `index create|list|drop`). |
| `config` | Inspect effective project configuration (`show`, default), validate `stury.toml` and referenced schemas/baselines (`validate`), or emit its JSON Schema (`schema`). |
| `repl` | Interactive cancellable multi-language query REPL (equivalent to `stury --repl`). |
| `serve` | Persistent NDJSON / JSON-RPC 2.0 daemon over `--stdio` or Unix domain `--socket PATH` with bounded LRU caching. |
| `mcp` | Model Context Protocol (MCP) JSON-RPC 2.0 stdio server exposing 7 `stury_*` tools (equivalent to `stury --mcp`). |
| `completions` | Emit shell completion scripts for `bash`, `zsh`, `fish`, `powershell`, or `elvish`. |
| `help` | Show focused help for a subcommand or topic (`validate`, `check`, `edit`, `patch`, `fmt`, `diff`, `merge`, `inspect`, `config`, `db`, `schema`, `repl`, `follow`, `serve`, `mcp`, `completions`, `formats`, `languages`, `exit-codes`, `all`). |

### Subcommand details

#### `validate` / `check`

- `stury validate [OPTIONS] [FILE...]` / `stury check [OPTIONS] [FILE...]`: strict syntax validation across all readable formats (including `--from toml:1.0`, `ndjson`, `json-seq`, `csv`, etc.).
- `stury check --schema SCHEMA [OPTIONS] [FILE...]`: validates inputs against JSON Schema (Draft 2020-12 / 2019-09 / Draft-07 / Draft-04), SQL DDL, or XSD 1.0. Accepts `--format text|json`, `--to json`, `-o`/`--output`/`--out FILE`, `--max-steps N`, and CI reporting (`--report`, `--baseline`, `--max-errors`). Cannot combine with `-n`/`--null-input` or `--sq`.
- `stury check --sq [OPTIONS] FILTER [FILE...]` (or `stury check -f rules.sq [FILE...]`): runs declarative `sq` validation rules (`check { ... }`, `assert`, `warn`, `shape`). Accepts `--max-steps N`, `--to json`, `--report`, `--baseline`, and `--arg`/`--argjson`/`--with` bindings.
- When `stury.toml` defines `[[rules]]` with `schema = "..."`, plain `stury check` automatically runs schema validation for matching files.

#### `schema`

- `stury schema infer [INPUT...]`: infers a schema from one or more inputs. Options: `--dialect json-schema|sql-ddl` (default: `json-schema`), `--two-pass` (re-validates and widens constraints), `--table NAME`, `--name NAME`, `-o`/`--output`/`--out PATH`.
- `stury schema impact <OLD> <NEW>`: compares two schemas for compatibility. Options: `--mode backward|forward|full` (default: `backward`), `--format text|json` (default: `text`), `-o`/`--output`/`--out PATH`. Exits `0` when compatible, `1` when breaking or review-required.
- `stury schema migrate <OLD> <NEW>`: generates a migration plan between schemas. Options: `--table NAME`, `--format text|json`, `-o`/`--output`/`--out PATH`. Exits `0` on valid schemas.
- `stury schema codegen <SCHEMA> --target TARGET`: emits typed definitions for `rust`, `ts`|`typescript`, `python`, `sql`, or `json-schema`. Options: `--name NAME`, `--table NAME`, `--serde` / `--no-serde` (Rust serde derives; default off), `--python-style dataclass|typeddict` (default: `dataclass`), `-o`/`--output`/`--out PATH`.

#### `fmt`

- Reformats or converts structured data (`--from FORMAT`, `--to FORMAT`). Supports `-i`/`--in-place` (refuses compressed inputs; requires `-r`/`--recursive` on directories), `-o`/`--output FILE` (atomic rename on overwrite), `--check` (exits `1` if any file would change; supports `--report`), and `--diff` (unified diff preview; exits `1` if changed).
- Writing multiple input files directly to single-table columnar/spreadsheet targets (`--to parquet`, `arrow`, `xlsx`, `ods`, `sty`) is rejected; use `--sql 'SELECT * FROM _'` to union multiple files.

#### `edit` & `patch`

- `stury edit [OPTIONS] FILTER [FILE...]` applies byte-preserving CST edits.
  - Default / `--jq` edit grammar supports `.a.b = <json>`, quoted keys and negative array indices (e.g. `."a.b"[-1] = 1`), `add(.a.b; <json>)`, `del(.a.b)`, `rename(.a.b; "new")`, inline RFC 6902 JSON Patch arrays (`[{"op":...}]`), and `|` pipelines (e.g. `.a = 1 | del(.b)`).
  - `stury edit --sq` (or `-f script.sq`) executes `sq` `update { ... }` blocks (or unwrapped `set` / `insert` / `drop` / `rename` statements).
  - Options: `-f`/`--from-file FILE`, `-i`/`--in-place`, `-o`/`--output FILE`, `--check`, `--diff`, `--create` / `--upsert` (create missing parent/leaf keys), `--verify` (run post-commit CST verifier), `--edit-anchors` (allow unsharing YAML anchors/aliases), `--facts-policy MODE`.
- `stury patch [OPTIONS] PATCH [FILE...]` applies an RFC 6902 JSON Patch (inline JSON array or path to patch file, or `-f PATCH_FILE`) losslessly via CST. Supports `-i`/`--in-place`, `-o`/`--output`, `--check`, `--diff`, `--verify`, `--edit-anchors`, `--facts-policy`.

#### `diff` & `merge`

- `stury diff [OPTIONS] OLD NEW`: compares two documents semantically.
  - Options: `--from FORMAT`, `--to json`, `--table` (aligned tabular diff), `--emit-patch` (RFC 6902 JSON Patch pipeable to `stury patch`), `--key COLS` (comma-separated primary key columns for tabular diff), `--stat` (`+added`, `-removed`, `~modified` summary counts), `--no-moves` (disable tree move detection), `-C`/`-M`/`--color`, `-o`/`--output FILE`.
  - Exits `0` if equal, `1` if differences are found.
- `stury merge [OPTIONS] BASE OURS THEIRS`: guarded 3-way semantic CST merge.
  - Options: `--from FORMAT`, `--strategy strict|ours|theirs|conflict-markers` (default: `strict`; `conflict-markers` applies to CST formats only), `--key COL` (single primary key field for keyed array merging), `-i`/`--in-place` (atomically writes merged result to `OURS`), `-o`/`--output FILE`.
  - Exits `0` on clean merge, `1` on conflict.

#### `inspect`

- `stury inspect [OPTIONS] [FILE...]`: O(1) footer/header inspection for Parquet, Arrow IPC, `.sty`, `.dbsty/` databases, XLSX/ODS workbooks, CSV/TSV headers, and sniffed documents without full scans.
- Options: `--from FORMAT`, `--to json|yaml|toml|csv|table` (default: `json`), `--table`, CSV/TSV options (`--header`/`--no-header`, `--delimiter`, `--quote`, `--all-strings`, `--comment`), `--max-memory BYTES`, `-c`, `-C`/`-M`/`--color`. (`--sheet` and `--explain` are not supported with `inspect`.)

#### `db`

Manages embedded ACID/MVCC `.dbsty/` directory databases (see [Native Formats](native.md)). Database directories can also be queried directly via `--sql 'SELECT ... FROM <table>' my.dbsty/`.

- `stury db init <DB_DIR>`: initialize a new `.dbsty/` database directory.
- `stury db import <DB_DIR> <TABLE> <FILE>`: import any readable tabular/document format into `TABLE`. Options: `--key COL[,COL...]` (default: first column), `--from FORMAT`, CSV/TSV and XLSX/ODS read options, `--threads N`.
- `stury db export <DB_DIR> <TABLE>`: export a table (`-o FILE`, `--to FORMAT`, `--table`, `--threads N`, `-e`/`--exit-status` exits `4` if no rows emitted).
- `stury db compact <DB_DIR>`: compact storage (`--budget-bytes N` for incremental maintenance budget; omit for full compaction).
- `stury db verify <DB_DIR>` / `stury db status <DB_DIR>`: verify checksums/integrity or inspect tables, versions, and stats (`--to`, `--table`, `-o`).
- `stury db index create <DB_DIR> <TABLE> <NAME> --cols COL[,COL...] [--unique|--secondary|--search] [--weights W[,W...]]`: create an index (default: `--unique`; `--weights` is only valid with `--search` and takes comma-separated positive numbers in `(0, 4095]` for per-column BM25F weighting).
- `stury db index list <DB_DIR> [TABLE]` / `stury db index drop <DB_DIR> <NAME>`: list or drop secondary/search indexes.

## Query languages

The 7 query language flags are mutually exclusive (`--sq` is the default). Passing a file to `-f`/`--from-file` without an explicit language flag auto-detects the language from its extension: `.sq`, `.jq`, `.sql`, `.jsonpath`/`.jp`, `.xpath`/`.xp`, `.css`, `.peg`.

| Flag | Language | Default identity | Notes |
| --- | --- | --- | --- |
| `--sq` | Stury Query *(default)* | `input` | Readable pipelines, joins, grouping/windows, `shape`/`check`, and lossless `update { ... }` blocks. Controlled by `--sq-shadowing-keywords warn\|disabled\|enforce\|strict-enforce`. See [sq Reference](sq/README.md). |
| `--jq` | jq 1.8.2 | `.` | Full jq 1.8.2 filter semantics, `-L`/`--library-path` modules, `--stream`/`--stream-errors`, `--arg`/`--argjson`/`--rawfile`/`--slurpfile`/`--args`/`--jsonargs`, `env`. |
| `--sql` | Stateless SQL | `SELECT * FROM _` | Vectorized SQL over any format (primary input bound as `_` or `input`; register extra tables with `--with NAME=[FORMAT:]PATH`, add source column with `--with-filename`, handle schema drift with `--null-missing-columns`, query `.dbsty/` tables directly). |
| `--jsonpath` | RFC 9535 JSONPath | `$` | Normalized JSONPath queries over tree formats (streams NDJSON and RFC 7464 sequences). |
| `--xpath` | W3C XPath 1.0 | `/*` | XPath 1.0 over XML/HTML and tree formats. Bind XML namespaces with repeatable `--xpath-ns PREFIX=URI`. Emits a hint when a default `xmlns="..."` causes 0 matches. |
| `--css` | CSS Selectors | `*` | CSS selector engine over HTML/XML with display suffixes: `text{}`, `attr{name}`, `html{}`, `json{}`, `table{}`. Also accepts `--xpath-ns PREFIX=URI`. |
| `--peg` | PEG Grammar | *(required)* | Cut-bounded Parsing Expression Grammar extraction over raw text (`-R` streams line-by-line) or structured documents. |

### Cross-language embeds (`~lang{...}`)

Inside `sq` (and supported host queries), any other query language can be invoked inline using `~lang[(target)][:mode][#...]{...}[#...]`:

- Supported tags: `~sq{...}`, `~jq{...}`, `~sql{...}`, `~jsonpath{...}`, `~xpath{...}`, `~css{...}`, `~peg{...}`.
- Optional `(target)` overrides the subject (defaults to `input`).
- Optional raw hash delimiters (`~jq#{ .a | "{" }#`) permit unbalanced braces inside the embedded query.

```sq
let names = ~jsonpath(input){$.items[*].name}
let links = ~css(input.html){a.external}
let rows  = ~jq(input){.records | map({id, score})}
```

## Supported formats

`stury` supports **23** native data formats (`FormatId`), plus two output-only renderers (`table` and `raw`). Format names are case-insensitive. When `--from` is omitted, `stury` infers the format from the file extension (after stripping `.gz`/`.gzip`, `.zst`/`.zstd`, or `.lz4`) or probes magic bytes/content on stdin and extensionless files. Gzip, Zstandard, and LZ4 inputs are decompressed transparently (bounded by `--max-memory`), and UTF-16/UTF-32 BOM inputs are transcoded automatically to UTF-8.

| Format | `--from` / `--to` name & aliases | Extensions | Read | Write | CST Edit | Notes |
| --- | --- | --- | :---: | :---: | :---: | --- |
| JSON | `json` | `.json` | Tree | Tree/Batch | Yes | Strict RFC 8259 JSON. |
| JSONC | `jsonc` | `.jsonc` | Tree | Tree | Yes | JSON with `//`/`/* */` comments and trailing commas. |
| JSON5 | `json5` | `.json5` | Tree | Tree | Yes | Unquoted keys, single quotes, hex/Inf/NaN, comments. |
| NDJSON | `ndjson`, `jsonl`, `ldjson`, `jsonlines` | `.ndjson`, `.jsonl` | Stream/Table | Tree/Batch | No | Newline-delimited JSON records. Refuses `--tab` and `--indent > 0` on `--to`. |
| JSON-seq | `json-seq`, `jsonseq`, `rfc7464`, `seq` | `.jsonseq` | Stream | Tree/Batch | No | RFC 7464 `0x1E`-framed JSON text sequences (`--seq`). Refuses `--tab` and `--indent > 0` on `--to`. |
| YAML | `yaml`, `yml` | `.yaml`, `.yml` | Tree (multi-doc) | Tree/Batch | Yes | YAML 1.2 (multi-doc, anchors/aliases, tags, comments; default refuses duplicate keys). |
| TOML | `toml`, `toml:1.1`, `toml1.1`, `toml:1.0`, `toml1.0` | `.toml` | Tree | Tree | Yes | TOML 1.1 default; pass `--from toml:1.0` for strict TOML 1.0. |
| HCL | `hcl`, `hcl2`, `tf`, `tfvars` | `.hcl`, `.tf`, `.tfvars` | Tree | Tree | Yes | HCL2 / Terraform configuration files. |
| XML | `xml` | `.xml` | Markup | Tree/Batch | Yes | XML 1.0/1.1 with namespaces, comments, and optional sandboxed `--xinclude`. |
| HTML | `html`, `htm`, `html5` | `.html`, `.htm` | Markup | Tree | No | HTML5 parser/serializer. |
| INI | `ini`, `cfg` | `.ini`, `.cfg` | Tree | Tree | Yes | INI sections & key-value pairs. |
| Dotenv | `dotenv`, `env` | `.env`, `.env.*` | Tree | Tree | Yes | `.env` key-value files (`--expand-env` expands `$VAR` / `${VAR}`). |
| Properties | `properties`, `props`, `java-properties` | `.properties` | Tree | Tree | Yes | Java `.properties` key-value files. |
| Lua | `lua`, `lua5.4`, `lua-config` | `.lua` | Tree | Tree | Yes | Data-only Lua 5.4 tables (no functions/control flow). |
| CSV | `csv` | `.csv` | Stream/Table | Batch | No | RFC 4180 comma-separated values. |
| TSV | `tsv`, `tab` | `.tsv`, `.tab` | Stream/Table | Batch | No | Tab-separated values. |
| CBOR | `cbor` | `.cbor` | Stream (multi-doc) | Tree | No | RFC 8949 binary sequence (native tags, bytes, non-string keys). |
| MessagePack | `msgpack`, `mp`, `mpk`, `msgpk` | `.msgpack`, `.mpk` | Stream (multi-doc) | Tree | No | MessagePack binary sequence (native ext/bytes). |
| Apache Parquet | `parquet`, `pq`, `parq` | `.parquet`, `.pq` | Parallel Table | Batch | No | Columnar Parquet files (rewrite-only). |
| Apache Arrow IPC | `arrow`, `arrow-ipc`, `arrow:file`, `arrow:stream`, `arrows`, `ipc`, `feather` | `.arrow`, `.ipc`, `.feather`, `.arrows` | Stream/Parallel Table | Batch | No | Arrow IPC file (`--to arrow`) or stream (`--to arrow:stream`). |
| Native `.sty` | `sty`, `styf` | `.sty`, `.styf` | Parallel Table | Batch | No | Native `STYF v1.0` single-file columnar binary container (see [Native Formats](native.md)). |
| Excel (XLSX) | `xlsx`, `xlsm`, `excel` | `.xlsx`, `.xlsm` | Tree/Table | Batch | No | Office Open XML workbook (`--sheet`, `--eval-formulas`). |
| OpenDocument (ODS) | `ods`, `odf`, `opendocument` | `.ods` | Tree/Table | Batch | No | OpenDocument Spreadsheet (`--sheet`, `--eval-formulas`). |
| Aligned table | `table` (`--to` only, or `--table`) | — | — | Display | — | Aligned terminal table (Unicode/ASCII box borders, CJK/emoji widths, `COLUMNS` clamping, right-aligned numbers, dimmed `null`). |
| Raw output | `raw` (`--to` only) | — | — | Scalar | — | Unquoted raw scalar strings (compact JSON for non-strings). |

Writing a binary format (`cbor`, `msgpack`, `parquet`, `arrow`, `sty`, `xlsx`, `ods`) directly to an interactive terminal is refused unless `--force` is passed or output is redirected / sent to `-o FILE`.

### Format-specific options

| Option | Formats | Behaviour |
| --- | --- | --- |
| `--from FORMAT` | All | Force input format (including `toml:1.0` / `toml:1.1`). |
| `--to FORMAT` | All writable + `table`, `raw` | Force output format (including `arrow:stream`, `arrow:file`). Cannot combine with `--table` unless both select `table`. |
| `--table` | Display / `schema` | Shorthand for `--to table`. Under `stury schema <infer\|migrate\|codegen>`, `--table NAME` sets the SQL table name instead. |
| `--force` | Binary outputs | Allow writing binary format bytes directly to an interactive TTY. |
| `--facts-policy MODE` | Cross-format `fmt`/`edit`/`patch` | How to handle semantic facts (comments, tags, attributes, styles) unsupported by the target format: `preserve` (default), `drop`, `strict` (error on loss), or `warn`. |
| `--binary-format MODE` | CBOR / MsgPack / Parquet / Arrow / STY → text | Encoding for binary byte scalars in text outputs: `base64` (default) or `hex`. |
| `--show-tags` | CBOR / YAML / MsgPack → JSON | Emit CBOR, YAML, or MessagePack semantic tags as JSON wrapper objects. |
| `--sheet NAME_OR_INDEX` | XLSX / ODS | Select worksheet by name or index. |
| `--eval-formulas` | XLSX / ODS | Re-evaluate spreadsheet formulas instead of reading cached cell values. |
| `--expand-env` | Dotenv | Expand `$VAR` and `${VAR}` variable references in Dotenv inputs. |
| `--header` / `--no-header` | CSV / TSV | Force header row interpretation on or off. |
| `--delimiter CHAR` | CSV / TSV | Single ASCII field delimiter byte (accepts `\t` or `tab` for tab). |
| `--quote CHAR` | CSV / TSV | Single ASCII quote byte (default `"`). |
| `--all-strings` | CSV / TSV | Disable CSV/TSV column type inference; read all cells as strings. |
| `--comment CHAR` | CSV / TSV | Single ASCII line-comment prefix byte (e.g. `#`). |
| `--ragged` | CSV / TSV | Tolerate ragged rows (pad/truncate instead of failing). |
| `--xinclude` | XML (not `edit`/`patch`/`inspect`/`config`) | Expand sandboxed W3C XInclude 1.0 `<xi:include>` directives (`parse="xml"`/`"text"`, direct-child `<xi:fallback>`). Rejects URI schemes (`://`, `file:`, `http:`, UNC paths) and NUL bytes, checks symlinks (including dangling symlinks) against the sandbox root, detects cycles, and enforces caps (depth `32`, `256` includes, `min(max_memory, 16 MiB)` live + output bytes). |
| `--xinclude-base DIR` | XML with `--xinclude` | Override the sandbox root directory for XInclude `href` resolution (defaults to the input file's directory, or CWD for stdin). Requires `--xinclude`. |

## Options

### Output & formatting options

| Option | Description |
| --- | --- |
| `-o`, `--output`, `--out FILE` | Write output to `FILE` instead of stdout (atomic temp-file rename on overwrite). Cannot combine with `-i` or `--check`. |
| `-c`, `--compact-output` | Compact single-line output. |
| `-r`, `--raw-output` | Emit raw unquoted strings (note: `-r` means `--recursive` on `fmt` and `edit`). |
| `-j`, `--join-output` | Like `-r`, without a trailing newline after each value. |
| `--raw-output0` | Like `-r`, terminating each value with a NUL (`\0`) byte. |
| `-S`, `--sort-keys` | Sort object/map keys lexicographically. |
| `-a`, `--ascii-output` | Escape non-ASCII characters in output. |
| `-C`, `--color-output` | Force ANSI color output. |
| `-M`, `--monochrome-output` | Disable ANSI color output. |
| `--color MODE` | Set color policy: `auto` (default), `always` (`true`/`1`), or `never` (`false`/`0`). |
| `--indent N` | Indentation width `-1..7` (`-1` selects tab indentation). |
| `--tab` | Indent with tabs (shorthand for `--indent -1`). |
| `--unbuffered` | Flush stdout after each emitted value. |

### Input, framing, binding & query options

| Option | Description |
| --- | --- |
| `-n`, `--null-input` | Evaluate filter once with `null` as input instead of reading stdin/files. |
| `-R`, `--raw-input` | Read input lines as raw strings (with `--peg`, streams line-by-line; with `-F`, tails raw lines). |
| `-s`, `--slurp` | Collect all input values into a single array before running the filter. |
| `-e`, `--exit-status` | Set exit status from the last emitted value (`1` if `false`/`null`, `4` if no output, `0` otherwise). |
| `-f`, `--from-file FILE` | Read filter, edit script, or patch from `FILE`. Auto-detects query language by extension if no language flag is set. |
| `-L`, `--library-path DIR` | Add a directory to the module search path (repeatable). |
| `--arg NAME VALUE` | Bind `$NAME` to string `VALUE` (repeatable). |
| `--argjson NAME JSON` | Bind `$NAME` to parsed JSON `JSON` (repeatable). |
| `--rawfile NAME FILE` | Bind `$NAME` to raw UTF-8 contents of `FILE` (repeatable). |
| `--slurpfile NAME FILE` | Bind `$NAME` to an array of JSON values read from `FILE` (repeatable). |
| `--args` | Consume remaining positional arguments as `$ARGS.positional` strings. |
| `--jsonargs` | Consume remaining positional arguments as `$ARGS.positional` parsed JSON values. |
| `--seq` | Read and write RFC 7464 JSON text sequences (defaults `--from` and `--to` to `json-seq`). |
| `--stream` | Emit jq streaming `[path, leaf]` events (`--jq` only). |
| `--stream-errors` | Implies `--stream`; emit parse errors as `[error_msg, path]` values (`--jq` only). |
| `--with NAME=[FORMAT:]PATH` | Register an auxiliary table or variable (repeatable; names must be unique case-insensitively). |
| `--with-filename` | Include a `_filename` provenance column in SQL/relational queries. |
| `--null-missing-columns` | Fill missing columns with `NULL` when unioning heterogeneous files in SQL/relational queries. |
| `--explain` | Print the compiled query/navigation execution plan to stderr and exit `0`. |
| `--explain-analyze` | Execute the query and print the plan plus runtime timings/metrics to stderr. |

### Rewrite, edit, diff, merge, schema & db options

| Option | Applies to | Description |
| --- | --- | --- |
| `-i`, `--in-place` | `fmt`, `edit`, `patch`, `merge` | Atomically update file(s) in place (refuses compressed files; requires `-r`/`--recursive` on directories). |
| `--check` | `fmt`, `edit`, `patch`, `config` | Exit `1` if any file would change (on `config`, alias for `config validate`). |
| `--diff` | `fmt`, `edit`, `patch` | Print a unified diff preview without writing (exits `1` if changed). |
| `--create`, `--upsert` | `edit` | Create missing parent/leaf keys when assigning paths. |
| `--verify` | `edit`, `patch` | Run post-commit CST verification before writing. |
| `--edit-anchors` | `edit`, `patch` | Allow unsharing YAML anchors/aliases when editing aliased nodes. |
| `--emit-patch` | `diff` | Emit an RFC 6902 JSON Patch array. |
| `--stat` | `diff` | Print summary counts (`+added`, `-removed`, `~modified`). |
| `--no-moves` | `diff` | Disable move detection on tree diffs. |
| `--key COLS` | `diff`, `merge`, `db import` | Comma-separated primary key column(s) (`merge` accepts a single key column). |
| `--strategy MODE` | `merge` | Conflict resolution strategy: `strict` (alias `fail`, default), `ours`, `theirs`, or `conflict-markers` (alias `markers`). |
| `--schema FILE` | `check`/`validate` | Validate inputs against a JSON Schema, SQL DDL, or XSD 1.0 file. |
| `--dialect NAME` | `schema infer` | Schema output dialect: `json-schema` (default) or `sql-ddl`. |
| `--two-pass` | `schema infer` | Run two-pass inference (re-validate and widen constraints). |
| `--mode MODE` | `schema impact` | Compatibility direction: `backward` (default), `forward`, or `full`. |
| `--format text\|json` | `check --schema`, `schema impact\|migrate` | Diagnostic/plan output format (`text` default or `json`). |
| `--target TARGET` | `schema codegen` | Codegen target: `rust`, `ts`\|`typescript`, `python`, `sql`, `json-schema`. |
| `--name NAME` | `schema infer\|codegen` | Root type or schema name. |
| `--serde` / `--no-serde` | `schema codegen` | Enable or disable Rust `serde` derives (default: off). |
| `--python-style MODE` | `schema codegen` | Python codegen style: `dataclass` (default) or `typeddict`. |
| `--budget-bytes N` | `db compact` | Incremental maintenance byte budget for compaction. |
| `--cols COLS` | `db index create` | Comma-separated indexed column names. |
| `--unique`, `--secondary`, `--search` | `db index create` | Mutually exclusive index kind (default: `--unique`). |
| `--weights W[,W...]` | `db index create --search` | Per-column positive finite BM25F weights in `(0, 4095]`. |

Legacy jq flags `--argfile`, `--run-tests`, `--debug-dump-disasm`, and `--debug-trace` are explicitly rejected with exit code `2`.

## Directory walk & ignore rules

Subcommands that accept multiple inputs (`query`, `validate`/`check`, `fmt`, `edit`, `inspect`, `schema infer`) recursively walk directory arguments in deterministic sorted order:

- **Symlink safety:** Uses `lstat` (`symlink_metadata`) only and never follows directory or file symlinks during a walk. Maximum recursion depth is `256`.
- **Automatic skips:** VCS directories (`.git`, `.hg`, `.svn`, `.jj`) and embedded `.dbsty/` database directories are never descended into as plain files. Compressed files (`.gz`, `.gzip`, `.zst`, `.zstd`, `.lz4`) are skipped automatically during `--in-place` walks.
- **Ignore files:** Honors hierarchical `.gitignore` (when inside a Git work tree, including `.git/info/exclude`, linked worktrees, and `core.ignorecase`), `.ignore`, and `.sturyignore`.
- **Format filtering:** Without positive globs, walks pick files whose extension matches a known format (or a `[[rules]]` format in `stury.toml`); if `--from` is set, filters to matching formats (`--from jsonc`/`json5` also matches `.json`).

| Option | Description |
| --- | --- |
| `-g`, `--glob PAT` | Filter walked files with gitignore-style glob patterns (`*`, `?`, `**`, `[abc]`, `{a,b}`, `!negation`; repeatable). |
| `--include PAT` | Alias for adding a positive `--glob` pattern. |
| `--exclude PAT` | Add a negated glob pattern (prepends `!` if absent). |
| `--no-ignore` | Disable `.gitignore`, `.ignore`, and `.sturyignore` filtering. |
| `--hidden` | Include hidden dotfiles/dotdirectories (VCS directories remain skipped). |
| `-r`, `--recursive` | Required to allow `--in-place` rewrites across directory arguments (short form `-r` applies on `fmt` and `edit`). |
| `--files-from FILE` | Read input file paths from `FILE` (or `-` for stdin; supports newline-delimited or NUL-delimited lists; bounded by `min(max_memory, 64 MiB)`). |

## Project configuration (`stury.toml`)

Unless `--no-config` is passed, `stury` discovers configuration in this precedence order:

1. `--config FILE` (explicit)
2. `STURY_CONFIG` environment variable (explicit)
3. Upward search for `stury.toml` starting from the current working directory and stopping at the first `.git` boundary (auto-discovered).

Explicit CLI flags always override `stury.toml` settings. Config files are capped at `16 MiB`, strictly reject unknown keys (with `did you mean` suggestions), and require `version = 1` if `version` is specified.

### Security jail for auto-discovered configs

When `stury.toml` is discovered automatically (not via `--config` or `STURY_CONFIG`), every filesystem path referenced inside it (`defaults.lib_dirs`, `check.baseline`, `rules[].schema`) is strictly jailed to the config's root directory:

- Absolute paths, `..` traversal, `$ORIGIN`, NUL bytes, and remote URI schemes (`://`) are rejected.
- Every path component is inspected with `lstat` before canonicalization so symlinks (including dangling symlinks) escaping the config root are rejected.
- Per-file `[[rules]]` do not apply to files outside the config root unless the config was loaded explicitly.

### Configuration schema & keys

```toml
version = 1

[defaults]
color = "auto"                  # auto | always | never
lib_dirs = ["lib"]              # module search dirs (-L)
threads = 4                     # >= 1
max_depth = 256                 # >= 1
max_memory = 268435456          # bytes, >= 1
max_steps = 10000000            # >= 1
max_nodes = 10000000            # >= 1
delimiter = ","                 # single ASCII byte or "\t"/"tab"
comment = "#"                   # single ASCII byte
quote = "\""                    # single ASCII byte
no_header = false
ragged = false
all_strings = false
facts_policy = "preserve"       # preserve | drop | strict | warn
sq_shadowing_keywords = "warn"  # warn | disabled | enforce | strict-enforce

[files]
include = ["config/**"]
exclude = ["vendor/**"]
respect_gitignore = true
hidden = false

[check]
report = "lines"                # lines | json | sarif | github | gitlab | junit
baseline = ".stury-baseline.json"
max_errors = 50                 # >= 1
skip_bad = false
max_bad_rows = 10               # >= 0
max_bad_ratio = 0.05            # 0.0..=1.0

[fmt]
indent = 2                      # 0..=7 (mutually exclusive with tab / compact)
tab = false
compact = false
sort_keys = false
ascii = false
facts_policy = "preserve"       # preserve | drop | strict | warn
report = "lines"                # lines | json | sarif | github | gitlab | junit

[[rules]]
files = ["deploy/**/*.yaml"]    # required, non-empty glob list
exclude = ["deploy/legacy/**"]
format = "yaml"
schema = "schemas/deploy.schema.json"   # set "" in a later rule to clear
indent = 2                      # 0..=7 (or tab / compact)
sort_keys = false
ascii = false
facts_policy = "strict"
delimiter = ","
comment = "#"
quote = "\""
no_header = false
ragged = false
all_strings = false
sheet = "Sheet1"
eval_formulas = false
expand_env = false
```

Matching `[[rules]]` apply in order (later rules override earlier ones; setting `schema = ""` clears an earlier rule's schema).

| Option / Subcommand | Description |
| --- | --- |
| `--config FILE` | Load an explicit `stury.toml` (cannot combine with `--no-config`). |
| `--no-config` | Disable `stury.toml` discovery and `STURY_CONFIG`. |
| `--explain-config` | Print the active config path/root and each file's resolved format, schema, layout, and matched rule indices to stderr. |
| `stury config [show]` | Print resolved configuration (`--to json` for JSON output; `--check` validates instead). |
| `stury config validate` | Validate `stury.toml`, its baseline file, and every schema referenced in `[[rules]]`. |
| `stury config schema` | Emit the JSON Schema (Draft 2020-12) for `stury.toml` (`-o FILE` supported). |

## CI reporting, baselines & quarantine

### CI reporters (`--report` / `--ci-format`)

Supported on `check` / `validate`, `check --schema`, `check --sq`, and `fmt --check`:

| Format | Aliases | Output |
| --- | --- | --- |
| `lines` | `text` | Human-readable `file:line:col: message` lines on stderr (default). |
| `json` | — | Structured JSON report (`version: 1`, `summary`, `diagnostics[]` with `code`, `severity`, `file`, `line`, `column`, `pointer`, `schema_path`, `fingerprint`, optional `offset`/`record`/`format`/`suggestion`). |
| `sarif` | — | SARIF v2.1.0 JSON (`runs[0].tool.driver.rules` + `results[]` with `partialFingerprints` and `physicalLocation`). |
| `github` | `github-actions` | GitHub Actions workflow commands (`::error file=...,line=...,col=...,title=...::message`). |
| `gitlab` | — | GitLab Code Quality JSON array (`description`, `check_name`, `fingerprint`, `severity`, `location`). |
| `junit` | `junit-xml` | JUnit XML `<testsuites>` / `<testsuite>` / `<testcase>` report. |

Every finding receives a deterministic, **line- and column-independent** 64-character lowercase SHA-256 fingerprint derived from `(code, file, pointer, schema_path, detail)` so unrelated line edits do not churn baselines.

### Baseline drift tracking

| Option | Description |
| --- | --- |
| `--baseline FILE` | Suppress findings already recorded in `FILE` (count-aware). Exits non-zero only on new findings. Cannot combine with `--update-baseline`. |
| `--update-baseline FILE`, `--write-baseline FILE` | Atomically write current findings as a sorted version-1 JSON baseline and exit `0`. |
| `--baseline-root DIR` | Root directory used to normalize relative finding paths (precedence: `--baseline-root` > `stury.toml` root > baseline file parent). |
| `--no-baseline` | Ignore a `baseline` configured in `stury.toml`. |
| `--max-errors N` | Cap emitted active findings per file to `N` (sets `summary.truncated = true` in JSON reports). |

### Quarantine & circuit breakers

For malformed rows in streaming NDJSON and CSV/TSV inputs:

| Option | Description |
| --- | --- |
| `--quarantine FILE` | Implies `--skip-bad`. Writes each bad record as a compact NDJSON envelope (`record`, `at`, `text` capped at 64 KiB with `truncated: true`, `problem: {title, status, errors}`) to `FILE` (or `/dev/stderr`, `/dev/stdout`; refuses `-`). |
| `--skip-bad` | Skip malformed records/rows instead of aborting immediately. |
| `--max-bad-rows N` | Circuit breaker: abort with exit `5` as soon as bad rows exceed `N` (`N >= 0`, cumulative across files). |
| `--max-bad-ratio R` | Circuit breaker: abort with exit `5` when `bad_rows / total_rows > R` (`0.0..=1.0`, checked mid-stream after 20 rows and always at EOF). |

## Interactive REPL & follow mode

### Interactive REPL (`stury repl` / `stury --repl`)

Launch with `stury repl [OPTIONS] [FILE]` or `stury --repl [OPTIONS] [FILE]` (defaults to `null` input if no file is given; accepts at most one initial file).

- Multi-line expressions continue automatically on unclosed strings, `()`, `[]`, `{}`, block comments, or an odd trailing `\`.
- Pressing `Ctrl-C` cancels an in-flight query or clears a pending multi-line buffer; pressing `Ctrl-C` twice on an empty prompt exits cleanly.
- Keeps up to 512 expressions in session history and supports all languages except `--peg`.

| REPL command | Action |
| --- | --- |
| `:lang [sq\|jq\|sql\|jsonpath\|xpath\|css]` | Show or switch the active query language. |
| `:load <FILE>` | Load a new input document (respecting `:from` override and resource caps). |
| `:to [FORMAT\|table\|raw]` | Show or switch the output format. |
| `:from [FORMAT\|auto]` | Show, set, or reset (`auto`) the input format override. |
| `:schema` | Infer JSON Schema (Draft 2020-12) for the loaded document. |
| `:history` | Print session expression history. |
| `:clear` | Clear terminal screen / reset multi-line buffer. |
| `:help`, `:?` | Print REPL command reference. |
| `:quit`, `:q`, `:exit` | Exit the REPL cleanly. |

### Incremental file tailing (`-F` / `--follow`)

Tail one or more named NDJSON, RFC 7464 JSON-seq (`--seq`), or raw-line (`-R`) files with bounded per-record memory (`--max-memory`, default `64 MiB` carry cap). Automatically detects file truncation (`size < pos`) and Unix log rotation (inode/device change or unlink), flushes after every emitted event, and exits `130` on `SIGINT`. Cannot follow stdin (`-`), directories, or combine with subcommands, `--slurp`, `--null-input`, `--stream`, `--in-place`, `--check`, or `--diff`.

| Option | Description |
| --- | --- |
| `-F`, `--follow` | Follow growing NDJSON, JSON-seq, or raw-line files. |
| `--follow-poll-ms N` | Idle poll interval in milliseconds (default: `25`). |
| `--from-start` | Start reading from byte `0` (default: tail from EOF). |
| `--follow-max-events N` | Stop cleanly with exit `0` after emitting `N` output events. |

## Persistent daemon (`serve`) & MCP server (`mcp`)

### `stury serve`

Runs a persistent request/response server with a bounded LRU cache of compiled queries and parsed schemas (`--max-cache` entries, default `128`, `0` disables; byte cap `min(16 MiB, max_memory / 4)`).

| Option | Description |
| --- | --- |
| `--stdio` | Serve newline-delimited requests over stdin/stdout (mutually exclusive with `--socket`). |
| `--socket PATH` | Listen on a Unix domain socket (Unix only). Atomically binds a temp socket, sets mode `0600`, renames into `PATH`, removes stale sockets safely, refuses live/non-socket paths, and unlinks `PATH` on exit. Per-connection read/write timeout is 30 s. |
| `--max-cache N` | Maximum cached compiled queries and schemas (`0` disables; default `128`). |
| `--max-request-bytes N` | Maximum single request payload in bytes (default: `4194304` / 4 MiB, further capped by `--max-memory`). |

`stury serve` accepts both **NDJSON op objects** (`{"id": 1, "op": "query", ...}` → `{"id": 1, "ok": true, ...}`) and **JSON-RPC 2.0 envelopes** (`{"jsonrpc": "2.0", "id": 1, "method": "query", "params": {...}}`):

| Operation (`op` / `method`) | Key fields / params |
| --- | --- |
| `ping`, `version` | Returns `{version, isa}`. |
| `stats` | Returns `{requests, cache: {entries, max, bytes, hits, misses, evictions}}`. |
| `query` | `filter`, `data`/`raw`/`input`, optional `lang` (`sq` default), `format`, `to`. Returns `{results, cached}` or `{output, cached}`. |
| `validate`, `check` | `data`/`raw`/`input`, optional `format` (delegates to `schema.check` if `schema` is provided). Returns `{valid, format[, error]}`. |
| `convert`, `fmt` | `data`/`raw`/`input`, `from`, `to`, optional `compact`, `sort_keys`. Returns `{output, from, to}`. |
| `diff` | `old` (`a`), `new` (`b`), optional `format`/`from`, `key`, `emit_patch`. Returns `{equal, ops[, patch]}`. |
| `edit` | `data`/`raw`/`input`, `format` (must support CST), and either `patch` (RFC 6902) or `filter` (`sq` update script). Returns `{output, changed}`. |
| `inspect` | `data`/`raw`/`input`, optional `format`. Returns `{format, bytes, root_kind[, len, keys]}`. |
| `schema.check` | `schema`, `data`/`raw`/`input`, optional `format`, `dialect` (`json-schema`, `sql-ddl`, `xsd`). Returns `{valid, error_count, errors, cached}`. |
| `schema.infer` | `data`/`raw`/`input`, optional `format`, `dialect` (`json-schema`, `sql-ddl`). Returns `{schema}`. |

### `stury mcp` / `stury --mcp`

Runs a Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio (accepts `--max-cache`, `--max-request-bytes`, and resource limits; `--socket` is not supported). Automatically handles both newline-delimited JSON-RPC and LSP-style `Content-Length` framing, negotiating protocol versions `2025-03-26` and `2024-11-05`.

- **Methods:** `initialize`, `notifications/initialized` (and other notifications), `ping`, `tools/list`, `tools/call`.
- **Exposed tools:**
  - `stury_query` — evaluate `sq`, `jq`, `sql`, `jsonpath`, `xpath`, or `css` queries.
  - `stury_validate` — validate syntax across supported formats.
  - `stury_convert` — transcode between formats (`compact`, `sort_keys`).
  - `stury_diff` — semantic structural diff and optional RFC 6902 JSON Patch.
  - `stury_inspect` — inspect format, size, root kind, and keys.
  - `stury_schema_check` — validate against JSON Schema, SQL DDL, or XSD.
  - `stury_schema_infer` — infer JSON Schema or SQL DDL from sample data.

## Resource limits

All resource limits take plain positive integers (`>= 1`, no unit suffixes) and can also be set under `[defaults]` in `stury.toml`:

| Option | Description |
| --- | --- |
| `--threads N` | Worker thread count for parallel scans, walks, and `db` import/export (inputs `< 256 KiB` run inline with zero thread-pool overhead). |
| `--max-depth N` | Maximum nesting depth for parsing, schemas, and query compilation/evaluation. |
| `--max-steps N` | Maximum evaluation steps for `sq`/`jq`/nav queries, `check --sq`, and `check --schema`. |
| `--max-nodes N` | Maximum tape/tree nodes per document. |
| `--max-memory N` | Hard memory budget in bytes (bounds file reads, decompression, `--files-from`, baselines, `--follow` carry buffer, XInclude expansion, and `serve`/`mcp` request & cache caps). |

## Exit codes & environment

### Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Success (valid input, equal documents, clean `--check`, or baseline updated). |
| `1` | Falsy last result (`false`/`null`) under `-e`, differences found (`diff`), merge conflict (`merge`), validation/schema/`check --sq` findings, incompatible `schema impact`, or dirty files under `--check`/`--diff`. |
| `2` | CLI usage error, invalid or conflicting flag, config error (`stury.toml`), schema parse error, or I/O open error. |
| `3` | Query, edit script, or PEG grammar compile error. |
| `4` | No output values produced under `-e`/`--exit-status`. |
| `5` | Runtime error, input parse error (`validate`), quarantine circuit-breaker trip, or resource-limit error. |
| `130` | Interrupted by `SIGINT` / `Ctrl-C`. |
| `141` *(Unix `SIGPIPE`)* | Broken stdout pipe (re-raises `SIGPIPE` cleanly on Unix). |

Under `--jq`, `halt_error(N)` exits with caller-specified code `N`.

### Environment variables

| Variable | Effect |
| --- | --- |
| `STURY_CONFIG` | Explicit path to `stury.toml` (used when `--config` and `--no-config` are not passed). |
| `NO_COLOR` | When non-empty, disables automatic ANSI color unless `-C`/`--color always` is set. |
| `CLICOLOR_FORCE` | When non-empty and not `"0"`, enables automatic ANSI color unless `-M`/`--color never` or `NO_COLOR` is set. |
| `CLICOLOR` | When `"0"`, disables automatic ANSI color under `--color auto`. |
| `JQ_COLORS` | Colon-separated SGR color palette used when colorized JSON output is enabled. |
| `COLUMNS` | Terminal width override (`>= 20`, default `120`) for `--table` / `--to table` clamping. |
| `LC_ALL`, `LC_CTYPE`, `LANG` | Checked for `UTF-8` to select Unicode vs. ASCII box borders in `--table`. |

Color precedence: `-C`/`-M`/`--color` > `NO_COLOR` > `CLICOLOR_FORCE` > `CLICOLOR` > TTY detection. Inside `--jq`, the `env` builtin exposes process environment variables.

## Shell completions

Generate completion scripts for any supported shell (`bash`, `zsh`, `fish`, `powershell`/`pwsh`/`ps`, `elvish`):

```sh
stury completions bash       > ~/.local/share/bash-completion/completions/stury
stury completions zsh        > "${fpath[1]}/_stury"
stury completions fish       > ~/.config/fish/completions/stury.fish
stury completions powershell > stury.ps1
stury completions elvish     > ~/.config/elvish/lib/stury.elv
```

See [Installing stury](install.md#shell-completions) for shell profile activation details.

## See also

- [Stury Query (`sq`) Reference](sq/README.md)
- [Library & User Guide](guide.md)
- [Installing stury](install.md)
- [Native Formats (`.sty` & `.dbsty/`)](native.md)
- [Architecture Overview](architecture.md)
- [C API Reference](capi.md)
- [Schema Conformance](schema-conformance.md)
- [Stability Policy](../STABILITY.md)
