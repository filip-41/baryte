# Stability Policy

`stury` `0.6.x` is pre-1.0 while the Rust rewrite matures toward `1.0.0`. Starting with **`1.0.0`**, Semantic Versioning (`MAJOR.MINOR.PATCH`) will formally freeze the `stury` CLI, the public Rust facade (`stury::*`), the versioned C99/C11 ABI (`STURY_ABI_VERSION`), and the `.sty` / `.dbsty/` on-disk wire formats. The compatibility contracts below describe the target surface maintained across `0.6.x` and guaranteed in `1.0.0`.

## Versioning Guarantees (`1.x`)

- **Patch releases (`1.x.y`):** Bug fixes, security hardening, performance improvements, and diagnostic refinements with no breaking changes to stable surfaces.
- **Minor releases (`1.x.0`):** Backward-compatible additions (new formats, flags, builtins, Rust API items, additive C ABI functions, or optional wire capability bits).
- **Major releases (`2.0.0`):** Required for breaking changes to stable CLI contracts, public Rust APIs, C ABI signatures/discriminants, or incompatible wire format majors.

Security fixes follow [SECURITY.md](SECURITY.md) and may tighten malformed-input validation or default anti-DoS limits in any release.

## Surface-by-Surface Stability

### 1. Command-Line Interface (`stury`)

- **Core subcommands & flags:** Default `sq` querying, `--jq` (jq 1.8.2 parity floor and `0–5` / `130` / `141` / `halt_error(N)` exit codes), `--sql`, `--jsonpath`, `--xpath`, `--css`, `--peg`, and subcommands (`validate`/`check`, `fmt`, `edit`, `patch`, `diff`, `merge`, `inspect`, `schema`, `db`, `config`, `repl`, `serve`, `mcp`, `completions`, `help`) maintain backward-compatible flag semantics across `1.x`.
- **Machine-readable reports:** `--report json`, `sarif` (SARIF v2.1.0), `github`, `gitlab`, and `junit` preserve top-level schemas and diagnostic codes across `1.x`; additive fields and new diagnostic codes may be introduced in minor releases.
- **Project configuration (`stury.toml`):** `version = 1` schema remains backward-compatible across `1.x`.
- **Human-readable stderr wording & `--explain` text:** Informational diagnostics and plan pretty-printing are not a machine-parsing contract and may improve in any release.

### 2. Rust Public Facade (`stury::*`)

- **Stable surface:** Crate-root facade functions (`sniff`, `validate`, `validate_with_options`, `format`, `convert`, `convert_with_read_options`, `edit`, `diff`, `diff_formats`, `patch`, `merge`), `stury::Error` / `ErrorKind`, `FormatId` / `FormatCaps`, `ReadOptions` / `WriteOptions`, `EditSession`, `QueryEngine`, `SchemaDoc` and `ops::schema::*`, `DbEngine` and `ops::store::*`, `host::*`, `SturyDecode` / `SturyEncode` (`derive`), and `serde_bridge` (`serde`).
- **Extensible enums & option structs:** Public enums (`FormatId`, `ErrorKind`, `QueryError`, `SchemaError`, `StyError`, `DbError`, `IsaTier`, etc.) and select option structs are marked `#[non_exhaustive]` so minor releases can add variants or fields safely.
- **Hidden internals:** Modules marked `#[doc(hidden)]` (`engine`, `io`, `ir`, `kern`, `lang`) are internal implementation details and carry no SemVer guarantee.

### 3. C99/C11 ABI (`bindings/c/include/stury.h` / `libstury_c`)

- **`STURY_ABI_VERSION == 1`:** All 52 exported `stury_*` symbols, error code ordinals (`STURY_OK`..`STURY_ERR_PANIC`), format ordinals (`STURY_FORMAT_JSON`..`STURY_FORMAT_STY`), node kind ordinals, flag bit positions, and opaque handle semantics (`stury_doc_t`, `StuCursorV1`, `stury_edit_t`, `stury_schema_t`, `stury_db_t`, `stury_db_read_t`, `stury_db_write_t`) remain ABI-compatible across `1.x`.
- **Apache Arrow C Data & C Stream:** `ArrowSchema`, `ArrowArray`, and `ArrowArrayStream` match the official Apache Arrow C ABI verbatim.
- Minor releases may add new `stury_*` symbols without bumping `STURY_ABI_VERSION`; breaking ABI changes bump `STURY_ABI_VERSION` and major version together.

### 4. Native On-Disk Formats (`.sty` & `.dbsty/`)

- **`.sty` (`STYF v1.0`):** `MAJOR_VERSION = 1`, `MINOR_VERSION = 0`. Every `1.x` reader reads all valid `STYF 1.0` files. Forward compatibility is governed by the 64-bit capability mask: bits `0..31` are mandatory reader capabilities (unknown required bits return `StyError::UnsupportedCapability`), and bits `32..63` are optional hints (safely skipped by older `1.x` readers).
- **`.dbsty/` (v1.0):** Superblock (`DBSTYSB1` v1), lock frame (`DBSTYLK1` v1), WAL (`WBTX`), Manifest (`MNFE` v1), CoW B+Tree (`DBPG`), and `.sidx` (`STYS` v1) wire formats remain readable across `1.x`. WAL and Manifest records reserve high ignorable-tag bits (`0x80` / `0x8000`) for backward-compatible minor extensions.

### 5. Minimum Supported Rust Version (MSRV)

- `stury` targets **Rust 1.89.0** (`edition = "2024"`), verified continuously by `make msrv` and CI.
- Raising the MSRV is treated as a minor-version change (`1.x.0`), never a patch release, and is announced clearly in [CHANGELOG.md](CHANGELOG.md).
