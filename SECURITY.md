# Security Policy

## Supported Versions

Security fixes ship on the latest `1.x` release line.

| Version | Supported |
| --- | --- |
| `1.x` (latest) | Yes |
| `< 1.0` (0.x Odin line) | No |

## Reporting a Vulnerability

Please report security vulnerabilities privately via [GitHub Security Advisories](https://github.com/filip-41/stury/security/advisories/new) on `filip-41/stury`. Do not open a public issue for an unpatched vulnerability.

Include where possible:

- `stury --version` (or commit SHA), target OS, and CPU architecture
- Exact CLI flags, library entry point, or C/Python API call used
- Minimal reproducer input (or crash / Miri / ASan trace)
- Expected versus actual behavior

## Threat Model & Hardening

`stury` is designed to process untrusted documents, archives, queries, and schemas safely without ambient network access, stack overflows, or unbounded resource amplification.

### Memory Safety & `unsafe` Isolation

- **Core `#![forbid(unsafe_code)]`:** Format parsers/writers, lossless CST editing, diff/merge, query frontends, schema validation/subsumption/codegen, `.sty`, `.dbsty/`, `api`, and `serde_bridge` forbid `unsafe` at compile time.
- **Audited `unsafe` boundaries:** `unsafe` is confined to SIMD kernels (`src/kern`), narrow host concurrency primitives, and the C/Python FFI crates (`bindings/`). Workspace lints enforce `unsafe_op_in_unsafe_fn = "deny"` and `clippy::undocumented_unsafe_blocks = "deny"`.
- **Verification:** `make miri` runs under `-Zmiri-strict-provenance -Zmiri-tree-borrows`, `make asan` runs AddressSanitizer across unit, integration, and `.dbsty/` DST suites, and 24 libFuzzer targets hammer parsers, writers, CST editing, compression, `.sty`, `.dbsty/`, and schemas.
- **FFI panic & poison barriers (`bindings/c`):** Every `extern "C"` entrypoint wraps execution in `ffi_guard!` (`std::panic::catch_unwind`), converting any unexpected panic into `STURY_ERR_PANIC` and poisoning mutable handles (`STURY_ERR_POISONED`) so torn state can never be observed.

### Input Budgets & Anti-Amplification Controls

- **Structural & execution limits:** Parsers and query engines enforce explicit depth (`max_depth`), node (`max_nodes`), step (`max_steps`), call-depth (`max_call_depth`), and memory (`max_memory` / dynamic `BudgetPool`) ceilings. The `jq`/`sq` bytecode VM (`JqVm`) and XML parser execute iteratively to prevent call-stack exhaustion.
- **Decompression & expansion caps:** Block decompression (`.sty`, Parquet, Arrow, gzip/zstd/LZ4/Snappy, `.xlsx`/`.ods` ZIP members, `.dbsty/` WAL/VLog) enforces explicit uncompressed ceilings and ratio caps (e.g. `MAX_DECOMP_RATIO = 256` with `MIN_DECOMP_ALLOWANCE = 64 KiB` in `.sty`), rejecting decompression bombs before allocation. YAML alias and XML internal entity expansions enforce cumulative byte budgets.
- **Fallible allocation & `wasm32` safety:** Binary container readers (`.sty`, `.dbsty/`, Parquet, Arrow, CBOR, MessagePack) use checked arithmetic and `try_reserve_exact` on untrusted lengths before allocating, preventing OOM panics from forged headers.
- **Zero-panic checksum verification:** `.sty` headers/pages/footers/trailers/CST slabs and `.dbsty/` superblocks/WAL/VLog/B+Tree/MANIFEST/`.sidx` frames verify masked Castagnoli CRC32C checksums and reject non-zero reserved fields.

### Offline Resolution & Filesystem Jailing

- **No XXE or network fetches:** XML parsing never resolves external entities or external DTD URIs. Schema compilation (`SchemaResolver`) defaults to `EmptyResolver` (strictly offline); local URIs require explicit mapping and enforce cycle detection (`SchemaError::CyclicInclude`).
- **Root-jailed `stury.toml`:** Project configuration enforces a 16 MiB file cap (`MAX_CONFIG_BYTES`), strict key validation, and directory-scoped rule resolution without executing arbitrary code.
- **Root-jailed XInclude (`--xinclude`):** Disabled by default. When enabled, URI schemes (`http:`, `file:`, `://`) are rejected, included paths are validated both lexically and after symlink canonicalization against the base root directory (`--xinclude-base`), cycles are rejected, `<xi:fallback>` applies only to missing contained files, and depth (`32`), include count (`256`), and total byte (`16 MiB`, clamped by `--max-memory`) limits apply.
- **Explicit host capabilities:** Library modules have zero ambient `std::fs`, `std::net`, `std::env`, or `std::process` access (enforced by `tests/it/layers.rs`); all I/O flows through caller-injected `stury::host` traits.

## Release Verification

Official GitHub Release archives (`linux-x86_64`, `linux-aarch64`, `linux-x86_64-musl`, `linux-aarch64-musl`, `macos-aarch64`, `macos-x86_64`, `windows-x86_64`) ship with `.sha256` checksums and GitHub Artifact Attestations:

```sh
gh attestation verify stury-<version>-linux-x86_64-musl.tar.gz --repo filip-41/stury
```
