# Contributing to stury

Contributions, bug reports, and cohesive pull requests are welcome.

## Toolchain Requirements

- **Rust 1.89.0+** (`rust-version = "1.89"`, `edition = "2024"`). Install via [rustup](https://rustup.rs/).
- **Nightly Rust** (optional, for `make miri`, `make asan`, and `make fuzz-smoke`).
- **WebAssembly targets** (`wasm32-unknown-unknown`, `wasm32-wasip1`) and `wasmtime` (optional, for `make wasm` / `make gate`).
- **`cargo-nextest`** (optional; `make check` uses it automatically when installed).

## Building & Testing

The `Makefile` defines the standard verification targets:

```sh
make check        # fast edit loop: cargo fmt --check, workspace tests, clippy -D warnings
make test         # workspace tests + derive/serde + no_std full/minimal feature-slice tests
make lint         # clippy across 15 feature-slice matrices, rustdoc -D warnings, serde-not-in-default check
make wasm         # wasm32-unknown-unknown (+simd128) & wasm32-wasip1 checks and wasmtime tests
make msrv         # verifies workspace & no_std feature slices under rustc +1.89.0
make gate         # full pre-merge gate: fmt + test + lint + wasm + msrv
make miri         # nightly Miri + strict-provenance + tree-borrows checks
make asan         # nightly AddressSanitizer on lib, integration tests, and dbsty_dst
make fuzz-smoke   # 15s smoke pass across all 24 libFuzzer targets in fuzz/
```

To run a single integration test file or case:

```sh
cargo test --test it layers
cargo test --test it sq_conformance
cargo test --test dbsty_dst
```

To build and test the C99/C11 bindings (`bindings/c`):

```sh
cargo test --manifest-path bindings/c/Cargo.toml
```

## Architectural & Safety Invariants

All contributions must uphold the invariants enforced by CI:

1. **Strict 12-Layer Acyclic DAG (`tests/it/layers.rs`):**
   - Imports flow strictly bottom-up: `kern`, `host` -> `model` -> `io` -> `formats` / `ir` -> `engine` / `lang` -> `ops` -> `api` -> `cli` (see [docs/architecture.md](docs/architecture.md)).
   - Sibling formats under `src/formats/*` never import each other (only `formats::dispatch` and the `yaml -> json` flow fast-path may cross format boundaries).
   - No ambient OS I/O (`std::fs`, `std::net`, `std::env`, `std::process`, `std::thread`, `std::time`, stdio macros) outside `host`, `cli`, and `main.rs`.
   - Zero global or thread-local mutable state (`static mut`, `thread_local!`, `OnceLock`, `LazyLock`, `Mutex`, `Atomic*`, `RefCell`, `UnsafeCell`) anywhere in library modules.
2. **`#![forbid(unsafe_code)]` Core Policy:**
   - All parsers, writers, CST editors, diff/merge, query frontends, optimizer, schema engine, `.sty`, `.dbsty/`, `api`, and `serde_bridge` enforce `#![forbid(unsafe_code)]`.
   - `unsafe` is strictly isolated to SIMD intrinsics (`src/kern`), explicit low-level concurrency/buffer primitives, and the C/Python FFI boundaries (`bindings/`), where `unsafe_op_in_unsafe_fn = "deny"` and `clippy::undocumented_unsafe_blocks = "deny"` are enforced workspace-wide.
   - Any change touching `unsafe` code must pass `make miri` (including `-Zmiri-strict-provenance -Zmiri-tree-borrows`) and `make asan`.
3. **`no_std + alloc` & Opt-In `serde`:**
   - Library modules must compile cleanly with `--no-default-features` across feature slices and on `wasm32-unknown-unknown`.
   - `serde` must remain strictly opt-in (never pulled into default features; enforced by `make lint`).
4. **Fuzzing & Deterministic Simulation Testing:**
   - New parsers, binary codecs, or untrusted-input paths should add or extend a fuzz target in `fuzz/` and pass `make fuzz-smoke`.
   - Storage engine changes (`.dbsty/`) must pass `cargo test --test dbsty_dst` (seeded VOPR DST).

## Commit & PR Guidelines

- **Correctness first:** Strict RFC 8259 JSON, format fidelity, and memory/depth budgets take priority over speedups. Add regression tests for every bug fix and new feature.
- **Commit messages:** Short, plain, capitalized imperative one-liner (~50–75 characters, no `feat:`/`fix:` prefix, no trailing period — e.g. `Add ...`, `Fix ...`, `Optimize ...`).
- **Cohesive batches:** Group related changes into clean, reviewable commits; run `make gate` before opening a PR (docs-only changes do not require a full gate).
- **Documentation & benchmarks:** Do not add unmeasured benchmark numbers or speculative claims to code or documentation.

## License

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE). Third-party attributions are tracked in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
