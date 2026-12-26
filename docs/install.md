# Installing stury

`stury` 1.0 ships as a standalone native CLI binary, a Rust library crate (`crates.io`), a Python package with zero-copy Arrow PyCapsule bindings, a C99/C11 shared/static library (`libstury_c`), container images, Nix flake, and WebAssembly (`wasm32-unknown-unknown` / WASI) artifacts.

## CLI Binary

### GitHub Releases

Prebuilt release archives (including static Linux `musl` tarballs), `.sha256` checksums, and GitHub Artifact Attestations are published on [GitHub Releases](https://github.com/filip-41/stury/releases).

```sh
# Example: static Linux musl tarball
ver=1.0.0
arch=x86_64 # or aarch64
curl -fsSLO "https://github.com/filip-41/stury/releases/download/v${ver}/stury-${ver}-linux-${arch}-musl.tar.gz"
curl -fsSLO "https://github.com/filip-41/stury/releases/download/v${ver}/stury-${ver}-linux-${arch}-musl.tar.gz.sha256"
sha256sum -c "stury-${ver}-linux-${arch}-musl.tar.gz.sha256"
tar -xzf "stury-${ver}-linux-${arch}-musl.tar.gz"
sudo install -m 755 "stury-${ver}-linux-${arch}-musl/stury" /usr/local/bin/stury
```

Verify release provenance with the GitHub CLI:

```sh
gh attestation verify "stury-${ver}-linux-${arch}-musl.tar.gz" --repo filip-41/stury
```

### Cargo (`crates.io`)

Requires Rust **1.89.0** or later (`edition = "2024"`):

```sh
cargo install stury --locked
```

### Homebrew (macOS & Linux)

```sh
brew install filip-41/tap/stury
```

### Docker / OCI Container (GHCR)

```sh
echo '{"name":"ada","age":36}' | docker run --rm -i ghcr.io/filip-41/stury 'input.name'
docker run --rm -v "$PWD:/work:ro" -w /work ghcr.io/filip-41/stury check config.yaml
```

### Nix (Flakes)

```sh
nix run github:filip-41/stury -- --version
nix profile install github:filip-41/stury
```

### Shell Completions

`stury completions` generates completion scripts for `bash`, `zsh`, `fish`, `powershell`, and `elvish` (see also [CLI Reference](cli.md#shell-completions)):

```sh
# Bash
stury completions bash       > ~/.local/share/bash-completion/completions/stury

# Zsh (ensure the target directory is in $fpath before compinit)
stury completions zsh        > "${fpath[1]}/_stury"

# Fish
stury completions fish       > ~/.config/fish/completions/stury.fish

# PowerShell (source from $PROFILE)
stury completions powershell > stury.ps1

# Elvish
stury completions elvish     > ~/.config/elvish/lib/stury.elv
```

## Rust Library (`crates.io`)

```sh
cargo add stury
```

For `no_std + alloc` or minimal feature slices (e.g. JSON + CST only):

```toml
[dependencies]
stury = { version = "1", default-features = false, features = ["fmt-json", "cst"] }
```

To enable the zero-`syn` derive macros (`#[derive(SturyDecode, SturyEncode)]`) or the opt-in `serde` bridge:

```toml
[dependencies]
stury = { version = "1", features = ["derive"] }
# or:
stury = { version = "1", features = ["serde"] }
```

## Python (`pip` / `uv`)

Prebuilt free-threaded Python wheels (CPython 3.10+, including free-threaded builds, with zero-copy Apache Arrow PyCapsule interop for Polars, PyArrow, DuckDB, and Pandas without requiring `pyarrow` at install time):

```sh
uv pip install stury
# or:
pip install stury
```

To install or run the CLI via `uv`:

```sh
uv tool install stury
uvx stury --version
```

## C99/C11 Shared & Static Library (`libstury_c`)

Build `libstury_c` (`cdylib` and `staticlib`) from the repository checkout alongside the public header [`bindings/c/include/stury.h`](../bindings/c/include/stury.h):

```sh
cargo build --manifest-path bindings/c/Cargo.toml --release
```

This produces:

- Header: `bindings/c/include/stury.h`
- Shared library: `bindings/c/target/release/libstury_c.{so,dylib}` (or `stury_c.dll` on Windows with `bindings/c/stury.def`)
- Static library: `bindings/c/target/release/libstury_c.a` (or `stury_c.lib`)

See [C API Reference](capi.md#building--linking) for exact C99 compiler and linker flags.

## WebAssembly (`wasm32-unknown-unknown` & WASI)

`stury` builds cleanly for both browser Wasm (`wasm32-unknown-unknown`, `no_std + alloc`) and WASI Preview 1 (`wasm32-wasip1`):

```sh
rustup target add wasm32-unknown-unknown wasm32-wasip1

# Freestanding library for browser Wasm with Wasm SIMD128:
CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --lib --release --target wasm32-unknown-unknown \
  --no-default-features --features fmt-json,cst,query-core

# WASI CLI / std build:
cargo build --release --target wasm32-wasip1
```

Note: native C compression (`io-zstd-c`) and `zlib-rs` are automatically excluded on `target_family = "wasm"`; pure-Rust `miniz_oxide` (`io-gzip`) and `ruzstd` (`io-zstd`) work identically on Wasm.

## CI Integrations

### GitHub Action

Pin the action to an immutable release tag:

```yaml
steps:
  - uses: actions/checkout@v4
  - uses: filip-41/stury@v1.0.0
    with:
      command: check
      args: "--schema schemas/deploy.schema.json deploy/"
```

Upload SARIF findings to GitHub Code Scanning:

```yaml
steps:
  - uses: actions/checkout@v4
  - uses: filip-41/stury@v1.0.0
    id: stury
    with:
      command: check
      args: "config/"
      sarif-file: results/stury.sarif
  - uses: github/codeql-action/upload-sarif@v3
    if: always() && steps.stury.outputs.sarif-file != ''
    with:
      sarif_file: ${{ steps.stury.outputs.sarif-file }}
```

### `pre-commit` Hooks

```yaml
repos:
  - repo: https://github.com/filip-41/stury
    rev: v1.0.0
    hooks:
      - id: stury-check
      - id: stury-fmt-check
```

## Building from Source

Install Rust **1.89.0+**, clone the repository, and build:

```sh
cargo build --profile release-cli --bin stury
```

For full verification (formatting, workspace tests, feature-slice clippy, Wasm checks, and MSRV), run:

```sh
make gate
```
