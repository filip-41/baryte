.DEFAULT_GOAL := check
.PHONY: check fmt test lint wasm miri asan fuzz-smoke clean

HOST_TARGET := $(shell rustc -vV | sed -n 's/^host: //p')

check: fmt test lint wasm

fmt:
	cargo fmt --all -- --check

test:
	cargo test
	cargo test --no-default-features --features std
	cargo test --lib --no-default-features
	cargo test --lib --no-default-features --features fmt-json

lint:
	cargo clippy --all-targets -- -D warnings
	cargo clippy --all-targets --no-default-features --features std -- -D warnings
	cargo clippy --lib --no-default-features -- -D warnings
	cargo clippy --lib --no-default-features --features fmt-json -- -D warnings

wasm:
	cargo check --lib --no-default-features --target wasm32-unknown-unknown
	cargo check --lib --no-default-features --features fmt-json --target wasm32-unknown-unknown
	RUSTFLAGS="-C target-feature=+simd128" cargo check --lib --no-default-features --features fmt-json --target wasm32-unknown-unknown
	cargo check --target wasm32-wasip1
	@if command -v wasmtime >/dev/null 2>&1; then \
		CARGO_TARGET_WASM32_WASIP1_RUNNER=wasmtime cargo test --lib --target wasm32-wasip1 && \
		CARGO_TARGET_WASM32_WASIP1_RUNNER=wasmtime cargo test --lib --no-default-features --features fmt-json --target wasm32-wasip1 && \
		RUSTFLAGS="-C target-feature=+simd128" CARGO_TARGET_WASM32_WASIP1_RUNNER=wasmtime cargo test --lib --target wasm32-wasip1; \
	fi

miri:
	cargo +nightly miri test --lib
	cargo +nightly miri test --lib --no-default-features --features fmt-json
	MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-tree-borrows" cargo +nightly miri test --lib
	MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-tree-borrows" cargo +nightly miri test --lib --no-default-features --features fmt-json

asan:
	RUSTFLAGS="-Zsanitizer=address" cargo +nightly test --lib --test conformance -Zbuild-std --target $(HOST_TARGET)

fuzz-smoke:
	cargo +nightly fuzz run json_parallel -- -dict=fuzz/dicts/json.dict -max_total_time=15 -max_len=4096
	cargo +nightly fuzz run json_stream_and_skip -- -dict=fuzz/dicts/json.dict -max_total_time=15 -max_len=4096

clean:
	cargo clean
