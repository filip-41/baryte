.DEFAULT_GOAL := check
.PHONY: check fmt test lint wasm miri asan clean

HOST_TARGET := $(shell rustc -vV | sed -n 's/^host: //p')

check: fmt test lint wasm

fmt:
	cargo fmt --all -- --check

test:
	cargo test
	cargo test --lib --no-default-features

lint:
	cargo clippy --all-targets -- -D warnings
	cargo clippy --lib --no-default-features -- -D warnings

wasm:
	cargo check --lib --no-default-features --target wasm32-unknown-unknown
	cargo check --target wasm32-wasip1

miri:
	cargo +nightly miri test --lib
	cargo +nightly miri test --lib --no-default-features

asan:
	RUSTFLAGS="-Zsanitizer=address" cargo +nightly test --lib -Zbuild-std --target $(HOST_TARGET)

clean:
	cargo clean
