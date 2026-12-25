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
	cargo test --lib --no-default-features --features cst
	cargo test --lib --no-default-features --features cst,fmt-json,fmt-yaml,fmt-xml
	cargo test --lib --no-default-features --features cst,fmt-json,fmt-yaml,fmt-xml,engine-nav,lang-nav
	cargo test --lib --no-default-features --features engine-vec
	cargo test --lib --no-default-features --features engine-peg,lang-peg
	cargo test --lib --no-default-features --features lang-jq
	cargo test --lib --no-default-features --features engine-vec,lang-jq
	cargo test --lib --no-default-features --features ops-query,lang-jq
	cargo test --lib --no-default-features --features fmt-csv,fmt-parquet,engine-vec
	cargo test --lib --no-default-features --features fmt-json,fmt-csv,fmt-parquet,engine-vec,lang-sql,ops-query

lint:
	cargo clippy --all-targets -- -D warnings
	cargo clippy --all-targets --no-default-features --features std -- -D warnings
	cargo clippy --lib --no-default-features -- -D warnings
	cargo clippy --lib --no-default-features --features fmt-json -- -D warnings
	cargo clippy --lib --no-default-features --features cst -- -D warnings
	cargo clippy --lib --no-default-features --features cst,fmt-json,fmt-yaml,fmt-xml -- -D warnings
	cargo clippy --lib --no-default-features --features cst,fmt-json,fmt-yaml,fmt-xml,engine-nav,lang-nav -- -D warnings
	cargo clippy --lib --no-default-features --features engine-vec -- -D warnings
	cargo clippy --lib --no-default-features --features engine-peg -- -D warnings
	cargo clippy --lib --no-default-features --features engine-peg,lang-peg -- -D warnings
	cargo clippy --lib --no-default-features --features lang-peg -- -D warnings
	cargo clippy --lib --no-default-features --features lang-jq -- -D warnings
	cargo clippy --lib --no-default-features --features engine-vec,lang-jq -- -D warnings
	cargo clippy --lib --no-default-features --features ops-query,lang-jq -- -D warnings
	cargo clippy --lib --no-default-features --features fmt-csv,fmt-parquet,engine-vec -- -D warnings
	cargo clippy --lib --no-default-features --features fmt-json,fmt-csv,fmt-parquet,engine-vec,lang-sql,ops-query -- -D warnings
	RUSTFLAGS="-D missing-docs" cargo check --lib
	RUSTDOCFLAGS="-D warnings" cargo doc --no-deps

wasm:
	cargo check --lib --no-default-features --target wasm32-unknown-unknown
	cargo check --lib --no-default-features --features fmt-json --target wasm32-unknown-unknown
	RUSTFLAGS="-C target-feature=+simd128" cargo check --lib --no-default-features --features fmt-json --target wasm32-unknown-unknown
	cargo check --lib --no-default-features --features cst,fmt-json,fmt-yaml,fmt-xml --target wasm32-unknown-unknown
	cargo check --lib --no-default-features --features cst,fmt-json,fmt-yaml,fmt-xml,engine-nav,lang-nav --target wasm32-unknown-unknown
	cargo check --lib --no-default-features --features fmt-csv,fmt-parquet,engine-vec --target wasm32-unknown-unknown
	cargo check --lib --no-default-features --features engine-peg --target wasm32-unknown-unknown
	cargo check --lib --no-default-features --features engine-peg,lang-peg --target wasm32-unknown-unknown
	cargo check --lib --no-default-features --features lang-jq --target wasm32-unknown-unknown
	cargo check --lib --no-default-features --features engine-vec,lang-jq --target wasm32-unknown-unknown
	cargo check --lib --no-default-features --features ops-query,lang-jq --target wasm32-unknown-unknown
	RUSTFLAGS="-C target-feature=+simd128" cargo check --lib --no-default-features --features fmt-csv,fmt-parquet,engine-vec --target wasm32-unknown-unknown
	cargo check --lib --no-default-features --features fmt-json,fmt-csv,fmt-parquet,engine-vec,lang-sql,ops-query --target wasm32-unknown-unknown
	cargo check --target wasm32-wasip1
	@if command -v wasmtime >/dev/null 2>&1; then \
		CARGO_TARGET_WASM32_WASIP1_RUNNER=wasmtime cargo test --lib --target wasm32-wasip1 && \
		CARGO_TARGET_WASM32_WASIP1_RUNNER=wasmtime cargo test --lib --no-default-features --features fmt-json --target wasm32-wasip1 && \
		RUSTFLAGS="-C target-feature=+simd128" CARGO_TARGET_WASM32_WASIP1_RUNNER=wasmtime cargo test --lib --target wasm32-wasip1; \
	fi

miri:
	cargo +nightly miri test --lib --no-default-features --features std,cst,fmt-json,fmt-yaml,fmt-xml,fmt-csv,fmt-parquet,engine-vec
	cargo +nightly miri test --lib --no-default-features --features cst,fmt-json,fmt-yaml,fmt-xml
	MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-tree-borrows" cargo +nightly miri test --lib --no-default-features --features std,cst,fmt-json,fmt-yaml,fmt-xml,fmt-csv,fmt-parquet,engine-vec
	MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-tree-borrows" cargo +nightly miri test --lib --no-default-features --features cst,fmt-json,fmt-yaml,fmt-xml

asan:
	RUSTFLAGS="-Zsanitizer=address" cargo +nightly test --lib --test conformance --test csv_conformance --test parquet_conformance --test engine_conformance --test dialect_conformance --test cst_jsonc --test cst_yaml --test cst_xml -Zbuild-std --target $(HOST_TARGET)

fuzz-smoke:
	cargo +nightly fuzz run json_parallel -- -dict=fuzz/dicts/json.dict -max_total_time=15 -max_len=4096
	cargo +nightly fuzz run json_stream_and_skip -- -dict=fuzz/dicts/json.dict -max_total_time=15 -max_len=4096
	cargo +nightly fuzz run csv_parse -- -max_total_time=15 -max_len=4096
	cargo +nightly fuzz run parquet_parse -- -max_total_time=15 -max_len=4096
	cargo +nightly fuzz run cst_roundtrip_and_edit -- -dict=fuzz/dicts/cst.dict -max_total_time=15 -max_len=8192
	cargo +nightly fuzz run ndjson_project -- -dict=fuzz/dicts/json.dict -max_total_time=15 -max_len=4096
	cargo +nightly fuzz run jq_parse -- -max_total_time=15 -max_len=4096

clean:
	cargo clean
