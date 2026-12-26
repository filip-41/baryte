.DEFAULT_GOAL := check
.PHONY: check gate fmt test lint wasm msrv miri asan fuzz-smoke release-check check-docs clean

HOST_TARGET := $(shell rustc -vV | sed -n 's/^host: //p')
HOST_TARGET_ENV := $(shell echo $(HOST_TARGET) | tr 'a-z-' 'A-Z_')
NO_STD_ALL := cst,fmt-json,fmt-csv,fmt-parquet,fmt-arrow,fmt-sty,dbsty,fmt-sheet,fmt-yaml,fmt-xml,fmt-html,fmt-config,fmt-binary,query-nav,query-peg,query-core,schema,io-gzip,io-zstd
NO_STD_TEST := $(NO_STD_ALL)
ASAN_TESTS := --lib --test it --test dbsty_dst

check: fmt
	@if command -v cargo-nextest >/dev/null 2>&1; then cargo nextest run --workspace; else cargo test --workspace; fi
	cargo clippy --workspace --all-targets -- -D warnings

gate: fmt test lint wasm msrv release-check

release-check:
	python3 tools/release_check.py

check-docs:
	cargo build --bin stury
	python3 tools/check_cli_docs.py --bin target/debug/stury

msrv:
	@if rustup toolchain list | grep -q '^1\.89\.0'; then \
		CARGO_TARGET_DIR=target/msrv cargo +1.89.0 check --workspace --all-targets && \
		CARGO_TARGET_DIR=target/msrv cargo +1.89.0 check --workspace --all-features --all-targets && \
		CARGO_TARGET_DIR=target/msrv cargo +1.89.0 check --workspace --features derive,serde && \
		CARGO_TARGET_DIR=target/msrv cargo +1.89.0 check --all-targets --no-default-features --features std && \
		CARGO_TARGET_DIR=target/msrv cargo +1.89.0 check --lib --no-default-features && \
		CARGO_TARGET_DIR=target/msrv cargo +1.89.0 check --lib --no-default-features --features schema && \
		CARGO_TARGET_DIR=target/msrv cargo +1.89.0 check --lib --no-default-features --features $(NO_STD_ALL); \
	fi

fmt:
	cargo fmt --all -- --check
	cargo fmt --manifest-path fuzz/Cargo.toml -- --check

test:
	cargo test --workspace
	cargo test --features derive,serde --test it -- derive_conformance
	cargo test --lib --no-default-features --features serde,fmt-json
	cargo test --lib --no-default-features --features $(NO_STD_TEST)
	cargo test --lib --no-default-features

lint:
	cargo clippy --workspace --all-targets -- -D warnings
	cargo clippy --workspace --all-features --all-targets -- -D warnings
	cargo clippy --all-targets --no-default-features --features std -- -D warnings
	cargo clippy --lib --no-default-features -- -D warnings
	cargo clippy --lib --no-default-features --features fmt-json -- -D warnings
	cargo clippy --lib --no-default-features --features fmt-config,fmt-html,cst -- -D warnings
	cargo clippy --lib --no-default-features --features fmt-binary,fmt-arrow,fmt-sheet -- -D warnings
	cargo clippy --lib --no-default-features --features fmt-sty -- -D warnings
	cargo clippy --lib --no-default-features --features dbsty -- -D warnings
	cargo clippy --lib --no-default-features --features cst,fmt-json,fmt-yaml,fmt-xml,query-nav -- -D warnings
	cargo clippy --lib --no-default-features --features query-core -- -D warnings
	cargo clippy --lib --no-default-features --features schema-validate -- -D warnings
	cargo clippy --lib --no-default-features --features schema -- -D warnings
	cargo clippy --lib --no-default-features --features derive -- -D warnings
	cargo clippy --lib --no-default-features --features serde,fmt-json -- -D warnings
	@if cargo tree -e normal | grep -iq serde; then echo "error: serde must stay opt-in (not in default features)" >&2; exit 1; fi
	RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace --all-features
	cargo clippy --manifest-path fuzz/Cargo.toml -- -D warnings

wasm:
	cargo check --lib --no-default-features --target wasm32-unknown-unknown
	cargo check --lib --no-default-features --features fmt-json --target wasm32-unknown-unknown
	cargo check --lib --no-default-features --features fmt-sheet --target wasm32-unknown-unknown
	cargo check --lib --no-default-features --features fmt-binary,fmt-arrow,fmt-sheet --target wasm32-unknown-unknown
	cargo check --lib --no-default-features --features fmt-sty --target wasm32-unknown-unknown
	cargo check --lib --no-default-features --features dbsty --target wasm32-unknown-unknown
	cargo check --lib --no-default-features --features schema-validate --target wasm32-unknown-unknown
	cargo check --lib --no-default-features --features schema --target wasm32-unknown-unknown
	cargo check --lib --no-default-features --features derive,serde --target wasm32-unknown-unknown
	cargo check --lib --no-default-features --features $(NO_STD_ALL) --target wasm32-unknown-unknown
	CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS="-C target-feature=+simd128" cargo check --lib --no-default-features --features $(NO_STD_ALL) --target wasm32-unknown-unknown
	cargo check --target wasm32-wasip1
	cargo check --target wasm32-wasip1 --no-default-features --features $(NO_STD_ALL)
	cargo clippy --lib --target wasm32-unknown-unknown -- -D warnings
	@if command -v wasmtime >/dev/null 2>&1; then \
		CARGO_TARGET_WASM32_WASIP1_RUNNER=wasmtime cargo test --lib --target wasm32-wasip1 && \
		CARGO_TARGET_WASM32_WASIP1_RUSTFLAGS="-C target-feature=+simd128" CARGO_TARGET_WASM32_WASIP1_RUNNER=wasmtime cargo test --lib --target wasm32-wasip1; \
	fi

miri:
	cargo +nightly miri test --lib --no-default-features --features std,$(NO_STD_ALL),serde
	cargo +nightly miri test --lib --no-default-features --features cst,fmt-json,fmt-yaml,fmt-xml
	MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-tree-borrows" cargo +nightly miri test --lib --no-default-features --features std,$(NO_STD_ALL),serde
	MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-tree-borrows" cargo +nightly miri test --lib --no-default-features --features cst,fmt-json,fmt-yaml,fmt-xml

asan:
	env CARGO_TARGET_$(HOST_TARGET_ENV)_RUSTFLAGS="-Zsanitizer=address" cargo +nightly test $(ASAN_TESTS) -Zbuild-std --target $(HOST_TARGET)

fuzz-smoke:
	@for spec in \
		json_parallel:json:4096 \
		json_stream_and_skip:json:4096 \
		csv_parse::4096 \
		parquet_parse:parquet:4096 \
		cst_roundtrip_and_edit:cst:8192 \
		ndjson_project:json:4096 \
		nav_parse:nav:4096 \
		hash_join::4096 \
		sql_parse:sql:4096 \
		peg_parse:peg:4096 \
		jq_parse:jq:4096 \
		sq_parse:sq:8192 \
		write_and_escape:json:8192 \
		fuzz_sheet_zip_formula::8192 \
		fuzz_diff_merge:cst:8192 \
		fuzz_html_parse_rewrite::8192 \
		fuzz_config_cst_edit:cst:8192 \
		fuzz_writers_transcode:json:8192 \
		fuzz_binary_arrow::8192 \
		fuzz_sty::8192 \
		fuzz_dbsty::8192 \
		fuzz_compress::16384 \
		fuzz_cursor_serde:json:8192 \
		fuzz_schema:json:8192; do \
		target=$${spec%%:*}; rest=$${spec#*:}; dict=$${rest%%:*}; maxlen=$${rest#*:}; \
		dflag=""; if [ -n "$$dict" ] && [ -f "fuzz/dicts/$$dict.dict" ]; then dflag="-dict=fuzz/dicts/$$dict.dict"; fi; \
		cargo +nightly fuzz run $$target -- $$dflag -max_total_time=15 -max_len=$$maxlen || exit 1; \
	done

clean:
	cargo clean
