.DEFAULT_GOAL := check
.PHONY: check gate fmt test lint wasm msrv miri asan fuzz-smoke clean

HOST_TARGET := $(shell rustc -vV | sed -n 's/^host: //p')
NO_STD_ALL := cst,fmt-json,fmt-csv,fmt-yaml,fmt-xml,fmt-parquet,engine-vec,engine-nav,engine-peg,lang-nav,lang-sql,lang-peg,lang-jq,lang-sq,ops-query
NO_STD_TEST := $(NO_STD_ALL)
ASAN_TESTS := --lib --test conformance --test csv_conformance --test parquet_conformance --test engine_conformance --test dialect_conformance --test cst_jsonc --test cst_yaml --test cst_xml --test join_conformance --test nav_conformance --test sql_conformance --test peg_conformance --test jq_conformance --test sq_conformance --test cli_conformance --test layers --test fuzz_regressions

check: fmt
	@if command -v cargo-nextest >/dev/null 2>&1; then cargo nextest run; else cargo test; fi
	cargo clippy --all-targets -- -D warnings

gate: fmt test lint wasm msrv

msrv:
	@if rustup toolchain list | grep -q '^1\.89\.0'; then \
		cargo +1.89.0 check --all-targets && \
		cargo +1.89.0 check --all-targets --no-default-features --features std && \
		cargo +1.89.0 check --lib --no-default-features && \
		cargo +1.89.0 check --lib --no-default-features --features $(NO_STD_ALL); \
	fi

fmt:
	cargo fmt --all -- --check
	cargo fmt --manifest-path fuzz/Cargo.toml -- --check

test:
	cargo test
	cargo test --lib --no-default-features --features $(NO_STD_TEST)
	cargo test --lib --no-default-features

lint:
	cargo clippy --all-targets -- -D warnings
	cargo clippy --all-targets --no-default-features --features std -- -D warnings
	cargo clippy --lib --no-default-features -- -D warnings
	cargo clippy --lib --no-default-features --features cst,fmt-json,fmt-yaml,fmt-xml,engine-nav,lang-nav -- -D warnings
	cargo clippy --lib --no-default-features --features fmt-csv,fmt-parquet,engine-vec,lang-sql,ops-query -- -D warnings
	cargo clippy --lib --no-default-features --features engine-peg,lang-peg,lang-jq,lang-sq -- -D warnings
	RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
	cargo clippy --manifest-path fuzz/Cargo.toml -- -D warnings

wasm:
	cargo check --lib --no-default-features --target wasm32-unknown-unknown
	cargo check --lib --no-default-features --features $(NO_STD_ALL) --target wasm32-unknown-unknown
	RUSTFLAGS="-C target-feature=+simd128" cargo check --lib --no-default-features --features $(NO_STD_ALL) --target wasm32-unknown-unknown
	cargo check --target wasm32-wasip1
	cargo clippy --lib --target wasm32-unknown-unknown -- -D warnings
	@if command -v wasmtime >/dev/null 2>&1; then \
		CARGO_TARGET_WASM32_WASIP1_RUNNER=wasmtime cargo test --lib --target wasm32-wasip1 && \
		RUSTFLAGS="-C target-feature=+simd128" CARGO_TARGET_WASM32_WASIP1_RUNNER=wasmtime cargo test --lib --target wasm32-wasip1; \
	fi

miri:
	cargo +nightly miri test --lib --no-default-features --features std,$(NO_STD_ALL)
	cargo +nightly miri test --lib --no-default-features --features cst,fmt-json,fmt-yaml,fmt-xml
	MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-tree-borrows" cargo +nightly miri test --lib --no-default-features --features std,$(NO_STD_ALL)
	MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-tree-borrows" cargo +nightly miri test --lib --no-default-features --features cst,fmt-json,fmt-yaml,fmt-xml

asan:
	RUSTFLAGS="-Zsanitizer=address" cargo +nightly test $(ASAN_TESTS) -Zbuild-std --target $(HOST_TARGET)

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
		write_and_escape:json:8192; do \
		target=$${spec%%:*}; rest=$${spec#*:}; dict=$${rest%%:*}; maxlen=$${rest#*:}; \
		dflag=""; if [ -n "$$dict" ] && [ -f "fuzz/dicts/$$dict.dict" ]; then dflag="-dict=fuzz/dicts/$$dict.dict"; fi; \
		cargo +nightly fuzz run $$target -- $$dflag -max_total_time=15 -max_len=$$maxlen || exit 1; \
	done

clean:
	cargo clean
