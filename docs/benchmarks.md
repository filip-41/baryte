# Benchmarks

All measurements below were produced directly by the tracked [`bench/`](../bench/README.md) harness (`stury-bench`) on the current repository tree (`0.6.0`) with **100% verified output parity** across every external peer.

- **Platform:** Apple M5 Max (`macos` / `aarch64` / `arm64-neon`), 18 logical CPUs
- **Build:** `cargo build --profile release-cli --bin stury` and `cargo build --release --manifest-path bench/Cargo.toml` (`lto = "fat"`, `codegen-units = 1`)
- **Methodology:** Interleaved CLI rounds (parity verified on warmup, timed with `Stdio::null()`), `wait4` per-child `Peak RSS`, macOS `proc_pid_rusage` V4 (`Insns/iter`), fair apples-to-apples peer configurations (`sonic_rs::from_slice::<serde::de::IgnoredAny>` for JSON validation, `ProjectionMask` + row-group min/max pruning for `parquet-rs`, equal Snappy codec for `.sty` vs Parquet writes, equal 1-column projection for CSV/TSV scans, and streaming `-n 'reduce inputs ...'` for `jq`/`jaq` NDJSON).
- **Reproduce:**
  ```sh
  cargo build --profile release-cli --bin stury
  cargo run --release --manifest-path bench/Cargo.toml -- fixtures
  cargo run --release --manifest-path bench/Cargo.toml -- lib --json bench/results/lib.json
  cargo run --release --manifest-path bench/Cargo.toml -- cli --stury target/release-cli/stury --json bench/results/cli.json
  cargo run --release --manifest-path bench/Cargo.toml -- report --in bench/results/lib.json
  ```

---

## CLI Scorecard (19 Cases, 13 External Peers)

Every CLI benchmark spawns fresh child processes in interleaved rounds, measures median / min / p95 wall time and exact per-child peak RSS, and checks canonical output parity against `stury`.

### JSON & NDJSON (`cli_json`)

| Case | Tool | Median | Min | P95 | Throughput | Peak RSS | vs stury | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `json_filter_count` | stury | 3.17 ms | 3.01 ms | 3.20 ms | 464.2 MB/s | 9.7 MiB | 1.00× | ok |
| | jq 1.8.2 | 18.86 ms | 18.45 ms | 19.57 ms | 78.1 MB/s | 18.6 MiB | **5.94× faster** | |
| | jaq 3.0.0 | 13.75 ms | 13.60 ms | 13.79 ms | 107.1 MB/s | 20.8 MiB | **4.33× faster** | |
| | yq 4.53.2 | 47.92 ms | 47.23 ms | 48.78 ms | 30.7 MB/s | 108.9 MiB | **15.10× faster** | |
| `json_extract_field` | stury (`sq`) | 2.43 ms | 2.38 ms | 2.73 ms | 606.3 MB/s | 9.5 MiB | 1.00× | ok |
| | jq 1.8.2 | 16.66 ms | 16.51 ms | 17.08 ms | 88.4 MB/s | 18.4 MiB | **6.86× faster** | |
| | jaq 3.0.0 | 10.00 ms | 9.71 ms | 10.13 ms | 147.3 MB/s | 20.5 MiB | **4.12× faster** | |
| | dasel | 36.55 ms | 35.80 ms | 38.52 ms | 40.3 MB/s | 40.6 MiB | **15.04× faster** | |
| `ndjson_filter_sum` | stury | 3.24 ms | 3.10 ms | 3.57 ms | 838.8 MB/s | 9.2 MiB | 1.00× | ok |
| | jaq 3.0.0 (`-n` stream) | 20.91 ms | 20.57 ms | 21.47 ms | 130.1 MB/s | 6.8 MiB | **6.45× faster** | |
| | jq 1.8.2 (`-n` stream) | 29.94 ms | 29.26 ms | 30.07 ms | 90.8 MB/s | 3.0 MiB | **9.23× faster** | |
| | duckdb 2.0.1 | 38.47 ms | 38.37 ms | 39.73 ms | 70.7 MB/s | 40.5 MiB | **11.86× faster** | |
| | mlr 6.18.1 | 81.40 ms | 79.98 ms | 83.32 ms | 33.4 MB/s | 95.4 MiB | **25.10× faster** | |

### Tabular & Analytical (`cli_tabular`)

| Case | Tool | Median | Min | P95 | Throughput | Peak RSS | vs stury | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `csv_count_50k` | stury | 3.52 ms | 3.40 ms | 3.68 ms | 1.04 GB/s | 12.8 MiB | 1.00× | ok |
| | stury-1t | 3.04 ms | 2.90 ms | 3.08 ms | 1.20 GB/s | 8.8 MiB | — | |
| | qsv 20.1.0 | 13.55 ms | 13.35 ms | 13.68 ms | 269.7 MB/s | 17.7 MiB | **3.84× faster** | |
| | mlr 6.18.1 | 32.74 ms | 32.12 ms | 34.54 ms | 111.6 MB/s | 82.1 MiB | **9.29× faster** | |
| | duckdb 2.0.1 | 42.15 ms | 41.91 ms | 42.37 ms | 86.7 MB/s | 38.5 MiB | **11.96× faster** | |
| `csv_groupby_sum_50k` | stury | 3.99 ms | 3.85 ms | 4.25 ms | 915.9 MB/s | 13.5 MiB | 1.00× | ok |
| | mlr 6.18.1 | 33.16 ms | 32.36 ms | 33.81 ms | 110.2 MB/s | 90.6 MiB | **8.31× faster** | |
| | duckdb 2.0.1 | 42.28 ms | 41.90 ms | 42.77 ms | 86.4 MB/s | 42.0 MiB | **10.60× faster** | |
| `parquet_groupby_sum_50k` | stury | 2.38 ms | 2.27 ms | 2.41 ms | 756.2 MB/s | 5.6 MiB | 1.00× | ok |
| | duckdb 2.0.1 | 19.88 ms | 19.40 ms | 20.25 ms | 90.5 MB/s | 33.0 MiB | **8.35× faster** | |
| `parquet_join_dim` | stury | 4.49 ms | 4.40 ms | 4.60 ms | 401.3 MB/s | 6.8 MiB | 1.00× | ok |
| | duckdb 2.0.1 | 21.67 ms | 21.18 ms | 21.91 ms | 83.0 MB/s | 40.5 MiB | **4.83× faster** | |
| `parquet_window_top10` | stury | 5.06 ms | 4.53 ms | 5.15 ms | 355.5 MB/s | 14.2 MiB | 1.00× | ok |
| | duckdb 2.0.1 | 22.07 ms | 21.76 ms | 23.67 ms | 81.6 MB/s | 36.0 MiB | **4.36× faster** | |
| `tsv_filter_count_50k` | stury | 3.61 ms | 3.46 ms | 3.81 ms | 1.01 GB/s | 13.1 MiB | 1.00× | ok |
| | duckdb 2.0.1 | 38.60 ms | 38.32 ms | 38.76 ms | 94.6 MB/s | 36.1 MiB | **10.70× faster** | |
| | mlr 6.18.1 | 49.62 ms | 49.40 ms | 54.59 ms | 73.6 MB/s | 122.1 MiB | **13.76× faster** | |

### Markup, Config, Logs, Edit & Storage (`cli_markup_config`, `cli_regex_log`, `cli_edit_diff`, `cli_db`)

| Case | Tool | Median | Min | P95 | Throughput | Peak RSS | vs stury | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `yaml_query_count` | stury | 3.45 ms | 3.26 ms | 3.53 ms | 53.8 MB/s | 5.8 MiB | 1.00× | ok |
| | yq 4.53.2 | 14.48 ms | 13.94 ms | 14.86 ms | 12.8 MB/s | 30.8 MiB | **4.19× faster** | |
| `toml_validate_1500` | stury | 1.91 ms | 1.87 ms | 2.07 ms | 87.7 MB/s | 3.4 MiB | 1.00× | ok |
| | taplo 0.10.0 | 19.11 ms | 18.57 ms | 19.78 ms | 8.8 MB/s | 20.2 MiB | **9.99× faster** | |
| `toml_extract_scalar` | stury | 2.35 ms | 2.11 ms | 2.41 ms | 71.5 MB/s | 4.7 MiB | 1.00× | ok |
| | dasel | 9.13 ms | 8.93 ms | 10.19 ms | 18.4 MB/s | 16.2 MiB | **3.89× faster** | |
| | yq 4.53.2 | 3.133 s | 3.104 s | 3.208 s | 0.1 MB/s | 46.5 MiB | **1,335.51× faster** | |
| `xml_xpath_count_6000` | stury | 2.39 ms | 2.34 ms | 2.48 ms | 301.1 MB/s | 5.5 MiB | 1.00× | ok |
| | xmllint | 5.13 ms | 5.08 ms | 5.32 ms | 140.0 MB/s | 9.9 MiB | **2.15× faster** | |
| | xmlstarlet 1.7.0 | 6.16 ms | 5.93 ms | 6.20 ms | 116.5 MB/s | 11.2 MiB | **2.58× faster** | |
| `html_css_titles_3000` | stury | 3.38 ms | 3.25 ms | 3.45 ms | 172.2 MB/s | 8.0 MiB | 1.00× | ok |
| | htmlq 0.4.0 | 14.02 ms | 13.75 ms | 14.26 ms | 41.5 MB/s | 17.0 MiB | **4.15× faster** | |
| `log_5xx_regex_count` | stury | 2.39 ms | 2.32 ms | 2.61 ms | 1.39 GB/s | 6.4 MiB | 1.00× | ok |
| | rg 15.2.0 | 3.19 ms | 3.11 ms | 3.39 ms | 1.04 GB/s | 5.4 MiB | **1.34× faster** | |
| `log_peg_extract_35k` | stury | 6.89 ms | 6.78 ms | 7.18 ms | 482.0 MB/s | 3.8 MiB | 1.00× | ok |
| `edit_yaml_scalar` | stury | 2.13 ms | 2.01 ms | 2.33 ms | 23.0 MB/s | 4.2 MiB | 1.00× | ok |
| | yq 4.53.2 | 10.69 ms | 10.57 ms | 10.88 ms | 4.6 MB/s | 25.8 MiB | **5.02× faster** | |
| `edit_json_scalar` | stury | 1.49 ms | 1.46 ms | 1.55 ms | 25.1 MB/s | 3.2 MiB | 1.00× | ok |
| | jq 1.8.2 | 3.53 ms | 3.33 ms | 3.57 ms | 10.6 MB/s | 3.4 MiB | **2.38× faster** | |
| `db_cli_sql_sum_5k` | stury | 2.01 ms | 1.83 ms | 2.10 ms | 452.3 MB/s | 5.3 MiB | 1.00× | ok |
| | sqlite3 3.54.0 | 3.41 ms | 3.21 ms | 3.70 ms | 267.1 MB/s | 3.5 MiB | **1.69× faster** | |

---

## Library Scorecard (50 Cases, 16 External Rust/C Peer Crates)

### JSON & NDJSON (`json`)

| Case | Tool | Median | Min | P95 | Throughput | Insns/iter | vs stury | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `validate_logs` | stury | 363.0 µs | 360.1 µs | 377.0 µs | 4.06 GB/s | 8.81M | 1.00× | ok |
| | serde_json (`IgnoredAny`) | 1.30 ms | 1.30 ms | 1.32 ms | 1.13 GB/s | 21.28M | **3.59× faster** | |
| | sonic-rs (`IgnoredAny`) | 1.44 ms | 1.43 ms | 1.45 ms | 1.02 GB/s | 18.71M | **3.96× faster** | |
| `dom_build_logs` | stury | 406.8 µs | 405.4 µs | 411.2 µs | 3.62 GB/s | 12.64M | 1.00× | ok |
| | sonic-rs | 597.1 µs | 589.4 µs | 609.8 µs | 2.47 GB/s | 18.59M | **1.47× faster** | |
| | serde_json | 4.41 ms | 4.37 ms | 4.58 ms | 334.0 MB/s | 114.44M | **10.84× faster** | |
| `validate_twitter` | stury | 88.8 µs | 85.3 µs | 93.0 µs | 7.11 GB/s | 2.17M | 1.00× | ok |
| | serde_json (`IgnoredAny`) | 247.5 µs | 243.8 µs | 248.8 µs | 2.55 GB/s | 5.07M | **2.79× faster** | |
| | sonic-rs (`IgnoredAny`) | 291.0 µs | 287.6 µs | 295.2 µs | 2.17 GB/s | 4.21M | **3.28× faster** | |
| `dom_build_twitter` | stury | 91.7 µs | 91.3 µs | 92.5 µs | 6.89 GB/s | 2.72M | 1.00× | ok |
| | sonic-rs | 199.1 µs | 197.7 µs | 201.5 µs | 3.17 GB/s | 5.46M | **2.17× faster** | |
| | serde_json | 999.6 µs | 974.9 µs | 1.03 ms | 631.8 MB/s | 21.96M | **10.91× faster** | |
| `validate_citm_catalog` | stury | 178.4 µs | 170.9 µs | 186.1 µs | 9.68 GB/s | 5.06M | 1.00× | ok |
| | sonic-rs (`IgnoredAny`) | 630.1 µs | 608.5 µs | 652.4 µs | 2.74 GB/s | 10.52M | **3.53× faster** | |
| | serde_json (`IgnoredAny`) | 712.9 µs | 695.6 µs | 719.0 µs | 2.42 GB/s | 19.51M | **4.00× faster** | |
| `dom_build_citm_catalog` | stury | 197.0 µs | 192.8 µs | 204.1 µs | 8.77 GB/s | 7.07M | 1.00× | ok |
| | sonic-rs | 487.1 µs | 470.7 µs | 489.6 µs | 3.55 GB/s | 12.41M | **2.47× faster** | |
| | serde_json | 1.72 ms | 1.69 ms | 1.78 ms | 1.00 GB/s | 47.57M | **8.73× faster** | |
| `validate_canada` | stury | 205.1 µs | 204.5 µs | 205.8 µs | 10.98 GB/s | 6.15M | 1.00× | ok |
| | serde_json (`IgnoredAny`) | 949.7 µs | 942.1 µs | 955.9 µs | 2.37 GB/s | 27.37M | **4.63× faster** | |
| | sonic-rs (`IgnoredAny`) | 1.24 ms | 1.22 ms | 1.26 ms | 1.81 GB/s | 24.16M | **6.06× faster** | |
| `dom_build_canada` | stury | 420.0 µs | 417.3 µs | 422.9 µs | 5.36 GB/s | 13.72M | 1.00× | ok |
| | sonic-rs | 1.14 ms | 1.13 ms | 1.17 ms | 1.97 GB/s | 36.09M | **2.72× faster** | |
| | serde_json | 4.82 ms | 4.79 ms | 5.07 ms | 466.8 MB/s | 107.91M | **11.48× faster** | |
| `typed_decode_logs` | stury (`#[derive(SturyDecode)]`) | 1.30 ms | 1.29 ms | 1.31 ms | 1.13 GB/s | 33.09M | 1.00× | ok |
| | sonic-rs | 1.69 ms | 1.68 ms | 1.71 ms | 869.3 MB/s | 44.27M | **1.30× faster** | |
| | stury-serde-bridge | 1.81 ms | 1.81 ms | 1.81 ms | 813.9 MB/s | 42.82M | — | |
| | serde_json | 2.38 ms | 2.36 ms | 2.39 ms | 619.1 MB/s | 58.40M | **1.83× faster** | |
| `ndjson_validate_20k` | stury-1t | 644.7 µs | 641.8 µs | 649.5 µs | 4.22 GB/s | 14.79M | 1.00× | ok |
| | stury (pool) | 645.0 µs | 642.2 µs | 650.4 µs | 4.22 GB/s | 14.79M | 1.00× | |
| | serde_json (`IgnoredAny`) | 3.07 ms | 3.07 ms | 3.10 ms | 885.8 MB/s | 57.12M | **4.76× faster** | |
| | sonic-rs (`IgnoredAny`) | 3.18 ms | 3.13 ms | 3.25 ms | 855.6 MB/s | 60.94M | **4.93× faster** | |
| `ndjson_columnar_sum` | stury | 2.01 ms | 1.99 ms | 2.12 ms | 1.35 GB/s | 59.86M | 1.00× | ok |
| | sonic-rs | 3.22 ms | 3.03 ms | 3.44 ms | 844.0 MB/s | 64.55M | **1.60× faster** | |
| | serde_json | 3.56 ms | 3.51 ms | 3.74 ms | 764.1 MB/s | 80.08M | **1.77× faster** | |

### Tabular (`tabular`)

| Case | Tool | Median | Min | P95 | Throughput | Insns/iter | vs stury | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `csv_scan_50k` | stury (1-col projection) | 1.01 ms | 964.5 µs | 1.06 ms | 3.60 GB/s | 23.68M | 1.00× | ok |
| | stury-1t | 1.03 ms | 971.5 µs | 1.05 ms | 3.55 GB/s | 23.75M | — | |
| | csv crate | 3.30 ms | 3.23 ms | 3.36 ms | 1.11 GB/s | 67.17M | **3.25× faster** | |
| `tsv_scan_50k` | stury-1t (1-col projection) | 1.01 ms | 970.1 µs | 1.04 ms | 3.63 GB/s | 23.43M | 1.00× | ok |
| | stury | 1.07 ms | 1.02 ms | 1.09 ms | 3.42 GB/s | 23.46M | — | |
| | csv crate | 3.23 ms | 3.13 ms | 3.34 ms | 1.13 GB/s | 67.17M | **3.20× faster** | |
| `parquet_read_50k` | stury-1t | 1.13 ms | 1.11 ms | 1.18 ms | 1.59 GB/s | 23.06M | 1.00× | ok |
| | stury | 1.20 ms | 1.14 ms | 1.25 ms | 1.50 GB/s | 23.06M | — | |
| | parquet-rs | 2.79 ms | 2.74 ms | 2.84 ms | 645.1 MB/s | 35.70M | **2.47× faster** | |
| `arrow_ipc_read_50k` | stury | 298.7 µs | 293.6 µs | 325.6 µs | 13.68 GB/s | 6.12M | 1.00× | ok |
| | arrow-ipc | 311.2 µs | 305.3 µs | 319.5 µs | 13.13 GB/s | 7.12M | **1.04× faster** | |
| `sql_groupby_parquet` | stury | 2.28 ms | 2.18 ms | 2.40 ms | 789.5 MB/s | 47.88M | 1.00× | ok |
| `sql_join_parquet` | stury | 2.72 ms | 2.53 ms | 3.32 ms | 661.9 MB/s | 63.90M | 1.00× | ok |
| `sql_window_parquet` | stury | 2.13 ms | 2.11 ms | 2.24 ms | 845.1 MB/s | 50.67M | 1.00× | ok |

### Markup & Config (`markup_config`)

| Case | Tool | Median | Min | P95 | Throughput | Insns/iter | vs stury | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `yaml_parse_1500` | stury | 2.12 ms | 2.08 ms | 2.25 ms | 87.7 MB/s | 55.42M | 1.00× | ok |
| | saphyr | 2.73 ms | 2.68 ms | 2.79 ms | 68.1 MB/s | 59.47M | **1.29× faster** | |
| | serde_yaml_ng | 3.32 ms | 3.29 ms | 3.61 ms | 56.0 MB/s | 91.88M | **1.57× faster** | |
| `toml_parse_1500` | stury | 165.7 µs | 164.7 µs | 167.2 µs | 1.01 GB/s | 5.35M | 1.00× | ok |
| | toml | 2.62 ms | 2.62 ms | 2.68 ms | 63.9 MB/s | 53.95M | **15.84× faster** | |
| `xml_parse_6000` | stury | 509.7 µs | 488.8 µs | 530.5 µs | 1.41 GB/s | 17.74M | 1.00× | ok |
| | quick-xml | 1.18 ms | 1.10 ms | 1.20 ms | 608.2 MB/s | 24.59M | **2.32× faster** | |
| | roxmltree | 1.50 ms | 1.48 ms | 1.57 ms | 479.8 MB/s | 44.96M | **2.94× faster** | |
| `html_parse_3000` | stury | 1.15 ms | 1.15 ms | 1.16 ms | 503.8 MB/s | 37.03M | 1.00× | ok |
| `hcl_validate_1000` | stury | 117.7 µs | 116.0 µs | 120.1 µs | 1.13 GB/s | 3.49M | 1.00× | ok |
| `ini_validate_1500` | stury | 477.3 µs | 475.4 µs | 478.7 µs | 258.2 MB/s | 14.57M | 1.00× | ok |
| `dotenv_validate_3000` | stury | 265.3 µs | 261.3 µs | 275.3 µs | 737.8 MB/s | 7.54M | 1.00× | ok |
| `properties_validate_3000` | stury | 367.8 µs | 365.9 µs | 375.6 µs | 556.2 MB/s | 9.98M | 1.00× | ok |
| `lua_validate_1200` | stury | 1.29 ms | 1.28 ms | 1.30 ms | 90.2 MB/s | 38.02M | 1.00× | ok |
| `jsonc_validate_1200` | stury | 640.4 µs | 635.4 µs | 642.0 µs | 236.7 MB/s | 20.21M | 1.00× | ok |
| `json5_validate_1200` | stury | 896.7 µs | 852.8 µs | 1.05 ms | 124.9 MB/s | 25.37M | 1.00× | ok |

### Binary & Spreadsheets (`binary_sheet`)

| Case | Tool | Median | Min | P95 | Throughput | Insns/iter | vs stury | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `cbor_decode_4000` | stury | 453.4 µs | 444.5 µs | 462.0 µs | 1.20 GB/s | 14.55M | 1.00× | ok |
| | ciborium | 2.83 ms | 2.81 ms | 3.20 ms | 193.3 MB/s | 69.49M | **6.23× faster** | |
| `msgpack_decode_4000` | stury | 291.0 µs | 287.7 µs | 293.7 µs | 1.89 GB/s | 9.04M | 1.00× | ok |
| | rmp-serde | 1.87 ms | 1.82 ms | 1.89 ms | 294.0 MB/s | 46.88M | **6.44× faster** | |
| `xlsx_read_4000` | stury | 1.56 ms | 1.55 ms | 1.61 ms | 122.2 MB/s | 39.37M | 1.00× | ok |
| | calamine | 7.31 ms | 7.20 ms | 7.40 ms | 26.1 MB/s | 182.14M | **4.67× faster** | |
| `ods_read_4000` | stury | 3.89 ms | 3.85 ms | 3.94 ms | 41.6 MB/s | 117.41M | 1.00× | ok |
| | calamine | 7.24 ms | 7.21 ms | 7.31 ms | 22.4 MB/s | 177.31M | **1.86× faster** | |

### Regex, PEG & Schema Validation (`regex_schema`)

> Note: `schema_tier1_4000` and `schema_tier2_4000` measure end-to-end raw JSON byte validation. `stury` validates raw JSON bytes directly with zero DOM construction (Tier 1) or zero-copy tape projection (Tier 2), while `jsonschema` and `boon` parse each record into `serde_json::Value` before validation.

| Case | Tool | Median | Min | P95 | Throughput | Insns/iter | vs stury | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `log_extract_35k` | stury (`~peg`) | 2.78 ms | 2.75 ms | 2.80 ms | 1.19 GB/s | 69.09M | 1.00× | ok |
| | regex crate | 7.99 ms | 7.92 ms | 8.07 ms | 415.9 MB/s | 127.21M | **2.87× faster** | |
| `schema_tier1_4000` | stury | 951.8 µs | 946.0 µs | 958.8 µs | 575.3 MB/s | 28.11M | 1.00× | ok |
| | jsonschema | 1.67 ms | 1.66 ms | 1.69 ms | 328.7 MB/s | 42.93M | **1.75× faster** | |
| | boon | 2.64 ms | 2.60 ms | 2.67 ms | 207.5 MB/s | 66.30M | **2.77× faster** | |
| `schema_tier2_4000` | stury | 1.06 ms | 1.06 ms | 1.07 ms | 514.4 MB/s | 30.72M | 1.00× | ok |
| | jsonschema | 1.79 ms | 1.76 ms | 1.81 ms | 305.4 MB/s | 46.56M | **1.68× faster** | |
| | boon | 2.96 ms | 2.95 ms | 2.99 ms | 185.0 MB/s | 75.31M | **2.78× faster** | |

### Storage (`.sty` & `.dbsty/`) and Lossless CST Edit / Diff (`storage`, `edit_diff`)

| Case | Tool | Median | Min | P95 | Throughput | Insns/iter | vs stury | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `container_write_50k` | stury-sty (Snappy, 927.6 KiB) | 6.44 ms | 6.39 ms | 6.55 ms | 566.8 MB/s | 118.58M | 1.00× | ok |
| | stury-parquet (Snappy, 1,757.6 KiB) | 3.06 ms | 3.05 ms | 3.14 ms | 1.19 GB/s | 50.44M | — | |
| | stury-arrow (3,990.4 KiB) | 4.51 ms | 4.47 ms | 4.57 ms | 809.5 MB/s | 112.96M | — | |
| `container_full_scan_50k` | stury-sty (926.4 KiB) | 913.9 µs | 898.6 µs | 925.4 µs | 1.04 GB/s | 17.28M | 1.00× | ok |
| | stury-parquet (1,757.6 KiB) | 1.12 ms | 1.09 ms | 1.14 ms | 1.61 GB/s | 23.00M | — | |
| | stury-arrow (3,990.4 KiB) | 276.6 µs | 271.1 µs | 287.9 µs | 14.77 GB/s | 6.07M | — | |
| | parquet-rs (1,757.6 KiB) | 2.58 ms | 2.53 ms | 2.63 ms | 697.7 MB/s | 35.20M | **2.82× faster** | |
| `container_selective_prune` | stury-sty (`Projection` + zone-map/SBBF) | 43.3 µs | 41.8 µs | 44.3 µs | 21.89 GB/s | 652.5K | 1.00× | ok |
| | stury-parquet (`Projection` + row-group stats) | 69.5 µs | 69.0 µs | 69.6 µs | 25.89 GB/s | 1.66M | — | |
| | parquet-rs (`ProjectionMask` + row-group stats) | 463.5 µs | 461.2 µs | 465.5 µs | 3.88 GB/s | 7.52M | **10.70× faster** | |
| `db_batch_insert_5k` | stury-dbsty (`Buffered`) | 2.27 ms | 2.22 ms | 2.40 ms | 401.1 MB/s | 54.84M | 1.00× | ok |
| | sqlite3-wal (`synchronous=NORMAL`) | 3.30 ms | 3.27 ms | 3.46 ms | 275.6 MB/s | 60.23M | **1.46× faster** | |
| `db_point_lookup_1000` | stury-dbsty | 473.1 µs | 471.1 µs | 477.3 µs | — | 8.77M | 1.00× | ok |
| | sqlite3-wal | 802.0 µs | 799.0 µs | 809.4 µs | — | 16.24M | **1.70× faster** | |
| `db_sql_scan_sum_5k` | stury-dbsty | 50.3 µs | 50.2 µs | 50.7 µs | 18.10 GB/s | 925.7K | 1.00× | ok |
| | sqlite3-wal | 92.8 µs | 92.2 µs | 93.0 µs | 9.81 GB/s | 2.14M | **1.85× faster** | |
| `db_fts_search_5k` | stury-dbsty-bm25f | 30.1 µs | 29.9 µs | 30.3 µs | 30.19 GB/s | 822.3K | 1.00× | ok |
| | sqlite3-fts5 | 80.1 µs | 79.7 µs | 82.4 µs | 11.35 GB/s | 1.85M | **2.66× faster** | |
| `edit_json_cst` | stury | 154.7 µs | 153.6 µs | 156.3 µs | 241.5 MB/s | 5.02M | 1.00× | ok |
| `edit_jsonc_cst` | stury | 118.4 µs | 117.8 µs | 120.0 µs | 317.7 MB/s | 3.89M | 1.00× | ok |
| `edit_yaml_cst` | stury | 326.2 µs | 323.2 µs | 329.8 µs | 150.1 MB/s | 9.55M | 1.00× | ok |
| `edit_toml_cst` | stury | 184.8 µs | 182.4 µs | 185.5 µs | 238.3 MB/s | 5.92M | 1.00× | ok |
| `edit_xml_cst` | stury | 217.8 µs | 216.2 µs | 219.4 µs | 327.2 MB/s | 7.28M | 1.00× | ok |
| `semantic_diff_json_500` | stury | 93.5 µs | 92.7 µs | 94.2 µs | 799.0 MB/s | 2.90M | 1.00× | ok |
| `rfc6902_patch_json_500` | stury | 195.0 µs | 194.2 µs | 196.6 µs | 191.6 MB/s | 6.04M | 1.00× | ok |
