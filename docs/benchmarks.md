# Benchmarks

All measurements below were produced directly by the tracked [`bench/`](../bench/README.md) harness (`stury-bench`) on the current repository tree with **100% verified output parity** across every external peer.

- **Platform:** Apple M5 Max (`macos` / `aarch64` / `arm64-neon`), 18 logical CPUs
- **Build:** `cargo build --profile release-cli --bin stury` and `cargo build --release --manifest-path bench/Cargo.toml`
- **Counters:** macOS `proc_pid_rusage` V4 (`Insns/iter`), `wait4` per-child `Peak RSS` for CLI peers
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

Every CLI benchmark spawns fresh child processes, measures median / min / p95 wall time and exact per-child peak RSS, and checks canonical output parity against `stury`.

### JSON & NDJSON (`cli_json`)

| Case | Tool | Median | Min | P95 | Throughput | Peak RSS | vs stury | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `json_filter_count` | stury | 3.14 ms | 3.04 ms | 3.71 ms | 468.4 MB/s | 9.7 MiB | 1.00× | ok |
| | jq 1.8.2 | 19.57 ms | 19.16 ms | 19.72 ms | 75.3 MB/s | 18.6 MiB | **6.22× faster** | |
| | jaq 3.0.0 | 14.25 ms | 13.57 ms | 14.88 ms | 103.4 MB/s | 20.8 MiB | **4.53× faster** | |
| | yq 4.53.2 | 50.75 ms | 50.48 ms | 50.93 ms | 29.0 MB/s | 109.1 MiB | **16.14× faster** | |
| `json_extract_field` | stury (`sq`) | 2.53 ms | 2.49 ms | 3.00 ms | 581.2 MB/s | 9.6 MiB | 1.00× | ok |
| | jq 1.8.2 | 17.57 ms | 17.17 ms | 17.71 ms | 83.8 MB/s | 18.5 MiB | **6.94× faster** | |
| | jaq 3.0.0 | 10.03 ms | 9.66 ms | 10.48 ms | 146.8 MB/s | 20.5 MiB | **3.96× faster** | |
| | dasel | 38.20 ms | 37.81 ms | 40.59 ms | 38.6 MB/s | 40.6 MiB | **15.10× faster** | |
| `ndjson_filter_sum` | stury | 3.04 ms | 2.74 ms | 3.31 ms | 893.9 MB/s | 9.2 MiB | 1.00× | ok |
| | jq 1.8.2 | 33.84 ms | 33.41 ms | 34.03 ms | 80.4 MB/s | 24.3 MiB | **11.12× faster** | |
| | jaq 3.0.0 | 29.27 ms | 29.26 ms | 29.77 ms | 92.9 MB/s | 38.4 MiB | **9.62× faster** | |
| | duckdb 2.0.1 | 40.74 ms | 40.47 ms | 41.12 ms | 66.8 MB/s | 40.5 MiB | **13.39× faster** | |
| | mlr 6.18.1 | 83.35 ms | 82.93 ms | 84.29 ms | 32.6 MB/s | 96.8 MiB | **27.39× faster** | |

### Tabular & Analytical (`cli_tabular`)

| Case | Tool | Median | Min | P95 | Throughput | Peak RSS | vs stury | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `csv_count_50k` | stury | 3.22 ms | 2.94 ms | 3.44 ms | 1.14 GB/s | 12.8 MiB | 1.00× | ok |
| | qsv 20.1.0 | 13.67 ms | 13.11 ms | 13.79 ms | 267.2 MB/s | 17.7 MiB | **4.25× faster** | |
| | mlr 6.18.1 | 33.07 ms | 32.61 ms | 33.16 ms | 110.5 MB/s | 83.7 MiB | **10.28× faster** | |
| | duckdb 2.0.1 | 44.49 ms | 43.88 ms | 44.85 ms | 82.1 MB/s | 38.5 MiB | **13.83× faster** | |
| `csv_groupby_sum_50k` | stury | 3.63 ms | 3.55 ms | 3.94 ms | 1.01 GB/s | 11.6 MiB | 1.00× | ok |
| | mlr 6.18.1 | 33.41 ms | 33.07 ms | 33.88 ms | 109.3 MB/s | 89.0 MiB | **9.21× faster** | |
| | duckdb 2.0.1 | 44.95 ms | 44.03 ms | 45.25 ms | 81.3 MB/s | 42.0 MiB | **12.39× faster** | |
| `parquet_groupby_sum_50k` | stury | 2.28 ms | 2.07 ms | 2.49 ms | 789.7 MB/s | 5.5 MiB | 1.00× | ok |
| | duckdb 2.0.1 | 22.14 ms | 21.75 ms | 22.53 ms | 81.3 MB/s | 33.4 MiB | **9.72× faster** | |
| `parquet_join_dim` | stury | 4.81 ms | 4.61 ms | 5.18 ms | 374.4 MB/s | 6.8 MiB | 1.00× | ok |
| | duckdb 2.0.1 | 24.37 ms | 23.96 ms | 25.19 ms | 73.8 MB/s | 40.4 MiB | **5.07× faster** | |
| `parquet_window_top10` | stury | 4.67 ms | 4.37 ms | 4.91 ms | 385.4 MB/s | 13.7 MiB | 1.00× | ok |
| | duckdb 2.0.1 | 23.28 ms | 22.66 ms | 23.74 ms | 77.3 MB/s | 35.8 MiB | **4.99× faster** | |
| `tsv_filter_count_50k` | stury | 3.28 ms | 3.21 ms | 3.61 ms | 1.12 GB/s | 13.1 MiB | 1.00× | ok |
| | duckdb 2.0.1 | 41.34 ms | 41.28 ms | 41.47 ms | 88.4 MB/s | 36.1 MiB | **12.62× faster** | |
| | mlr 6.18.1 | 51.67 ms | 50.70 ms | 52.13 ms | 70.7 MB/s | 119.1 MiB | **15.78× faster** | |

### Markup, Config, Logs, Edit & Storage (`cli_markup_config`, `cli_regex_log`, `cli_edit_diff`, `cli_db`)

| Case | Tool | Median | Min | P95 | Throughput | Peak RSS | vs stury | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `yaml_query_count` | stury | 3.62 ms | 3.31 ms | 4.30 ms | 51.4 MB/s | 5.8 MiB | 1.00× | ok |
| | yq 4.53.2 | 15.93 ms | 15.25 ms | 17.33 ms | 11.7 MB/s | 30.9 MiB | **4.41× faster** | |
| `toml_validate_1500` | stury | 1.87 ms | 1.70 ms | 2.32 ms | 89.6 MB/s | 3.5 MiB | 1.00× | ok |
| | taplo 0.10.0 | 21.33 ms | 20.75 ms | 22.66 ms | 7.9 MB/s | 20.1 MiB | **11.39× faster** | |
| `toml_extract_scalar` | stury | 1.94 ms | 1.88 ms | 2.06 ms | 86.5 MB/s | 4.8 MiB | 1.00× | ok |
| | dasel | 8.46 ms | 8.11 ms | 8.53 ms | 19.8 MB/s | 16.3 MiB | **4.36× faster** | |
| | yq 4.53.2 | 3.331 s | 3.306 s | 3.340 s | 0.1 MB/s | 46.7 MiB | **1,717.77× faster** | |
| `xml_xpath_count_6000` | stury | 2.85 ms | 2.54 ms | 3.11 ms | 251.9 MB/s | 5.6 MiB | 1.00× | ok |
| | xmllint | 5.56 ms | 5.08 ms | 6.08 ms | 129.1 MB/s | 9.9 MiB | **1.95× faster** | |
| | xmlstarlet 1.7.0 | 6.67 ms | 6.17 ms | 7.17 ms | 107.6 MB/s | 11.0 MiB | **2.34× faster** | |
| `html_css_titles_3000` | stury | 3.60 ms | 3.42 ms | 3.74 ms | 161.5 MB/s | 8.0 MiB | 1.00× | ok |
| | htmlq 0.4.0 | 14.79 ms | 13.92 ms | 15.23 ms | 39.3 MB/s | 17.0 MiB | **4.11× faster** | |
| `log_5xx_regex_count` | stury | 2.59 ms | 2.52 ms | 2.63 ms | 1.28 GB/s | 6.5 MiB | 1.00× | ok |
| | rg 15.2.0 | 3.35 ms | 2.97 ms | 3.48 ms | 992.8 MB/s | 5.4 MiB | **1.29× faster** | |
| `log_peg_extract_35k` | stury | 7.58 ms | 7.46 ms | 7.95 ms | 438.5 MB/s | 3.9 MiB | 1.00× | ok |
| `edit_yaml_scalar` | stury | 2.16 ms | 2.09 ms | 2.20 ms | 22.7 MB/s | 4.2 MiB | 1.00× | ok |
| | yq 4.53.2 | 9.03 ms | 8.49 ms | 9.56 ms | 5.4 MB/s | 24.3 MiB | **4.18× faster** | |
| `edit_json_scalar` | stury | 1.67 ms | 1.56 ms | 1.76 ms | 22.4 MB/s | 3.2 MiB | 1.00× | ok |
| | jq 1.8.2 | 3.66 ms | 3.58 ms | 3.68 ms | 10.2 MB/s | 3.4 MiB | **2.19× faster** | |
| `db_cli_sql_sum_5k` | stury | 1.83 ms | 1.77 ms | 1.88 ms | 496.3 MB/s | 5.4 MiB | 1.00× | ok |
| | sqlite3 3.54.0 | 3.63 ms | 3.56 ms | 3.70 ms | 250.8 MB/s | 3.5 MiB | **1.98× faster** | |

---

## Library Scorecard (50 Cases, 16 External Rust/C Peer Crates)

### JSON & NDJSON (`json`)

| Case | Tool | Median | Min | P95 | Throughput | Insns/iter | vs stury | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `validate_logs` | stury | 403.8 µs | 395.1 µs | 416.2 µs | 3.65 GB/s | 8.83M | 1.00× | ok |
| | sonic-rs | 682.4 µs | 663.0 µs | 718.2 µs | 2.16 GB/s | 18.46M | **1.69× faster** | |
| | serde_json | 1.45 ms | 1.42 ms | 1.67 ms | 1.01 GB/s | 21.95M | **3.60× faster** | |
| `dom_build_logs` | stury | 480.2 µs | 446.3 µs | 485.4 µs | 3.07 GB/s | 12.93M | 1.00× | ok |
| | sonic-rs | 707.9 µs | 686.3 µs | 724.5 µs | 2.08 GB/s | 18.46M | **1.47× faster** | |
| | serde_json | 5.09 ms | 4.92 ms | 5.27 ms | 289.6 MB/s | 117.08M | **10.59× faster** | |
| `validate_twitter` | stury | 90.7 µs | 85.6 µs | 101.2 µs | 6.97 GB/s | 2.17M | 1.00× | ok |
| | sonic-rs | 227.1 µs | 214.5 µs | 269.4 µs | 2.78 GB/s | 5.45M | **2.51× faster** | |
| | serde_json | 275.3 µs | 271.2 µs | 283.6 µs | 2.29 GB/s | 5.25M | **3.04× faster** | |
| `dom_build_twitter` | stury | 108.8 µs | 105.1 µs | 112.1 µs | 5.80 GB/s | 2.75M | 1.00× | ok |
| | sonic-rs | 219.3 µs | 214.7 µs | 230.7 µs | 2.88 GB/s | 5.45M | **2.02× faster** | |
| | serde_json | 1.03 ms | 996.8 µs | 1.10 ms | 614.6 MB/s | 22.48M | **9.44× faster** | |
| `validate_citm_catalog` | stury | 186.8 µs | 178.4 µs | 193.6 µs | 9.24 GB/s | 5.14M | 1.00× | ok |
| | sonic-rs | 527.8 µs | 503.0 µs | 576.5 µs | 3.27 GB/s | 12.39M | **2.83× faster** | |
| | serde_json | 782.4 µs | 747.7 µs | 790.4 µs | 2.21 GB/s | 20.47M | **4.19× faster** | |
| `dom_build_citm_catalog` | stury | 227.1 µs | 211.0 µs | 230.1 µs | 7.61 GB/s | 7.26M | 1.00× | ok |
| | sonic-rs | 518.0 µs | 484.1 µs | 566.6 µs | 3.33 GB/s | 12.39M | **2.28× faster** | |
| | serde_json | 1.94 ms | 1.86 ms | 2.06 ms | 891.9 MB/s | 48.65M | **8.53× faster** | |
| `validate_canada` | stury | 236.1 µs | 232.0 µs | 239.5 µs | 9.54 GB/s | 6.25M | 1.00× | ok |
| | sonic-rs | 1.30 ms | 1.25 ms | 1.37 ms | 1.73 GB/s | 36.04M | **5.52× faster** | |
| | serde_json | 1.21 ms | 1.16 ms | 1.26 ms | 1.87 GB/s | 29.72M | **5.11× faster** | |
| `dom_build_canada` | stury | 469.8 µs | 459.1 µs | 517.0 µs | 4.79 GB/s | 13.77M | 1.00× | ok |
| | sonic-rs | 1.35 ms | 1.32 ms | 1.38 ms | 1.67 GB/s | 36.04M | **2.87× faster** | |
| | serde_json | 5.45 ms | 5.16 ms | 5.52 ms | 412.8 MB/s | 109.52M | **11.61× faster** | |
| `typed_decode_logs` | stury (`#[derive(SturyDecode)]`) | 1.40 ms | 1.36 ms | 1.49 ms | 1.05 GB/s | 33.17M | 1.00× | ok |
| | sonic-rs | 1.87 ms | 1.79 ms | 1.92 ms | 787.6 MB/s | 45.20M | **1.34× faster** | |
| | serde_json | 2.63 ms | 2.46 ms | 2.73 ms | 560.1 MB/s | 59.98M | **1.88× faster** | |
| `ndjson_validate_20k` | stury | 694.4 µs | 678.8 µs | 712.0 µs | 3.92 GB/s | 14.97M | 1.00× | ok |
| | sonic-rs | 3.12 ms | 3.07 ms | 3.33 ms | 871.8 MB/s | 83.47M | **4.49× faster** | |
| | serde_json | 3.32 ms | 3.27 ms | 3.36 ms | 818.1 MB/s | 58.33M | **4.79× faster** | |
| `ndjson_columnar_sum` | stury | 2.35 ms | 2.31 ms | 2.50 ms | 1.16 GB/s | 60.29M | 1.00× | ok |
| | sonic-rs | 3.28 ms | 3.07 ms | 3.33 ms | 829.1 MB/s | 67.80M | **1.39× faster** | |
| | serde_json | 3.79 ms | 3.73 ms | 3.84 ms | 717.5 MB/s | 81.30M | **1.61× faster** | |

### Tabular (`tabular`)

| Case | Tool | Median | Min | P95 | Throughput | Insns/iter | vs stury | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `csv_scan_50k` | stury (full 8-col typed) | 3.25 ms | 3.17 ms | 3.42 ms | 1.12 GB/s | 64.73M | 1.00× | ok |
| | csv crate | 3.25 ms | 3.15 ms | 3.37 ms | 1.13 GB/s | 66.82M | 1.00× (3.2% fewer insns) | |
| `tsv_scan_50k` | stury | 3.17 ms | 3.13 ms | 3.20 ms | 1.15 GB/s | 64.47M | 1.00× | ok |
| | csv crate | 3.32 ms | 3.17 ms | 3.44 ms | 1.10 GB/s | 66.82M | **1.05× faster** | |
| `parquet_read_50k` | stury | 1.19 ms | 1.16 ms | 1.20 ms | 1.51 GB/s | 23.42M | 1.00× | ok |
| | parquet-rs | 2.79 ms | 2.75 ms | 2.83 ms | 644.1 MB/s | 35.80M | **2.35× faster** | |
| `arrow_ipc_read_50k` | stury | 292.1 µs | 279.4 µs | 305.5 µs | 13.99 GB/s | 6.01M | 1.00× | ok |
| | arrow-ipc | 323.5 µs | 311.0 µs | 333.3 µs | 12.63 GB/s | 7.43M | **1.11× faster** | |
| `sql_groupby_parquet` | stury | 2.14 ms | 2.11 ms | 2.26 ms | 839.7 MB/s | 47.88M | 1.00× | ok |
| `sql_join_parquet` | stury | 2.61 ms | 2.57 ms | 2.75 ms | 688.4 MB/s | 63.93M | 1.00× | ok |
| `sql_window_parquet` | stury | 2.26 ms | 2.19 ms | 2.29 ms | 797.7 MB/s | 51.14M | 1.00× | ok |

### Markup & Config (`markup_config`)

| Case | Tool | Median | Min | P95 | Throughput | Insns/iter | vs stury | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `yaml_parse_1500` | stury | 2.16 ms | 2.13 ms | 2.21 ms | 86.2 MB/s | 55.58M | 1.00× | ok |
| | saphyr | 2.87 ms | 2.78 ms | 2.98 ms | 64.8 MB/s | 60.17M | **1.33× faster** | |
| | serde_yaml_ng | 3.23 ms | 3.17 ms | 3.44 ms | 57.5 MB/s | 86.76M | **1.50× faster** | |
| `toml_parse_1500` | stury | 183.4 µs | 176.8 µs | 194.4 µs | 914.5 MB/s | 5.45M | 1.00× | ok |
| | toml | 2.81 ms | 2.70 ms | 2.83 ms | 59.8 MB/s | 54.05M | **15.30× faster** | |
| `xml_parse_6000` | stury | 528.6 µs | 503.2 µs | 546.2 µs | 1.36 GB/s | 18.23M | 1.00× | ok |
| | quick-xml | 1.27 ms | 1.23 ms | 1.29 ms | 563.4 MB/s | 28.74M | **2.41× faster** | |
| | roxmltree | 1.61 ms | 1.57 ms | 1.64 ms | 446.7 MB/s | 45.61M | **3.04× faster** | |
| `html_parse_3000` | stury | 1.21 ms | 1.16 ms | 1.26 ms | 479.3 MB/s | 35.92M | 1.00× | ok |
| `hcl_validate_1000` | stury | 127.6 µs | 123.5 µs | 132.5 µs | 1.04 GB/s | 3.68M | 1.00× | ok |
| `ini_validate_1500` | stury | 505.0 µs | 489.7 µs | 526.4 µs | 244.0 MB/s | 14.55M | 1.00× | ok |
| `dotenv_validate_3000` | stury | 285.3 µs | 275.7 µs | 294.3 µs | 686.1 MB/s | 7.43M | 1.00× | ok |
| `properties_validate_3000` | stury | 395.5 µs | 390.7 µs | 435.8 µs | 517.4 MB/s | 10.04M | 1.00× | ok |
| `lua_validate_1200` | stury | 1.34 ms | 1.29 ms | 1.38 ms | 86.8 MB/s | 37.18M | 1.00× | ok |
| `jsonc_validate_1200` | stury | 696.6 µs | 673.7 µs | 716.4 µs | 217.6 MB/s | 20.31M | 1.00× | ok |
| `json5_validate_1200` | stury | 924.0 µs | 903.5 µs | 943.7 µs | 121.2 MB/s | 25.44M | 1.00× | ok |

### Binary & Spreadsheets (`binary_sheet`)

| Case | Tool | Median | Min | P95 | Throughput | Insns/iter | vs stury | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `cbor_decode_4000` | stury | 490.4 µs | 480.4 µs | 584.3 µs | 1.11 GB/s | 14.66M | 1.00× | ok |
| | ciborium | 3.19 ms | 3.17 ms | 3.25 ms | 171.3 MB/s | 71.91M | **6.50× faster** | |
| `msgpack_decode_4000` | stury | 293.4 µs | 280.1 µs | 304.6 µs | 1.88 GB/s | 8.89M | 1.00× | ok |
| | rmp-serde | 2.07 ms | 2.02 ms | 2.08 ms | 266.4 MB/s | 50.47M | **7.05× faster** | |
| `xlsx_read_4000` | stury | 1.79 ms | 1.76 ms | 1.84 ms | 106.9 MB/s | 43.87M | 1.00× | ok |
| | calamine | 7.24 ms | 7.17 ms | 7.48 ms | 26.4 MB/s | 182.55M | **4.05× faster** | |
| `ods_read_4000` | stury | 4.28 ms | 4.19 ms | 4.29 ms | 37.9 MB/s | 121.73M | 1.00× | ok |
| | calamine | 7.22 ms | 7.08 ms | 7.31 ms | 22.4 MB/s | 178.20M | **1.69× faster** | |

### Regex, PEG & Schema Validation (`regex_schema`)

| Case | Tool | Median | Min | P95 | Throughput | Insns/iter | vs stury | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `log_extract_35k` | stury (`~peg`) | 4.44 ms | 4.38 ms | 4.51 ms | 748.5 MB/s | 116.78M | 1.00× | ok |
| | regex crate | 8.49 ms | 8.25 ms | 8.55 ms | 391.5 MB/s | 125.99M | **1.91× faster** | |
| `schema_tier1_4000` | stury | 1.01 ms | 997.8 µs | 1.04 ms | 542.8 MB/s | 28.27M | 1.00× | ok |
| | jsonschema | 1.75 ms | 1.72 ms | 1.78 ms | 312.7 MB/s | 44.30M | **1.74× faster** | |
| | boon | 2.76 ms | 2.70 ms | 2.81 ms | 198.4 MB/s | 67.66M | **2.74× faster** | |
| `schema_tier2_4000` | stury | 1.14 ms | 1.11 ms | 1.17 ms | 482.0 MB/s | 31.06M | 1.00× | ok |
| | jsonschema | 1.91 ms | 1.87 ms | 1.92 ms | 287.2 MB/s | 48.09M | **1.68× faster** | |
| | boon | 3.13 ms | 3.08 ms | 3.39 ms | 174.8 MB/s | 75.01M | **2.76× faster** | |

### Storage (`.sty` & `.dbsty/`) and Lossless CST Edit / Diff (`storage`, `edit_diff`)

| Case | Tool | Median | Min | P95 | Throughput | Insns/iter | vs stury | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `container_write_50k` | stury-sty (926.4 KiB) | 8.21 ms | 8.00 ms | 8.29 ms | 445.0 MB/s | 146.35M | 1.00× | ok |
| | stury-parquet (1,757.6 KiB) | 3.30 ms | 3.22 ms | 3.35 ms | 1.11 GB/s | 49.18M | — | |
| | stury-arrow (3,990.4 KiB) | 4.82 ms | 4.76 ms | 5.00 ms | 758.4 MB/s | 113.94M | — | |
| `container_full_scan_50k` | stury-sty (926.4 KiB) | 954.3 µs | 942.0 µs | 966.5 µs | 994.1 MB/s | 18.39M | 1.00× | ok |
| | stury-arrow (3,990.4 KiB) | 280.9 µs | 272.5 µs | 283.9 µs | 14.54 GB/s | 5.95M | — | |
| | parquet-rs (1,757.6 KiB) | 2.76 ms | 2.69 ms | 2.82 ms | 652.9 MB/s | 35.30M | **2.89× faster** | |
| `container_selective_prune` | stury-sty | 43.9 µs | 42.6 µs | 46.2 µs | 21.59 GB/s | 669.5K | 1.00× | ok |
| | parquet-rs | 2.74 ms | 2.69 ms | 2.80 ms | 655.8 MB/s | 35.73M | **62.46× faster** | |
| `db_batch_insert_5k` | stury-dbsty | 2.26 ms | 2.25 ms | 2.28 ms | 402.7 MB/s | 54.35M | 1.00× | ok |
| | sqlite3-wal | 3.51 ms | 3.49 ms | 3.67 ms | 259.2 MB/s | 59.93M | **1.55× faster** | |
| `db_point_lookup_1000` | stury-dbsty | 511.3 µs | 491.2 µs | 512.7 µs | — | 8.82M | 1.00× | ok |
| | sqlite3-wal | 862.2 µs | 835.3 µs | 867.7 µs | — | 16.31M | **1.69× faster** | |
| `db_sql_scan_sum_5k` | stury-dbsty | 55.6 µs | 53.7 µs | 57.7 µs | 16.38 GB/s | 928.3K | 1.00× | ok |
| | sqlite3-wal | 99.7 µs | 95.9 µs | 103.4 µs | 9.13 GB/s | 2.14M | **1.79× faster** | |
| `db_fts_search_5k` | stury-dbsty-bm25f | 32.2 µs | 30.8 µs | 33.2 µs | 28.25 GB/s | 833.7K | 1.00× | ok |
| | sqlite3-fts5 | 83.9 µs | 81.9 µs | 85.0 µs | 10.85 GB/s | 1.85M | **2.60× faster** | |
| `edit_json_cst` | stury | 167.7 µs | 166.9 µs | 168.6 µs | 222.8 MB/s | 5.10M | 1.00× | ok |
| `edit_jsonc_cst` | stury | 129.4 µs | 125.8 µs | 130.1 µs | 290.7 MB/s | 3.96M | 1.00× | ok |
| `edit_yaml_cst` | stury | 325.4 µs | 318.9 µs | 327.8 µs | 150.4 MB/s | 9.19M | 1.00× | ok |
| `edit_toml_cst` | stury | 201.3 µs | 194.8 µs | 203.4 µs | 218.7 MB/s | 6.00M | 1.00× | ok |
| `edit_xml_cst` | stury | 222.0 µs | 215.9 µs | 233.4 µs | 321.0 MB/s | 6.94M | 1.00× | ok |
| `semantic_diff_json_500` | stury | 94.5 µs | 91.9 µs | 95.6 µs | 790.5 MB/s | 2.90M | 1.00× | ok |
| `rfc6902_patch_json_500` | stury | 210.1 µs | 203.7 µs | 211.2 µs | 177.8 MB/s | 6.15M | 1.00× | ok |
