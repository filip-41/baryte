//! End-to-end CLI benchmark runner measuring wall time, per-child peak RSS (`wait4`),
//! and strict output parity between `stury` and installed external CLI peers:
//! `jq`, `jaq`, `duckdb`, `dasel`, `mlr`, `qsv`, `yq`, `taplo`, `xmllint`, `xmlstarlet`,
//! `htmlq`, `rg`, and `sqlite3`.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

#[cfg(unix)]
use crate::counters::maxrss_to_bytes;
use crate::model::{CaseRecord, ToolMeasurement};
use crate::timing::{check_case_parity, summarize_ns};

/// Configuration for CLI peer benchmarks.
#[derive(Debug, Clone)]
pub struct CliBenchConfig {
    pub stury_bin: PathBuf,
    pub warmups: usize,
    pub rounds: usize,
    pub suites: Vec<String>,
}

/// Known CLI benchmark suite names.
pub const ALL_CLI_SUITES: &[&str] = &[
    "cli_json",
    "cli_tabular",
    "cli_markup_config",
    "cli_regex_log",
    "cli_edit_diff",
    "cli_db",
];

/// How stdout is canonicalized into a parity digest for apples-to-apples comparison.
#[derive(Debug, Clone, Copy)]
enum ParityMode {
    /// Trimmed stdout string (strips surrounding quotes if any).
    TrimmedScalar,
    /// Exact integer parsed from the first/last numeric token on stdout.
    FirstInt,
    /// Number of non-empty lines emitted on stdout.
    LineCount,
    /// Sort non-empty lines, normalize whitespace/CSV commas, and hash (for GROUP BY tables).
    SortedTableHash,
    /// Verify stdout contains a required edited substring and is non-empty.
    Contains(&'static str),
    /// Exit code 0 check (e.g. validation).
    ExitOk,
}

struct CmdSpec {
    tool: &'static str,
    program: String,
    args: Vec<String>,
    stdin_file: Option<PathBuf>,
    parity_mode: ParityMode,
}

/// Run all selected CLI benchmark suites.
pub fn run_cli_suites(
    fixtures_dir: &Path,
    cfg: &CliBenchConfig,
) -> Result<Vec<CaseRecord>, String> {
    if !cfg.stury_bin.exists() {
        return Err(format!(
            "stury CLI binary not found at {} (pass --stury PATH or build with `cargo build --profile release-cli`)",
            cfg.stury_bin.display()
        ));
    }
    let stury_path = cfg.stury_bin.to_string_lossy().into_owned();
    let want = |name: &str| {
        cfg.suites.is_empty()
            || cfg
                .suites
                .iter()
                .any(|s| s.eq_ignore_ascii_case(name) || s.eq_ignore_ascii_case("all"))
    };

    let mut cases = Vec::new();

    // =========================================================================
    // 1. CLI JSON / NDJSON / Streaming Queries: stury vs jq, jaq, duckdb, dasel, mlr, yq
    // =========================================================================
    if want("cli_json") {
        eprintln!("[cli] running suite: cli_json");
        let logs_json = fixtures_dir.join("logs.json");
        let logs_ndjson = fixtures_dir.join("logs.ndjson");
        let json_len = file_len(&logs_json)?;
        let ndjson_len = file_len(&logs_ndjson)?;

        // 1a. Count 5xx records in logs.json
        let mut cmds = vec![
            CmdSpec {
                tool: "stury",
                program: stury_path.clone(),
                args: vec![
                    "--jq".into(),
                    "[.records[] | select(.status >= 500)] | length".into(),
                    p(&logs_json),
                ],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            },
            CmdSpec {
                tool: "stury-sq",
                program: stury_path.clone(),
                args: vec![
                    "--sq".into(),
                    "count(for r in input.records where r.status >= 500 { yield r })".into(),
                    p(&logs_json),
                ],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            },
        ];
        if has_bin("jq") {
            cmds.push(CmdSpec {
                tool: "jq",
                program: "jq".into(),
                args: vec![
                    "[.records[] | select(.status >= 500)] | length".into(),
                    p(&logs_json),
                ],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            });
        }
        if has_bin("jaq") {
            cmds.push(CmdSpec {
                tool: "jaq",
                program: "jaq".into(),
                args: vec![
                    "[.records[] | select(.status >= 500)] | length".into(),
                    p(&logs_json),
                ],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            });
        }
        if has_bin("yq") {
            cmds.push(CmdSpec {
                tool: "yq",
                program: "yq".into(),
                args: vec![
                    "-p".into(),
                    "json".into(),
                    "[.records[] | select(.status >= 500)] | length".into(),
                    p(&logs_json),
                ],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            });
        }
        cases.push(run_cli_case(
            "cli_json",
            "json_filter_count",
            "Count status>=500 records in logs.json (8k objects)",
            json_len,
            &cmds,
            cfg,
        )?);

        // 1b. Extract single nested field `.records[5000].service`
        let mut cmds = vec![
            CmdSpec {
                tool: "stury",
                program: stury_path.clone(),
                args: vec![
                    "--jq".into(),
                    "-r".into(),
                    ".records[5000].service".into(),
                    p(&logs_json),
                ],
                stdin_file: None,
                parity_mode: ParityMode::TrimmedScalar,
            },
            CmdSpec {
                tool: "stury-sq",
                program: stury_path.clone(),
                args: vec![
                    "--sq".into(),
                    "-r".into(),
                    "input.records[5000].service".into(),
                    p(&logs_json),
                ],
                stdin_file: None,
                parity_mode: ParityMode::TrimmedScalar,
            },
        ];
        if has_bin("jq") {
            cmds.push(CmdSpec {
                tool: "jq",
                program: "jq".into(),
                args: vec!["-r".into(), ".records[5000].service".into(), p(&logs_json)],
                stdin_file: None,
                parity_mode: ParityMode::TrimmedScalar,
            });
        }
        if has_bin("jaq") {
            cmds.push(CmdSpec {
                tool: "jaq",
                program: "jaq".into(),
                args: vec!["-r".into(), ".records[5000].service".into(), p(&logs_json)],
                stdin_file: None,
                parity_mode: ParityMode::TrimmedScalar,
            });
        }
        if has_bin("dasel") {
            cmds.push(CmdSpec {
                tool: "dasel",
                program: "dasel".into(),
                args: vec![
                    "-i".into(),
                    "json".into(),
                    "-o".into(),
                    "json".into(),
                    "records[5000].service".into(),
                ],
                stdin_file: Some(logs_json.clone()),
                parity_mode: ParityMode::TrimmedScalar,
            });
        }
        cases.push(run_cli_case(
            "cli_json",
            "json_extract_field",
            "Extract .records[5000].service from logs.json",
            json_len,
            &cmds,
            cfg,
        )?);

        // 1c. NDJSON filtered sum: SUM(bytes) WHERE status == 503 over 20k lines
        let mut cmds = vec![
            CmdSpec {
                tool: "stury",
                program: stury_path.clone(),
                args: vec![
                    "--sql".into(),
                    "SELECT SUM(bytes) FROM input WHERE status = 503".into(),
                    "--to".into(),
                    "csv".into(),
                    p(&logs_ndjson),
                ],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            },
            CmdSpec {
                tool: "stury-jq",
                program: stury_path.clone(),
                args: vec![
                    "--jq".into(),
                    "-n".into(),
                    "reduce inputs as $r (0; if $r.status == 503 then . + $r.bytes else . end)"
                        .into(),
                    p(&logs_ndjson),
                ],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            },
        ];
        if has_bin("jq") {
            cmds.push(CmdSpec {
                tool: "jq",
                program: "jq".into(),
                args: vec![
                    "-n".into(),
                    "reduce inputs as $r (0; if $r.status == 503 then . + $r.bytes else . end)"
                        .into(),
                    p(&logs_ndjson),
                ],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            });
        }
        if has_bin("jaq") {
            cmds.push(CmdSpec {
                tool: "jaq",
                program: "jaq".into(),
                args: vec![
                    "-n".into(),
                    "reduce inputs as $r (0; if $r.status == 503 then . + $r.bytes else . end)"
                        .into(),
                    p(&logs_ndjson),
                ],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            });
        }
        if has_bin("duckdb") {
            cmds.push(CmdSpec {
                tool: "duckdb",
                program: "duckdb".into(),
                args: vec![
                    "-csv".into(),
                    "-noheader".into(),
                    "-c".into(),
                    format!(
                        "SELECT CAST(SUM(bytes) AS BIGINT) FROM read_ndjson_auto('{}') WHERE status = 503",
                        sql_esc(&logs_ndjson)
                    ),
                ],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            });
        }
        if has_bin("mlr") {
            cmds.push(CmdSpec {
                tool: "mlr",
                program: "mlr".into(),
                args: vec![
                    "--ijsonl".into(),
                    "--ocsv".into(),
                    "--headerless-csv-output".into(),
                    "filter".into(),
                    "$status == 503".into(),
                    "then".into(),
                    "stats1".into(),
                    "-a".into(),
                    "sum".into(),
                    "-f".into(),
                    "bytes".into(),
                    p(&logs_ndjson),
                ],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            });
        }
        cases.push(run_cli_case(
            "cli_json",
            "ndjson_filter_sum",
            "NDJSON filtered SUM(bytes) WHERE status=503 over 20k records",
            ndjson_len,
            &cmds,
            cfg,
        )?);
    }

    // =========================================================================
    // 2. CLI Tabular / Analytical: CSV, TSV, Parquet, Join, Group-By, Windows
    // =========================================================================
    if want("cli_tabular") {
        eprintln!("[cli] running suite: cli_tabular");
        let csv_p = fixtures_dir.join("table.csv");
        let tsv_p = fixtures_dir.join("table.tsv");
        let pq_p = fixtures_dir.join("table.parquet");
        let dim_p = fixtures_dir.join("dim_dept.csv");
        let csv_len = file_len(&csv_p)?;
        let tsv_len = file_len(&tsv_p)?;
        let pq_len = file_len(&pq_p)?;

        // 2a. CSV row count
        let mut cmds = vec![
            CmdSpec {
                tool: "stury",
                program: stury_path.clone(),
                args: vec![
                    "--sql".into(),
                    "SELECT COUNT(*) FROM input".into(),
                    "--to".into(),
                    "csv".into(),
                    p(&csv_p),
                ],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            },
            CmdSpec {
                tool: "stury-1t",
                program: stury_path.clone(),
                args: vec![
                    "--threads".into(),
                    "1".into(),
                    "--sql".into(),
                    "SELECT COUNT(*) FROM input".into(),
                    "--to".into(),
                    "csv".into(),
                    p(&csv_p),
                ],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            },
        ];
        if has_bin("duckdb") {
            cmds.push(CmdSpec {
                tool: "duckdb",
                program: "duckdb".into(),
                args: vec![
                    "-csv".into(),
                    "-noheader".into(),
                    "-c".into(),
                    format!("SELECT COUNT(*) FROM read_csv_auto('{}')", sql_esc(&csv_p)),
                ],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            });
        }
        if has_bin("qsv") {
            cmds.push(CmdSpec {
                tool: "qsv",
                program: "qsv".into(),
                args: vec!["count".into(), p(&csv_p)],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            });
        }
        if has_bin("mlr") {
            cmds.push(CmdSpec {
                tool: "mlr",
                program: "mlr".into(),
                args: vec![
                    "--csv".into(),
                    "--headerless-csv-output".into(),
                    "count".into(),
                    p(&csv_p),
                ],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            });
        }
        cases.push(run_cli_case(
            "cli_tabular",
            "csv_count_50k",
            "CSV row count over 50,000 rows",
            csv_len,
            &cmds,
            cfg,
        )?);

        // 2b. CSV GROUP BY dept SUM(score)
        let mut cmds = vec![
            CmdSpec {
                tool: "stury",
                program: stury_path.clone(),
                args: vec![
                    "--sql".into(),
                    "SELECT dept, SUM(score) AS s FROM input GROUP BY dept ORDER BY dept".into(),
                    "--to".into(),
                    "csv".into(),
                    p(&csv_p),
                ],
                stdin_file: None,
                parity_mode: ParityMode::SortedTableHash,
            },
            CmdSpec {
                tool: "stury-1t",
                program: stury_path.clone(),
                args: vec![
                    "--threads".into(),
                    "1".into(),
                    "--sql".into(),
                    "SELECT dept, SUM(score) AS s FROM input GROUP BY dept ORDER BY dept".into(),
                    "--to".into(),
                    "csv".into(),
                    p(&csv_p),
                ],
                stdin_file: None,
                parity_mode: ParityMode::SortedTableHash,
            },
        ];
        if has_bin("duckdb") {
            cmds.push(CmdSpec {
                tool: "duckdb",
                program: "duckdb".into(),
                args: vec![
                    "-csv".into(),
                    "-c".into(),
                    format!(
                        "SELECT dept, CAST(SUM(score) AS BIGINT) AS s FROM read_csv_auto('{}') GROUP BY dept ORDER BY dept",
                        sql_esc(&csv_p)
                    ),
                ],
                stdin_file: None,
                parity_mode: ParityMode::SortedTableHash,
            });
        }
        if has_bin("mlr") {
            cmds.push(CmdSpec {
                tool: "mlr",
                program: "mlr".into(),
                args: vec![
                    "--csv".into(),
                    "stats1".into(),
                    "-a".into(),
                    "sum".into(),
                    "-f".into(),
                    "score".into(),
                    "-g".into(),
                    "dept".into(),
                    "then".into(),
                    "rename".into(),
                    "score_sum,s".into(),
                    "then".into(),
                    "sort".into(),
                    "-f".into(),
                    "dept".into(),
                    p(&csv_p),
                ],
                stdin_file: None,
                parity_mode: ParityMode::SortedTableHash,
            });
        }
        cases.push(run_cli_case(
            "cli_tabular",
            "csv_groupby_sum_50k",
            "CSV GROUP BY dept SUM(score) over 50,000 rows",
            csv_len,
            &cmds,
            cfg,
        )?);

        // 2c. Parquet GROUP BY dept SUM(score)
        let mut cmds = vec![
            CmdSpec {
                tool: "stury",
                program: stury_path.clone(),
                args: vec![
                    "--sql".into(),
                    "SELECT dept, SUM(score) AS s FROM input GROUP BY dept ORDER BY dept".into(),
                    "--to".into(),
                    "csv".into(),
                    p(&pq_p),
                ],
                stdin_file: None,
                parity_mode: ParityMode::SortedTableHash,
            },
            CmdSpec {
                tool: "stury-1t",
                program: stury_path.clone(),
                args: vec![
                    "--threads".into(),
                    "1".into(),
                    "--sql".into(),
                    "SELECT dept, SUM(score) AS s FROM input GROUP BY dept ORDER BY dept".into(),
                    "--to".into(),
                    "csv".into(),
                    p(&pq_p),
                ],
                stdin_file: None,
                parity_mode: ParityMode::SortedTableHash,
            },
        ];
        if has_bin("duckdb") {
            cmds.push(CmdSpec {
                tool: "duckdb",
                program: "duckdb".into(),
                args: vec![
                    "-csv".into(),
                    "-c".into(),
                    format!(
                        "SELECT dept, CAST(SUM(score) AS BIGINT) AS s FROM read_parquet('{}') GROUP BY dept ORDER BY dept",
                        sql_esc(&pq_p)
                    ),
                ],
                stdin_file: None,
                parity_mode: ParityMode::SortedTableHash,
            });
        }
        cases.push(run_cli_case(
            "cli_tabular",
            "parquet_groupby_sum_50k",
            "Parquet GROUP BY dept SUM(score) over 50,000 rows",
            pq_len,
            &cmds,
            cfg,
        )?);

        // 2d. Parquet x CSV Hash Join + GROUP BY
        let mut cmds = vec![CmdSpec {
            tool: "stury",
            program: stury_path.clone(),
            args: vec![
                "--sql".into(),
                "--with".into(),
                format!("dim={}", p(&dim_p)),
                "SELECT i.dept, SUM(i.score) AS s, MAX(d.budget) AS b FROM input i JOIN dim d ON i.dept = d.dept GROUP BY i.dept ORDER BY i.dept".into(),
                "--to".into(),
                "csv".into(),
                p(&pq_p),
            ],
            stdin_file: None,
            parity_mode: ParityMode::SortedTableHash,
        }];
        if has_bin("duckdb") {
            cmds.push(CmdSpec {
                tool: "duckdb",
                program: "duckdb".into(),
                args: vec![
                    "-csv".into(),
                    "-c".into(),
                    format!(
                        "SELECT i.dept, CAST(SUM(i.score) AS BIGINT) AS s, MAX(d.budget) AS b FROM read_parquet('{}') i JOIN read_csv_auto('{}') d ON i.dept = d.dept GROUP BY i.dept ORDER BY i.dept",
                        sql_esc(&pq_p),
                        sql_esc(&dim_p)
                    ),
                ],
                stdin_file: None,
                parity_mode: ParityMode::SortedTableHash,
            });
        }
        cases.push(run_cli_case(
            "cli_tabular",
            "parquet_join_dim",
            "Parquet x CSV Hash Join + GROUP BY (50k x 8)",
            pq_len,
            &cmds,
            cfg,
        )?);

        // 2e. Parquet Window Function
        let mut cmds = vec![CmdSpec {
            tool: "stury",
            program: stury_path.clone(),
            args: vec![
                "--sql".into(),
                "SELECT COUNT(*) FROM (SELECT id, ROW_NUMBER() OVER (PARTITION BY dept ORDER BY score DESC, id ASC) AS rn FROM input WHERE score > 900) t WHERE rn <= 10".into(),
                "--to".into(),
                "csv".into(),
                p(&pq_p),
            ],
            stdin_file: None,
            parity_mode: ParityMode::FirstInt,
        }];
        if has_bin("duckdb") {
            cmds.push(CmdSpec {
                tool: "duckdb",
                program: "duckdb".into(),
                args: vec![
                    "-csv".into(),
                    "-noheader".into(),
                    "-c".into(),
                    format!(
                        "SELECT COUNT(*) FROM (SELECT id, ROW_NUMBER() OVER (PARTITION BY dept ORDER BY score DESC, id ASC) AS rn FROM read_parquet('{}') WHERE score > 900) t WHERE rn <= 10",
                        sql_esc(&pq_p)
                    ),
                ],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            });
        }
        cases.push(run_cli_case(
            "cli_tabular",
            "parquet_window_top10",
            "Parquet Window ROW_NUMBER() top-10 per dept",
            pq_len,
            &cmds,
            cfg,
        )?);

        // 2f. TSV filtered count
        let mut cmds = vec![CmdSpec {
            tool: "stury",
            program: stury_path.clone(),
            args: vec![
                "--sql".into(),
                "SELECT COUNT(*) FROM input WHERE score > 900".into(),
                "--to".into(),
                "csv".into(),
                p(&tsv_p),
            ],
            stdin_file: None,
            parity_mode: ParityMode::FirstInt,
        }];
        if has_bin("duckdb") {
            cmds.push(CmdSpec {
                tool: "duckdb",
                program: "duckdb".into(),
                args: vec![
                    "-csv".into(),
                    "-noheader".into(),
                    "-c".into(),
                    format!(
                        "SELECT COUNT(*) FROM read_csv_auto('{}', delim='\t') WHERE score > 900",
                        sql_esc(&tsv_p)
                    ),
                ],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            });
        }
        if has_bin("mlr") {
            cmds.push(CmdSpec {
                tool: "mlr",
                program: "mlr".into(),
                args: vec![
                    "--tsv".into(),
                    "--headerless-csv-output".into(),
                    "filter".into(),
                    "$score > 900".into(),
                    "then".into(),
                    "count".into(),
                    p(&tsv_p),
                ],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            });
        }
        cases.push(run_cli_case(
            "cli_tabular",
            "tsv_filter_count_50k",
            "TSV filtered row count WHERE score > 900 over 50k rows",
            tsv_len,
            &cmds,
            cfg,
        )?);
    }

    // =========================================================================
    // 3. CLI Markup & Config: YAML, TOML, XML, HTML
    // =========================================================================
    if want("cli_markup_config") {
        eprintln!("[cli] running suite: cli_markup_config");
        let yaml_p = fixtures_dir.join("config.yaml");
        let toml_p = fixtures_dir.join("config.toml");
        let xml_p = fixtures_dir.join("catalog.xml");
        let html_p = fixtures_dir.join("page.html");

        // 3a. YAML query count
        let yaml_len = file_len(&yaml_p)?;
        let mut cmds = vec![CmdSpec {
            tool: "stury",
            program: stury_path.clone(),
            args: vec![
                "--jq".into(),
                "[.services[] | select(.replicas >= 5)] | length".into(),
                p(&yaml_p),
            ],
            stdin_file: None,
            parity_mode: ParityMode::FirstInt,
        }];
        if has_bin("yq") {
            cmds.push(CmdSpec {
                tool: "yq",
                program: "yq".into(),
                args: vec![
                    "[.services[] | select(.replicas >= 5)] | length".into(),
                    p(&yaml_p),
                ],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            });
        }
        cases.push(run_cli_case(
            "cli_markup_config",
            "yaml_query_count",
            "YAML query: count services with replicas >= 5 (1,500 entries)",
            yaml_len,
            &cmds,
            cfg,
        )?);

        // 3b. TOML validate: stury validate vs taplo check
        let toml_len = file_len(&toml_p)?;
        let mut cmds = vec![CmdSpec {
            tool: "stury",
            program: stury_path.clone(),
            args: vec!["validate".into(), p(&toml_p)],
            stdin_file: None,
            parity_mode: ParityMode::ExitOk,
        }];
        if has_bin("taplo") {
            cmds.push(CmdSpec {
                tool: "taplo",
                program: "taplo".into(),
                args: vec!["check".into(), p(&toml_p)],
                stdin_file: None,
                parity_mode: ParityMode::ExitOk,
            });
        }
        cases.push(run_cli_case(
            "cli_markup_config",
            "toml_validate_1500",
            "TOML validation over 1,500 package tables",
            toml_len,
            &cmds,
            cfg,
        )?);

        // 3c. TOML extract scalar: stury vs yq vs dasel
        let mut cmds = vec![CmdSpec {
            tool: "stury",
            program: stury_path.clone(),
            args: vec!["--jq".into(), "-r".into(), ".cluster".into(), p(&toml_p)],
            stdin_file: None,
            parity_mode: ParityMode::TrimmedScalar,
        }];
        if has_bin("yq") {
            cmds.push(CmdSpec {
                tool: "yq",
                program: "yq".into(),
                args: vec!["-p".into(), "toml".into(), ".cluster".into(), p(&toml_p)],
                stdin_file: None,
                parity_mode: ParityMode::TrimmedScalar,
            });
        }
        if has_bin("dasel") {
            cmds.push(CmdSpec {
                tool: "dasel",
                program: "dasel".into(),
                args: vec![
                    "-i".into(),
                    "toml".into(),
                    "-o".into(),
                    "json".into(),
                    "cluster".into(),
                ],
                stdin_file: Some(toml_p.clone()),
                parity_mode: ParityMode::TrimmedScalar,
            });
        }
        cases.push(run_cli_case(
            "cli_markup_config",
            "toml_extract_scalar",
            "TOML scalar extraction (.cluster) on 1,500-table file",
            toml_len,
            &cmds,
            cfg,
        )?);

        // 3d. XML XPath count: stury --xpath vs xmlstarlet vs xmllint
        let xml_len = file_len(&xml_p)?;
        let mut cmds = vec![CmdSpec {
            tool: "stury",
            program: stury_path.clone(),
            args: vec!["--xpath".into(), "count(//record)".into(), p(&xml_p)],
            stdin_file: None,
            parity_mode: ParityMode::FirstInt,
        }];
        if has_bin("xmlstarlet") {
            cmds.push(CmdSpec {
                tool: "xmlstarlet",
                program: "xmlstarlet".into(),
                args: vec![
                    "sel".into(),
                    "-t".into(),
                    "-v".into(),
                    "count(//record)".into(),
                    p(&xml_p),
                ],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            });
        }
        if has_bin("xmllint") {
            cmds.push(CmdSpec {
                tool: "xmllint",
                program: "xmllint".into(),
                args: vec!["--xpath".into(), "count(//record)".into(), p(&xml_p)],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            });
        }
        cases.push(run_cli_case(
            "cli_markup_config",
            "xml_xpath_count_6000",
            "XML XPath count(//record) over 6,000 records",
            xml_len,
            &cmds,
            cfg,
        )?);

        // 3e. HTML CSS selector extraction: stury --css vs htmlq
        let html_len = file_len(&html_p)?;
        let mut cmds = vec![CmdSpec {
            tool: "stury",
            program: stury_path.clone(),
            args: vec![
                "--css".into(),
                "-r".into(),
                "article.card h2.title text{}".into(),
                p(&html_p),
            ],
            stdin_file: None,
            parity_mode: ParityMode::LineCount,
        }];
        if has_bin("htmlq") {
            cmds.push(CmdSpec {
                tool: "htmlq",
                program: "htmlq".into(),
                args: vec!["--text".into(), "article.card h2.title".into()],
                stdin_file: Some(html_p.clone()),
                parity_mode: ParityMode::LineCount,
            });
        }
        cases.push(run_cli_case(
            "cli_markup_config",
            "html_css_titles_3000",
            "HTML5 CSS selector `article.card h2.title` text extraction (3,000 cards)",
            html_len,
            &cmds,
            cfg,
        )?);
    }

    // =========================================================================
    // 4. CLI Regex / Log Extraction: stury vs rg (ripgrep)
    // =========================================================================
    if want("cli_regex_log") {
        eprintln!("[cli] running suite: cli_regex_log");
        let log_p = fixtures_dir.join("access.log");
        let log_len = file_len(&log_p)?;
        let mut cmds = vec![CmdSpec {
            tool: "stury",
            program: stury_path.clone(),
            args: vec![
                "-R".into(),
                "-r".into(),
                "--jq".into(),
                "select(test(\"status=5[0-9]{2}\"))".into(),
                p(&log_p),
            ],
            stdin_file: None,
            parity_mode: ParityMode::LineCount,
        }];
        if has_bin("rg") {
            cmds.push(CmdSpec {
                tool: "rg",
                program: "rg".into(),
                args: vec!["status=5[0-9]{2}".into(), p(&log_p)],
                stdin_file: None,
                parity_mode: ParityMode::LineCount,
            });
        }
        cases.push(run_cli_case(
            "cli_regex_log",
            "log_5xx_regex_count",
            "Filter status=5xx lines in 35k-line access.log (streaming stury -R -r --jq vs rg)",
            log_len,
            &cmds,
            cfg,
        )?);

        // 4b. Structured PEG log extraction across all 35k lines (`stury -R --peg`)
        let peg_cmds = vec![CmdSpec {
            tool: "stury",
            program: stury_path.clone(),
            args: vec![
                "-R".into(),
                "--peg".into(),
                "line <- { [0-9T:\\-Z]+ ' ' [0-9.]+ ' ' [A-Z]+ ' ' [^ ]+ ' status=' status: num ' latency_ms=' lat: num }; num := [0-9]+ :int".into(),
                "-c".into(),
                p(&log_p),
            ],
            stdin_file: None,
            parity_mode: ParityMode::LineCount,
        }];
        cases.push(run_cli_case(
            "cli_regex_log",
            "log_peg_extract_35k",
            "Structured --peg extraction of status & latency_ms across 35k access.log lines",
            log_len,
            &peg_cmds,
            cfg,
        )?);
    }

    // =========================================================================
    // 5. CLI Lossless Edit: stury edit vs yq / jq
    // =========================================================================
    if want("cli_edit_diff") {
        eprintln!("[cli] running suite: cli_edit_diff");
        let edit_yaml = fixtures_dir.join("edit_a.yaml");
        let edit_json = fixtures_dir.join("edit_a.json");
        let yaml_len = file_len(&edit_yaml)?;
        let json_len = file_len(&edit_json)?;

        let mut cmds = vec![CmdSpec {
            tool: "stury",
            program: stury_path.clone(),
            args: vec!["edit".into(), ".replicas = 99".into(), p(&edit_yaml)],
            stdin_file: None,
            parity_mode: ParityMode::Contains("replicas: 99"),
        }];
        if has_bin("yq") {
            cmds.push(CmdSpec {
                tool: "yq",
                program: "yq".into(),
                args: vec![".replicas = 99".into(), p(&edit_yaml)],
                stdin_file: None,
                parity_mode: ParityMode::Contains("replicas: 99"),
            });
        }
        cases.push(run_cli_case(
            "cli_edit_diff",
            "edit_yaml_scalar",
            "YAML scalar edit `.replicas = 99` (stury lossless CST edit vs yq)",
            yaml_len,
            &cmds,
            cfg,
        )?);

        let mut cmds = vec![CmdSpec {
            tool: "stury",
            program: stury_path.clone(),
            args: vec!["edit".into(), ".version = 99".into(), p(&edit_json)],
            stdin_file: None,
            parity_mode: ParityMode::Contains("99"),
        }];
        if has_bin("jq") {
            cmds.push(CmdSpec {
                tool: "jq",
                program: "jq".into(),
                args: vec![".version = 99".into(), p(&edit_json)],
                stdin_file: None,
                parity_mode: ParityMode::Contains("99"),
            });
        }
        cases.push(run_cli_case(
            "cli_edit_diff",
            "edit_json_scalar",
            "JSON scalar edit `.version = 99` (stury lossless edit vs jq)",
            json_len,
            &cmds,
            cfg,
        )?);
    }

    // =========================================================================
    // 6. CLI Embedded DB: stury db + SQL vs sqlite3 CLI
    // =========================================================================
    if want("cli_db") {
        eprintln!("[cli] running suite: cli_db");
        let seed_p = fixtures_dir.join("dbsty_seed.ndjson");
        let seed_len = file_len(&seed_p)?;
        let tmp = std::env::temp_dir().join(format!("stury_cli_db_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).map_err(|e| format!("mkdir tmp db: {e}"))?;
        let db_dir = tmp.join("bench.dbsty");
        let sq_file = tmp.join("bench.sqlite");

        // Setup .dbsty/ via `stury db init` + `stury db import`
        let st = Command::new(&stury_path)
            .args(["db", "init", &p(&db_dir)])
            .status()
            .map_err(|e| format!("stury db init: {e}"))?;
        if !st.success() {
            return Err("stury db init failed".into());
        }
        let st = Command::new(&stury_path)
            .args([
                "db",
                "import",
                &p(&db_dir),
                "docs",
                &p(&seed_p),
                "--key",
                "id",
            ])
            .status()
            .map_err(|e| format!("stury db import: {e}"))?;
        if !st.success() {
            return Err("stury db import failed".into());
        }

        // Setup sqlite3 database using rusqlite so both have identical 5k rows
        {
            let conn = rusqlite::Connection::open(&sq_file)
                .map_err(|e| format!("sqlite setup open: {e}"))?;
            conn.execute_batch(
                "PRAGMA journal_mode=WAL;
                 CREATE TABLE docs (id INTEGER PRIMARY KEY, category TEXT, score INTEGER, title TEXT, body TEXT);",
            )
            .map_err(|e| format!("sqlite ddl: {e}"))?;
            let raw = fs::read(&seed_p).map_err(|e| format!("read seed: {e}"))?;
            let tx = conn
                .unchecked_transaction()
                .map_err(|e| format!("tx: {e}"))?;
            let mut stmt = tx
                .prepare("INSERT INTO docs VALUES (?1, ?2, ?3, ?4, ?5)")
                .map_err(|e| format!("prep: {e}"))?;
            for line in raw.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
                let v: serde_json::Value = serde_json::from_slice(line).expect("json");
                stmt.execute(rusqlite::params![
                    v["id"].as_i64().unwrap(),
                    v["category"].as_str().unwrap(),
                    v["score"].as_i64().unwrap(),
                    v["title"].as_str().unwrap(),
                    v["body"].as_str().unwrap(),
                ])
                .map_err(|e| format!("ins: {e}"))?;
            }
            drop(stmt);
            tx.commit().map_err(|e| format!("commit: {e}"))?;
        }

        let mut cmds = vec![CmdSpec {
            tool: "stury",
            program: stury_path.clone(),
            args: vec![
                "--sql".into(),
                "SELECT SUM(score) FROM docs".into(),
                "--to".into(),
                "csv".into(),
                p(&db_dir),
            ],
            stdin_file: None,
            parity_mode: ParityMode::FirstInt,
        }];
        if has_bin("sqlite3") {
            cmds.push(CmdSpec {
                tool: "sqlite3",
                program: "sqlite3".into(),
                args: vec![p(&sq_file), "SELECT SUM(score) FROM docs;".into()],
                stdin_file: None,
                parity_mode: ParityMode::FirstInt,
            });
        }
        cases.push(run_cli_case(
            "cli_db",
            "db_cli_sql_sum_5k",
            "CLI embedded DB SQL SUM(score) over 5,000 rows (.dbsty/ vs sqlite3)",
            seed_len,
            &cmds,
            cfg,
        )?);

        let _ = fs::remove_dir_all(&tmp);
    }

    Ok(cases)
}

fn run_cli_case(
    suite: &str,
    case_id: &str,
    desc: &str,
    input_bytes: u64,
    cmds: &[CmdSpec],
    cfg: &CliBenchConfig,
) -> Result<CaseRecord, String> {
    // 1. Warm up every tool and capture canonical parity output once (with concurrent pipe drain).
    let mut parity_digests = Vec::with_capacity(cmds.len());
    let mut versions = Vec::with_capacity(cmds.len());
    for spec in cmds {
        let mut last_stdout = Vec::new();
        for _ in 0..cfg.warmups.max(1) {
            let (out, _) = run_once(spec, true)?;
            last_stdout = out;
        }
        parity_digests.push(canonical_parity(&last_stdout, spec.parity_mode));
        versions.push(detect_tool_version(&spec.program));
    }

    // 2. Interleave timed rounds across tools so thermal/load drift affects all peers equally,
    //    using Stdio::null() so stdout pipe copying does not distort process timing.
    let mut all_round_ns: Vec<Vec<f64>> = vec![Vec::with_capacity(cfg.rounds); cmds.len()];
    let mut all_max_rss: Vec<u64> = vec![0; cmds.len()];
    for _ in 0..cfg.rounds {
        for (i, spec) in cmds.iter().enumerate() {
            let t0 = Instant::now();
            let (_, rss) = run_once(spec, false)?;
            let dt_ns = t0.elapsed().as_nanos().max(1) as f64;
            all_round_ns[i].push(dt_ns);
            if let Some(r) = rss {
                all_max_rss[i] = all_max_rss[i].max(r);
            }
        }
    }

    let mut entries = Vec::with_capacity(cmds.len());
    for (i, spec) in cmds.iter().enumerate() {
        let round_ns = std::mem::take(&mut all_round_ns[i]);
        let (median_ns, min_ns, p95_ns) = summarize_ns(&round_ns);
        let sec = median_ns * 1e-9;
        let throughput_mib_s = if sec > 0.0 && input_bytes > 0 {
            (input_bytes as f64) / (1024.0 * 1024.0) / sec
        } else {
            0.0
        };
        let throughput_mb_s = if sec > 0.0 && input_bytes > 0 {
            (input_bytes as f64) / 1_000_000.0 / sec
        } else {
            0.0
        };
        entries.push(ToolMeasurement {
            tool: spec.tool.to_owned(),
            version: versions[i].clone(),
            rounds: cfg.rounds,
            iters_per_round: 1,
            median_ns,
            min_ns,
            p95_ns,
            round_ns,
            throughput_mib_s,
            throughput_mb_s,
            peak_rss_bytes: (all_max_rss[i] > 0).then_some(all_max_rss[i]),
            insns_per_iter: None,
            insns_spread: None,
            cycles_per_iter: None,
            parity_digest: parity_digests[i].clone(),
            output_bytes: None,
        });
    }
    let parity = check_case_parity(&entries);
    Ok(CaseRecord {
        suite: suite.to_owned(),
        case_id: case_id.to_owned(),
        description: desc.to_owned(),
        input_bytes,
        parity,
        extra_note: None,
        entries,
    })
}

fn run_once(spec: &CmdSpec, capture_stdout: bool) -> Result<(Vec<u8>, Option<u64>), String> {
    let mut cmd = Command::new(&spec.program);
    cmd.args(&spec.args);
    if capture_stdout {
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
    } else {
        cmd.stdout(Stdio::null());
        cmd.stderr(Stdio::piped());
    }
    if let Some(ref f) = spec.stdin_file {
        let file = fs::File::open(f).map_err(|e| format!("open stdin {}: {e}", f.display()))?;
        cmd.stdin(Stdio::from(file));
    } else {
        cmd.stdin(Stdio::null());
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("spawn {} {:?}: {e}", spec.program, spec.args))?;

    // Drain stdout and stderr concurrently to avoid pipe-buffer deadlocks.
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let (stdout_buf, stderr_buf) = std::thread::scope(|s| {
        let err_handle = s.spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut err) = stderr_pipe {
                let _ = err.read_to_end(&mut buf);
            }
            buf
        });
        let mut out_buf = Vec::new();
        if let Some(mut out) = stdout_pipe {
            let _ = out.read_to_end(&mut out_buf);
        }
        let err_buf = err_handle.join().unwrap_or_default();
        (out_buf, err_buf)
    });

    #[cfg(unix)]
    let (success, rss) = {
        let pid = child.id() as libc::pid_t;
        let mut status: libc::c_int = 0;
        let mut ru: libc::rusage =
            // SAFETY: `libc::rusage` is a plain C struct where all-zeroes is valid.
            unsafe { std::mem::zeroed() };
        // SAFETY: Valid pid and pointers for `wait4`.
        let rc = unsafe { libc::wait4(pid, &mut status, 0, &mut ru) };
        let ok = rc == pid && libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0;
        let rss_bytes = (rc == pid && ru.ru_maxrss > 0).then(|| maxrss_to_bytes(ru.ru_maxrss));
        (ok, rss_bytes)
    };
    #[cfg(not(unix))]
    let (success, rss) = {
        let st = child
            .wait()
            .map_err(|e| format!("wait {}: {e}", spec.program))?;
        (st.success(), None)
    };

    if !success {
        return Err(format!(
            "command `{}` {:?} failed:\n{}",
            spec.program,
            spec.args,
            String::from_utf8_lossy(&stderr_buf)
        ));
    }
    Ok((stdout_buf, rss))
}

fn detect_tool_version(program: &str) -> Option<String> {
    let out = Command::new(program)
        .arg("--version")
        .stdin(Stdio::null())
        .output()
        .ok()?;
    let raw = if out.stdout.is_empty() {
        String::from_utf8_lossy(&out.stderr)
    } else {
        String::from_utf8_lossy(&out.stdout)
    };
    let line = raw.lines().find(|l| !l.trim().is_empty())?.trim();
    if line.is_empty() {
        None
    } else {
        Some(line.chars().take(64).collect())
    }
}

fn canonical_parity(stdout: &[u8], mode: ParityMode) -> String {
    let s = String::from_utf8_lossy(stdout);
    match mode {
        ParityMode::ExitOk => "exit=0".to_owned(),
        ParityMode::Contains(needle) => {
            if !s.is_empty() && s.contains(needle) {
                format!("contains={needle}")
            } else {
                format!("missing={needle} len={}", stdout.len())
            }
        }
        ParityMode::TrimmedScalar => {
            let t = s.trim().trim_matches('"').trim_matches('\'');
            format!("val={t}")
        }
        ParityMode::LineCount => {
            let n = s.lines().filter(|l| !l.trim().is_empty()).count();
            format!("lines={n}")
        }
        ParityMode::FirstInt => {
            // Find the last numeric token on stdout (skips optional CSV header line).
            let mut found = None;
            for line in s.lines() {
                let t = line.trim().trim_matches('"');
                if let Ok(v) = t.parse::<i64>() {
                    found = Some(v);
                } else if let Ok(f) = t.parse::<f64>()
                    && f.is_finite()
                {
                    found = Some(f.round() as i64);
                }
            }
            match found {
                Some(v) => format!("int={v}"),
                None => format!("raw={}", s.trim()),
            }
        }
        ParityMode::SortedTableHash => {
            // Skip header row (line 0), canonicalize each row's CSV cells, sort, and FNV-1a hash.
            let mut rows: Vec<String> = s
                .lines()
                .skip(1)
                .map(|l| l.trim().replace('"', ""))
                .filter(|l| !l.is_empty())
                .collect();
            rows.sort();
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for r in &rows {
                for b in r.as_bytes() {
                    h ^= u64::from(*b);
                    h = h.wrapping_mul(0x0100_0000_01b3);
                }
                h ^= u64::from(b'\n');
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            format!("rows={} chk={h:016x}", rows.len())
        }
    }
}

fn has_bin(name: &str) -> bool {
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    #[cfg(windows)]
    let exts: Vec<String> = std::env::var("PATHEXT")
        .unwrap_or_else(|_| ".EXE;.CMD;.BAT;.COM".to_owned())
        .split(';')
        .filter(|e| !e.is_empty())
        .map(str::to_owned)
        .collect();
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(name);
        if cand.is_file() {
            return true;
        }
        #[cfg(windows)]
        for ext in &exts {
            let cand_ext = dir.join(format!("{name}{ext}"));
            if cand_ext.is_file() {
                return true;
            }
        }
    }
    false
}

fn file_len(path: &Path) -> Result<u64, String> {
    fs::metadata(path)
        .map(|m| m.len())
        .map_err(|e| format!("stat {}: {e}", path.display()))
}

fn p(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn sql_esc(path: &Path) -> String {
    path.to_string_lossy().replace('\'', "''")
}
