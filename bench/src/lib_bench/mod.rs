//! In-process Rust library benchmark suites comparing `stury` against real external crates.

pub mod binary_sheet;
pub mod edit_diff;
pub mod json;
pub mod markup_config;
pub mod regex_schema;
pub mod storage;
pub mod tabular;

use std::path::Path;

use crate::model::CaseRecord;
use crate::timing::BenchConfig;

/// Known library benchmark suite names.
pub const ALL_SUITES: &[&str] = &[
    "json",
    "tabular",
    "markup_config",
    "binary_sheet",
    "regex_schema",
    "storage",
    "edit_diff",
];

/// Run all selected library suites (empty slice = all suites).
pub fn run_suites(
    fixtures_dir: &Path,
    selected: &[String],
    cfg: BenchConfig,
) -> Result<Vec<CaseRecord>, String> {
    let want = |name: &str| {
        selected.is_empty()
            || selected
                .iter()
                .any(|s| s.eq_ignore_ascii_case(name) || s.eq_ignore_ascii_case("all"))
    };

    let mut cases = Vec::new();
    if want("json") {
        eprintln!("[lib] running suite: json");
        cases.extend(json::run(fixtures_dir, cfg)?);
    }
    if want("tabular") {
        eprintln!("[lib] running suite: tabular");
        cases.extend(tabular::run(fixtures_dir, cfg)?);
    }
    if want("markup_config") {
        eprintln!("[lib] running suite: markup_config");
        cases.extend(markup_config::run(fixtures_dir, cfg)?);
    }
    if want("binary_sheet") {
        eprintln!("[lib] running suite: binary_sheet");
        cases.extend(binary_sheet::run(fixtures_dir, cfg)?);
    }
    if want("regex_schema") {
        eprintln!("[lib] running suite: regex_schema");
        cases.extend(regex_schema::run(fixtures_dir, cfg)?);
    }
    if want("storage") {
        eprintln!("[lib] running suite: storage");
        cases.extend(storage::run(fixtures_dir, cfg)?);
    }
    if want("edit_diff") {
        eprintln!("[lib] running suite: edit_diff");
        cases.extend(edit_diff::run(fixtures_dir, cfg)?);
    }
    Ok(cases)
}
