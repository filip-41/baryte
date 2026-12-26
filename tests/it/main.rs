//! Consolidated integration test harness for `stury`.
//!
//! All standard integration test suites live as submodules of this single binary so Cargo links
//! `libstury.rlib` once instead of 26 separate times. Raw `mmap`/`mprotect(PROT_NONE)` SIMD
//! guard-page tests remain isolated in `tests/guard_page.rs` (they provoke SIGSEGV on bounds
//! violations and are excluded from AddressSanitizer runs).

#[cfg(all(feature = "std", feature = "fmt-json"))]
#[path = "../common/mod.rs"]
mod common;

#[cfg(all(
    feature = "std",
    feature = "fmt-binary",
    feature = "fmt-arrow",
    feature = "query-core"
))]
mod binary_arrow_conformance;

#[cfg(feature = "cli")]
mod cli_conformance;

#[cfg(feature = "cli")]
mod cli_m5_parity;

#[cfg(feature = "cli")]
mod cli_m5_parity_b;

#[cfg(all(feature = "fmt-config", feature = "fmt-json"))]
mod config_kv_lua_conformance;

#[cfg(all(feature = "std", feature = "fmt-json"))]
mod conformance;

#[cfg(all(
    feature = "std",
    feature = "cst",
    feature = "fmt-json",
    feature = "fmt-yaml",
    feature = "fmt-xml",
    feature = "fmt-parquet",
    feature = "query-core"
))]
mod corpus_replay;

#[cfg(all(feature = "cst", feature = "fmt-json"))]
mod cst_jsonc;

#[cfg(all(feature = "cst", feature = "fmt-xml"))]
mod cst_xml;

#[cfg(all(feature = "cst", feature = "fmt-yaml"))]
mod cst_yaml;

#[cfg(all(feature = "std", feature = "fmt-csv"))]
mod csv_conformance;

#[cfg(any(feature = "derive", feature = "serde"))]
mod derive_conformance;

#[cfg(all(feature = "std", feature = "fmt-json", feature = "query-core"))]
mod dialect_conformance;

#[cfg(all(
    feature = "cst",
    feature = "__columnar",
    feature = "fmt-json",
    feature = "fmt-yaml",
    feature = "fmt-xml"
))]
mod diff_merge_conformance;

#[cfg(all(
    feature = "std",
    feature = "fmt-csv",
    feature = "fmt-parquet",
    feature = "query-core"
))]
mod engine_conformance;

#[cfg(feature = "fmt-html")]
mod html_conformance;

#[cfg(all(
    feature = "std",
    feature = "query-core",
    feature = "fmt-csv",
    feature = "fmt-parquet"
))]
mod join_conformance;

#[cfg(all(feature = "std", feature = "query-core", feature = "fmt-json"))]
mod jq_conformance;

#[cfg(feature = "std")]
mod layers;

#[cfg(all(
    feature = "cst",
    feature = "fmt-json",
    feature = "fmt-xml",
    feature = "query-nav"
))]
mod nav_conformance;

#[cfg(all(feature = "std", feature = "fmt-parquet"))]
mod parquet_conformance;

#[cfg(feature = "query-peg")]
mod peg_conformance;

#[cfg(feature = "fmt-sheet")]
mod sheet_conformance;

#[cfg(all(
    feature = "cli",
    feature = "schema",
    feature = "cst",
    feature = "fmt-json",
    feature = "fmt-xml",
    feature = "fmt-yaml",
    feature = "fmt-csv"
))]
mod schema_conformance;

#[cfg(all(
    feature = "query-core",
    feature = "cst",
    feature = "fmt-json",
    feature = "fmt-yaml",
    feature = "fmt-xml"
))]
mod sq_conformance;

#[cfg(all(feature = "std", feature = "query-core"))]
mod sql_conformance;

#[cfg(all(feature = "std", feature = "fmt-sty"))]
mod sty_conformance;

#[cfg(all(
    feature = "std",
    feature = "fmt-config",
    feature = "fmt-json",
    feature = "__columnar"
))]
mod toml_hcl_conformance;

#[cfg(all(
    feature = "std",
    feature = "fmt-json",
    feature = "fmt-yaml",
    feature = "fmt-xml",
    feature = "fmt-parquet"
))]
mod writers_conformance;

#[cfg(all(feature = "cst", feature = "fmt-xml"))]
mod xml_conformance;

#[cfg(all(feature = "cst", feature = "fmt-yaml", feature = "fmt-xml"))]
mod yaml_conformance;
