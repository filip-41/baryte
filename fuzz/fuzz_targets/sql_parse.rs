#![no_main]

use libfuzzer_sys::fuzz_target;
use stury::engine::opt::{OptimizerConfig, optimize_plan};
use stury::lang::sql::{SqlCatalog, SqlOptions, TableSchema, compile_sql_with_options};
use stury::model::columnar::LogicalType;

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > 4096 {
        return;
    }
    let Ok(sql) = core::str::from_utf8(data) else {
        return;
    };
    let catalog = SqlCatalog::new()
        .with_primary(TableSchema::from_pairs([
            ("id", LogicalType::Int64),
            ("name", LogicalType::Utf8),
            ("val", LogicalType::Float64),
            ("flag", LogicalType::Bool),
            ("dt", LogicalType::Date32),
        ]))
        .with_table(
            "t",
            TableSchema::from_pairs([
                ("id", LogicalType::Int64),
                ("k", LogicalType::Utf8),
                ("x", LogicalType::Int64),
            ]),
        );
    let opts = SqlOptions {
        max_depth: 32,
        ..SqlOptions::default()
    };
    if let Ok(compiled) = compile_sql_with_options(sql, &catalog, &opts) {
        let _ = optimize_plan(compiled.plan, &OptimizerConfig::default());
    }
});
