#![no_main]

use std::sync::Arc;

use libfuzzer_sys::fuzz_target;
use stury::engine::opt::OptimizerConfig;
use stury::lang::sql::{SqlOptions, TableSchema};
use stury::model::columnar::{
    LogicalType, ScalarValue, TimeUnit, VARIANT_EMPTY_METADATA, variant_enc,
};
use stury::ops::query::{BatchTableSource, QueryEngine, QueryOptions};

fn make_variant(sc: &ScalarValue) -> ScalarValue {
    let mut raw = Vec::new();
    variant_enc::encode_scalar(&mut raw, sc);
    let mut framed = Vec::with_capacity(4 + VARIANT_EMPTY_METADATA.len() + raw.len());
    framed.extend_from_slice(&(VARIANT_EMPTY_METADATA.len() as u32).to_le_bytes());
    framed.extend_from_slice(&VARIANT_EMPTY_METADATA);
    framed.extend_from_slice(&raw);
    ScalarValue::Variant(framed)
}

fn build_engines() -> (QueryEngine, QueryEngine) {
    let ts_us = LogicalType::Timestamp64 {
        unit: TimeUnit::Microsecond,
        tz_id: 0,
    };
    let dec10_2 = LogicalType::Decimal {
        precision: 10,
        scale: 2,
    };
    let input_schema = TableSchema::from_pairs([
        ("id", LogicalType::Int64),
        ("name", LogicalType::Utf8),
        ("val", LogicalType::Float64),
        ("price", dec10_2.clone()),
        ("dt", LogicalType::Date32),
        ("ts", ts_us.clone()),
        ("flag", LogicalType::Bool),
        ("v", LogicalType::Variant),
    ]);
    let input_rows = vec![
        vec![
            ScalarValue::Int64(1),
            ScalarValue::Utf8("alice".into()),
            ScalarValue::Float64(1.5),
            ScalarValue::Decimal128 {
                value: 1050,
                precision: 10,
                scale: 2,
            },
            ScalarValue::Date32(20_000),
            ScalarValue::Timestamp64 {
                ticks: 1_720_051_200_000_000,
                unit: TimeUnit::Microsecond,
                tz_id: 0,
            },
            ScalarValue::Bool(true),
            make_variant(&ScalarValue::Int64(10)),
        ],
        vec![
            ScalarValue::Int64(2),
            ScalarValue::Utf8("bob".into()),
            ScalarValue::Float64(-2.25),
            ScalarValue::Decimal128 {
                value: 2500,
                precision: 10,
                scale: 2,
            },
            ScalarValue::Date32(20_001),
            ScalarValue::Timestamp64 {
                ticks: 1_720_137_600_000_000,
                unit: TimeUnit::Microsecond,
                tz_id: 0,
            },
            ScalarValue::Bool(false),
            make_variant(&ScalarValue::Utf8("hi".into())),
        ],
        vec![
            ScalarValue::Int64(3),
            ScalarValue::Null,
            ScalarValue::Float64(0.0),
            ScalarValue::Null,
            ScalarValue::Null,
            ScalarValue::Null,
            ScalarValue::Null,
            ScalarValue::Null,
        ],
    ];
    let t_schema = TableSchema::from_pairs([
        ("id", LogicalType::Int64),
        ("k", LogicalType::Utf8),
        ("x", LogicalType::Int64),
    ]);
    let t_rows = vec![
        vec![
            ScalarValue::Int64(1),
            ScalarValue::Utf8("a".into()),
            ScalarValue::Int64(100),
        ],
        vec![
            ScalarValue::Int64(2),
            ScalarValue::Utf8("b".into()),
            ScalarValue::Int64(200),
        ],
    ];
    let src_in = Arc::new(BatchTableSource::from_rows(input_schema, &input_rows).unwrap());
    let src_t = Arc::new(BatchTableSource::from_rows(t_schema, &t_rows).unwrap());

    let mut opt_opts = QueryOptions {
        sql: SqlOptions {
            max_depth: 24,
            ..SqlOptions::default()
        },
        ..QueryOptions::default()
    };
    opt_opts.engine.memory_limit = 4 << 20;

    let mut unopt_opts = opt_opts.clone();
    unopt_opts.optimizer = OptimizerConfig {
        enable_decorrelation: true,
        enable_aegraph: false,
        enable_passes: false,
        enable_join_reorder: false,
        ..OptimizerConfig::default()
    };

    let eng_opt = QueryEngine::new()
        .with_options(opt_opts)
        .with_primary(Arc::clone(&src_in) as Arc<_>)
        .with_table("t", Arc::clone(&src_t) as Arc<_>);
    let eng_unopt = QueryEngine::new()
        .with_options(unopt_opts)
        .with_primary(src_in)
        .with_table("t", src_t);
    (eng_opt, eng_unopt)
}

fn canonical_rows(rows: &[Vec<ScalarValue>]) -> Vec<Vec<String>> {
    let mut out: Vec<Vec<String>> = rows
        .iter()
        .map(|r| {
            r.iter()
                .map(|s| match s {
                    ScalarValue::Float64(f) if f.is_nan() => String::from("Float64(NaN)"),
                    ScalarValue::Float64(f) if *f == 0.0 => String::from("Float64(0.0)"),
                    _ => format!("{s:?}"),
                })
                .collect()
        })
        .collect();
    out.sort();
    out
}

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > 2048 {
        return;
    }
    let Ok(sql) = core::str::from_utf8(data) else {
        return;
    };
    // Avoid pathological cross-join explosions or non-deterministic builtins during parity check.
    let upper = sql.to_ascii_uppercase();
    if upper.contains("RANDOM") || upper.contains("UUID") || upper.contains("NOW(") {
        return;
    }
    let (eng_opt, eng_unopt) = build_engines();
    let res_opt = eng_opt.query_sql_serial(sql);
    let res_unopt = eng_unopt.query_sql_serial(sql);

    if let (Ok(o), Ok(u)) = (res_opt, res_unopt) {
        let o_rows = o.rows();
        let u_rows = u.rows();
        assert_eq!(
            o_rows.len(),
            u_rows.len(),
            "opt vs unopt row count mismatch for SQL: {sql}"
        );
        // Without ORDER BY + LIMIT, row order before LIMIT may differ; compare sorted multisets
        // when LIMIT/OFFSET is absent.
        if !upper.contains("LIMIT") && !upper.contains("OFFSET") && !upper.contains("FETCH") {
            assert_eq!(
                canonical_rows(&o_rows),
                canonical_rows(&u_rows),
                "opt vs unopt result mismatch for SQL: {sql}"
            );
        }
    }
});
