#![no_main]

use std::sync::Arc;

use libfuzzer_sys::fuzz_target;
use stury::engine::opt::OptimizerConfig;
use stury::lang::sql::{SqlOptions, TableSchema};
use stury::model::columnar::{
    BufferBackingList, ColumnData, ColumnVector, DictKeys, LogicalType, OwnedBatch, ScalarValue,
    StringView, TimeUnit, VARIANT_EMPTY_METADATA, ValidityBitmap, VariantColumn, variant_enc,
};
use stury::ops::query::{BatchTableSource, QueryEngine, QueryOptions};

fn build_input_batch(ts_us: LogicalType, dec10_2: LogicalType, dict_ty: LogicalType) -> OwnedBatch {
    // 20 rows (>= 16) with 3-entry low-cardinality Dictionary columns (`name` and `cat`) so
    // `peelable_dict` / `finish_peeled_dict` (requires `0 < dlen < len / 2`) executes during
    // SQL expression/filter evaluation!
    const N: usize = 20;
    let mut ids = Vec::with_capacity(N);
    let mut vals = Vec::with_capacity(N);
    let mut prices = Vec::with_capacity(N);
    let mut dts = Vec::with_capacity(N);
    let mut tss = Vec::with_capacity(N);
    let mut flags = Vec::with_capacity(N);
    let mut name_keys = Vec::with_capacity(N);
    let mut cat_keys = Vec::with_capacity(N);
    let mut v_views = Vec::with_capacity(N);

    let mut null_mask = ValidityBitmap::all_valid(N);
    let mut cat_mask = ValidityBitmap::all_valid(N);

    let mut raw_i10 = Vec::new();
    variant_enc::encode_i64(&mut raw_i10, 10);
    let mut raw_hi = Vec::new();
    variant_enc::encode_str(&mut raw_hi, b"hi");
    let v_i10 = StringView::try_new_inline(&raw_i10).unwrap();
    let v_hi = StringView::try_new_inline(&raw_hi).unwrap();

    for i in 0..N {
        ids.push((i as i64) + 1);
        vals.push(match i % 4 {
            0 => 1.5,
            1 => -2.25,
            2 => 0.0,
            _ => (i as f64) * 0.5,
        });
        prices.push(1050 + (i as i128) * 150);
        dts.push(20_000 + (i as i32));
        tss.push(1_720_051_200_000_000 + (i as i64) * 86_400_000_000);
        flags.push(u8::from(i % 2 == 0));
        name_keys.push((i % 3) as u16);
        cat_keys.push((i % 3) as u16);

        if i % 5 == 2 {
            null_mask.set_null(i);
            v_views.push(VariantColumn::null_view());
        } else {
            v_views.push(if i % 2 == 0 { v_i10 } else { v_hi });
        }
        if i % 7 == 6 {
            cat_mask.set_null(i);
        }
    }

    let name_dict = Arc::new(ColumnVector::new(
        LogicalType::Utf8,
        ColumnData::StringView {
            views: vec![
                StringView::new_inline(b"alice"),
                StringView::new_inline(b"bob"),
                StringView::new_inline(b"carol"),
            ],
            buffers: BufferBackingList::Empty,
        },
    ));
    let cat_dict = Arc::new(ColumnVector::new(
        LogicalType::Utf8,
        ColumnData::StringView {
            views: vec![
                StringView::new_inline(b"alpha"),
                StringView::new_inline(b"beta"),
                StringView::new_inline(b"gamma"),
            ],
            buffers: BufferBackingList::Empty,
        },
    ));

    OwnedBatch {
        columns: vec![
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(ids)),
            ColumnVector::with_validity(
                dict_ty.clone(),
                ColumnData::Dictionary {
                    keys: DictKeys::U16(name_keys),
                    values: name_dict,
                },
                Some(null_mask.clone()),
            ),
            ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(vals)),
            ColumnVector::with_validity(
                dec10_2,
                ColumnData::FlatI128(prices),
                Some(null_mask.clone()),
            ),
            ColumnVector::with_validity(
                LogicalType::Date32,
                ColumnData::FlatI32(dts),
                Some(null_mask.clone()),
            ),
            ColumnVector::with_validity(ts_us, ColumnData::FlatI64(tss), Some(null_mask.clone())),
            ColumnVector::with_validity(
                LogicalType::Bool,
                ColumnData::FlatBool(flags),
                Some(null_mask),
            ),
            ColumnVector::new(
                LogicalType::Variant,
                ColumnData::Variant(Box::new(VariantColumn::from_parts(
                    Arc::<[u8]>::from(VARIANT_EMPTY_METADATA.as_slice()),
                    v_views,
                    BufferBackingList::Empty,
                ))),
            ),
            ColumnVector::with_validity(
                dict_ty,
                ColumnData::Dictionary {
                    keys: DictKeys::U16(cat_keys),
                    values: cat_dict,
                },
                Some(cat_mask),
            ),
        ],
        sel: None,
        raw_len: N,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    }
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
    let dict_ty = LogicalType::Dict {
        key_bits: 16,
        value_type: Box::new(LogicalType::Utf8),
    };
    let input_schema = TableSchema::from_pairs([
        ("id", LogicalType::Int64),
        ("name", dict_ty.clone()),
        ("val", LogicalType::Float64),
        ("price", dec10_2.clone()),
        ("dt", LogicalType::Date32),
        ("ts", ts_us.clone()),
        ("flag", LogicalType::Bool),
        ("v", LogicalType::Variant),
        ("cat", dict_ty.clone()),
    ]);
    let input_batch = build_input_batch(ts_us, dec10_2, dict_ty);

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
    let src_in = Arc::new(BatchTableSource::new(input_schema, vec![input_batch]));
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
