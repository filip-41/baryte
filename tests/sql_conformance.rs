//! End-to-end analytical SQL conformance, optimizer soundness, multi-format execution, and
//! optional DuckDB differential cross-check suite.

#![cfg(all(
    feature = "std",
    feature = "engine-vec",
    feature = "lang-sql",
    feature = "ops-query"
))]

use std::sync::Arc;

use stury::engine::opt::aegraph::ScopedAegraph;
use stury::engine::opt::{OptimizerConfig, optimize_plan};
use stury::ir::{BinaryOp, BuiltinId, ColId, EvalDialect, ExprArena, ExprNode, PlanOp, UnaryOp};
use stury::lang::sql::{ColumnDef, SqlOptions, TableSchema};
use stury::model::columnar::{LogicalType, ScalarValue};
use stury::ops::query::{BatchTableSource, QueryEngine, QueryOptions};

#[cfg(feature = "fmt-csv")]
use stury::ops::query::CsvTableSource;
#[cfg(feature = "fmt-json")]
use stury::ops::query::NdjsonTableSource;
#[cfg(feature = "fmt-parquet")]
use stury::ops::query::ParquetTableSource;

fn sample_sales_engine() -> QueryEngine {
    let sales_schema = TableSchema::from_pairs([
        ("id", LogicalType::Int64),
        ("dept", LogicalType::Utf8),
        ("region", LogicalType::Utf8),
        ("amount", LogicalType::Int64),
    ]);
    let sales = BatchTableSource::from_rows(
        sales_schema,
        &[
            vec![
                ScalarValue::Int64(1),
                ScalarValue::Utf8("eng".into()),
                ScalarValue::Utf8("us".into()),
                ScalarValue::Int64(100),
            ],
            vec![
                ScalarValue::Int64(2),
                ScalarValue::Utf8("eng".into()),
                ScalarValue::Utf8("eu".into()),
                ScalarValue::Int64(200),
            ],
            vec![
                ScalarValue::Int64(3),
                ScalarValue::Utf8("sales".into()),
                ScalarValue::Utf8("us".into()),
                ScalarValue::Int64(150),
            ],
            vec![
                ScalarValue::Int64(4),
                ScalarValue::Utf8("sales".into()),
                ScalarValue::Utf8("eu".into()),
                ScalarValue::Int64(50),
            ],
            vec![
                ScalarValue::Int64(5),
                ScalarValue::Utf8("ops".into()),
                ScalarValue::Utf8("us".into()),
                ScalarValue::Int64(300),
            ],
        ],
    )
    .unwrap();

    let depts_schema =
        TableSchema::from_pairs([("dept", LogicalType::Utf8), ("budget", LogicalType::Int64)]);
    let depts = BatchTableSource::from_rows(
        depts_schema,
        &[
            vec![ScalarValue::Utf8("eng".into()), ScalarValue::Int64(500)],
            vec![ScalarValue::Utf8("sales".into()), ScalarValue::Int64(250)],
            vec![ScalarValue::Utf8("hr".into()), ScalarValue::Int64(100)],
        ],
    )
    .unwrap();

    QueryEngine::new()
        .with_primary(Arc::new(sales.clone()))
        .with_table("sales", Arc::new(sales))
        .with_table("depts", Arc::new(depts))
}

#[test]
fn end_to_end_csv_parquet_ndjson_and_tree_tape() {
    // 1. CSV
    #[cfg(feature = "fmt-csv")]
    {
        let csv = b"id,name,score\n1,Alice,95\n2,Bob,82\n3,Carol,91\n".to_vec();
        let src = CsvTableSource::from_bytes(csv).unwrap();
        let eng = QueryEngine::new().with_primary(Arc::new(src));
        let res = eng
            .query_sql_serial("SELECT name, score FROM input WHERE score >= 90 ORDER BY score DESC")
            .unwrap();
        assert_eq!(
            res.rows(),
            vec![
                vec![ScalarValue::Utf8("Alice".into()), ScalarValue::Int64(95)],
                vec![ScalarValue::Utf8("Carol".into()), ScalarValue::Int64(91)],
            ]
        );
    }

    // 2. NDJSON
    #[cfg(feature = "fmt-json")]
    {
        let ndjson =
            b"{\"k\":\"a\",\"v\":10}\n{\"k\":\"b\",\"v\":25}\n{\"k\":\"a\",\"v\":15}\n".to_vec();
        let src = NdjsonTableSource::from_bytes(ndjson).unwrap();
        let eng = QueryEngine::new().with_primary(Arc::new(src));
        let res = eng
            .query_sql_serial("SELECT k, SUM(v) AS total FROM input GROUP BY k ORDER BY k ASC")
            .unwrap();
        let dec = |v: i128| ScalarValue::Decimal128 {
            value: v,
            precision: 38,
            scale: 0,
        };
        assert_eq!(
            res.rows(),
            vec![
                vec![ScalarValue::Utf8("a".into()), dec(25)],
                vec![ScalarValue::Utf8("b".into()), dec(25)],
            ]
        );
    }

    // 3. TreeTape (JSON array of objects)
    #[cfg(feature = "fmt-json")]
    {
        let json = br#"[{"city":"Prague","pop":1350},{"city":"Brno","pop":400}]"#;
        let tape = stury::formats::json::build(json).unwrap();
        let src = BatchTableSource::from_tree_tape(&tape).unwrap();
        let eng = QueryEngine::new().with_primary(Arc::new(src));
        let res = eng
            .query_sql_serial("SELECT city FROM _ WHERE pop > 500")
            .unwrap();
        assert_eq!(res.rows(), vec![vec![ScalarValue::Utf8("Prague".into())]]);
    }

    // 4. Parquet (via fixture if present in repo)
    #[cfg(feature = "fmt-parquet")]
    {
        let sample_path = std::path::Path::new("tests/fixtures/parquet/alltypes_plain.parquet");
        if sample_path.exists() {
            let bytes = std::fs::read(sample_path).unwrap();
            let reader = Arc::new(stury::host::OwnedReadAt::new(bytes.into()));
            let src = ParquetTableSource::from_read_at(reader).unwrap();
            let eng = QueryEngine::new().with_primary(Arc::new(src));
            let res = eng.query_sql_serial("SELECT COUNT(*) FROM input").unwrap();
            assert_eq!(res.row_count(), 1);
        }
    }
}

#[test]
fn correlated_subqueries_decorrelate_with_zero_nested_loop_and_empty_count_zero() {
    let eng = sample_sales_engine();

    // 1. Correlated scalar COUNT(*) over empty correlated group ('hr' has 0 rows in sales -> 0, not NULL!).
    let sql_count = "SELECT d.dept, (SELECT COUNT(*) FROM sales s WHERE s.dept = d.dept) AS n \
                     FROM depts d ORDER BY d.dept ASC";
    let plan = eng.compile_sql(sql_count).unwrap();
    // Verify Stage 1 eliminated ALL DependentJoin & Subquery nodes!
    assert!(
        plan.optimized
            .plan
            .nodes()
            .iter()
            .all(|n| !matches!(n.op, PlanOp::DependentJoin { .. })),
        "DependentJoin must be fully eliminated by Stage 1 decorrelation"
    );
    assert!(
        plan.optimized
            .plan
            .exprs()
            .nodes()
            .iter()
            .all(|n| !matches!(n, ExprNode::Subquery(_) | ExprNode::OuterCol(..))),
        "all Subquery/OuterCol nodes must be decorrelated"
    );
    let res = eng.query_sql_serial(sql_count).unwrap();
    assert_eq!(
        res.rows(),
        vec![
            vec![ScalarValue::Utf8("eng".into()), ScalarValue::Int64(2)],
            vec![ScalarValue::Utf8("hr".into()), ScalarValue::Int64(0)],
            vec![ScalarValue::Utf8("sales".into()), ScalarValue::Int64(2)],
        ]
    );

    // 2. Correlated EXISTS and NOT EXISTS
    let res_exists = eng
        .query_sql_serial(
            "SELECT d.dept FROM depts d \
             WHERE EXISTS (SELECT 1 FROM sales s WHERE s.dept = d.dept AND s.amount >= 200) \
             ORDER BY d.dept",
        )
        .unwrap();
    assert_eq!(
        res_exists.rows(),
        vec![vec![ScalarValue::Utf8("eng".into())]]
    );

    let res_not_exists = eng
        .query_sql_serial(
            "SELECT d.dept FROM depts d \
             WHERE NOT EXISTS (SELECT 1 FROM sales s WHERE s.dept = d.dept) \
             ORDER BY d.dept",
        )
        .unwrap();
    assert_eq!(
        res_not_exists.rows(),
        vec![vec![ScalarValue::Utf8("hr".into())]]
    );

    // 3. IN and NOT IN subqueries
    let res_in = eng
        .query_sql_serial("SELECT id FROM sales WHERE dept IN (SELECT dept FROM depts) ORDER BY id")
        .unwrap();
    assert_eq!(
        res_in.rows(),
        vec![
            vec![ScalarValue::Int64(1)],
            vec![ScalarValue::Int64(2)],
            vec![ScalarValue::Int64(3)],
            vec![ScalarValue::Int64(4)],
        ]
    );

    let res_not_in = eng
        .query_sql_serial(
            "SELECT id FROM sales WHERE dept NOT IN (SELECT dept FROM depts) ORDER BY id",
        )
        .unwrap();
    assert_eq!(res_not_in.rows(), vec![vec![ScalarValue::Int64(5)]]);

    // 4. LATERAL join
    let res_lat = eng
        .query_sql_serial(
            "SELECT d.dept, sub.total FROM depts d \
             JOIN LATERAL (SELECT SUM(s.amount) AS total FROM sales s WHERE s.dept = d.dept) sub ON TRUE \
             WHERE sub.total IS NOT NULL ORDER BY d.dept",
        )
        .unwrap();
    let dec = |v: i128| ScalarValue::Decimal128 {
        value: v,
        precision: 38,
        scale: 0,
    };
    assert_eq!(
        res_lat.rows(),
        vec![
            vec![ScalarValue::Utf8("eng".into()), dec(300)],
            vec![ScalarValue::Utf8("sales".into()), dec(200)],
        ]
    );
}

#[test]
fn recursive_cte_and_using_key_fixpoint() {
    let eng = QueryEngine::new();

    // Standard WITH RECURSIVE counter 1..=5
    let res = eng
        .query_sql_serial(
            "WITH RECURSIVE seq(n) AS ( \
                SELECT 1 \
                UNION ALL \
                SELECT n + 1 FROM seq WHERE n < 5 \
             ) SELECT n FROM seq ORDER BY n ASC",
        )
        .unwrap();
    assert_eq!(
        res.rows(),
        (1..=5)
            .map(|i| vec![ScalarValue::Int64(i)])
            .collect::<Vec<_>>()
    );

    // WITH RECURSIVE USING KEY retained-state fixpoint
    let res_key = eng
        .query_sql_serial(
            "WITH RECURSIVE acc(k, v) USING KEY (k) AS ( \
                SELECT 'a', 1 \
                UNION \
                SELECT k, v + 1 FROM acc WHERE v < 4 \
             ) SELECT k, v FROM acc",
        )
        .unwrap();
    assert_eq!(
        res_key.rows(),
        vec![vec![ScalarValue::Utf8("a".into()), ScalarValue::Int64(4)]]
    );
}

#[test]
fn pivot_unpivot_qualify_grouping_sets_windows_and_sketches() {
    let eng = sample_sales_engine();

    // 1. Static PIVOT (<= 20 values -> lowered to filtered HashAggregate)
    let res_piv = eng
        .query_sql_serial("PIVOT sales ON region IN ('us', 'eu') USING SUM(amount) GROUP BY dept")
        .unwrap();
    assert_eq!(res_piv.row_count(), 3);

    // 2. Dynamic PIVOT (no IN list -> 2-stage dynamic pivot)
    let res_dyn_piv = eng
        .query_sql_serial("PIVOT sales ON region USING SUM(amount) GROUP BY dept")
        .unwrap();
    assert_eq!(res_dyn_piv.row_count(), 3);

    // 3. UNPIVOT
    let wide = BatchTableSource::from_rows(
        TableSchema::from_pairs([
            ("k", LogicalType::Utf8),
            ("q1", LogicalType::Int64),
            ("q2", LogicalType::Int64),
        ]),
        &[
            vec![
                ScalarValue::Utf8("a".into()),
                ScalarValue::Int64(10),
                ScalarValue::Int64(20),
            ],
            vec![
                ScalarValue::Utf8("b".into()),
                ScalarValue::Int64(30),
                ScalarValue::Null,
            ],
        ],
    )
    .unwrap();
    let weng = QueryEngine::new().with_table("wide", Arc::new(wide));
    let res_unp = weng
        .query_sql_serial("UNPIVOT wide ON q1, q2 INTO NAME quarter VALUE rev")
        .unwrap();
    assert_eq!(res_unp.row_count(), 3); // skips NULL by default

    // 4. ROLLUP / CUBE / GROUPING SETS + GROUPING()
    let res_rollup = eng
        .query_sql_serial(
            "SELECT dept, region, SUM(amount), GROUPING(dept, region) \
             FROM sales GROUP BY ROLLUP(dept, region)",
        )
        .unwrap();
    assert!(res_rollup.row_count() >= 5);

    // 5. QUALIFY + ROW_NUMBER() + top-N window elimination
    let qual_sql =
        "SELECT id, amount FROM sales QUALIFY ROW_NUMBER() OVER (ORDER BY amount DESC) <= 2";
    let qual_plan = eng.compile_sql(qual_sql).unwrap();
    assert_eq!(qual_plan.optimized.stats.top_n_windows_eliminated, 1);
    let res_qual = eng.query_sql_serial(qual_sql).unwrap();
    assert_eq!(
        res_qual.rows(),
        vec![
            vec![ScalarValue::Int64(5), ScalarValue::Int64(300)],
            vec![ScalarValue::Int64(2), ScalarValue::Int64(200)],
        ]
    );

    // 6. GROUPS / EXCLUDE / IGNORE NULLS / INTERVAL RANGE windows
    let ts_src = BatchTableSource::from_rows(
        TableSchema::from_pairs([("d", LogicalType::Date32), ("v", LogicalType::Int64)]),
        &[
            vec![ScalarValue::Date32(19000), ScalarValue::Int64(10)],
            vec![ScalarValue::Date32(19001), ScalarValue::Null],
            vec![ScalarValue::Date32(19005), ScalarValue::Int64(30)],
        ],
    )
    .unwrap();
    let ts_eng = QueryEngine::new().with_table("ts", Arc::new(ts_src));
    let res_win = ts_eng
        .query_sql_serial(
            "SELECT d, \
             SUM(v) OVER (ORDER BY d ASC RANGE BETWEEN INTERVAL '2 days' PRECEDING AND CURRENT ROW), \
             LAST_VALUE(v IGNORE NULLS) OVER (ORDER BY d ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) \
             FROM ts ORDER BY d ASC",
        )
        .unwrap();
    assert_eq!(res_win.row_count(), 3);
    assert_eq!(res_win.rows()[1][2], ScalarValue::Int64(10));

    // 7. APPROX_COUNT_DISTINCT / APPROX_QUANTILE
    let res_sk = eng
        .query_sql_serial(
            "SELECT APPROX_COUNT_DISTINCT(dept), APPROX_QUANTILE(amount, 0.5) FROM sales",
        )
        .unwrap();
    assert_eq!(res_sk.row_count(), 1);
    assert_eq!(res_sk.rows()[0][0], ScalarValue::Int64(3));
}

#[test]
fn describe_summarize_explain_and_params() {
    let eng = sample_sales_engine().with_param("min_amt", ScalarValue::Int64(150));

    let desc = eng.query_sql_serial("DESCRIBE sales").unwrap();
    assert_eq!(desc.row_count(), 4);

    let summ = eng.query_sql_serial("SUMMARIZE sales").unwrap();
    assert_eq!(summ.row_count(), 4);

    let exp = eng
        .query_sql_serial(
            "EXPLAIN SELECT dept, SUM(amount) FROM sales WHERE amount >= $min_amt GROUP BY dept",
        )
        .unwrap();
    assert_eq!(exp.row_count(), 1);
    let ScalarValue::Utf8(exp_txt) = &exp.rows()[0][0] else {
        panic!("expected explain string");
    };
    assert!(exp_txt.contains("Optimized Physical Plan"));
    assert!(exp_txt.contains("HashAggregate"));

    let exp_an = eng
        .query_sql_serial("EXPLAIN ANALYZE SELECT dept FROM sales WHERE amount >= $min_amt")
        .unwrap();
    let ScalarValue::Utf8(an_txt) = &exp_an.rows()[0][0] else {
        panic!("expected explain analyze string");
    };
    assert!(an_txt.contains("Execution Profile"));
    assert!(an_txt.contains("Operator"));

    // SELECT * EXCLUDE / REPLACE + DISTINCT + $param
    let res_star = eng
        .query_sql_serial(
            "SELECT * EXCLUDE (region) REPLACE (amount * 2 AS amount) FROM sales WHERE amount >= $min_amt ORDER BY id",
        )
        .unwrap();
    assert_eq!(res_star.column_names, vec!["id", "dept", "amount"]);
    assert_eq!(res_star.rows()[0][2], ScalarValue::Int64(400));
}

#[test]
fn stdlib_math_string_datetime_encoding_decimal_and_try_cast() {
    let eng = QueryEngine::new();
    let res = eng
        .query_sql_serial(
            "SELECT \
                ROUND(SQRT(2.0), 4), \
                ABS(-42), \
                UPPER(TRIM('  hello  ')), \
                SUBSTR('abcdef', 2, 3), \
                REPLACE('foo-bar', '-', '_'), \
                SPLIT_PART('a,b,c', ',', 2), \
                CONCAT_WS('-', 'x', NULL, 'y'), \
                'abc%' LIKE 'abc\\%' ESCAPE '\\', \
                STRFTIME(MAKE_DATE(2025, 3, 15), '%Y/%m/%d'), \
                EXTRACT(YEAR FROM DATE '2025-03-15'), \
                DATE_DIFF('day', DATE '2025-03-10', DATE '2025-03-15'), \
                TO_HEX('Hi'), \
                BASE64_ENCODE('stury'), \
                SHA256('abc'), \
                CAST('12.34' AS DECIMAL(10, 2)), \
                TRY_CAST('not_a_num' AS BIGINT)",
        )
        .unwrap();
    let row = &res.rows()[0];
    assert_eq!(row[0], ScalarValue::Float64(14_142.0 / 10_000.0));
    assert_eq!(row[1], ScalarValue::Int64(42));
    assert_eq!(row[2], ScalarValue::Utf8("HELLO".into()));
    assert_eq!(row[3], ScalarValue::Utf8("bcd".into()));
    assert_eq!(row[4], ScalarValue::Utf8("foo_bar".into()));
    assert_eq!(row[5], ScalarValue::Utf8("b".into()));
    assert_eq!(row[6], ScalarValue::Utf8("x-y".into()));
    assert_eq!(row[7], ScalarValue::Bool(true));
    assert_eq!(row[8], ScalarValue::Utf8("2025/03/15".into()));
    assert_eq!(row[9], ScalarValue::Int64(2025));
    assert_eq!(row[10], ScalarValue::Int64(5));
    assert_eq!(row[11], ScalarValue::Utf8("4869".into()));
    assert_eq!(row[12], ScalarValue::Utf8("c3R1cnk=".into()));
    assert_eq!(
        row[13],
        ScalarValue::Utf8(
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad".into()
        )
    );
    assert_eq!(
        row[14],
        ScalarValue::Decimal128 {
            value: 1234,
            precision: 10,
            scale: 2,
        }
    );
    assert_eq!(row[15], ScalarValue::Null);
}

#[test]
fn missing_column_strict_vs_null_and_loud_string_number_error() {
    let eng = sample_sales_engine();

    // 1. Strict missing column error by default
    let err = eng
        .compile_sql("SELECT nonexistent FROM sales")
        .unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("nonexistent"), "got: {msg}");

    // 2. With null_missing_columns = true, missing column evaluates to NULL
    let opts = QueryOptions {
        sql: SqlOptions {
            null_missing_columns: true,
            ..SqlOptions::default()
        },
        ..QueryOptions::default()
    };
    let lenient = sample_sales_engine().with_options(opts);
    let res = lenient
        .query_sql_serial("SELECT id, nonexistent FROM sales WHERE id = 1")
        .unwrap();
    assert_eq!(
        res.rows(),
        vec![vec![ScalarValue::Int64(1), ScalarValue::Null]]
    );

    // 3. Loud string-vs-number diagnostic
    let err_sn = eng
        .compile_sql("SELECT * FROM sales WHERE dept = 42")
        .unwrap_err();
    let msg_sn = err_sn.to_string();
    assert!(
        msg_sn.contains("CAST"),
        "expected loud CAST hint, got: {msg_sn}"
    );
}

#[test]
fn aegraph_dialect_soundness_blocks_unsound_rewrites() {
    // 1. `e = e` MUST NEVER rewrite to `true` in ANY dialect (NaN/NULL unsoundness!)
    for dialect in [EvalDialect::Sql3vl, EvalDialect::Jq2vl, EvalDialect::Sq] {
        let mut arena = ExprArena::new();
        let c = arena.col(ColId(0));
        let eq = arena.binary(BinaryOp::Eq, c, c);
        let mut g = ScopedAegraph::new(dialect);
        let opt = g.optimize_expr(&mut arena, eq);
        assert!(
            matches!(arena.node(opt), Some(ExprNode::Binary(BinaryOp::Eq, _, _))),
            "e = e must never fold to true under {dialect:?}"
        );
    }

    // 2. `x + 0` MUST NEVER rewrite to `x` (type-check / string / variant unsoundness!)
    for dialect in [EvalDialect::Sql3vl, EvalDialect::Jq2vl, EvalDialect::Sq] {
        let mut arena = ExprArena::new();
        let c = arena.col(ColId(0));
        let z = arena.lit_expr(ScalarValue::Int64(0));
        let add = arena.binary(BinaryOp::Add, c, z);
        let mut g = ScopedAegraph::new(dialect);
        let opt = g.optimize_expr(&mut arena, add);
        assert!(
            matches!(arena.node(opt), Some(ExprNode::Binary(BinaryOp::Add, _, _))),
            "x + 0 must never fold to x under {dialect:?}"
        );
    }

    // 3. `NOT (NOT col)` MUST NOT simplify under Jq2vl / Sq (non-bool truthiness!)
    for dialect in [EvalDialect::Jq2vl, EvalDialect::Sq] {
        let mut arena = ExprArena::new();
        let c = arena.col(ColId(0));
        let n1 = arena.unary(UnaryOp::Not, c);
        let n2 = arena.unary(UnaryOp::Not, n1);
        let mut g = ScopedAegraph::new(dialect);
        let opt = g.optimize_expr(&mut arena, n2);
        assert!(
            matches!(arena.node(opt), Some(ExprNode::Unary(UnaryOp::Not, _))),
            "NOT (NOT x) must be blocked under {dialect:?}"
        );
    }

    // 4. `COALESCE` constant fold blocked under Jq2vl/Sq (never conflated with `//` or `??`)
    for dialect in [EvalDialect::Jq2vl, EvalDialect::Sq] {
        let mut arena = ExprArena::new();
        let l1 = arena.lit_expr(ScalarValue::Bool(false));
        let l2 = arena.lit_expr(ScalarValue::Int64(1));
        let call = arena.call(BuiltinId::Coalesce, &[l1, l2]);
        let mut g = ScopedAegraph::new(dialect);
        let opt = g.optimize_expr(&mut arena, call);
        assert!(
            matches!(
                arena.node(opt),
                Some(ExprNode::Call(BuiltinId::Coalesce, _, _))
            ),
            "Coalesce must not fold across dialects under {dialect:?}"
        );
    }

    // 5. Path fusion & CSE work cleanly in O(n)
    let mut arena = ExprArena::new();
    let c = arena.col(ColId(0));
    let sa = arena.intern_sym("a");
    let sb = arena.intern_sym("b");
    let p1 = arena.path_get(c, &[sa]);
    let p2 = arena.path_get(p1, &[sb]);
    let mut g = ScopedAegraph::new(EvalDialect::Sql3vl);
    let fused = g.optimize_expr(&mut arena, p2);
    assert_eq!(arena.node(fused), Some(ExprNode::PathGet(c, 2, 2)));
    assert_eq!(arena.path(2, 2), &[sa, sb]);
}

#[test]
fn optional_duckdb_differential_check() {
    let Ok(out) = std::process::Command::new("duckdb")
        .args([
            "-csv",
            "-noheader",
            "-c",
            "SELECT 1 + 2, UPPER('stury'), EXTRACT(YEAR FROM DATE '2025-07-04')",
        ])
        .output()
    else {
        return; // DuckDB not installed on PATH; skip gracefully.
    };
    if !out.status.success() {
        return;
    }
    let duck = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let eng = QueryEngine::new();
    let res = eng
        .query_sql_serial("SELECT 1 + 2, UPPER('stury'), EXTRACT(YEAR FROM DATE '2025-07-04')")
        .unwrap();
    let r = &res.rows()[0];
    let stury_line = format!(
        "{},{},{}",
        match &r[0] {
            ScalarValue::Int64(v) => v.to_string(),
            _ => String::new(),
        },
        match &r[1] {
            ScalarValue::Utf8(s) => s.clone(),
            _ => String::new(),
        },
        match &r[2] {
            ScalarValue::Int64(v) => v.to_string(),
            _ => String::new(),
        },
    );
    assert_eq!(stury_line, duck);

    // Also verify cost-based dynamic filter optimizer runs cleanly via optimize_plan
    let plan = eng.compile_sql("SELECT 1").unwrap();
    let reopt = optimize_plan(plan.logical_plan, &OptimizerConfig::default()).unwrap();
    assert!(reopt.plan.root().is_some());
    let _ = ColumnDef::new("x", LogicalType::Int64);
}

#[test]
fn unnest_set_ops_distinct_on_intervals_and_embed_registry() {
    let eng = sample_sales_engine();

    // 1. UNNEST WITH ORDINALITY
    let u = eng
        .query_sql_serial("SELECT v, ord FROM UNNEST([10, 20, 30]) WITH ORDINALITY AS t(v, ord)")
        .unwrap();
    assert_eq!(
        u.rows(),
        vec![
            vec![ScalarValue::Int64(10), ScalarValue::Int64(1)],
            vec![ScalarValue::Int64(20), ScalarValue::Int64(2)],
            vec![ScalarValue::Int64(30), ScalarValue::Int64(3)],
        ]
    );

    // 2. UNION, INTERSECT, EXCEPT
    let set_r = eng
        .query_sql_serial(
            "(SELECT id FROM sales WHERE id <= 3 UNION SELECT id FROM sales WHERE id = 2) \
             EXCEPT SELECT id FROM sales WHERE id = 1 ORDER BY id",
        )
        .unwrap();
    assert_eq!(
        set_r.rows(),
        vec![vec![ScalarValue::Int64(2)], vec![ScalarValue::Int64(3)]]
    );

    let inter = eng
        .query_sql_serial(
            "SELECT id FROM sales WHERE id <= 3 INTERSECT SELECT id FROM sales WHERE id >= 2 ORDER BY id",
        )
        .unwrap();
    assert_eq!(
        inter.rows(),
        vec![vec![ScalarValue::Int64(2)], vec![ScalarValue::Int64(3)]]
    );

    // 3. DISTINCT ON
    let don = eng
        .query_sql_serial("SELECT DISTINCT ON (dept) dept, id FROM sales ORDER BY dept, id")
        .unwrap();
    assert_eq!(don.row_count(), 3);

    // 4. DATE + INTERVAL arithmetic
    let iv = eng
        .query_sql_serial("SELECT STRFTIME(DATE '2025-01-25' + INTERVAL '10 days', '%Y-%m-%d')")
        .unwrap();
    assert_eq!(
        iv.rows(),
        vec![vec![ScalarValue::Utf8("2025-02-04".into())]]
    );

    // 5. Built-in `~jsonpath{...}` embed registered on EmbedRegistry
    let emb = eng.query_sql_serial("SELECT * FROM ~jsonpath{$}").unwrap();
    assert_eq!(emb.row_count(), 1);
}

#[test]
fn decorrelation_correlated_in_wrapped_agg_limit_window_values_and_joins() {
    let eng = sample_sales_engine();

    // Correlated IN / NOT IN with aggregate (DelimJoin.delim_cols separate from spec.left_keys).
    let a = BatchTableSource::from_rows(
        TableSchema::from_pairs([("k", LogicalType::Int64), ("x", LogicalType::Int64)]),
        &[
            vec![ScalarValue::Int64(1), ScalarValue::Int64(10)],
            vec![ScalarValue::Int64(2), ScalarValue::Int64(20)],
        ],
    )
    .unwrap();
    let b = BatchTableSource::from_rows(
        TableSchema::from_pairs([("k", LogicalType::Int64), ("v", LogicalType::Int64)]),
        &[
            vec![ScalarValue::Int64(1), ScalarValue::Int64(4)],
            vec![ScalarValue::Int64(1), ScalarValue::Int64(6)],
            vec![ScalarValue::Int64(2), ScalarValue::Int64(99)],
        ],
    )
    .unwrap();
    let ab_eng = QueryEngine::new()
        .with_table("a", Arc::new(a))
        .with_table("b", Arc::new(b));
    let in_res = ab_eng
        .query_sql_serial("SELECT a.x FROM a WHERE a.x IN (SELECT SUM(b.v) FROM b WHERE b.k = a.k)")
        .unwrap();
    assert_eq!(in_res.rows(), vec![vec![ScalarValue::Int64(10)]]);
    let not_in_res = ab_eng
        .query_sql_serial(
            "SELECT a.x FROM a WHERE a.x NOT IN (SELECT SUM(b.v) FROM b WHERE b.k = a.k)",
        )
        .unwrap();
    assert_eq!(not_in_res.rows(), vec![vec![ScalarValue::Int64(20)]]);

    // Correlated scalar subquery with wrapped ungrouped aggregates (`COUNT(*) + 1`, `COALESCE(SUM(x), 0)`).
    let wrapped_cnt = eng
        .query_sql_serial(
            "SELECT d.dept, (SELECT COUNT(*) + 1 FROM sales s WHERE s.dept = d.dept) AS n \
             FROM depts d ORDER BY d.dept",
        )
        .unwrap();
    assert_eq!(
        wrapped_cnt.rows(),
        vec![
            vec![ScalarValue::Utf8("eng".into()), ScalarValue::Int64(3)],
            vec![ScalarValue::Utf8("hr".into()), ScalarValue::Int64(1)],
            vec![ScalarValue::Utf8("sales".into()), ScalarValue::Int64(3)],
        ]
    );
    let wrapped_sum = eng
        .query_sql_serial(
            "SELECT d.dept, (SELECT COALESCE(SUM(s.amount), 0) FROM sales s WHERE s.dept = d.dept) AS tot \
             FROM depts d ORDER BY d.dept",
        )
        .unwrap();
    let dec = |v: i128| ScalarValue::Decimal128 {
        value: v,
        precision: 38,
        scale: 0,
    };
    assert_eq!(
        wrapped_sum.rows(),
        vec![
            vec![ScalarValue::Utf8("eng".into()), dec(300)],
            vec![ScalarValue::Utf8("hr".into()), dec(0)],
            vec![ScalarValue::Utf8("sales".into()), dec(200)],
        ]
    );

    // Correlated ORDER BY ... LIMIT 1 (TopK) and LIMIT 1 OFFSET 1 (Limit over Sort).
    let corr_topk = eng
        .query_sql_serial(
            "SELECT d.dept, \
             (SELECT s.amount FROM sales s WHERE s.dept = d.dept ORDER BY s.amount DESC LIMIT 1) AS top1 \
             FROM depts d ORDER BY d.dept",
        )
        .unwrap();
    assert_eq!(
        corr_topk.rows(),
        vec![
            vec![ScalarValue::Utf8("eng".into()), ScalarValue::Int64(200)],
            vec![ScalarValue::Utf8("hr".into()), ScalarValue::Null],
            vec![ScalarValue::Utf8("sales".into()), ScalarValue::Int64(150)],
        ]
    );
    let corr_off = eng
        .query_sql_serial(
            "SELECT d.dept, \
             (SELECT s.amount FROM sales s WHERE s.dept = d.dept ORDER BY s.amount DESC LIMIT 1 OFFSET 1) AS top2 \
             FROM depts d ORDER BY d.dept",
        )
        .unwrap();
    assert_eq!(
        corr_off.rows(),
        vec![
            vec![ScalarValue::Utf8("eng".into()), ScalarValue::Int64(100)],
            vec![ScalarValue::Utf8("hr".into()), ScalarValue::Null],
            vec![ScalarValue::Utf8("sales".into()), ScalarValue::Int64(50)],
        ]
    );

    // Correlated Window inside subquery.
    let corr_win = eng
        .query_sql_serial(
            "SELECT d.dept, \
             (SELECT MAX(t.rn) FROM (SELECT ROW_NUMBER() OVER (ORDER BY s.amount) AS rn FROM sales s WHERE s.dept = d.dept) t) AS max_rn \
             FROM depts d ORDER BY d.dept",
        )
        .unwrap();
    assert_eq!(
        corr_win.rows(),
        vec![
            vec![ScalarValue::Utf8("eng".into()), ScalarValue::Int64(2)],
            vec![ScalarValue::Utf8("hr".into()), ScalarValue::Null],
            vec![ScalarValue::Utf8("sales".into()), ScalarValue::Int64(2)],
        ]
    );

    // Correlated VALUES inside subquery.
    let corr_vals = eng
        .query_sql_serial(
            "SELECT d.dept, (SELECT v FROM (VALUES (d.budget + 1)) t(v)) AS b1 \
             FROM depts d ORDER BY d.dept",
        )
        .unwrap();
    assert_eq!(
        corr_vals.rows(),
        vec![
            vec![ScalarValue::Utf8("eng".into()), ScalarValue::Int64(501)],
            vec![ScalarValue::Utf8("hr".into()), ScalarValue::Int64(101)],
            vec![ScalarValue::Utf8("sales".into()), ScalarValue::Int64(251)],
        ]
    );

    // Nested correlated subquery referencing outer scope two levels up.
    let nested = eng
        .query_sql_serial(
            "SELECT d.dept FROM depts d \
             WHERE EXISTS ( \
               SELECT 1 FROM sales s WHERE s.dept = d.dept \
               AND EXISTS (SELECT 1 FROM depts d2 WHERE d2.dept = d.dept AND d2.budget > s.amount) \
             ) ORDER BY d.dept",
        )
        .unwrap();
    assert_eq!(
        nested.rows(),
        vec![
            vec![ScalarValue::Utf8("eng".into())],
            vec![ScalarValue::Utf8("sales".into())],
        ]
    );

    // HashJoin inside correlated subquery preserves NULL != NULL semantics on original equi-keys.
    let null_t = BatchTableSource::from_rows(
        TableSchema::from_pairs([("grp", LogicalType::Int64), ("k", LogicalType::Int64)]),
        &[
            vec![ScalarValue::Int64(1), ScalarValue::Null],
            vec![ScalarValue::Int64(1), ScalarValue::Int64(7)],
        ],
    )
    .unwrap();
    let null_eng = QueryEngine::new()
        .with_table("t1", Arc::new(null_t.clone()))
        .with_table("t2", Arc::new(null_t));
    let join_res = null_eng
        .query_sql_serial(
            "SELECT o.grp, \
             (SELECT COUNT(*) FROM t1 l JOIN t2 r ON l.k = r.k WHERE l.grp = o.grp AND r.grp = o.grp) AS cnt \
             FROM (VALUES (1)) o(grp)",
        )
        .unwrap();
    // Only k=7 matches (1 match), NULL = NULL must NOT match!
    assert_eq!(
        join_res.rows(),
        vec![vec![ScalarValue::Int64(1), ScalarValue::Int64(1)]]
    );

    // Surviving OuterCol with no enclosing DependentJoin must return Err, never silently wipe to Null.
    let mut bad_plan = stury::ir::PlanArena::new();
    let one = bad_plan.exprs_mut().lit_expr(ScalarValue::Int64(1));
    let vals = bad_plan.add_named_node(
        EvalDialect::Sql3vl,
        PlanOp::Values {
            rows: vec![vec![one]],
        },
        vec![LogicalType::Int64],
        vec!["x".into()],
    );
    let oc = bad_plan.exprs_mut().outer_col(0, ColId(0));
    bad_plan.add_named_node(
        EvalDialect::Sql3vl,
        PlanOp::Project {
            input: vals,
            exprs: vec![oc],
        },
        vec![LogicalType::Int64],
        vec!["bad".into()],
    );
    assert!(
        stury::engine::opt::decorrelate_plan(&mut bad_plan).is_err(),
        "live OuterCol must error instead of silently turning into Null"
    );
}

#[test]
fn aggregation_having_structural_keys_and_distinct_aggregates() {
    let eng = sample_sales_engine();

    // HAVING with aggregate call AND HAVING with SELECT alias.
    let hav1 = eng
        .query_sql_serial(
            "SELECT dept, COUNT(*) FROM sales GROUP BY dept HAVING COUNT(*) > 1 ORDER BY dept",
        )
        .unwrap();
    assert_eq!(
        hav1.rows(),
        vec![
            vec![ScalarValue::Utf8("eng".into()), ScalarValue::Int64(2)],
            vec![ScalarValue::Utf8("sales".into()), ScalarValue::Int64(2)],
        ]
    );
    let hav2 = eng
        .query_sql_serial(
            "SELECT dept, COUNT(*) AS cnt FROM sales GROUP BY dept HAVING cnt > 1 ORDER BY dept",
        )
        .unwrap();
    assert_eq!(hav2.rows(), hav1.rows());

    // Structural GROUP BY expressions (`a + 1, b + 2`) and structural agg deduplication (`FILTER`, qualifiers).
    let struct_gb = eng
        .query_sql_serial(
            "SELECT id + 1 AS g1, amount + 2 AS g2, \
             SUM(id + 1) AS s1, SUM(amount + 2) AS s2 \
             FROM sales WHERE id <= 2 GROUP BY id + 1, amount + 2 ORDER BY g1",
        )
        .unwrap();
    let dec = |v: i128| ScalarValue::Decimal128 {
        value: v,
        precision: 38,
        scale: 0,
    };
    assert_eq!(
        struct_gb.rows(),
        vec![
            vec![
                ScalarValue::Int64(2),
                ScalarValue::Int64(102),
                dec(2),
                dec(102),
            ],
            vec![
                ScalarValue::Int64(3),
                ScalarValue::Int64(202),
                dec(3),
                dec(202),
            ],
        ]
    );

    // Distinct FILTER predicates on COUNT(*) must never collide.
    let flt = eng
        .query_sql_serial(
            "SELECT COUNT(*) FILTER (WHERE amount > 100) AS hi, \
                    COUNT(*) FILTER (WHERE amount <= 100) AS lo FROM sales",
        )
        .unwrap();
    assert_eq!(
        flt.rows(),
        vec![vec![ScalarValue::Int64(3), ScalarValue::Int64(2)]]
    );

    // Qualified aggregates on same column name across joined tables must never collide.
    let qual = eng
        .query_sql_serial(
            "SELECT SUM(s.amount), SUM(d.budget) FROM sales s JOIN depts d ON s.dept = d.dept",
        )
        .unwrap();
    assert_eq!(qual.rows(), vec![vec![dec(500), dec(1500)]]);

    // Ungrouped expression `id + 100` must not collide with `GROUP BY id + 1`.
    assert!(
        eng.compile_sql("SELECT id + 100 FROM sales GROUP BY id + 1")
            .is_err()
    );

    // COUNT(DISTINCT), SUM(DISTINCT), AVG(DISTINCT) both ungrouped and grouped.
    let cd = eng
        .query_sql_serial("SELECT COUNT(DISTINCT dept) FROM sales")
        .unwrap();
    assert_eq!(cd.rows(), vec![vec![ScalarValue::Int64(3)]]);

    let dup_tbl = BatchTableSource::from_rows(
        TableSchema::from_pairs([("g", LogicalType::Utf8), ("v", LogicalType::Int64)]),
        &[
            vec![ScalarValue::Utf8("a".into()), ScalarValue::Int64(10)],
            vec![ScalarValue::Utf8("a".into()), ScalarValue::Int64(10)],
            vec![ScalarValue::Utf8("a".into()), ScalarValue::Int64(20)],
            vec![ScalarValue::Utf8("a".into()), ScalarValue::Null],
            vec![ScalarValue::Utf8("b".into()), ScalarValue::Int64(5)],
            vec![ScalarValue::Utf8("b".into()), ScalarValue::Int64(5)],
        ],
    )
    .unwrap();
    let dup_eng = QueryEngine::new().with_table("t", Arc::new(dup_tbl));
    let dist_res = dup_eng
        .query_sql_serial(
            "SELECT g, COUNT(DISTINCT v), SUM(DISTINCT v), AVG(DISTINCT v) \
             FROM t GROUP BY g ORDER BY g",
        )
        .unwrap();
    assert_eq!(
        dist_res.rows(),
        vec![
            vec![
                ScalarValue::Utf8("a".into()),
                ScalarValue::Int64(2),
                dec(30),
                ScalarValue::Float64(15.0),
            ],
            vec![
                ScalarValue::Utf8("b".into()),
                ScalarValue::Int64(1),
                dec(5),
                ScalarValue::Float64(5.0),
            ],
        ]
    );
}

#[test]
fn set_ops_coercion_precedence_paren_limit_and_typed_scalars() {
    let eng = sample_sales_engine();

    // UNION ALL NULL + Int64 and Int64 + Float64 coercion.
    let u1 = eng
        .query_sql_serial("SELECT NULL UNION ALL SELECT 1")
        .unwrap();
    assert_eq!(
        u1.rows(),
        vec![vec![ScalarValue::Null], vec![ScalarValue::Int64(1)]]
    );
    let u2 = eng
        .query_sql_serial("SELECT 1 UNION ALL SELECT 1.5")
        .unwrap();
    assert_eq!(
        u2.rows(),
        vec![
            vec![ScalarValue::Float64(1.0)],
            vec![ScalarValue::Float64(1.5)],
        ]
    );
    assert!(eng.compile_sql("SELECT 'abc' UNION ALL SELECT 1").is_err());

    // INTERSECT has higher precedence than UNION.
    let prec = eng
        .query_sql_serial("SELECT 1 UNION SELECT 2 INTERSECT SELECT 3")
        .unwrap();
    assert_eq!(prec.rows(), vec![vec![ScalarValue::Int64(1)]]);

    // Parenthesized right-side ORDER BY / LIMIT is not stolen by enclosing UNION.
    let paren = eng
        .query_sql_serial(
            "(SELECT id FROM sales ORDER BY id DESC LIMIT 1) \
             UNION ALL \
             (SELECT id FROM sales ORDER BY id ASC LIMIT 1)",
        )
        .unwrap();
    assert_eq!(
        paren.rows(),
        vec![vec![ScalarValue::Int64(5)], vec![ScalarValue::Int64(1)]]
    );

    // Decimal rescaling and Date32 -> Timestamp64 conversion in VALUES / CASE / IS DISTINCT FROM.
    let dec_vals = eng
        .query_sql_serial("SELECT * FROM (VALUES (CAST(1.25 AS DECIMAL(10, 2))), (2)) t(v)")
        .unwrap();
    assert_eq!(
        dec_vals.rows(),
        vec![
            vec![ScalarValue::Decimal128 {
                value: 125,
                precision: 38,
                scale: 2,
            }],
            vec![ScalarValue::Decimal128 {
                value: 200,
                precision: 38,
                scale: 2,
            }],
        ]
    );
    let ts_vals = eng
        .query_sql_serial(
            "SELECT STRFTIME(v, '%Y-%m-%d %H:%M:%S') FROM \
             (VALUES (DATE '2025-01-02'), (TIMESTAMP '2025-01-03 12:30:00')) t(v)",
        )
        .unwrap();
    assert_eq!(
        ts_vals.rows(),
        vec![
            vec![ScalarValue::Utf8("2025-01-02 00:00:00".into())],
            vec![ScalarValue::Utf8("2025-01-03 12:30:00".into())],
        ]
    );
    let case_dec = eng
        .query_sql_serial(
            "SELECT CASE WHEN TRUE THEN CAST(12.34 AS DECIMAL(10, 2)) ELSE CAST(0.00 AS DECIMAL(10, 2)) END, \
             CAST(1.50 AS DECIMAL(10, 2)) IS NOT DISTINCT FROM CAST(1.5 AS DECIMAL(10, 1))",
        )
        .unwrap();
    assert_eq!(
        case_dec.rows(),
        vec![vec![
            ScalarValue::Decimal128 {
                value: 1234,
                precision: 10,
                scale: 2,
            },
            ScalarValue::Bool(true),
        ]]
    );

    // UNPIVOT uses unified value type across Int64 + Float64 columns.
    let mix = BatchTableSource::from_rows(
        TableSchema::from_pairs([
            ("k", LogicalType::Utf8),
            ("a", LogicalType::Int64),
            ("b", LogicalType::Float64),
        ]),
        &[vec![
            ScalarValue::Utf8("r1".into()),
            ScalarValue::Int64(1),
            ScalarValue::Float64(2.5),
        ]],
    )
    .unwrap();
    let mix_eng = QueryEngine::new().with_table("m", Arc::new(mix));
    let unp = mix_eng
        .query_sql_serial("UNPIVOT m ON a, b INTO NAME col VALUE val")
        .unwrap();
    assert_eq!(
        unp.rows(),
        vec![
            vec![
                ScalarValue::Utf8("r1".into()),
                ScalarValue::Utf8("a".into()),
                ScalarValue::Float64(1.0),
            ],
            vec![
                ScalarValue::Utf8("r1".into()),
                ScalarValue::Utf8("b".into()),
                ScalarValue::Float64(2.5),
            ],
        ]
    );
}

#[test]
fn parser_binder_guards_order_by_ambiguity_arrays_intervals_and_concat() {
    let eng = sample_sales_engine();

    // 0-argument window functions return semantic error instead of panicking.
    for q in [
        "SELECT SUM() OVER () FROM sales",
        "SELECT COUNT() OVER () FROM sales",
        "SELECT LAG() OVER () FROM sales",
    ] {
        assert!(eng.compile_sql(q).is_err(), "expected error for {q}");
    }

    // Deeply nested PIVOT / UNPIVOT returns Depth error without stack overflow.
    let deep_pivot = "PIVOT ".repeat(50_000);
    let err = eng.compile_sql(&deep_pivot).unwrap_err();
    assert!(err.to_string().contains("Depth"), "got: {err}");
    let deep_unpivot = "UNPIVOT ".repeat(50_000);
    let err2 = eng.compile_sql(&deep_unpivot).unwrap_err();
    assert!(err2.to_string().contains("Depth"), "got: {err2}");

    // Multiple hidden ORDER BY columns preserve independent sort keys.
    let multi_ord = eng
        .query_sql_serial("SELECT id FROM sales ORDER BY dept ASC, amount DESC")
        .unwrap();
    assert_eq!(
        multi_ord.rows(),
        vec![
            vec![ScalarValue::Int64(2)], // eng, 200
            vec![ScalarValue::Int64(1)], // eng, 100
            vec![ScalarValue::Int64(5)], // ops, 300
            vec![ScalarValue::Int64(3)], // sales, 150
            vec![ScalarValue::Int64(4)], // sales, 50
        ]
    );

    // SELECT DISTINCT rejects non-SELECT ORDER BY; out-of-range positional ORDER BY errors.
    assert!(
        eng.compile_sql("SELECT DISTINCT dept FROM sales ORDER BY amount")
            .is_err()
    );
    assert!(
        eng.compile_sql("SELECT dept FROM sales ORDER BY 100")
            .is_err()
    );

    // Ambiguous column reference returns semantic error.
    let amb = eng
        .compile_sql("SELECT dept FROM sales JOIN depts ON sales.dept = depts.dept")
        .unwrap_err();
    assert!(amb.to_string().contains("ambiguous"), "got: {amb}");

    // ARRAY[...] and nested [[...]] and -9223372036854775808 (i64::MIN).
    let arr = eng
        .query_sql_serial("SELECT ARRAY[1, 2, 3], [[1, 2], [3, 4]], -9223372036854775808")
        .unwrap();
    assert_eq!(
        arr.rows(),
        vec![vec![
            ScalarValue::List(vec![
                ScalarValue::Int64(1),
                ScalarValue::Int64(2),
                ScalarValue::Int64(3),
            ]),
            ScalarValue::List(vec![
                ScalarValue::List(vec![ScalarValue::Int64(1), ScalarValue::Int64(2)]),
                ScalarValue::List(vec![ScalarValue::Int64(3), ScalarValue::Int64(4)]),
            ]),
            ScalarValue::Int64(i64::MIN),
        ]]
    );

    // Empty and odd-token INTERVAL strings rejected.
    assert!(
        eng.compile_sql("SELECT DATE '2025-01-01' + INTERVAL ''")
            .is_err()
    );
    assert!(
        eng.compile_sql("SELECT DATE '2025-01-01' + INTERVAL '1 day extra'")
            .is_err()
    );

    // Linear `||` concat chain (40 chained concats) + NULL propagation.
    let chain = (0..40).map(|_| "'a'").collect::<Vec<_>>().join(" || ");
    let cat_res = eng
        .query_sql_serial(&format!("SELECT {chain}, 'a' || NULL || 'b'"))
        .unwrap();
    assert_eq!(
        cat_res.rows(),
        vec![vec![ScalarValue::Utf8("a".repeat(40)), ScalarValue::Null,]]
    );
}

#[test]
fn optimizer_short_circuit_pruning_pivot_distinct_on_qualify_unnest_and_strict_types() {
    let eng = sample_sales_engine();

    // Short-circuit `x <> 0 AND 10 / x > 2` preserved by aegraph.
    let zt = BatchTableSource::from_rows(
        TableSchema::from_pairs([("id", LogicalType::Int64), ("x", LogicalType::Int64)]),
        &[
            vec![ScalarValue::Int64(1), ScalarValue::Int64(0)],
            vec![ScalarValue::Int64(2), ScalarValue::Int64(2)],
            vec![ScalarValue::Int64(3), ScalarValue::Int64(10)],
        ],
    )
    .unwrap();
    let z_eng = QueryEngine::new().with_table("z", Arc::new(zt));
    let sc = z_eng
        .query_sql_serial("SELECT id FROM z WHERE x <> 0 AND 10 / x > 2")
        .unwrap();
    assert_eq!(sc.rows(), vec![vec![ScalarValue::Int64(2)]]);

    // Jq2vl Mul is non-commutative in aegraph.
    let mut arena = ExprArena::new();
    let c0 = arena.col(ColId(0));
    let c1 = arena.col(ColId(1));
    let m1 = arena.binary(BinaryOp::Mul, c1, c0);
    let mut g = ScopedAegraph::new(EvalDialect::Jq2vl);
    let m_opt = g.optimize_expr(&mut arena, m1);
    assert_eq!(
        arena.node(m_opt),
        Some(ExprNode::Binary(BinaryOp::Mul, c1, c0))
    );

    // Scan column pruning actually sets Scan.projection and increments stats.scans_pruned.
    let pruned = eng.compile_sql("SELECT dept FROM sales").unwrap();
    assert!(pruned.optimized.stats.scans_pruned >= 1);
    assert!(pruned.optimized.plan.nodes().iter().any(|n| matches!(
        &n.op,
        PlanOp::Scan {
            projection: Some(p),
            ..
        } if p.len() == 1
    )));
    assert_eq!(
        eng.query_sql_serial("SELECT dept FROM sales")
            .unwrap()
            .row_count(),
        5
    );

    // PIVOT with NULL key and COUNT(*) default 0 (static and dynamic).
    let p_tbl = BatchTableSource::from_rows(
        TableSchema::from_pairs([
            ("g", LogicalType::Utf8),
            ("k", LogicalType::Utf8),
            ("v", LogicalType::Int64),
        ]),
        &[
            vec![
                ScalarValue::Utf8("r1".into()),
                ScalarValue::Utf8("a".into()),
                ScalarValue::Int64(10),
            ],
            vec![
                ScalarValue::Utf8("r1".into()),
                ScalarValue::Null,
                ScalarValue::Int64(5),
            ],
            vec![
                ScalarValue::Utf8("r2".into()),
                ScalarValue::Utf8("b".into()),
                ScalarValue::Int64(7),
            ],
        ],
    )
    .unwrap();
    let p_eng = QueryEngine::new().with_table("p", Arc::new(p_tbl));
    let spiv = p_eng
        .query_sql_serial("PIVOT p ON k IN ('a', NULL) USING COUNT(*) GROUP BY g")
        .unwrap();
    assert_eq!(spiv.row_count(), 2);
    let r1 = spiv
        .rows()
        .into_iter()
        .find(|r| r[0] == ScalarValue::Utf8("r1".into()))
        .unwrap();
    assert_eq!(r1[1], ScalarValue::Int64(1));
    assert_eq!(r1[2], ScalarValue::Int64(1));
    let dpiv = p_eng
        .query_sql_serial("PIVOT p ON k USING COUNT(*) GROUP BY g")
        .unwrap();
    let dr2 = dpiv
        .rows()
        .into_iter()
        .find(|r| r[0] == ScalarValue::Utf8("r2".into()))
        .unwrap();
    // Dynamic pivot missing COUNT cell must be 0, not NULL!
    assert_eq!(dr2[1], ScalarValue::Int64(0));
    assert_eq!(dr2[2], ScalarValue::Int64(1));

    // DISTINCT ON sorts BEFORE deduplicating and supports non-column expressions.
    let don = eng
        .query_sql_serial(
            "SELECT DISTINCT ON (dept) dept, amount FROM sales ORDER BY dept ASC, amount DESC",
        )
        .unwrap();
    assert_eq!(
        don.rows(),
        vec![
            vec![ScalarValue::Utf8("eng".into()), ScalarValue::Int64(200)],
            vec![ScalarValue::Utf8("ops".into()), ScalarValue::Int64(300)],
            vec![ScalarValue::Utf8("sales".into()), ScalarValue::Int64(150)],
        ]
    );
    let don_expr = eng
        .query_sql_serial(
            "SELECT DISTINCT ON (UPPER(dept)) dept, amount FROM sales ORDER BY UPPER(dept) ASC, amount DESC",
        )
        .unwrap();
    assert_eq!(don_expr.rows(), don.rows());

    // QUALIFY resolves SELECT aliases.
    let q_alias = eng
        .query_sql_serial(
            "SELECT id, ROW_NUMBER() OVER (PARTITION BY dept ORDER BY amount DESC) AS rn \
             FROM sales QUALIFY rn = 1 ORDER BY id",
        )
        .unwrap();
    assert_eq!(
        q_alias.rows(),
        vec![
            vec![ScalarValue::Int64(2), ScalarValue::Int64(1)],
            vec![ScalarValue::Int64(3), ScalarValue::Int64(1)],
            vec![ScalarValue::Int64(5), ScalarValue::Int64(1)],
        ]
    );

    // Lateral UNNEST with arbitrary expression, LEFT JOIN empty-list NULL emission, and ON predicate.
    let tags_tbl = BatchTableSource::from_rows(
        TableSchema::from_pairs([("id", LogicalType::Int64), ("tags", LogicalType::Utf8)]),
        &[
            vec![ScalarValue::Int64(1), ScalarValue::Utf8("a,b".into())],
            vec![ScalarValue::Int64(2), ScalarValue::Null],
        ],
    )
    .unwrap();
    let tag_eng = QueryEngine::new().with_table("t", Arc::new(tags_tbl));
    let lu = tag_eng
        .query_sql_serial(
            "SELECT t.id, u.tok FROM t LEFT JOIN UNNEST(STRING_SPLIT(t.tags, ',')) AS u(tok) ON TRUE ORDER BY t.id, u.tok",
        )
        .unwrap();
    assert_eq!(
        lu.rows(),
        vec![
            vec![ScalarValue::Int64(1), ScalarValue::Utf8("a".into())],
            vec![ScalarValue::Int64(1), ScalarValue::Utf8("b".into())],
            vec![ScalarValue::Int64(2), ScalarValue::Null],
        ]
    );

    // strict_string_number_cmp across IS DISTINCT FROM, CASE, IN subquery, Quantified.
    assert!(
        eng.compile_sql("SELECT dept IS DISTINCT FROM 1 FROM sales")
            .is_err()
    );
    assert!(
        eng.compile_sql("SELECT CASE dept WHEN 1 THEN 'x' END FROM sales")
            .is_err()
    );
    assert!(
        eng.compile_sql("SELECT * FROM sales WHERE dept IN (SELECT amount FROM sales)")
            .is_err()
    );
    assert!(
        eng.compile_sql("SELECT * FROM sales WHERE dept = ANY (SELECT amount FROM sales)")
            .is_err()
    );

    // SUMMARIZE computes avg for Decimal128.
    let dec_tbl = BatchTableSource::from_rows(
        TableSchema::from_pairs([(
            "price",
            LogicalType::Decimal {
                precision: 10,
                scale: 2,
            },
        )]),
        &[
            vec![ScalarValue::Decimal128 {
                value: 1000,
                precision: 10,
                scale: 2,
            }],
            vec![ScalarValue::Decimal128 {
                value: 2000,
                precision: 10,
                scale: 2,
            }],
        ],
    )
    .unwrap();
    let dec_eng = QueryEngine::new().with_table("d", Arc::new(dec_tbl));
    let sum_res = dec_eng.query_sql_serial("SUMMARIZE d").unwrap();
    assert_eq!(sum_res.rows()[0][5], ScalarValue::Utf8("15.0000".into()));
}

#[test]
fn recursive_cte_limits_and_stdlib_edge_cases() {
    let eng = sample_sales_engine();

    // Infinite recursive CTE returns Err instead of silently truncating.
    let inf = eng.query_sql_serial(
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT * FROM r",
    );
    assert!(inf.is_err(), "infinite recursive CTE must error");

    // USING KEY with NaN converges instead of looping.
    let nan_rec = eng
        .query_sql_serial(
            "WITH RECURSIVE r(k, v) USING KEY (k) AS ( \
                SELECT 1, CAST('NaN' AS DOUBLE) \
                UNION ALL \
                SELECT k, CAST('NaN' AS DOUBLE) FROM r \
             ) SELECT k FROM r",
        )
        .unwrap();
    assert_eq!(nan_rec.rows(), vec![vec![ScalarValue::Int64(1)]]);

    // Recursive CTE widens anchor NULL to step Int64.
    let wide = eng
        .query_sql_serial(
            "WITH RECURSIVE r(n, v) AS ( \
                SELECT 1, NULL \
                UNION ALL \
                SELECT n + 1, n * 10 FROM r WHERE n < 3 \
             ) SELECT n, v FROM r ORDER BY n",
        )
        .unwrap();
    assert_eq!(
        wide.rows(),
        vec![
            vec![ScalarValue::Int64(1), ScalarValue::Null],
            vec![ScalarValue::Int64(2), ScalarValue::Int64(10)],
            vec![ScalarValue::Int64(3), ScalarValue::Int64(20)],
        ]
    );

    // Datetime fixes: DATE + INTERVAL '1 hour' -> Timestamp64, DATE_ADD(d, NULL) -> NULL,
    // EXTRACT(EPOCH) on empty table -> Float64, MAKE_TIMESTAMP micro carry & NaN rejection,
    // %W vs %V, STRPTIME trailing garbage rejection + %p/%j/%F/%T/%b/%B/%z.
    let dt = eng
        .query_sql_serial(
            "SELECT STRFTIME(DATE '2025-01-01' + INTERVAL '1 hour', '%Y-%m-%d %H:%M:%S'), \
             DATE_ADD(DATE '2025-01-01', NULL), \
             STRFTIME(MAKE_TIMESTAMP(2025, 1, 1, 0, 0, 5.9999999), '%Y-%m-%d %H:%M:%S.%f'), \
             STRFTIME(DATE '2025-01-01', '%W-%V'), \
             STRFTIME(STRPTIME('2025-07-04 02:30:00 PM +0200', '%F %I:%M:%S %p %z'), '%F %T'), \
             STRFTIME(STRPTIME('2025-060', '%Y-%j'), '%F'), \
             STRFTIME(STRPTIME('Mar 15 2025', '%b %d %Y'), '%F')",
        )
        .unwrap();
    assert_eq!(
        dt.rows(),
        vec![vec![
            ScalarValue::Utf8("2025-01-01 01:00:00".into()),
            ScalarValue::Null,
            ScalarValue::Utf8("2025-01-01 00:00:06.000000".into()),
            ScalarValue::Utf8("00-01".into()),
            ScalarValue::Utf8("2025-07-04 12:30:00".into()),
            ScalarValue::Utf8("2025-03-01".into()),
            ScalarValue::Utf8("2025-03-15".into()),
        ]]
    );
    assert!(
        eng.query_sql_serial("SELECT STRPTIME('2025-01-01garbage', '%Y-%m-%d')")
            .is_err()
    );
    assert!(
        eng.query_sql_serial("SELECT TO_TIMESTAMP(CAST('NaN' AS DOUBLE))")
            .is_err()
    );
    assert!(
        eng.query_sql_serial("SELECT MAKE_TIMESTAMP(2025, 1, 1, 0, 0, CAST('NaN' AS DOUBLE))")
            .is_err()
    );

    let empty_ts =
        BatchTableSource::from_rows(TableSchema::from_pairs([("d", LogicalType::Date32)]), &[])
            .unwrap();
    let empty_eng = QueryEngine::new().with_table("e", Arc::new(empty_ts));
    let ep = empty_eng
        .query_sql_serial("SELECT EXTRACT(EPOCH FROM d) FROM e")
        .unwrap();
    assert_eq!(ep.schema, vec![LogicalType::Float64]);

    // String & math fixes: SUBSTR negative start & i64::MIN, ILIKE uppercase escape, SIMILAR TO,
    // SIGN(u64::MAX), ROUND/TRUNC(..., NaN), NULLIF(NaN, NaN).
    let sm = eng
        .query_sql_serial(
            "SELECT SUBSTR('abc', -5, 3), \
             SUBSTR('abc', 0, -9223372036854775808), \
             'a%b' ILIKE 'AE%B' ESCAPE 'E', \
             'a]b' SIMILAR TO 'a[\\]]b' ESCAPE '\\', \
             'abc' SIMILAR TO 'abc)', \
             ISNAN(ROUND(1.5, CAST('NaN' AS DOUBLE))), \
             ISNAN(TRUNC(1.5, CAST('NaN' AS DOUBLE))), \
             ISNAN(NULLIF(CAST('NaN' AS DOUBLE), CAST('NaN' AS DOUBLE)))",
        )
        .unwrap();
    assert_eq!(
        sm.rows(),
        vec![vec![
            ScalarValue::Utf8("a".into()),
            ScalarValue::Utf8("".into()),
            ScalarValue::Bool(true),
            ScalarValue::Bool(true),
            ScalarValue::Bool(false),
            ScalarValue::Bool(true),
            ScalarValue::Bool(true),
            ScalarValue::Bool(true),
        ]]
    );

    let u_tbl = BatchTableSource::from_rows(
        TableSchema::from_pairs([("u", LogicalType::UInt64)]),
        &[
            vec![ScalarValue::UInt64(u64::MAX)],
            vec![ScalarValue::UInt64(0)],
        ],
    )
    .unwrap();
    let u_eng = QueryEngine::new().with_table("u", Arc::new(u_tbl));
    let sgn = u_eng.query_sql_serial("SELECT SIGN(u) FROM u").unwrap();
    assert_eq!(
        sgn.rows(),
        vec![vec![ScalarValue::Int64(1)], vec![ScalarValue::Int64(0)]]
    );

    // TreeTape escapes + nested object Variant preservation + streaming Limit across batches.
    #[cfg(feature = "fmt-json")]
    {
        let json = br#"[{"k":"a\"b\nc","nested":{"x":42}}]"#;
        let tape = stury::formats::json::build(json).unwrap();
        let src = BatchTableSource::from_tree_tape(&tape).unwrap();
        let j_eng = QueryEngine::new().with_primary(Arc::new(src));
        let jr = j_eng
            .query_sql_serial("SELECT k, nested IS NOT NULL FROM input")
            .unwrap();
        assert_eq!(
            jr.rows(),
            vec![vec![
                ScalarValue::Utf8("a\"b\nc".into()),
                ScalarValue::Bool(true),
            ]]
        );
    }

    // Streaming Limit over multiple batches with offset.
    let lim = eng
        .query_sql_serial("SELECT id FROM sales ORDER BY id LIMIT 2 OFFSET 2")
        .unwrap();
    assert_eq!(
        lim.rows(),
        vec![vec![ScalarValue::Int64(3)], vec![ScalarValue::Int64(4)]]
    );

    // XML xpath embed on NavEmbedProvider.
    #[cfg(all(feature = "engine-nav", feature = "lang-nav", feature = "fmt-xml"))]
    {
        let x_res = eng.query_sql_serial("SELECT * FROM ~xpath{/root}").unwrap();
        assert_eq!(x_res.row_count(), 1);
    }
}

#[test]
fn dead_project_column_pruning_skips_dead_expressions() {
    let str_tbl = BatchTableSource::from_rows(
        TableSchema::from_pairs([("a", LogicalType::Int64), ("b", LogicalType::Utf8)]),
        &[
            vec![ScalarValue::Int64(1), ScalarValue::Utf8("hi".into())],
            vec![ScalarValue::Int64(2), ScalarValue::Utf8("yo".into())],
        ],
    )
    .unwrap();
    let div_tbl = BatchTableSource::from_rows(
        TableSchema::from_pairs([("a", LogicalType::Int64), ("b", LogicalType::Int64)]),
        &[
            vec![ScalarValue::Int64(0), ScalarValue::Int64(2)],
            vec![ScalarValue::Int64(0), ScalarValue::Int64(5)],
        ],
    )
    .unwrap();
    let eng = QueryEngine::new()
        .with_table("t_str", Arc::new(str_tbl))
        .with_table("t_div", Arc::new(div_tbl));

    // Dead `UPPER(b)` must not be remapped to col 0 (`Int64`), avoiding TypeMismatch.
    let r1 = eng
        .query_sql_serial(
            "SELECT sub.a FROM (SELECT a, UPPER(b) AS ub FROM t_str) sub ORDER BY sub.a",
        )
        .unwrap();
    assert_eq!(
        r1.rows(),
        vec![vec![ScalarValue::Int64(1)], vec![ScalarValue::Int64(2)]]
    );

    // Dead `100 / b` must not be remapped to col 0 (`0`), avoiding DivisionByZero.
    let r2 = eng
        .query_sql_serial("SELECT sub.a FROM (SELECT a, 100 / b AS ratio FROM t_div) sub")
        .unwrap();
    assert_eq!(
        r2.rows(),
        vec![vec![ScalarValue::Int64(0)], vec![ScalarValue::Int64(0)]]
    );
}

#[test]
fn left_join_unnest_uncorrelated_and_correlated_with_on_predicate() {
    let list_ty = LogicalType::List(Box::new(LogicalType::Int64));
    let tbl = BatchTableSource::from_rows(
        TableSchema::from_pairs([("id", LogicalType::Int64), ("arr", list_ty)]),
        &[
            vec![
                ScalarValue::Int64(1),
                ScalarValue::List(vec![ScalarValue::Int64(1), ScalarValue::Int64(2)]),
            ],
            vec![
                ScalarValue::Int64(2),
                ScalarValue::List(vec![ScalarValue::Int64(1), ScalarValue::Int64(10)]),
            ],
            vec![ScalarValue::Int64(3), ScalarValue::List(vec![])],
            vec![ScalarValue::Int64(4), ScalarValue::Null],
            vec![
                ScalarValue::Int64(5),
                ScalarValue::List(vec![ScalarValue::Int64(6), ScalarValue::Int64(8)]),
            ],
        ],
    )
    .unwrap();
    let eng = QueryEngine::new().with_table("t", Arc::new(tbl));

    // Uncorrelated constant UNNEST preserves unmatched left rows.
    let uncorr = eng
        .query_sql_serial(
            "SELECT t.id, u.x FROM t LEFT JOIN UNNEST([1, 2]) AS u(x) ON u.x = t.id ORDER BY t.id",
        )
        .unwrap();
    assert_eq!(
        uncorr.rows(),
        vec![
            vec![ScalarValue::Int64(1), ScalarValue::Int64(1)],
            vec![ScalarValue::Int64(2), ScalarValue::Int64(2)],
            vec![ScalarValue::Int64(3), ScalarValue::Null],
            vec![ScalarValue::Int64(4), ScalarValue::Null],
            vec![ScalarValue::Int64(5), ScalarValue::Null],
        ]
    );

    // Correlated LEFT JOIN UNNEST with ON predicate preserves unmatched left rows with NULLs.
    let corr = eng
        .query_sql_serial(
            "SELECT t.id, u.x FROM t LEFT JOIN UNNEST(t.arr) AS u(x) ON u.x > 5 ORDER BY t.id, u.x",
        )
        .unwrap();
    assert_eq!(
        corr.rows(),
        vec![
            vec![ScalarValue::Int64(1), ScalarValue::Null],
            vec![ScalarValue::Int64(2), ScalarValue::Int64(10)],
            vec![ScalarValue::Int64(3), ScalarValue::Null],
            vec![ScalarValue::Int64(4), ScalarValue::Null],
            vec![ScalarValue::Int64(5), ScalarValue::Int64(6)],
            vec![ScalarValue::Int64(5), ScalarValue::Int64(8)],
        ]
    );

    // Correlated LEFT JOIN UNNEST WITH ORDINALITY preserves original ordinality and NULL-pads misses.
    let corr_ord = eng
        .query_sql_serial(
            "SELECT t.id, u.x, u.ord FROM t \
             LEFT JOIN UNNEST(t.arr) WITH ORDINALITY AS u(x, ord) ON u.x > 5 \
             ORDER BY t.id, u.ord",
        )
        .unwrap();
    assert_eq!(
        corr_ord.rows(),
        vec![
            vec![ScalarValue::Int64(1), ScalarValue::Null, ScalarValue::Null],
            vec![
                ScalarValue::Int64(2),
                ScalarValue::Int64(10),
                ScalarValue::Int64(2)
            ],
            vec![ScalarValue::Int64(3), ScalarValue::Null, ScalarValue::Null],
            vec![ScalarValue::Int64(4), ScalarValue::Null, ScalarValue::Null],
            vec![
                ScalarValue::Int64(5),
                ScalarValue::Int64(6),
                ScalarValue::Int64(1)
            ],
            vec![
                ScalarValue::Int64(5),
                ScalarValue::Int64(8),
                ScalarValue::Int64(2)
            ],
        ]
    );
}

#[test]
fn set_op_union_intersect_order_limit_and_temporal_dedup() {
    let mk = |vals: &[i64]| {
        let rows: Vec<_> = vals.iter().map(|&v| vec![ScalarValue::Int64(v)]).collect();
        Arc::new(
            BatchTableSource::from_rows(
                TableSchema::from_pairs([("x", LogicalType::Int64)]),
                &rows,
            )
            .unwrap(),
        )
    };
    let eng = QueryEngine::new()
        .with_table("t1", mk(&[5]))
        .with_table("t2", mk(&[1, 2]))
        .with_table("t3", mk(&[1, 2]));

    // Unparenthesized trailing ORDER BY / LIMIT applies to the outer UNION, not INTERSECT RHS.
    let outer = eng
        .query_sql_serial(
            "SELECT x FROM t1 UNION SELECT x FROM t2 INTERSECT SELECT x FROM t3 ORDER BY x LIMIT 1",
        )
        .unwrap();
    assert_eq!(outer.rows(), vec![vec![ScalarValue::Int64(1)]]);

    // Parenthesized RHS keeps its own ORDER BY / LIMIT.
    let paren = eng
        .query_sql_serial(
            "SELECT x FROM t1 UNION SELECT x FROM t2 INTERSECT (SELECT x FROM t3 ORDER BY x DESC LIMIT 1) ORDER BY x",
        )
        .unwrap();
    assert_eq!(
        paren.rows(),
        vec![vec![ScalarValue::Int64(2)], vec![ScalarValue::Int64(5)]]
    );

    // Date32 vs Timestamp64 set-op deduplication and matching.
    let u1 = eng
        .query_sql_serial("SELECT DATE '2024-01-01' UNION SELECT TIMESTAMP '2024-01-01 00:00:00'")
        .unwrap();
    assert_eq!(u1.row_count(), 1);
    let u2 = eng
        .query_sql_serial("SELECT TIMESTAMP '2024-01-01 00:00:00' UNION SELECT DATE '2024-01-01'")
        .unwrap();
    assert_eq!(u2.row_count(), 1);
    let u3 = eng
        .query_sql_serial("SELECT DATE '2024-01-01' UNION SELECT TIMESTAMP '2024-01-01 00:00:01'")
        .unwrap();
    assert_eq!(u3.row_count(), 2);
    let inter = eng
        .query_sql_serial(
            "SELECT DATE '2024-01-01' INTERSECT SELECT TIMESTAMP '2024-01-01 00:00:00'",
        )
        .unwrap();
    assert_eq!(inter.row_count(), 1);
    let exc = eng
        .query_sql_serial("SELECT DATE '2024-01-01' EXCEPT SELECT TIMESTAMP '2024-01-01 00:00:00'")
        .unwrap();
    assert_eq!(exc.row_count(), 0);
}

#[test]
fn distinct_agg_grouping_zero_and_mixed_variant_avg() {
    use stury::engine::{BudgetPool, aggregate_batches};
    use stury::host::{InlineExecutor, NeverCancel};
    use stury::ir::{AggOp, AggregateSpec};

    let mixed_tbl = BatchTableSource::from_rows(
        TableSchema::from_pairs([
            ("g1", LogicalType::Int64),
            ("g2", LogicalType::Int64),
            ("v", LogicalType::Variant),
        ]),
        &[
            vec![
                ScalarValue::Int64(10),
                ScalarValue::Int64(20),
                ScalarValue::Int64(1),
            ],
            vec![
                ScalarValue::Int64(10),
                ScalarValue::Int64(20),
                ScalarValue::Utf8("foo".into()),
            ],
            vec![
                ScalarValue::Int64(10),
                ScalarValue::Int64(20),
                ScalarValue::Int64(1),
            ],
            vec![
                ScalarValue::Int64(10),
                ScalarValue::Int64(20),
                ScalarValue::Int64(3),
            ],
        ],
    )
    .unwrap();
    let str_only_tbl = BatchTableSource::from_rows(
        TableSchema::from_pairs([("v", LogicalType::Variant)]),
        &[
            vec![ScalarValue::Utf8("alpha".into())],
            vec![ScalarValue::Utf8("beta".into())],
        ],
    )
    .unwrap();
    let eng = QueryEngine::new()
        .with_table("mv", Arc::new(mixed_tbl))
        .with_table("sv", Arc::new(str_only_tbl));

    // SQL-level mixed-Variant SUM/AVG(DISTINCT): non-numeric "foo" must be skipped (AVG = 2.0).
    let sql_mv = eng
        .query_sql_serial("SELECT SUM(DISTINCT v), AVG(DISTINCT v) FROM mv")
        .unwrap();
    assert_eq!(
        sql_mv.rows(),
        vec![vec![ScalarValue::Float64(4.0), ScalarValue::Float64(2.0)]]
    );

    // All-non-numeric Variant column yields NULL for SUM/AVG(DISTINCT).
    let sql_sv = eng
        .query_sql_serial("SELECT SUM(DISTINCT v), AVG(DISTINCT v) FROM sv")
        .unwrap();
    assert_eq!(
        sql_sv.rows(),
        vec![vec![ScalarValue::Null, ScalarValue::Null]]
    );

    // Direct distinct-agg fallback with AggOp::Grouping(0) across grouping sets [0, 1], [0], [].
    let raw = eng.query_sql_serial("SELECT g1, g2, v FROM mv").unwrap();
    let schema = [LogicalType::Int64, LogicalType::Int64, LogicalType::Variant];
    let spec = AggregateSpec::with_grouping_sets(
        vec![0, 1],
        vec![
            AggOp::SumDistinct(2),
            AggOp::AvgDistinct(2),
            AggOp::Grouping(0),
        ],
        vec![vec![0, 1], vec![0], vec![]],
    );
    let pool = BudgetPool::new(1 << 20, None);
    let (out, _) = aggregate_batches(
        &raw.batches,
        &schema,
        &spec,
        &pool,
        0,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].len(), 3);
    let rows: Vec<(ScalarValue, ScalarValue, ScalarValue)> = (0..3)
        .map(|r| {
            (
                out[0].columns[2].slice_row_typed_scalar(r),
                out[0].columns[3].slice_row_typed_scalar(r),
                out[0].columns[4].slice_row_typed_scalar(r),
            )
        })
        .collect();
    let masks: Vec<ScalarValue> = rows.iter().map(|(_, _, g)| g.clone()).collect();
    assert_eq!(
        masks,
        vec![
            ScalarValue::Int64(0),
            ScalarValue::Int64(1),
            ScalarValue::Int64(3)
        ]
    );
    for (s, a, _) in rows {
        assert_eq!(s, ScalarValue::Float64(4.0));
        assert_eq!(a, ScalarValue::Float64(2.0));
    }
}

#[test]
fn correlated_limit_offset_overflow_and_window_over_aggregates() {
    let t = BatchTableSource::from_rows(
        TableSchema::from_pairs([("id", LogicalType::Int64)]),
        &[vec![ScalarValue::Int64(1)]],
    )
    .unwrap();
    let s = BatchTableSource::from_rows(
        TableSchema::from_pairs([("tid", LogicalType::Int64), ("v", LogicalType::Int64)]),
        &[
            vec![ScalarValue::Int64(1), ScalarValue::Int64(10)],
            vec![ScalarValue::Int64(1), ScalarValue::Int64(20)],
            vec![ScalarValue::Int64(1), ScalarValue::Int64(30)],
        ],
    )
    .unwrap();
    let g = BatchTableSource::from_rows(
        TableSchema::from_pairs([("a", LogicalType::Utf8), ("x", LogicalType::Int64)]),
        &[
            vec![ScalarValue::Utf8("lo".into()), ScalarValue::Int64(5)],
            vec![ScalarValue::Utf8("hi".into()), ScalarValue::Int64(20)],
            vec![ScalarValue::Utf8("hi".into()), ScalarValue::Int64(10)],
            vec![ScalarValue::Utf8("mid".into()), ScalarValue::Int64(15)],
        ],
    )
    .unwrap();
    let eng = QueryEngine::new()
        .with_table("t", Arc::new(t))
        .with_table("s", Arc::new(s))
        .with_table("g", Arc::new(g));

    // `offset + limit` overflowing `i64::MAX` must not wrap negative and drop all rows.
    let lim_hi = eng
        .query_sql_serial(
            "SELECT t.id, u.v FROM t \
             LEFT JOIN LATERAL (SELECT s.v FROM s WHERE s.tid = t.id ORDER BY s.v LIMIT 9223372036854775807 OFFSET 1) u \
             ON TRUE ORDER BY u.v",
        )
        .unwrap();
    assert_eq!(
        lim_hi.rows(),
        vec![
            vec![ScalarValue::Int64(1), ScalarValue::Int64(20)],
            vec![ScalarValue::Int64(1), ScalarValue::Int64(30)],
        ]
    );

    // Huge offset >= i64::MAX skips all inner rows without wrapping negative.
    let off_hi = eng
        .query_sql_serial(
            "SELECT t.id, u.v FROM t \
             LEFT JOIN LATERAL (SELECT s.v FROM s WHERE s.tid = t.id ORDER BY s.v LIMIT 5 OFFSET 9223372036854775807) u \
             ON TRUE",
        )
        .unwrap();
    assert_eq!(
        off_hi.rows(),
        vec![vec![ScalarValue::Int64(1), ScalarValue::Null]]
    );

    // Aggregate inside `OVER (ORDER BY ...)` must be collected and rewritten post-aggregation.
    let win_agg = eng
        .query_sql_serial(
            "SELECT a, SUM(x) AS sx, RANK() OVER (ORDER BY SUM(x) DESC) AS rk \
             FROM g GROUP BY a ORDER BY rk",
        )
        .unwrap();
    assert_eq!(
        win_agg.rows(),
        vec![
            vec![
                ScalarValue::Utf8("hi".into()),
                ScalarValue::Decimal128 {
                    value: 30,
                    precision: 38,
                    scale: 0
                },
                ScalarValue::Int64(1),
            ],
            vec![
                ScalarValue::Utf8("mid".into()),
                ScalarValue::Decimal128 {
                    value: 15,
                    precision: 38,
                    scale: 0
                },
                ScalarValue::Int64(2),
            ],
            vec![
                ScalarValue::Utf8("lo".into()),
                ScalarValue::Decimal128 {
                    value: 5,
                    precision: 38,
                    scale: 0
                },
                ScalarValue::Int64(3),
            ],
        ]
    );
}
