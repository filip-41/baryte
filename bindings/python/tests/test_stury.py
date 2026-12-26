"""End-to-end tests for stury Python bindings and zero-copy Arrow PyCapsule interop."""

from __future__ import annotations

import collections.abc
import concurrent.futures
import ctypes
import datetime
import decimal
import gc
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import duckdb
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import stury


class VariantExtensionType(pa.ExtensionType):
    """Minimal Arrow extension type matching `arrow.parquet.variant`."""

    def __init__(self, storage_type: pa.DataType | None = None) -> None:
        if storage_type is None:
            storage_type = pa.struct(
                [
                    pa.field("metadata", pa.binary_view(), nullable=False),
                    pa.field("value", pa.binary_view(), nullable=False),
                ]
            )
        super().__init__(storage_type, "arrow.parquet.variant")

    def __arrow_ext_serialize__(self) -> bytes:
        return b""

    @classmethod
    def __arrow_ext_deserialize__(
        cls, storage_type: pa.DataType, serialized: bytes
    ) -> VariantExtensionType:
        return cls(storage_type)


try:
    pa.register_extension_type(VariantExtensionType())
except pa.ArrowKeyError:
    pass


# ---------------------------------------------------------------------------
# Core functions: version, sniff, validate, convert, diff, query
# ---------------------------------------------------------------------------


def test_zero_pyarrow_runtime_dependency() -> None:
    """Importing and running stury Arrow PyCapsule export requires ZERO pyarrow runtime dependency."""
    code = (
        "import sys, stury; "
        "assert 'pyarrow' not in sys.modules; "
        "s = stury.query_arrow(b'a,b\\n1,2\\n', 'SELECT a, b FROM input', format='csv'); "
        "tbl = s.read_all(); "
        "assert tbl.to_pydict() == {'a': [1], 'b': [2]}; "
        "assert 'pyarrow' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_version_and_sniff() -> None:
    assert isinstance(stury.version(), str)
    assert stury.__version__ == stury.version()

    s_json = stury.sniff(b'{"a": 1, "b": [2, 3]}')
    assert s_json.format == "json"
    assert s_json.compression == "none"
    assert s_json.to_dict()["format"] == "json"

    s_xml = stury.sniff("<root><item>hi</item></root>")
    assert s_xml.format == "xml"

    s_csv = stury.sniff(b"name,score\nalice,10\nbob,20\n")
    assert s_csv.format == "csv"


def test_validate_and_syntax_error() -> None:
    stury.validate(b'{"ok": true, "nums": [1, 2, 3]}', format="json")
    stury.validate("a = 1\nb = 'hello'\n", format="toml")

    with pytest.raises(stury.SturySyntaxError):
        stury.validate(b'{"broken": [1, 2', format="json")


def test_convert_across_formats() -> None:
    src = b'{"z": 1, "a": [2, 3]}'
    yaml_bytes = stury.convert(src, to="yaml", from_format="json")
    assert b"a:" in yaml_bytes

    roundtrip = stury.convert(yaml_bytes, to="json", from_format="yaml", compact=True, sort_keys=True)
    assert json.loads(roundtrip) == {"a": [2, 3], "z": 1}

    csv_data = b"id,name\n1,alice\n2,bob\n"
    pq_bytes = stury.convert(csv_data, to="parquet", from_format="csv")
    assert stury.sniff(pq_bytes).format == "parquet"
    back_json = stury.convert(pq_bytes, to="json", from_format="parquet")
    assert json.loads(back_json) == [{"id": 1, "name": "alice"}, {"id": 2, "name": "bob"}]


def test_diff_ops_and_patch() -> None:
    old = b'{"a": 1, "b": 2}'
    new = b'{"a": 1, "b": 3, "c": 4}'

    ops = stury.diff(old, new, format="json")
    assert isinstance(ops, list)
    assert any(op["op"] == "replace" and op["path"] == "/b" and op["value"] == 3 for op in ops)
    assert any(op["op"] == "add" and op["path"] == "/c" and op["value"] == 4 for op in ops)

    patch_str = stury.diff(old, new, format="json", emit_patch=True)
    assert isinstance(patch_str, str)
    assert json.loads(patch_str) == ops


def test_query_all_languages() -> None:
    # sq over JSON
    res_sq = stury.query(b'{"user": "ada", "active": true}', 'if input.active then input.user else "guest"', lang="sq")
    assert res_sq == ["ada"]

    # jq over JSON
    res_jq = stury.query(b'{"items": [1, 2, 3]}', ".items | map(. * 10)", lang="jq")
    assert res_jq == [[10, 20, 30]]

    # sql over CSV
    csv = b"team,pts\na,10\nb,25\na,15\n"
    res_sql = stury.query(
        csv,
        "SELECT team, SUM(pts) AS total FROM input GROUP BY team ORDER BY team",
        lang="sql",
        format="csv",
    )
    assert res_sql == [{"team": "a", "total": 25}, {"team": "b", "total": 25}]

    # as_json mode
    raw_json = stury.query(b'{"x": 42}', ".x", lang="jq", as_json=True)
    assert raw_json == b"[42]"

    # jsonpath over JSON
    res_jp = stury.query(b'{"store": {"books": [{"price": 8}, {"price": 12}]}}', "$.store.books[*].price", lang="jsonpath")
    assert res_jp == [8, 12]

    # xpath over XML
    xml = b"<books><book><title>Rust</title></book><book><title>Arrow</title></book></books>"
    res_xp = stury.query(xml, "//book/title/text()", lang="xpath", format="xml")
    assert res_xp == ["Rust", "Arrow"]

    # css over HTML
    html = b"<html><body><p class='hi'>Hello</p><p class='hi'>World</p></body></html>"
    res_css = stury.query(html, "p.hi", lang="css", format="html")
    assert len(res_css) == 2

    # query syntax error -> SturyQueryError
    with pytest.raises(stury.SturyQueryError):
        stury.query(csv, "SELECT FROM WHERE ???", lang="sql", format="csv")


# ---------------------------------------------------------------------------
# Lossless CST Editing
# ---------------------------------------------------------------------------


def test_edit_session_lossless_cst() -> None:
    doc = (
        "// leading comment must survive\n"
        "{\n"
        '  "name": "stury", // inline comment\n'
        '  "version": 1,\n'
        '  "tags": ["fast", "zero-copy"],\n'
        '  "drop_me": true\n'
        "}\n"
    )
    with stury.open_edit(doc, format="jsonc") as sess:
        sess.set("/version", 2)
        sess.delete("/drop_me")
        sess.insert("/tags", "arrow")
        sess.insert("", True, key="free_threaded")
        out = sess.commit().decode("utf-8")

    assert "// leading comment must survive" in out
    assert "// inline comment" in out
    assert '"version": 2' in out
    assert "drop_me" not in out
    assert '"arrow"' in out
    assert '"free_threaded": true' in out


# ---------------------------------------------------------------------------
# Schema Compilation, Checking & Inference
# ---------------------------------------------------------------------------


def test_schema_compile_check_and_infer() -> None:
    schema_src = json.dumps(
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "required": ["id", "name"],
            "properties": {
                "id": {"type": "integer", "minimum": 1},
                "name": {"type": "string"},
            },
        }
    )
    schema = stury.compile_schema(schema_src, format="json")

    ok = schema.check(b'{"id": 7, "name": "ada"}')
    assert ok
    assert ok.valid is True
    assert ok.errors == []

    bad = schema.check(b'{"id": 0, "name": 123}')
    assert not bad
    assert bad.valid is False
    assert len(bad.errors) >= 1

    with pytest.raises(stury.SturySchemaError):
        schema.check(b'{"id": -5}', raise_on_error=True)

    inferred = stury.infer_schema(b'[{"id": 1, "name": "a"}, {"id": 2, "name": "b"}]', format="json")
    inferred_obj = json.loads(inferred)
    assert inferred_obj["type"] == "array"


# ---------------------------------------------------------------------------
# Embedded .dbsty/ ACID/MVCC Database
# ---------------------------------------------------------------------------


def test_database_mvcc_busy_and_sql_arrow(tmp_path: Path) -> None:
    db_dir = tmp_path / "test.dbsty"
    with stury.open_db(db_dir, create=True) as db:
        with db.write() as w:
            w.create_table(
                "users",
                [
                    {"name": "id", "type": "int64", "pk": True},
                    {"name": "name", "type": "utf8"},
                    {"name": "score", "type": "float64", "nullable": True},
                ],
            )
            w.put("users", {"id": 1, "name": "alice", "score": 98.5})
            w.put("users", {"id": 2, "name": "bob", "score": 82.0})
            w.put("users", {"id": 3, "name": "carol", "score": None})
            assert w.get("users", 1) == {"id": 1, "name": "alice", "score": 98.5}

        assert "users" in db.tables()

        # MVCC read snapshot
        with db.read() as r:
            assert r.get("users", 2) == {"id": 2, "name": "bob", "score": 82.0}
            assert r.get("users", 999) is None
            rows = r.scan("users")
            assert len(rows) == 3

        # Non-blocking try_write raises SturyBusyError when another WriteTx is active
        w1 = db.write()
        try:
            with pytest.raises(stury.SturyBusyError):
                db.try_write()
            w1.delete("users", 3)
            w1.commit()
        finally:
            w1.abort()

        # Exception inside `with db.write()` aborts automatically
        with pytest.raises(RuntimeError):
            with db.write() as w_abort:
                w_abort.put("users", {"id": 99, "name": "ghost", "score": 0.0})
                raise RuntimeError("rollback me")

        with db.read() as r2:
            assert r2.get("users", 99) is None
            assert r2.get("users", 3) is None

        # Zero-copy SQL query -> Arrow PyCapsule -> PyArrow, Polars, DuckDB!
        pa_tbl = pa.table(db.query_arrow("SELECT id, name, score FROM users ORDER BY id"))
        assert pa_tbl.to_pydict() == {
            "id": [1, 2],
            "name": ["alice", "bob"],
            "score": [98.5, 82.0],
        }

        pl_df = pl.DataFrame(db.query_arrow("SELECT name, score FROM users WHERE score > 90"))
        assert pl_df.to_dict(as_series=False) == {"name": ["alice"], "score": [98.5]}

        pl_arrow = pl.from_arrow(db.query_arrow("SELECT name, score FROM users WHERE score > 90"))
        pl_arrow_df = pl_arrow.struct.unnest() if isinstance(pl_arrow, pl.Series) else pl_arrow
        assert pl_arrow_df.to_dict(as_series=False) == {"name": ["alice"], "score": [98.5]}

        ddb_rows = duckdb.from_arrow(db.query_arrow("SELECT SUM(score) AS s FROM users")).fetchall()
        assert ddb_rows == [(180.5,)]

        assert db.query("SELECT id, name FROM users ORDER BY id") == [
            {"id": 1, "name": "alice"},
            {"id": 2, "name": "bob"},
        ]


# ---------------------------------------------------------------------------
# LIVE Zero-Copy Arrow PyCapsule Interop: PyArrow, Polars, DuckDB, Pandas
# ---------------------------------------------------------------------------


def test_arrow_stream_interop_pyarrow_polars_duckdb() -> None:
    csv = b"k,v,label\n1,10.5,alpha\n2,20.25,beta\n3,30.0,gamma\n"
    sql = "SELECT k, v, label FROM input WHERE k >= 2 ORDER BY k"

    # 1. PyArrow zero-copy consumption
    pa_tbl = pa.table(stury.query_arrow(csv, sql, lang="sql", format="csv"))
    assert pa_tbl.to_pydict() == {
        "k": [2, 3],
        "v": [20.25, 30.0],
        "label": ["beta", "gamma"],
    }

    # 2. Polars zero-copy consumption (both pl.DataFrame and pl.from_arrow)
    pl_df = pl.DataFrame(stury.query_arrow(csv, sql, lang="sql", format="csv"))
    assert isinstance(pl_df, pl.DataFrame)
    assert pl_df.to_dict(as_series=False) == {
        "k": [2, 3],
        "v": [20.25, 30.0],
        "label": ["beta", "gamma"],
    }
    pl_res = pl.from_arrow(stury.query_arrow(csv, sql, lang="sql", format="csv"))
    pl_res_df = pl_res.struct.unnest() if isinstance(pl_res, pl.Series) else pl_res
    assert pl_res_df.to_dict(as_series=False) == {
        "k": [2, 3],
        "v": [20.25, 30.0],
        "label": ["beta", "gamma"],
    }

    # 3. DuckDB zero-copy consumption
    ddb_res = duckdb.from_arrow(stury.query_arrow(csv, sql, lang="sql", format="csv")).fetchall()
    assert ddb_res == [(2, 20.25, "beta"), (3, 30.0, "gamma")]

    # 4. query(..., as_arrow=True) + iteration + RecordBatch PyCapsule export
    stream = stury.query(csv, sql, lang="sql", format="csv", as_arrow=True)
    batches = list(stream)
    assert len(batches) >= 1
    rb = batches[0]
    pa_rb = pa.record_batch(rb)
    assert pa_rb.num_rows == rb.num_rows
    assert pa_rb.schema.names == ["k", "v", "label"]

    # 5. Unconsumed capsule GC safety + stream cancellation
    s2 = stury.query_arrow(csv, sql, lang="sql", format="csv")
    _schema_cap = s2.__arrow_c_schema__()
    _stream_cap = s2.__arrow_c_stream__()
    del _schema_cap, _stream_cap
    gc.collect()

    s3 = stury.query_arrow(csv, sql, lang="sql", format="csv")
    s3.cancel()
    assert s3.is_cancelled is True
    assert list(s3) == []


def test_from_arrow_roundtrip_rich_types() -> None:
    # Build a rich PyArrow Table covering ints, floats, strings, StringView, nulls, dates,
    # timestamps, decimals, structs, lists, dictionaries, and `arrow.parquet.variant`!
    variant_type = VariantExtensionType()
    # Parquet VARIANT v1 minimal metadata (version=1, 0 dict entries) & primitive INT8 value (42)
    empty_meta = b"\x01\x00"
    # basic_type=0 (primitive), type_id=3 (INT8) => header (3<<2)|0 = 0x0c, payload = 42
    val_int42 = b"\x0c\x2a"
    variant_storage = pa.StructArray.from_arrays(
        [
            pa.array([empty_meta, empty_meta, empty_meta], type=pa.binary_view()),
            pa.array([val_int42, val_int42, val_int42], type=pa.binary_view()),
        ],
        fields=[
            pa.field("metadata", pa.binary_view(), nullable=False),
            pa.field("value", pa.binary_view(), nullable=False),
        ],
        mask=pa.array([False, False, True], type=pa.bool_()),
    )
    variant_arr = pa.ExtensionArray.from_storage(variant_type, variant_storage)

    pa_in = pa.table(
        {
            "i32": pa.array([1, None, -3], type=pa.int32()),
            "i64": pa.array([100, 200, None], type=pa.int64()),
            "u64": pa.array([10, 20, 30], type=pa.uint64()),
            "f64": pa.array([1.5, None, 3.25], type=pa.float64()),
            "flag": pa.array([True, False, None], type=pa.bool_()),
            "s_utf8": pa.array(["short", "a much longer string exceeding 12 bytes", None], type=pa.string()),
            "s_view": pa.array(["inline", "another outline string view payload!", None], type=pa.string_view()),
            "d32": pa.array([datetime.date(2025, 1, 15), None, datetime.date(1970, 1, 1)], type=pa.date32()),
            "ts_us": pa.array(
                [datetime.datetime(2025, 6, 1, 12, 30, 0, tzinfo=datetime.timezone.utc), None, datetime.datetime(2020, 1, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)],
                type=pa.timestamp("us", tz="UTC"),
            ),
            "dec": pa.array([decimal.Decimal("12.34"), None, decimal.Decimal("-0.05")], type=pa.decimal128(10, 2)),
            "nested_struct": pa.array(
                [{"x": 1, "y": "a"}, None, {"x": 3, "y": "c"}],
                type=pa.struct([("x", pa.int64()), ("y", pa.string())]),
            ),
            "nested_list": pa.array([[1, 2], None, [3]], type=pa.list_(pa.int64())),
            "dict_col": pa.array(["red", "blue", "red"], type=pa.dictionary(pa.int32(), pa.string())),
            "var_col": variant_arr,
        }
    )

    # Import PyArrow Table -> stury Table -> export back to PyArrow Table!
    st_tbl = stury.from_arrow(pa_in)
    assert st_tbl.num_rows == 3
    assert st_tbl.num_columns == len(pa_in.column_names)

    pa_out = pa.table(st_tbl)
    assert pa_out.num_rows == 3
    assert pa_out.column_names == pa_in.column_names
    assert pa_out["i32"].to_pylist() == [1, None, -3]
    assert pa_out["i64"].to_pylist() == [100, 200, None]
    assert pa_out["u64"].to_pylist() == [10, 20, 30]
    assert pa_out["f64"].to_pylist() == [1.5, None, 3.25]
    assert pa_out["flag"].to_pylist() == [True, False, None]
    assert pa_out["s_utf8"].to_pylist() == ["short", "a much longer string exceeding 12 bytes", None]
    assert pa_out["s_view"].to_pylist() == ["inline", "another outline string view payload!", None]
    assert pa_out["d32"].to_pylist() == [datetime.date(2025, 1, 15), None, datetime.date(1970, 1, 1)]
    assert pa_out["ts_us"].to_pylist() == pa_in["ts_us"].to_pylist()
    assert pa_out["dec"].to_pylist() == [decimal.Decimal("12.34"), None, decimal.Decimal("-0.05")]
    assert pa_out["nested_struct"].to_pylist() == [{"x": 1, "y": "a"}, None, {"x": 3, "y": "c"}]
    assert pa_out["nested_list"].to_pylist() == [[1, 2], None, [3]]
    assert pa_out["dict_col"].to_pylist() == ["red", "blue", "red"]
    # Verify variant extension metadata preserved!
    assert pa_out.schema.field("var_col").type == variant_type
    assert pa_out["var_col"].chunk(0).storage.to_pylist() == [
        {"metadata": empty_meta, "value": val_int42},
        {"metadata": empty_meta, "value": val_int42},
        None,
    ]

    # Import PyArrow RecordBatch via __arrow_c_array__
    rb_in = pa_in.to_batches()[0]
    st_from_rb = stury.from_arrow(rb_in)
    assert st_from_rb.num_rows == 3


def test_from_arrow_polars_duckdb_and_pandas_roundtrip() -> None:
    # Polars DataFrame -> stury.from_arrow -> SQL query in stury -> Polars DataFrame
    pl_in = pl.DataFrame(
        {
            "dept": ["eng", "eng", "sales", "sales"],
            "salary": [150, 200, 120, 130],
        }
    )
    st_tbl = stury.from_arrow(pl_in)
    pl_agg = pl.DataFrame(
        st_tbl.query_arrow("SELECT dept, SUM(salary) AS total FROM input GROUP BY dept ORDER BY dept")
    )
    assert pl_agg.to_dict(as_series=False) == {"dept": ["eng", "sales"], "total": [350, 250]}

    # Serialize imported Polars DataFrame directly to Parquet via stury
    pq_bytes = st_tbl.to_bytes("parquet")
    assert stury.sniff(pq_bytes).format == "parquet"

    # DuckDB Relation -> stury.from_arrow -> JSON bytes
    ddb_rel = duckdb.sql("SELECT 1 AS a, 'hello' AS b UNION ALL SELECT 2, 'world'")
    st_from_ddb = stury.from_arrow(ddb_rel)
    assert st_from_ddb.to_pylist() == [{"a": 1, "b": "hello"}, {"a": 2, "b": "world"}]

    # Pandas DataFrame -> Arrow PyCapsule (direct if Pandas >= 3 / Arrow stream, else via PyArrow)
    pd_df = pd.DataFrame({"x": [10, 20, 30], "y": ["p", "q", "r"]})
    arrow_obj = pd_df if hasattr(pd_df, "__arrow_c_stream__") else pa.Table.from_pandas(pd_df, preserve_index=False)
    st_from_pd = stury.from_arrow(arrow_obj)
    assert st_from_pd.to_pydict() == {"x": [10, 20, 30], "y": ["p", "q", "r"]}


# ---------------------------------------------------------------------------
# Free-Threaded Concurrency Safety
# ---------------------------------------------------------------------------


def test_multithreaded_concurrent_queries_and_db_reads(tmp_path: Path) -> None:
    db_dir = tmp_path / "mt.dbsty"
    db = stury.open_db(db_dir, create=True)
    with db.write() as w:
        w.create_table(
            "items",
            [
                {"name": "id", "type": "int64", "pk": True},
                {"name": "val", "type": "int64"},
            ],
        )
        for i in range(50):
            w.put("items", {"id": i, "val": i * 3})

    csv_payload = b"id,v\n" + b"".join(f"{i},{i * 2}\n".encode() for i in range(100))
    schema = stury.compile_schema('{"type":"object","required":["id"]}', format="json")

    def worker(tid: int) -> tuple[int, int, bool]:
        # Concurrent SQL over CSV -> PyArrow
        tbl = pa.table(
            stury.query_arrow(
                csv_payload,
                f"SELECT SUM(v) AS s FROM input WHERE id >= {tid}",
                lang="sql",
                format="csv",
            )
        )
        csv_sum = tbl["s"][0].as_py()

        # Concurrent .dbsty/ MVCC ReadTx + SQL Arrow query
        with db.read() as r:
            row = r.get("items", tid)
            assert row is not None and row["val"] == tid * 3
        db_tbl = pa.table(db.query_arrow("SELECT COUNT(*) AS c FROM items"))
        db_cnt = db_tbl["c"][0].as_py()

        # Concurrent schema validation
        ok = bool(schema.check(f'{{"id": {tid}}}'))
        return (csv_sum, db_cnt, ok)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(16)))

    for tid, (csv_sum, db_cnt, ok) in enumerate(results):
        expected_sum = sum(i * 2 for i in range(tid, 100))
        assert csv_sum == expected_sum
        assert db_cnt == 50
        assert ok is True

    db.close()


# ---------------------------------------------------------------------------
# P0 / P1 Regression Tests: Capsule GC, Cancellation, Timestamps, Variant, API
# ---------------------------------------------------------------------------


def test_renamed_capsule_gc_clean() -> None:
    """Renaming exported Arrow capsules to `used_arrow_*` must not leak or leave a pending error."""
    set_name = ctypes.pythonapi.PyCapsule_SetName
    set_name.argtypes = [ctypes.py_object, ctypes.c_char_p]
    set_name.restype = ctypes.c_int

    csv = b"a,b\n1,2\n3,4\n"
    tbl = stury.query_arrow(csv, "SELECT a, b FROM input", lang="sql", format="csv").read_all()
    rb = tbl.to_batches()[0]

    schema_cap, array_cap = rb.__arrow_c_array__()
    stream_cap = stury.query_arrow(csv, "SELECT a FROM input", lang="sql", format="csv").__arrow_c_stream__()

    assert set_name(schema_cap, b"used_arrow_schema") == 0
    assert set_name(array_cap, b"used_arrow_array") == 0
    assert set_name(stream_cap, b"used_arrow_array_stream") == 0

    del schema_cap, array_cap, stream_cap
    gc.collect()
    # Any uncleared error inside tp_dealloc would surface here as SystemError.
    assert sys.exc_info() == (None, None, None)
    assert tbl.to_pydict() == {"a": [1, 3], "b": [2, 4]}


def test_stream_context_manager_preserves_exported_capsule() -> None:
    """Exiting `with query_arrow(...) as s:` after `__arrow_c_stream__()` must not cancel the capsule."""
    csv = b"id,v\n" + b"".join(f"{i},{i * 10}\n".encode() for i in range(50))
    with stury.query_arrow(csv, "SELECT id, v FROM input ORDER BY id", lang="sql", format="csv") as s:
        cap = s.__arrow_c_stream__()

    class _CapWrapper:
        def __arrow_c_stream__(self, requested_schema=None):
            return cap

    pa_tbl = pa.table(_CapWrapper())
    assert pa_tbl.num_rows == 50
    assert pa_tbl["id"].to_pylist() == list(range(50))
    assert pa_tbl["v"].to_pylist() == [i * 10 for i in range(50)]


def test_exception_modules_and_exit_keyword_args(tmp_path: Path) -> None:
    for exc_cls in (
        stury.SturyError,
        stury.SturySyntaxError,
        stury.SturyQueryError,
        stury.SturySchemaError,
        stury.SturyBusyError,
        stury.SturyIoError,
    ):
        assert exc_cls.__module__ == "stury"

    s = stury.query_arrow(b"a\n1\n", "SELECT a FROM input", lang="sql", format="csv")
    assert s.__exit__(exc_type=None, exc_val=None, exc_tb=None) is False

    ed = stury.open_edit(b'{"a": 1}', format="json")
    assert ed.__exit__(exc_type=None, exc_val=None, exc_tb=None) is False

    db = stury.open_db(tmp_path / "kw.dbsty", create=True)
    r = db.read()
    assert r.__exit__(exc_type=None, exc_val=None, exc_tb=None) is False
    w = db.write()
    assert w.__exit__(exc_type=None, exc_val=None, exc_tb=None) is False
    assert db.__exit__(exc_type=None, exc_val=None, exc_tb=None) is False


def test_naive_pre1970_timestamps_and_precision() -> None:
    naive_pre_1970 = datetime.datetime(1969, 12, 31, 23, 59, 59, 123456)
    naive_1900 = datetime.datetime(1900, 1, 1, 0, 0, 0, 1)
    utc_hi = datetime.datetime(2026, 6, 15, 12, 34, 56, 789123, tzinfo=datetime.timezone.utc)

    pa_tbl = pa.table(
        {
            "ts_naive": pa.array([naive_pre_1970, naive_1900], type=pa.timestamp("us")),
            "ts_utc": pa.array([utc_hi, utc_hi], type=pa.timestamp("us", tz="UTC")),
        }
    )
    st_tbl = stury.from_arrow(pa_tbl)
    got = st_tbl.to_pydict()
    assert got["ts_naive"][0].tzinfo is None
    assert got["ts_naive"] == [naive_pre_1970, naive_1900]
    assert got["ts_utc"] == [utc_hi, utc_hi]


def test_database_variant_auto_pk_and_rich_types(tmp_path: Path) -> None:
    class _SeqRow(collections.abc.Sequence):
        def __init__(self, items: list[object]) -> None:
            self._items = items

        def __getitem__(self, idx):
            return self._items[idx]

        def __len__(self) -> int:
            return len(self._items)

    d1 = datetime.date(1969, 7, 20)
    ts1 = datetime.datetime(2026, 6, 1, 8, 15, 30, 654321, tzinfo=datetime.timezone.utc)

    with stury.open_db(tmp_path / "rich.dbsty", create=True) as db:
        with db.write() as w:
            # No explicit pk=True -> auto-selects col 0 and enforces nullable=False.
            w.create_table(
                "events",
                [
                    {"name": "id", "type": "int64"},
                    {"name": "payload", "type": "variant", "nullable": True},
                    {"name": "day", "type": "date"},
                    {"name": "at", "type": "timestamp"},
                    {"name": "price", "type": "decimal(10,2)"},
                    {"name": "raw", "type": "binary"},
                ],
            )
            with pytest.raises(stury.SturyError):
                w.put(
                    "events",
                    {
                        "id": None,
                        "payload": {},
                        "day": d1,
                        "at": ts1,
                        "price": decimal.Decimal("1.00"),
                        "raw": b"x",
                    },
                )

            w.put(
                "events",
                {
                    "id": 1,
                    "payload": {"nested": [1, True, "ok"]},
                    "day": d1,
                    "at": ts1,
                    "price": decimal.Decimal("123.45"),
                    "raw": bytearray(b"mut-bytes"),
                },
            )
            w.put(
                "events",
                _SeqRow([2, ["a", 2], d1, ts1, decimal.Decimal("-0.50"), b"seq-bytes"]),
            )
            w.put(
                "events",
                {
                    "id": 3,
                    "payload": None,
                    "day": d1,
                    "at": ts1,
                    "price": decimal.Decimal("0.00"),
                    "raw": b"nil",
                },
            )

        with db.read() as r:
            r1 = r.get("events", 1)
            assert r1 == {
                "id": 1,
                "payload": {"nested": [1, True, "ok"]},
                "day": d1,
                "at": ts1,
                "price": decimal.Decimal("123.45"),
                "raw": b"mut-bytes",
            }
            r2 = r.get("events", 2)
            assert (
                r2 is not None
                and r2["payload"] == ["a", 2]
                and r2["price"] == decimal.Decimal("-0.50")
                and r2["raw"] == b"seq-bytes"
            )
            r3 = r.get("events", 3)
            assert r3 is not None and r3["payload"] is None and r3["price"] == decimal.Decimal("0.00")

    # Decimal round-trip via py_to_scalar -> EditSession -> JSON
    with stury.open_edit(b'{"price": 0}', format="json") as sess:
        sess.set("/price", decimal.Decimal("123.45"))
        out = json.loads(sess.commit())
        assert out["price"] == pytest.approx(123.45)


def test_edit_numeric_key_negative_index_and_api_guards() -> None:
    # Numeric object key fallback in EditSession.insert + negative index validation
    with stury.open_edit(b'{"0": [1, 2], "1": {"a": 1}}', format="json") as sess:
        sess.insert("/0", 3)
        sess.insert("/0", 4, index=-1)
        sess.insert("/1", 2, key="b")
        with pytest.raises(ValueError):
            sess.insert("/0", 99, index=-2)
        out = json.loads(sess.commit())
    assert out == {"0": [1, 2, 3, 4], "1": {"a": 1, "b": 2}}

    # Conflicting query flags raise ValueError
    with pytest.raises(ValueError):
        stury.query(b'{"a": 1}', ".a", lang="jq", as_arrow=True, as_json=True)

    # UTF-8 BOM-prefixed JSON Schema auto-detects as JSON Schema (not SqlDdl)
    bom_schema = b'\xef\xbb\xbf{"type": "object", "required": ["x"]}'
    compiled = stury.compile_schema(bom_schema)
    assert compiled.check(b'{"x": 1}').valid is True
    assert compiled.check(b'{"y": 1}').valid is False

    # Safe bytearray extraction
    stury.validate(bytearray(b'{"ok": true}'), format="json")


def test_from_arrow_concurrent_shared_capsule_and_multibatch_array() -> None:
    csv = b"a,b\n1,10\n2,20\n"
    cap = stury.query_arrow(csv, "SELECT a, b FROM input", lang="sql", format="csv").__arrow_c_stream__()

    class _SharedCap:
        def __arrow_c_stream__(self, requested_schema=None):
            return cap

    shared = _SharedCap()

    def _consume(_: int) -> bool:
        try:
            tbl = stury.from_arrow(shared)
            return tbl.num_rows == 2
        except stury.SturyError:
            return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(_consume, range(8)))
    assert outcomes.count(True) == 1
    assert outcomes.count(False) == 7

    # Multi-batch Table -> __arrow_c_array__ (materialized off-GIL)
    b1 = pa.record_batch({"x": pa.array([1, 2], type=pa.int64())})
    b2 = pa.record_batch({"x": pa.array([3, 4], type=pa.int64())})
    st_tbl = stury.from_arrow(pa.Table.from_batches([b1, b2]))
    assert st_tbl.num_batches == 2
    pa_rb = pa.record_batch(st_tbl)
    assert pa_rb.to_pydict() == {"x": [1, 2, 3, 4]}


@pytest.mark.skipif(not hasattr(signal, "SIGINT") or os.name == "nt", reason="POSIX SIGINT test")
def test_ctrl_c_interrupts_blocking_query() -> None:
    """SIGINT must interrupt a long-running jq query within ~50ms polling window."""
    timer = threading.Timer(0.08, lambda: signal.raise_signal(signal.SIGINT))
    t0 = time.monotonic()
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            stury.query(b"0", "while(true; . + 1)", lang="jq")
    finally:
        timer.cancel()
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, f"Ctrl-C took too long: {elapsed:.2f}s"
