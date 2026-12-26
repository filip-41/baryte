//! Comprehensive integration tests for the `stury-c` versioned C ABI and zero-copy Arrow C
//! Data / C Stream interface.

use std::ffi::{CStr, c_char};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread;

use stury::model::columnar::{
    BufferBacking, BufferBackingList, ColumnData, ColumnVector, DictKeys, LogicalType, OwnedBatch,
    ScalarValue, StringView, TimeUnit, TimezoneTable, ValidityBitmap, VariantColumn, VariantMeta,
};

use stury_c::arrow::export::{
    export_batch, export_batch_array, export_batch_with_tz, export_field_schema_with_tz,
};
use stury_c::arrow::import::{
    MAX_ARROW_DEPTH, import_batch, import_batch_consuming, import_batch_consuming_with_tz,
    import_batch_with_tz, import_column,
};
use stury_c::arrow::stream::{stream_from_batches, stream_from_sink_producer};
use stury_c::arrow::{
    ArrowArray, ArrowArrayStream, ArrowSchema, stury_arrow_array_release,
    stury_arrow_schema_release, stury_arrow_stream_release,
};
use stury_c::bytes::{SturyBytes, stury_bytes_free};
use stury_c::db::{
    STURY_DB_CREATE, SturyDb, SturyDbRead, SturyDbWrite, stury_db_begin_read, stury_db_begin_write,
    stury_db_close, stury_db_open, stury_db_query_stream, stury_db_read_free, stury_db_read_get,
    stury_db_try_begin_write, stury_db_write_abort, stury_db_write_commit,
    stury_db_write_create_table, stury_db_write_delete, stury_db_write_put,
};
use stury_c::doc::{
    STURY_KIND_ARRAY, STURY_KIND_BOOL, STURY_KIND_BYTES, STURY_KIND_FLOAT, STURY_KIND_INT,
    STURY_KIND_INVALID, STURY_KIND_OBJECT, STURY_KIND_STRING, StuCursorV1, SturyDoc,
    stury_cursor_bool, stury_cursor_child_at, stury_cursor_f64, stury_cursor_field,
    stury_cursor_free, stury_cursor_i64, stury_cursor_kind, stury_cursor_len, stury_cursor_next,
    stury_cursor_root, stury_cursor_str, stury_doc_free, stury_doc_parse,
};
use stury_c::edit::{
    SturyEdit, stury_edit_commit, stury_edit_delete, stury_edit_free, stury_edit_insert,
    stury_edit_open, stury_edit_set,
};
use stury_c::error::{
    STURY_ERR_BUSY, STURY_ERR_INVALID_ARG, STURY_ERR_NOT_FOUND, STURY_ERR_SCHEMA_INVALID,
    STURY_ERR_SYNTAX, STURY_OK, stury_last_error, stury_last_error_clear,
};
use stury_c::ops::{
    STURY_LANG_CSS, STURY_LANG_JQ, STURY_LANG_JSONPATH, STURY_LANG_PEG, STURY_LANG_SQ,
    STURY_LANG_SQL, STURY_LANG_XPATH, STURY_WRITE_COMPACT, STURY_WRITE_SORT_KEYS,
    stury_arrow_to_format, stury_convert, stury_diff, stury_query, stury_query_stream,
    stury_validate,
};
use stury_c::schema::{
    STURY_SCHEMA_DDL, STURY_SCHEMA_JSON, SturySchema, stury_schema_check, stury_schema_compile,
    stury_schema_free, stury_schema_infer,
};
use stury_c::{
    STURY_ABI_VERSION, STURY_FORMAT_CBOR, STURY_FORMAT_CSV, STURY_FORMAT_HTML, STURY_FORMAT_JSON,
    STURY_FORMAT_JSONC, STURY_FORMAT_PARQUET, STURY_FORMAT_TOML, STURY_FORMAT_UNKNOWN,
    STURY_FORMAT_XML, STURY_FORMAT_YAML, stury_abi_version, stury_format_from_name, stury_sniff,
    stury_version,
};

fn last_err_str() -> String {
    // SAFETY: `stury_last_error()` always returns a valid NUL-terminated string.
    unsafe { CStr::from_ptr(stury_last_error()) }
        .to_string_lossy()
        .into_owned()
}

fn take_bytes(b: SturyBytes) -> Vec<u8> {
    // SAFETY: `b` was returned by a `stury_*` call and is freed immediately after copying.
    let v = unsafe { b.as_slice().to_vec() };
    // SAFETY: `b` is freed exactly once here.
    unsafe { stury_bytes_free(b) };
    v
}

fn temp_db_path(tag: &str) -> std::path::PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("stury_c_test_{tag}_{pid}_{id}"));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn discovery_version_sniff_and_null_safety() {
    assert_eq!(stury_abi_version(), STURY_ABI_VERSION);
    // SAFETY: `stury_version` returns a static NUL-terminated C string.
    let ver = unsafe { CStr::from_ptr(stury_version()) }.to_str().unwrap();
    assert!(!ver.is_empty());

    let json = br#"{"hello": "world"}"#;
    // SAFETY: Valid slice pointers.
    unsafe {
        assert_eq!(stury_sniff(json.as_ptr(), json.len()), STURY_FORMAT_JSON);
        assert_eq!(stury_sniff(ptr::null(), 0), STURY_FORMAT_UNKNOWN);
        assert_eq!(
            stury_format_from_name(c"parquet".as_ptr(), 7),
            STURY_FORMAT_PARQUET
        );
        assert_eq!(
            stury_format_from_name(c"json".as_ptr(), 4),
            STURY_FORMAT_JSON
        );
        assert_eq!(
            stury_format_from_name(c"nonexistent".as_ptr(), 11),
            STURY_FORMAT_UNKNOWN
        );
        assert_eq!(stury_format_from_name(ptr::null(), 0), STURY_FORMAT_UNKNOWN);

        // NULL safety for free functions and invalid args.
        stury_bytes_free(SturyBytes::empty());
        stury_doc_free(ptr::null_mut());
        stury_cursor_free(ptr::null_mut());
        stury_edit_free(ptr::null_mut());
        stury_schema_free(ptr::null_mut());
        stury_db_read_free(ptr::null_mut());
        stury_db_write_abort(ptr::null_mut());
        assert_eq!(stury_db_close(ptr::null_mut()), STURY_OK);
        stury_arrow_schema_release(ptr::null_mut());
        stury_arrow_array_release(ptr::null_mut());
        stury_arrow_stream_release(ptr::null_mut());
        assert_eq!(stury_cursor_kind(ptr::null()), STURY_KIND_INVALID);

        assert_eq!(
            stury_validate(ptr::null(), 0, STURY_FORMAT_JSON),
            STURY_ERR_INVALID_ARG
        );
        assert!(!last_err_str().is_empty());
        stury_last_error_clear();
        assert_eq!(last_err_str(), "");
    }
}

#[test]
fn cursor_v1_traversal_and_doc_lifetime() {
    let json =
        br#"{"ok":true,"n":42,"pi":3.5,"esc":"hi\n\u0041","arr":[10,20,30],"obj":{"x":"y"}}"#;
    let mut doc: *mut SturyDoc = ptr::null_mut();
    // SAFETY: All pointers are valid stack locals / slices.
    unsafe {
        assert_eq!(
            stury_doc_parse(json.as_ptr(), json.len(), STURY_FORMAT_JSON, &mut doc),
            STURY_OK
        );
        assert!(!doc.is_null());

        let mut root: *mut StuCursorV1 = ptr::null_mut();
        assert_eq!(stury_cursor_root(doc, &mut root), STURY_OK);
        // Verify versioned cursor header.
        assert_eq!((*root).version, STURY_ABI_VERSION);
        assert!((*root).size as usize >= std::mem::size_of::<u64>());

        // Free doc BEFORE using cursor — cursor holds Arc<OwnedTape>, so this stays 100% sound!
        stury_doc_free(doc);

        assert_eq!(stury_cursor_kind(root), STURY_KIND_OBJECT);
        let mut obj_len = 0usize;
        assert_eq!(stury_cursor_len(root, &mut obj_len), STURY_OK);
        assert_eq!(obj_len, 6);

        // Field lookup: bool
        let mut c_ok: *mut StuCursorV1 = ptr::null_mut();
        assert_eq!(
            stury_cursor_field(root, c"ok".as_ptr(), 2, &mut c_ok),
            STURY_OK
        );
        assert_eq!(stury_cursor_kind(c_ok), STURY_KIND_BOOL);
        let mut b = false;
        assert_eq!(stury_cursor_bool(c_ok, &mut b), STURY_OK);
        assert!(b);
        stury_cursor_free(c_ok);

        // Field lookup: int
        let mut c_n: *mut StuCursorV1 = ptr::null_mut();
        assert_eq!(
            stury_cursor_field(root, c"n".as_ptr(), 1, &mut c_n),
            STURY_OK
        );
        assert_eq!(stury_cursor_kind(c_n), STURY_KIND_INT);
        let mut n = 0i64;
        assert_eq!(stury_cursor_i64(c_n, &mut n), STURY_OK);
        assert_eq!(n, 42);
        stury_cursor_free(c_n);

        // Field lookup: float
        let mut c_pi: *mut StuCursorV1 = ptr::null_mut();
        assert_eq!(
            stury_cursor_field(root, c"pi".as_ptr(), 2, &mut c_pi),
            STURY_OK
        );
        assert_eq!(stury_cursor_kind(c_pi), STURY_KIND_FLOAT);
        let mut f = 0.0f64;
        assert_eq!(stury_cursor_f64(c_pi, &mut f), STURY_OK);
        assert!((f - 3.5).abs() < 1e-12);
        stury_cursor_free(c_pi);

        // Field lookup: escaped string decoded lazily into cursor scratch
        let mut c_esc: *mut StuCursorV1 = ptr::null_mut();
        assert_eq!(
            stury_cursor_field(root, c"esc".as_ptr(), 3, &mut c_esc),
            STURY_OK
        );
        assert_eq!(stury_cursor_kind(c_esc), STURY_KIND_STRING);
        let mut sp: *const c_char = ptr::null();
        let mut sl = 0usize;
        assert_eq!(stury_cursor_str(c_esc, &mut sp, &mut sl), STURY_OK);
        let decoded = std::slice::from_raw_parts(sp.cast::<u8>(), sl);
        assert_eq!(decoded, b"hi\nA");
        let mut str_len = 0usize;
        assert_eq!(stury_cursor_len(c_esc, &mut str_len), STURY_OK);
        assert_eq!(str_len, 4);
        stury_cursor_free(c_esc);

        // Array child_at + next iteration
        let mut c_arr: *mut StuCursorV1 = ptr::null_mut();
        assert_eq!(
            stury_cursor_field(root, c"arr".as_ptr(), 3, &mut c_arr),
            STURY_OK
        );
        assert_eq!(stury_cursor_kind(c_arr), STURY_KIND_ARRAY);
        let mut elem: *mut StuCursorV1 = ptr::null_mut();
        assert_eq!(stury_cursor_child_at(c_arr, 0, &mut elem), STURY_OK);
        let mut collected = Vec::new();
        loop {
            let mut v = 0i64;
            assert_eq!(stury_cursor_i64(elem, &mut v), STURY_OK);
            collected.push(v);
            let mut has_next = false;
            assert_eq!(stury_cursor_next(elem, &mut has_next), STURY_OK);
            if !has_next {
                break;
            }
        }
        assert_eq!(collected, vec![10, 20, 30]);
        stury_cursor_free(elem);
        stury_cursor_free(c_arr);

        // Missing field returns STURY_ERR_NOT_FOUND
        let mut missing: *mut StuCursorV1 = ptr::null_mut();
        assert_eq!(
            stury_cursor_field(root, c"nope".as_ptr(), 4, &mut missing),
            STURY_ERR_NOT_FOUND
        );

        stury_cursor_free(root);
    }
}

#[test]
fn ops_validate_convert_diff_and_all_7_query_languages() {
    // SAFETY: All pointers are valid stack locals / slices.
    unsafe {
        // Validate
        let good = br#"{"a":1,"b":2}"#;
        let bad = br#"{"a": }"#;
        assert_eq!(
            stury_validate(good.as_ptr(), good.len(), STURY_FORMAT_JSON),
            STURY_OK
        );
        assert_eq!(
            stury_validate(bad.as_ptr(), bad.len(), STURY_FORMAT_JSON),
            STURY_ERR_SYNTAX
        );

        // Convert JSON -> TOML -> JSON
        let mut toml_out = SturyBytes::empty();
        assert_eq!(
            stury_convert(
                good.as_ptr(),
                good.len(),
                STURY_FORMAT_JSON,
                STURY_FORMAT_TOML,
                0,
                &mut toml_out
            ),
            STURY_OK
        );
        let toml_bytes = take_bytes(toml_out);
        let mut json_back = SturyBytes::empty();
        assert_eq!(
            stury_convert(
                toml_bytes.as_ptr(),
                toml_bytes.len(),
                STURY_FORMAT_TOML,
                STURY_FORMAT_JSON,
                STURY_WRITE_COMPACT | STURY_WRITE_SORT_KEYS,
                &mut json_back
            ),
            STURY_OK
        );
        assert_eq!(
            String::from_utf8(take_bytes(json_back)).unwrap().trim(),
            r#"{"a":1,"b":2}"#
        );

        // Diff (cross-format JSON vs YAML)
        let mut patch = SturyBytes::empty();
        let yaml = b"a: 1\nb: 9\n";
        assert_eq!(
            stury_diff(
                good.as_ptr(),
                good.len(),
                STURY_FORMAT_JSON,
                yaml.as_ptr(),
                yaml.len(),
                STURY_FORMAT_YAML,
                &mut patch
            ),
            STURY_OK
        );
        let patch_str = String::from_utf8(take_bytes(patch)).unwrap();
        assert!(
            patch_str.contains("\"replace\"") && patch_str.contains("/b"),
            "{patch_str}"
        );

        // 1. SQL
        let csv = b"team,pts\na,10\nb,25\na,15\n";
        let sql = "SELECT team, SUM(pts) AS total FROM input GROUP BY team ORDER BY team";
        let mut out = SturyBytes::empty();
        assert_eq!(
            stury_query(
                csv.as_ptr(),
                csv.len(),
                STURY_FORMAT_CSV,
                STURY_LANG_SQL,
                sql.as_ptr().cast(),
                sql.len(),
                &mut out
            ),
            STURY_OK
        );
        let sql_s = String::from_utf8(take_bytes(out)).unwrap();
        assert!(
            sql_s.contains("\"team\":\"a\"") && sql_s.contains("25"),
            "{sql_s}"
        );

        // 2. jq
        let jq_expr = ".items | map(. * 2)";
        let jq_in = br#"{"items":[1,2,3]}"#;
        let mut out = SturyBytes::empty();
        assert_eq!(
            stury_query(
                jq_in.as_ptr(),
                jq_in.len(),
                STURY_FORMAT_JSON,
                STURY_LANG_JQ,
                jq_expr.as_ptr().cast(),
                jq_expr.len(),
                &mut out
            ),
            STURY_OK
        );
        assert_eq!(String::from_utf8(take_bytes(out)).unwrap(), "[[2,4,6]]");

        // 3. sq
        let sq_expr = "input.a + input.b";
        let mut out = SturyBytes::empty();
        assert_eq!(
            stury_query(
                good.as_ptr(),
                good.len(),
                STURY_FORMAT_JSON,
                STURY_LANG_SQ,
                sq_expr.as_ptr().cast(),
                sq_expr.len(),
                &mut out
            ),
            STURY_OK
        );
        assert_eq!(String::from_utf8(take_bytes(out)).unwrap(), "[3]");

        // 4. JSONPath
        let jp = "$.items[*]";
        let mut out = SturyBytes::empty();
        assert_eq!(
            stury_query(
                jq_in.as_ptr(),
                jq_in.len(),
                STURY_FORMAT_JSON,
                STURY_LANG_JSONPATH,
                jp.as_ptr().cast(),
                jp.len(),
                &mut out
            ),
            STURY_OK
        );
        assert_eq!(String::from_utf8(take_bytes(out)).unwrap(), "[1,2,3]");

        // 5. XPath
        let xml = b"<root><item>alpha</item><item>beta</item></root>";
        let xp = "//item/text()";
        let mut out = SturyBytes::empty();
        assert_eq!(
            stury_query(
                xml.as_ptr(),
                xml.len(),
                STURY_FORMAT_XML,
                STURY_LANG_XPATH,
                xp.as_ptr().cast(),
                xp.len(),
                &mut out
            ),
            STURY_OK
        );
        assert_eq!(
            String::from_utf8(take_bytes(out)).unwrap(),
            r#"["alpha","beta"]"#
        );

        // 6. CSS
        let html = b"<html><body><p class='hi'>hello</p></body></html>";
        let css_q = "p.hi";
        let mut out = SturyBytes::empty();
        assert_eq!(
            stury_query(
                html.as_ptr(),
                html.len(),
                STURY_FORMAT_HTML,
                STURY_LANG_CSS,
                css_q.as_ptr().cast(),
                css_q.len(),
                &mut out
            ),
            STURY_OK
        );
        let css_s = String::from_utf8(take_bytes(out)).unwrap();
        assert!(css_s.contains("hello"), "{css_s}");

        // 7. PEG
        let peg_in = b"42:ada";
        let peg_g = "row <- (?<id:int> [0-9]+) ':' (?<name> [a-z]+)";
        let mut out = SturyBytes::empty();
        assert_eq!(
            stury_query(
                peg_in.as_ptr(),
                peg_in.len(),
                STURY_FORMAT_UNKNOWN,
                STURY_LANG_PEG,
                peg_g.as_ptr().cast(),
                peg_g.len(),
                &mut out
            ),
            STURY_OK,
            "peg error: {}",
            last_err_str()
        );
        let peg_s = String::from_utf8(take_bytes(out)).unwrap();
        assert!(peg_s.contains("42") && peg_s.contains("ada"), "{peg_s}");

        // Streaming SQL query via ArrowArrayStream
        let mut stream = ArrowArrayStream::empty();
        assert_eq!(
            stury_query_stream(
                csv.as_ptr(),
                csv.len(),
                STURY_FORMAT_CSV,
                STURY_LANG_SQL,
                sql.as_ptr().cast(),
                sql.len(),
                &mut stream
            ),
            STURY_OK
        );
        let mut schema = ArrowSchema::empty();
        assert_eq!(stream.get_schema.unwrap()(&mut stream, &mut schema), 0);
        assert_eq!(schema.n_children, 2);

        let mut total_rows = 0usize;
        loop {
            let mut arr = ArrowArray::empty();
            assert_eq!(stream.get_next.unwrap()(&mut stream, &mut arr), 0);
            if arr.release.is_none() {
                break;
            }
            let (names, batch) = import_batch(&schema, &arr).unwrap();
            assert_eq!(names, vec!["team", "total"]);
            total_rows += batch.len();
            arr.release_in_place();
        }
        assert_eq!(total_rows, 2);
        schema.release_in_place();
        stream.release_in_place();
    }
}

#[test]
fn lossless_cst_edit_preserves_comments() {
    let src = b"// top comment\n{\n  \"a\": 1,\n  /* keep me */\n  \"arr\": [10, 20]\n}\n";
    let mut edit: *mut SturyEdit = ptr::null_mut();
    // SAFETY: All pointers are valid stack locals / slices.
    unsafe {
        assert_eq!(
            stury_edit_open(src.as_ptr(), src.len(), STURY_FORMAT_JSONC, &mut edit),
            STURY_OK
        );
        assert_eq!(
            stury_edit_set(edit, c"/a".as_ptr(), 2, b"99".as_ptr(), 2),
            STURY_OK
        );
        assert_eq!(
            stury_edit_insert(
                edit,
                c"".as_ptr(),
                0,
                c"added".as_ptr(),
                5,
                -1,
                b"true".as_ptr(),
                4
            ),
            STURY_OK
        );
        assert_eq!(
            stury_edit_insert(
                edit,
                c"/arr".as_ptr(),
                4,
                ptr::null(),
                0,
                -1,
                b"30".as_ptr(),
                2
            ),
            STURY_OK
        );
        assert_eq!(stury_edit_delete(edit, c"/arr/0".as_ptr(), 6), STURY_OK);

        let mut out = SturyBytes::empty();
        assert_eq!(
            stury_edit_commit(edit, STURY_FORMAT_UNKNOWN, 0, &mut out),
            STURY_OK
        );
        let rendered = String::from_utf8(take_bytes(out)).unwrap();
        assert!(rendered.contains("// top comment"), "{rendered}");
        assert!(rendered.contains("/* keep me */"), "{rendered}");
        assert!(rendered.contains("\"a\": 99"), "{rendered}");
        assert!(rendered.contains("\"added\": true"), "{rendered}");
        assert!(
            rendered.contains("20") && rendered.contains("30"),
            "{rendered}"
        );
        stury_edit_free(edit);
    }
}

#[test]
fn schema_compile_check_and_infer() {
    let schema_src = br#"{"type":"object","required":["id"],"properties":{"id":{"type":"integer","minimum":1}}}"#;
    let valid_doc = br#"{"id":7}"#;
    let bad_doc = br#"{"id":0}"#;

    let mut schema: *mut SturySchema = ptr::null_mut();
    // SAFETY: All pointers are valid stack locals / slices.
    unsafe {
        assert_eq!(
            stury_schema_compile(
                schema_src.as_ptr(),
                schema_src.len(),
                STURY_SCHEMA_JSON,
                &mut schema
            ),
            STURY_OK
        );

        let mut ok = false;
        assert_eq!(
            stury_schema_check(
                schema,
                valid_doc.as_ptr(),
                valid_doc.len(),
                STURY_FORMAT_JSON,
                &mut ok,
                ptr::null_mut()
            ),
            STURY_OK
        );
        assert!(ok);

        let mut errs = SturyBytes::empty();
        assert_eq!(
            stury_schema_check(
                schema,
                bad_doc.as_ptr(),
                bad_doc.len(),
                STURY_FORMAT_JSON,
                &mut ok,
                &mut errs
            ),
            STURY_ERR_SCHEMA_INVALID
        );
        assert!(!ok);
        let err_json = String::from_utf8(take_bytes(errs)).unwrap();
        assert!(err_json.contains("minimum"), "{err_json}");
        stury_schema_free(schema);

        // SQL DDL compilation
        let ddl = b"CREATE TABLE users (id BIGINT NOT NULL, name TEXT);";
        let mut ddl_schema: *mut SturySchema = ptr::null_mut();
        assert_eq!(
            stury_schema_compile(ddl.as_ptr(), ddl.len(), STURY_SCHEMA_DDL, &mut ddl_schema),
            STURY_OK
        );
        stury_schema_free(ddl_schema);

        // Schema inference
        let sample = br#"{"name":"ada","score":99}"#;
        let mut inferred = SturyBytes::empty();
        assert_eq!(
            stury_schema_infer(
                sample.as_ptr(),
                sample.len(),
                STURY_FORMAT_JSON,
                &mut inferred
            ),
            STURY_OK
        );
        let inf_s = String::from_utf8(take_bytes(inferred)).unwrap();
        assert!(
            inf_s.contains("https://json-schema.org/draft/2020-12/schema"),
            "{inf_s}"
        );
        assert!(
            inf_s.contains("\"name\"") && inf_s.contains("\"score\""),
            "{inf_s}"
        );
    }
}

#[test]
fn dbsty_crud_busy_and_arrow_query_stream() {
    let dir = temp_db_path("crud");
    let path_str = dir.to_string_lossy().into_owned();
    let mut db: *mut SturyDb = ptr::null_mut();

    // SAFETY: All pointers are valid stack locals / slices.
    unsafe {
        assert_eq!(
            stury_db_open(
                path_str.as_ptr().cast(),
                path_str.len(),
                STURY_DB_CREATE,
                &mut db
            ),
            STURY_OK,
            "open error: {}",
            last_err_str()
        );

        let mut w1: *mut SturyDbWrite = ptr::null_mut();
        assert_eq!(stury_db_begin_write(db, &mut w1), STURY_OK);

        // Second exclusive write attempt via try_begin_write MUST immediately return STURY_ERR_BUSY!
        let mut w2: *mut SturyDbWrite = ptr::null_mut();
        assert_eq!(stury_db_try_begin_write(db, &mut w2), STURY_ERR_BUSY);
        assert!(w2.is_null());

        let cols = br#"[{"name":"id","type":"int64","pk":true},{"name":"name","type":"utf8","nullable":false},{"name":"score","type":"float64","nullable":true}]"#;
        assert_eq!(
            stury_db_write_create_table(w1, c"users".as_ptr(), 5, cols.as_ptr(), cols.len()),
            STURY_OK,
            "{}",
            last_err_str()
        );

        let r1 = br#"{"id":1,"name":"ada","score":98.5}"#;
        let r2 = br#"{"id":2,"name":"grace","score":99.0}"#;
        let r3 = br#"{"id":3,"name":"temp","score":1.0}"#;
        assert_eq!(
            stury_db_write_put(w1, c"users".as_ptr(), 5, r1.as_ptr(), r1.len()),
            STURY_OK
        );
        assert_eq!(
            stury_db_write_put(w1, c"users".as_ptr(), 5, r2.as_ptr(), r2.len()),
            STURY_OK
        );
        assert_eq!(
            stury_db_write_put(w1, c"users".as_ptr(), 5, r3.as_ptr(), r3.len()),
            STURY_OK
        );
        assert_eq!(
            stury_db_write_delete(w1, c"users".as_ptr(), 5, b"3".as_ptr(), 1),
            STURY_OK
        );

        let mut seq = 0u64;
        assert_eq!(stury_db_write_commit(w1, &mut seq), STURY_OK);
        assert!(seq >= 1);

        // Now try_begin_write succeeds and can be aborted cleanly!
        let mut w3: *mut SturyDbWrite = ptr::null_mut();
        assert_eq!(stury_db_try_begin_write(db, &mut w3), STURY_OK);
        stury_db_write_abort(w3);

        // Read transaction point lookup
        let mut rtx: *mut SturyDbRead = ptr::null_mut();
        assert_eq!(stury_db_begin_read(db, &mut rtx), STURY_OK);

        let mut found = false;
        let mut row_json = SturyBytes::empty();
        assert_eq!(
            stury_db_read_get(
                rtx,
                c"users".as_ptr(),
                5,
                b"1".as_ptr(),
                1,
                &mut found,
                &mut row_json
            ),
            STURY_OK
        );
        assert!(found);
        let row_s = String::from_utf8(take_bytes(row_json)).unwrap();
        assert!(
            row_s.contains("\"name\":\"ada\"") && row_s.contains("98.5"),
            "{row_s}"
        );

        // Deleted key is absent
        assert_eq!(
            stury_db_read_get(
                rtx,
                c"users".as_ptr(),
                5,
                b"3".as_ptr(),
                1,
                &mut found,
                ptr::null_mut()
            ),
            STURY_OK
        );
        assert!(!found);
        stury_db_read_free(rtx);

        // SQL query over `.dbsty/` returning ArrowArrayStream!
        let sql = "SELECT id, name FROM users ORDER BY id";
        let mut stream = ArrowArrayStream::empty();
        assert_eq!(
            stury_db_query_stream(db, sql.as_ptr().cast(), sql.len(), &mut stream),
            STURY_OK,
            "{}",
            last_err_str()
        );
        let mut schema = ArrowSchema::empty();
        assert_eq!(stream.get_schema.unwrap()(&mut stream, &mut schema), 0);
        let mut rows = Vec::new();
        loop {
            let mut arr = ArrowArray::empty();
            assert_eq!(stream.get_next.unwrap()(&mut stream, &mut arr), 0);
            if arr.release.is_none() {
                break;
            }
            let (_, batch) = import_batch(&schema, &arr).unwrap();
            for r in 0..batch.len() {
                rows.push((
                    batch.columns[0].slice_row_typed_scalar(r),
                    batch.columns[1].slice_row_typed_scalar(r),
                ));
            }
            arr.release_in_place();
        }
        assert_eq!(
            rows,
            vec![
                (ScalarValue::Int64(1), ScalarValue::Utf8("ada".into())),
                (ScalarValue::Int64(2), ScalarValue::Utf8("grace".into())),
            ]
        );
        schema.release_in_place();
        stream.release_in_place();

        assert_eq!(stury_db_close(db), STURY_OK);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn arrow_c_data_roundtrip_all_types_nulls_sel_and_cross_thread_release() {
    // 1. Construct a rich batch with every Arrow-supported type!
    let n = 4usize;
    let mut null_mask = ValidityBitmap::all_valid(n);
    null_mask.set_null(2);

    // StringView with inline (<= 12 B) and out-of-line (> 12 B) strings.
    let long_a = b"this is an out-of-line utf8 string view";
    let long_b = b"another heap-backed string exceeding twelve bytes";
    let mut str_buf = Vec::new();
    let off_a = str_buf.len() as u32;
    str_buf.extend_from_slice(long_a);
    let off_b = str_buf.len() as u32;
    str_buf.extend_from_slice(long_b);
    let mut str_buffers = BufferBackingList::Empty;
    let _ = str_buffers.push(BufferBacking::from_vec(str_buf));
    let str_col = ColumnVector::with_validity(
        LogicalType::Utf8,
        ColumnData::StringView {
            views: vec![
                StringView::new_inline(b"short"),
                StringView::new_outline(long_a, 0, off_a),
                StringView::EMPTY,
                StringView::new_outline(long_b, 0, off_b),
            ],
            buffers: str_buffers,
        },
        Some(null_mask.clone()),
    );

    // BinaryView
    let bin_col = ColumnVector::new(
        LogicalType::Binary,
        ColumnData::StringView {
            views: vec![
                StringView::new_inline(&[0xDE, 0xAD]),
                StringView::new_inline(&[0xBE, 0xEF]),
                StringView::new_inline(&[0x00]),
                StringView::new_inline(&[0x01, 0x02, 0x03]),
            ],
            buffers: BufferBackingList::Empty,
        },
    );

    // Dictionary (U16 keys -> Utf8 values)
    let dict_vals = Arc::new(ColumnVector::new(
        LogicalType::Utf8,
        ColumnData::StringView {
            views: vec![
                StringView::new_inline(b"red"),
                StringView::new_inline(b"blue"),
            ],
            buffers: BufferBackingList::Empty,
        },
    ));
    let dict_col = ColumnVector::with_validity(
        LogicalType::Dict {
            key_bits: 16,
            value_type: Box::new(LogicalType::Utf8),
        },
        ColumnData::Dictionary {
            keys: DictKeys::U16(vec![0, 1, 0, 1]),
            values: dict_vals,
        },
        Some(null_mask.clone()),
    );

    // List<Int64>
    let list_col = ColumnVector::new(
        LogicalType::List(Box::new(LogicalType::Int64)),
        ColumnData::List {
            offsets: vec![0, 2, 2, 3, 5],
            values: Box::new(ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![10, 20, 30, 40, 50]),
            )),
        },
    );

    // Struct<{k: Int32, v: Bool}>
    let struct_col = ColumnVector::new(
        LogicalType::Struct(Arc::from([
            (Box::from("k"), LogicalType::Int32),
            (Box::from("v"), LogicalType::Bool),
        ])),
        ColumnData::Struct {
            fields: vec![
                (
                    Box::from("k"),
                    ColumnVector::new(LogicalType::Int32, ColumnData::FlatI32(vec![1, 2, 3, 4])),
                ),
                (
                    Box::from("v"),
                    ColumnVector::new(LogicalType::Bool, ColumnData::FlatBool(vec![1, 0, 1, 0])),
                ),
            ],
            len: n,
        },
    );

    // Variant (canonical `arrow.parquet.variant`) with shared >12B metadata!
    let big_meta: Vec<u8> = (0u8..24).collect();
    let var_val_big = b"variant-payload-longer-than-12-bytes";
    let mut var_bufs = BufferBackingList::Empty;
    let _ = var_bufs.push(BufferBacking::from_vec(var_val_big.to_vec()));
    let var_col = ColumnVector::with_validity(
        LogicalType::Variant,
        ColumnData::Variant(Box::new(VariantColumn::from_meta_parts(
            VariantMeta::from_shared(big_meta.clone()),
            vec![
                StringView::new_inline(&[0x04]),
                StringView::new_outline(var_val_big, 0, 0),
                VariantColumn::null_view(),
                StringView::new_inline(&[0x08]),
            ],
            var_bufs,
        ))),
        Some(null_mask.clone()),
    );

    // Decimal backed by FlatI32 (tests widening to i128!) & FlatI128 (zero-copy)
    let dec_narrow = ColumnVector::new(
        LogicalType::Decimal {
            precision: 8,
            scale: 2,
        },
        ColumnData::FlatI32(vec![100, -250, 0, 999]),
    );
    let dec_wide = ColumnVector::new(
        LogicalType::Decimal {
            precision: 30,
            scale: 4,
        },
        ColumnData::FlatI128(vec![12345678901234567890, -1, 0, 42]),
    );

    // Constant column (materialized on export)
    let const_col = ColumnVector::new(
        LogicalType::Int64,
        ColumnData::Constant {
            value: ScalarValue::Int64(777),
            len: n,
        },
    );

    // Null column
    let null_col = ColumnVector::new(
        LogicalType::Null,
        ColumnData::Constant {
            value: ScalarValue::Null,
            len: n,
        },
    );

    let names: Vec<String> = vec![
        "i32",
        "i64",
        "u64",
        "f64",
        "bool",
        "date32",
        "ts_utc",
        "str",
        "bin",
        "dict",
        "list",
        "st",
        "var",
        "dec_widen",
        "dec128",
        "const_i64",
        "all_null",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    let mut batch = OwnedBatch {
        columns: vec![
            ColumnVector::with_validity(
                LogicalType::Int32,
                ColumnData::FlatI32(vec![1, -2, 0, 4]),
                Some(null_mask.clone()),
            ),
            ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![10, 20, 30, 40]),
            ),
            ColumnVector::new(
                LogicalType::UInt64,
                ColumnData::FlatU64(vec![1, 2, 3, u64::MAX]),
            ),
            ColumnVector::new(
                LogicalType::Float64,
                ColumnData::FlatF64(vec![1.5, -2.25, 0.0, 9.0]),
            ),
            ColumnVector::new(LogicalType::Bool, ColumnData::FlatBool(vec![1, 0, 1, 1])),
            ColumnVector::new(
                LogicalType::Date32,
                ColumnData::FlatI32(vec![0, 19000, -1, 20000]),
            ),
            ColumnVector::new(
                LogicalType::Timestamp64 {
                    unit: TimeUnit::Microsecond,
                    tz_id: 1,
                },
                ColumnData::FlatI64(vec![1_000, 2_000, 3_000, 4_000]),
            ),
            str_col,
            bin_col,
            dict_col,
            list_col,
            struct_col,
            var_col,
            dec_narrow,
            dec_wide,
            const_col,
            null_col,
        ],
        sel: Some(vec![0, 1, 2, 3]), // Exercise selection compaction too!
        raw_len: n,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    // Also test outlier rejection first on a clone!
    let mut outlier_batch = batch.clone();
    outlier_batch.mark_outlier(1);
    assert!(export_batch_array(outlier_batch).is_err());

    // Select a subset [0, 2, 3] via selection vector!
    batch.apply_selection(vec![0, 2, 3]);
    let (schema, array) = export_batch(&names, batch).unwrap();

    // Verify Arrow C Data serialization via `stury_arrow_to_format` -> JSON
    let mut json_out = SturyBytes::empty();
    // SAFETY: `schema` and `array` are valid exported Arrow C Data structs.
    unsafe {
        assert_eq!(
            stury_arrow_to_format(
                &schema,
                &array,
                STURY_FORMAT_JSON,
                STURY_WRITE_COMPACT,
                &mut json_out
            ),
            STURY_OK,
            "arrow_to_format err: {}",
            last_err_str()
        );
    }
    let json_s = String::from_utf8(take_bytes(json_out)).unwrap();
    assert!(
        json_s.contains("short") && json_s.contains("777"),
        "{json_s}"
    );

    // Roundtrip import and verify every single column value!
    // SAFETY: `schema` and `array` are valid exported Arrow C Data structs.
    let (imp_names, imp_batch) = unsafe { import_batch(&schema, &array).unwrap() };
    assert_eq!(imp_names, names);
    assert_eq!(imp_batch.len(), 3);
    assert_eq!(
        imp_batch.columns[0].slice_row_typed_scalar(0),
        ScalarValue::Int32(1)
    );
    assert_eq!(
        imp_batch.columns[0].slice_row_typed_scalar(1),
        ScalarValue::Null
    );
    assert_eq!(
        imp_batch.columns[0].slice_row_typed_scalar(2),
        ScalarValue::Int32(4)
    );
    assert_eq!(
        imp_batch.columns[2].slice_row_typed_scalar(2),
        ScalarValue::UInt64(u64::MAX)
    );
    assert_eq!(
        imp_batch.columns[4].slice_row_typed_scalar(0),
        ScalarValue::Bool(true)
    );
    assert_eq!(
        imp_batch.columns[4].slice_row_typed_scalar(1),
        ScalarValue::Bool(true)
    );
    assert_eq!(
        imp_batch.columns[6].logical_type,
        LogicalType::Timestamp64 {
            unit: TimeUnit::Microsecond,
            tz_id: 1
        }
    );
    assert_eq!(
        imp_batch.columns[7].slice_row_typed_scalar(0),
        ScalarValue::Utf8("short".into())
    );
    assert_eq!(
        imp_batch.columns[7].slice_row_typed_scalar(1),
        ScalarValue::Null
    );
    assert_eq!(
        imp_batch.columns[7].slice_row_typed_scalar(2),
        ScalarValue::Utf8(String::from_utf8(long_b.to_vec()).unwrap())
    );
    assert_eq!(
        imp_batch.columns[9].slice_row_typed_scalar(0),
        ScalarValue::Utf8("red".into())
    );
    assert_eq!(
        imp_batch.columns[9].slice_row_typed_scalar(1),
        ScalarValue::Null
    );
    assert_eq!(
        imp_batch.columns[9].slice_row_typed_scalar(2),
        ScalarValue::Utf8("blue".into())
    );
    assert_eq!(
        imp_batch.columns[10].slice_row_typed_scalar(0),
        ScalarValue::List(vec![ScalarValue::Int64(10), ScalarValue::Int64(20)])
    );
    assert_eq!(imp_batch.columns[12].logical_type, LogicalType::Variant);
    // Parquet VARIANT v1 byte 0x04 decodes to Bool(true), 0x08 to Bool(false).
    assert_eq!(
        imp_batch.columns[12].slice_row_typed_scalar(0),
        ScalarValue::Bool(true)
    );
    assert_eq!(
        imp_batch.columns[12].slice_row_typed_scalar(1),
        ScalarValue::Null
    );
    assert_eq!(
        imp_batch.columns[12].slice_row_typed_scalar(2),
        ScalarValue::Bool(false)
    );
    if let ColumnData::Variant(vc) = &imp_batch.columns[12].data {
        assert_eq!(vc.metadata.meta_for_row(0), big_meta.as_slice());
        assert_eq!(vc.metadata.meta_for_row(2), big_meta.as_slice());
        assert_eq!(vc.values[0].as_bytes(vc.buffers.as_slice()), &[0x04]);
        assert_eq!(vc.values[2].as_bytes(vc.buffers.as_slice()), &[0x08]);
    } else {
        panic!("expected ColumnData::Variant");
    }
    assert_eq!(
        imp_batch.columns[13].slice_row_typed_scalar(0),
        ScalarValue::Decimal128 {
            value: 100,
            precision: 8,
            scale: 2
        }
    );
    assert_eq!(
        imp_batch.columns[14].slice_row_typed_scalar(0),
        ScalarValue::Decimal128 {
            value: 12345678901234567890,
            precision: 30,
            scale: 4
        }
    );
    assert_eq!(
        imp_batch.columns[15].slice_row_typed_scalar(2),
        ScalarValue::Int64(777)
    );
    assert_eq!(
        imp_batch.columns[16].slice_row_typed_scalar(0),
        ScalarValue::Null
    );

    // Cross-thread release test! Preserve pointer provenance across threads with `SendPtr<T>`.
    struct SendPtr<T>(*mut T);
    impl<T> SendPtr<T> {
        fn into_raw(self) -> *mut T {
            self.0
        }
    }
    // SAFETY: Ownership of the boxed Arrow C Data struct is uniquely transferred to the thread.
    unsafe impl<T> Send for SendPtr<T> {}

    let schema_box = SendPtr(Box::into_raw(Box::new(schema)));
    let array_box = SendPtr(Box::into_raw(Box::new(array)));
    thread::spawn(move || {
        let sp = schema_box.into_raw();
        let ap = array_box.into_raw();
        // SAFETY: Sole ownership of boxed `ArrowSchema` and `ArrowArray` moved to this thread.
        unsafe {
            let mut s = Box::from_raw(sp);
            let mut a = Box::from_raw(ap);
            s.release_in_place();
            a.release_in_place();
            assert!(s.release.is_none());
            assert!(a.release.is_none());
        }
    })
    .join()
    .unwrap();

    // Test consuming import always releases even on error.
    let (mut s2, mut a2) = export_batch(
        &[String::from("v")],
        OwnedBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![1, 2]),
            )],
            sel: None,
            raw_len: 2,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        },
    )
    .unwrap();
    // Corrupt length to trigger import error and verify release STILL runs!
    a2.length = -5;
    // SAFETY: Valid mutable pointers to `s2` and `a2`.
    let err = unsafe { import_batch_consuming(&mut s2, &mut a2) };
    assert!(err.is_err());
    assert!(s2.release.is_none());
    assert!(a2.release.is_none());
}

#[test]
fn arrow_c_stream_backpressure_early_cancel_and_last_error() {
    // 1. Early cancel after reading 1 batch of a 50-batch producer: must cancel cleanly & join.
    let produced = Arc::new(AtomicUsize::new(0));
    let produced_bg = Arc::clone(&produced);
    let mut stream = stream_from_sink_producer(
        vec![String::from("x")],
        vec![LogicalType::Int64],
        move |sink, cancel| {
            for i in 0..50i64 {
                if cancel.is_cancelled() {
                    break;
                }
                let batch = OwnedBatch {
                    columns: vec![ColumnVector::new(
                        LogicalType::Int64,
                        ColumnData::FlatI64(vec![i, i + 1]),
                    )],
                    sel: None,
                    raw_len: 2,
                    batch_seq: i as u64,
                    batch_sub_seq: 0,
                    outlier_mask: None,
                    outlier_rows: None,
                };
                if sink.push_batch(batch).is_err() {
                    break;
                }
                produced_bg.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        },
    )
    .unwrap();

    // SAFETY: `stream` is a valid `ArrowArrayStream`.
    unsafe {
        let mut schema = ArrowSchema::empty();
        assert_eq!(stream.get_schema.unwrap()(&mut stream, &mut schema), 0);
        schema.release_in_place();

        let mut arr = ArrowArray::empty();
        assert_eq!(stream.get_next.unwrap()(&mut stream, &mut arr), 0);
        assert_eq!(arr.length, 2);
        arr.release_in_place();

        // Release early -> cancels token, drops rx, joins producer thread cleanly.
        stream.release_in_place();
        assert!(stream.release.is_none());
    }
    assert!(produced.load(Ordering::Relaxed) < 50);

    // 2. Producer error propagates via errno + `get_last_error`.
    let mut err_stream = stream_from_sink_producer(
        vec![String::from("x")],
        vec![LogicalType::Int64],
        move |_sink, _cancel| Err(String::from("simulated stream failure")),
    )
    .unwrap();

    // SAFETY: `err_stream` is a valid `ArrowArrayStream`.
    unsafe {
        let mut arr = ArrowArray::empty();
        let rc = err_stream.get_next.unwrap()(&mut err_stream, &mut arr);
        assert_ne!(rc, 0);
        assert!(arr.release.is_none());
        let msg_ptr = err_stream.get_last_error.unwrap()(&mut err_stream);
        assert!(!msg_ptr.is_null());
        let msg = CStr::from_ptr(msg_ptr).to_str().unwrap();
        assert!(msg.contains("simulated stream failure"), "got: {msg}");
        err_stream.release_in_place();
    }

    // 3. Variant PerRow metadata roundtrip (two distinct non-empty metadata dicts)
    let meta_a: [u8; 5] = [0x01, 0x01, 0x00, 0x01, b'a'];
    let meta_k: [u8; 5] = [0x01, 0x01, 0x00, 0x01, b'k'];
    let mut vmeta = VariantMeta::empty();
    vmeta.push_row_meta(0, &meta_a);
    vmeta.push_row_meta(1, &meta_k);
    assert!(
        !vmeta.is_shared(),
        "distinct non-empty metadata must use PerRow"
    );
    let vcol = ColumnVector::new(
        LogicalType::Variant,
        ColumnData::Variant(Box::new(VariantColumn::from_meta_parts(
            vmeta,
            vec![
                StringView::new_inline(&[0x04]),
                StringView::new_inline(&[0x08]),
            ],
            BufferBackingList::Empty,
        ))),
    );
    let (mut vs, mut va) = export_batch(
        &[String::from("v")],
        OwnedBatch {
            columns: vec![vcol],
            sel: None,
            raw_len: 2,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        },
    )
    .unwrap();
    // SAFETY: `vs` and `va` are valid exported Arrow C Data structs.
    let (_, v_imp) = unsafe { import_batch(&vs, &va).unwrap() };
    assert_eq!(v_imp.columns[0].logical_type, LogicalType::Variant);
    assert_eq!(
        v_imp.columns[0].slice_row_typed_scalar(0),
        ScalarValue::Bool(true)
    );
    assert_eq!(
        v_imp.columns[0].slice_row_typed_scalar(1),
        ScalarValue::Bool(false)
    );
    if let ColumnData::Variant(vc) = &v_imp.columns[0].data {
        assert_eq!(vc.metadata.meta_for_row(0), &meta_a);
        assert_eq!(vc.metadata.meta_for_row(1), &meta_k);
    } else {
        panic!("expected ColumnData::Variant");
    }
    vs.release_in_place();
    va.release_in_place();

    // 4. Multi-word Bool bit-packing (>65 rows) + FlatI64 Decimal widening + U32 Dict keys.
    let m = 130usize;
    let bools: Vec<u8> = (0..m).map(|i| u8::from(i % 3 == 0)).collect();
    let dec64: Vec<i64> = (0..m as i64).map(|i| i * 100 - 500).collect();
    let u32_keys: Vec<u32> = (0..m).map(|i| (i % 2) as u32).collect();
    let dict_u32 = ColumnVector::new(
        LogicalType::Dict {
            key_bits: 32,
            value_type: Box::new(LogicalType::Int64),
        },
        ColumnData::Dictionary {
            keys: DictKeys::U32(u32_keys),
            values: Arc::new(ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![111, 222]),
            )),
        },
    );
    let (mut s3, mut a3) = export_batch(
        &[String::from("b"), String::from("d64"), String::from("du32")],
        OwnedBatch {
            columns: vec![
                ColumnVector::new(LogicalType::Bool, ColumnData::FlatBool(bools.clone())),
                ColumnVector::new(
                    LogicalType::Decimal {
                        precision: 15,
                        scale: 2,
                    },
                    ColumnData::FlatI64(dec64.clone()),
                ),
                dict_u32,
            ],
            sel: None,
            raw_len: m,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        },
    )
    .unwrap();
    // Test sliced import (`offset > 0`) on the exported ArrowArray!
    a3.offset = 5;
    a3.length = 120;
    // SAFETY: `s3` and `a3` are valid exported Arrow C Data structs; `offset + length <= 130`.
    let (_, b3) = unsafe { import_batch(&s3, &a3).unwrap() };
    assert_eq!(b3.len(), 120);
    for i in 0..120 {
        let orig = i + 5;
        assert_eq!(
            b3.columns[0].slice_row_typed_scalar(i),
            ScalarValue::Bool(orig % 3 == 0)
        );
        assert_eq!(
            b3.columns[1].slice_row_typed_scalar(i),
            ScalarValue::Decimal128 {
                value: i128::from(dec64[orig]),
                precision: 15,
                scale: 2
            }
        );
        assert_eq!(
            b3.columns[2].slice_row_typed_scalar(i),
            ScalarValue::Int64(if orig % 2 == 0 { 111 } else { 222 })
        );
    }
    s3.release_in_place();
    a3.release_in_place();
}

#[test]
fn arrow_signed_dict_timezones_zero_copy_outliers_and_adversarial_guards() {
    // 1. Named timezone preservation (`"America/New_York"`) across C Arrow FFI.
    let mut exp_tz = TimezoneTable::new();
    let ny_id = exp_tz.try_intern(Some("America/New_York")).unwrap();
    assert!(ny_id >= 2);
    let ts_batch = OwnedBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Timestamp64 {
                unit: TimeUnit::Microsecond,
                tz_id: ny_id,
            },
            ColumnData::FlatI64(vec![1_700_000_000_000_000, 1_700_000_001_000_000]),
        )],
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let (mut ts_schema, mut ts_array) =
        export_batch_with_tz(&[String::from("ts_ny")], ts_batch, &exp_tz).unwrap();
    // SAFETY: `ts_schema` is a valid exported `ArrowSchema`.
    unsafe {
        let child_fmt = CStr::from_ptr((*(*ts_schema.children)).format)
            .to_str()
            .unwrap();
        assert_eq!(child_fmt, "tsu:America/New_York");
    }
    let mut imp_tz_nc = TimezoneTable::new();
    // SAFETY: Valid shared refs to `ts_schema` and `ts_array`.
    let (_, imp_ts_nc) =
        unsafe { import_batch_with_tz(&ts_schema, &ts_array, &mut imp_tz_nc) }.unwrap();
    if let LogicalType::Timestamp64 { tz_id, .. } = imp_ts_nc.columns[0].logical_type {
        assert_eq!(imp_tz_nc.resolve(tz_id), Some("America/New_York"));
    } else {
        panic!("expected Timestamp64");
    }
    let mut imp_tz = TimezoneTable::new();
    // SAFETY: Valid mutable pointers to `ts_schema` and `ts_array`.
    let (_, imp_ts_batch) =
        unsafe { import_batch_consuming_with_tz(&mut ts_schema, &mut ts_array, &mut imp_tz) }
            .unwrap();
    assert!(ts_schema.release.is_none());
    assert!(ts_array.release.is_none());
    match imp_ts_batch.columns[0].logical_type {
        LogicalType::Timestamp64 { unit, tz_id } => {
            assert_eq!(unit, TimeUnit::Microsecond);
            assert_eq!(imp_tz.resolve(tz_id), Some("America/New_York"));
        }
        ref other => panic!("expected Timestamp64, got {other:?}"),
    }

    // 2. Signed Arrow Dictionary index export: U16 <= 32767 -> "s" (zero-copy), U16 > 32767 -> "i".
    let small_dict = ColumnVector::new(
        LogicalType::Dict {
            key_bits: 16,
            value_type: Box::new(LogicalType::Utf8),
        },
        ColumnData::Dictionary {
            keys: DictKeys::U16(vec![0, 1]),
            values: Arc::new(
                ColumnVector::try_from_scalars(
                    LogicalType::Utf8,
                    &[
                        ScalarValue::Utf8("alpha".into()),
                        ScalarValue::Utf8("beta".into()),
                    ],
                )
                .unwrap(),
            ),
        },
    );
    let (mut ds_small, mut da_small) = export_batch(
        &[String::from("d")],
        OwnedBatch::dense(vec![small_dict], 2, 0),
    )
    .unwrap();
    // SAFETY: Valid exported `ArrowSchema`.
    unsafe {
        let fmt = CStr::from_ptr((*(*ds_small.children)).format)
            .to_str()
            .unwrap();
        assert_eq!(fmt, "s");
    }
    ds_small.release_in_place();
    da_small.release_in_place();

    // Large U16 dictionary (> i16::MAX = 32,767) widens cleanly to signed "i" (i32) and roundtrips!
    let n_dict = 33_000i64;
    let big_dict = ColumnVector::new(
        LogicalType::Dict {
            key_bits: 16,
            value_type: Box::new(LogicalType::Int64),
        },
        ColumnData::Dictionary {
            keys: DictKeys::U16(vec![0, 32_767, 32_768, 32_999]),
            values: Arc::new(ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64((0..n_dict).collect()),
            )),
        },
    );
    let (mut ds_big, mut da_big) = export_batch(
        &[String::from("d")],
        OwnedBatch::dense(vec![big_dict], 4, 0),
    )
    .unwrap();
    // SAFETY: Valid exported `ArrowSchema`.
    unsafe {
        let fmt = CStr::from_ptr((*(*ds_big.children)).format)
            .to_str()
            .unwrap();
        assert_eq!(fmt, "i");
        let (_, back) = import_batch(&ds_big, &da_big).unwrap();
        assert_eq!(
            back.columns[0].slice_row_typed_scalar(2),
            ScalarValue::Int64(32_768)
        );
        assert_eq!(
            back.columns[0].slice_row_typed_scalar(3),
            ScalarValue::Int64(32_999)
        );
    }
    ds_big.release_in_place();
    da_big.release_in_place();

    // Mismatched `key_bits` vs `DictKeys` variant must be rejected!
    let bad_dict = ColumnVector::new(
        LogicalType::Dict {
            key_bits: 16,
            value_type: Box::new(LogicalType::Int64),
        },
        ColumnData::Dictionary {
            keys: DictKeys::U32(vec![0]),
            values: Arc::new(ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![1]),
            )),
        },
    );
    assert!(
        export_batch(
            &[String::from("bad")],
            OwnedBatch::dense(vec![bad_dict], 1, 0)
        )
        .is_err()
    );

    // 3. Zero-copy `import_batch_consuming` via `BufferBacking::from_foreign` preserves pointer
    // identity and defers `ArrowArray::release` until the imported batch drops!
    let long_s = "zero-copy-arrow-foreign-buffer-payload-over-12-bytes";
    let sv_col =
        ColumnVector::try_from_scalars(LogicalType::Utf8, &[ScalarValue::Utf8(long_s.into())])
            .unwrap();
    let (mut zs, mut za) =
        export_batch(&[String::from("s")], OwnedBatch::dense(vec![sv_col], 1, 0)).unwrap();
    // SAFETY: Inspect exported variadic buffer pointer before consuming import.
    let orig_buf_ptr = unsafe {
        let child = *za.children;
        (*(*child).buffers.add(2)).cast::<u8>()
    };
    // SAFETY: Valid mutable pointers to `zs` and `za`.
    let (_, z_imp) = unsafe { import_batch_consuming(&mut zs, &mut za) }.unwrap();
    assert!(zs.release.is_none());
    assert!(za.release.is_none());
    if let ColumnData::StringView { buffers, .. } = &z_imp.columns[0].data {
        assert_eq!(buffers.as_slice()[0].as_slice().as_ptr(), orig_buf_ptr);
    } else {
        panic!("expected StringView");
    }
    assert_eq!(
        z_imp.columns[0].slice_row_typed_scalar(0),
        ScalarValue::Utf8(long_s.into())
    );
    drop(z_imp);

    // 4. Selection-filtered outlier batch succeeds via `ensure_no_outliers()`.
    let mut sel_outlier = OwnedBatch::dense(
        vec![ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![10, 20, 30]),
        )],
        3,
        0,
    );
    sel_outlier.mark_outlier(1);
    sel_outlier.apply_selection(vec![0, 2]);
    let mut arr_ok = export_batch_array(sel_outlier).unwrap();
    assert_eq!(arr_ok.length, 2);
    arr_ok.release_in_place();

    // 5. Producer-thread panic in `ArrowArrayStream` surfaces as error (never clean EOS!).
    let mut panic_stream = stream_from_sink_producer(
        vec![String::from("x")],
        vec![LogicalType::Int64],
        move |_sink, _cancel| -> Result<(), String> {
            panic!("boom inside stream producer");
        },
    )
    .unwrap();
    // SAFETY: Valid `ArrowArrayStream`.
    unsafe {
        let mut arr = ArrowArray::empty();
        let rc = panic_stream.get_next.unwrap()(&mut panic_stream, &mut arr);
        assert_ne!(rc, 0);
        assert!(arr.release.is_none());
        let msg = CStr::from_ptr(panic_stream.get_last_error.unwrap()(&mut panic_stream))
            .to_str()
            .unwrap();
        assert!(msg.contains("boom inside stream producer"), "got: {msg}");
        panic_stream.release_in_place();
    }

    // 6. Empty stream with known column names pads types to `Null` instead of failing `EINVAL`.
    let mut empty_named = stream_from_batches(
        vec![String::from("a"), String::from("b")],
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    // SAFETY: Valid `ArrowArrayStream`.
    unsafe {
        let mut sch = ArrowSchema::empty();
        assert_eq!(
            empty_named.get_schema.unwrap()(&mut empty_named, &mut sch),
            0
        );
        assert_eq!(sch.n_children, 2);
        sch.release_in_place();
        empty_named.release_in_place();
    }

    // 7. Adversarial Arrow import guards:
    // 7a. Invalid `null_count` (`< -1`, `> length`, `> 0` with NULL validity buffer).
    let (mut ns, mut na) = export_batch(
        &[String::from("x")],
        OwnedBatch::dense(
            vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![1, 2]),
            )],
            2,
            0,
        ),
    )
    .unwrap();
    // SAFETY: Temporarily mutate child `null_count` for validation checks, then restore before release.
    unsafe {
        let ch = *na.children;
        (*ch).null_count = -2;
        assert!(import_batch(&ns, &na).is_err());
        (*ch).null_count = 3;
        assert!(import_batch(&ns, &na).is_err());
        (*ch).null_count = 1; // buffers[0] is NULL -> MUST fail!
        assert!(import_batch(&ns, &na).is_err());
        (*ch).null_count = 0;
    }
    ns.release_in_place();
    na.release_in_place();

    // 7b. 0-length `+l` List with `buffers[1] == NULL` succeeds without reading OOB!
    let mut item_s =
        export_field_schema_with_tz("item", &LogicalType::Int64, true, &exp_tz).unwrap();
    let mut item_ptr: *mut ArrowSchema = &mut item_s;
    let list_schema = ArrowSchema {
        format: c"+l".as_ptr(),
        name: c"xs".as_ptr(),
        metadata: ptr::null(),
        flags: 0,
        n_children: 1,
        children: &mut item_ptr,
        dictionary: ptr::null_mut(),
        release: None,
        private_data: ptr::null_mut(),
    };
    let mut item_bufs: [*const std::ffi::c_void; 2] = [ptr::null(), ptr::null()];
    let mut item_arr = ArrowArray {
        length: 0,
        null_count: 0,
        offset: 0,
        n_buffers: 2,
        n_children: 0,
        buffers: item_bufs.as_mut_ptr(),
        children: ptr::null_mut(),
        dictionary: ptr::null_mut(),
        release: None,
        private_data: ptr::null_mut(),
    };
    let mut item_arr_ptr: *mut ArrowArray = &mut item_arr;
    let mut list_bufs: [*const std::ffi::c_void; 2] = [ptr::null(), ptr::null()];
    let list_arr = ArrowArray {
        length: 0,
        null_count: 0,
        offset: 0,
        n_buffers: 2,
        n_children: 1,
        buffers: list_bufs.as_mut_ptr(),
        children: &mut item_arr_ptr,
        dictionary: ptr::null_mut(),
        release: None,
        private_data: ptr::null_mut(),
    };
    // SAFETY: Stack-constructed valid 0-length Arrow List schema + array.
    let imported_list = unsafe { import_column(&list_schema, &list_arr) }.unwrap();
    assert_eq!(imported_list.len(), 0);
    item_s.release_in_place();

    // 7c. Forged outline StringView prefix mismatch is rejected!
    let payload = b"actual_payload_bytes_over_12";
    let mut bad_view = [0u8; 16];
    bad_view[0..4].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    bad_view[4..8].copy_from_slice(b"FAKE"); // Mismatched 4-byte prefix!
    bad_view[8..12].copy_from_slice(&0i32.to_le_bytes());
    bad_view[12..16].copy_from_slice(&0i32.to_le_bytes());
    let sizes = [payload.len() as i64];
    let mut vbufs: [*const std::ffi::c_void; 4] = [
        ptr::null(),
        bad_view.as_ptr().cast(),
        payload.as_ptr().cast(),
        sizes.as_ptr().cast(),
    ];
    let v_schema = ArrowSchema {
        format: c"vu".as_ptr(),
        name: c"s".as_ptr(),
        metadata: ptr::null(),
        flags: 0,
        n_children: 0,
        children: ptr::null_mut(),
        dictionary: ptr::null_mut(),
        release: None,
        private_data: ptr::null_mut(),
    };
    let v_arr = ArrowArray {
        length: 1,
        null_count: 0,
        offset: 0,
        n_buffers: 4,
        n_children: 0,
        buffers: vbufs.as_mut_ptr(),
        children: ptr::null_mut(),
        dictionary: ptr::null_mut(),
        release: None,
        private_data: ptr::null_mut(),
    };
    // SAFETY: Valid stack-constructed Arrow Utf8View with forged prefix.
    assert!(unsafe { import_column(&v_schema, &v_arr) }.is_err());

    // 7d. Reversed `arrow.parquet.variant` children (`value` before `metadata`) import by name!
    let vcol = ColumnVector::new(
        LogicalType::Variant,
        ColumnData::Variant(Box::new(VariantColumn::from_meta_parts(
            VariantMeta::from_shared(vec![0x01, 0x00, 0x00]),
            vec![StringView::new_inline(&[0x04])],
            BufferBackingList::Empty,
        ))),
    );
    let (mut vs, mut va) =
        export_batch(&[String::from("v")], OwnedBatch::dense(vec![vcol], 1, 0)).unwrap();
    // SAFETY: Swap child pointers [0] and [1] on both schema and array, import, then swap back.
    unsafe {
        let v_sc = *vs.children;
        let v_ar = *va.children;
        std::ptr::swap((*v_sc).children, (*v_sc).children.add(1));
        std::ptr::swap((*v_ar).children, (*v_ar).children.add(1));
        let (_, rev_imp) = import_batch(&vs, &va).unwrap();
        assert_eq!(
            rev_imp.columns[0].slice_row_typed_scalar(0),
            ScalarValue::Bool(true)
        );
        std::ptr::swap((*v_sc).children, (*v_sc).children.add(1));
        std::ptr::swap((*v_ar).children, (*v_ar).children.add(1));
    }
    vs.release_in_place();
    va.release_in_place();

    // 7e. Recursion depth limit (`MAX_ARROW_DEPTH`) rejects deeply nested schemas cleanly.
    let mut ty = LogicalType::Int64;
    for _ in 0..=MAX_ARROW_DEPTH {
        ty = LogicalType::List(Box::new(ty));
    }
    let mut deep_s = export_field_schema_with_tz("deep", &ty, true, &exp_tz).unwrap();
    let mut deep_nodes: Vec<ArrowArray> = (0..=MAX_ARROW_DEPTH + 1)
        .map(|_| ArrowArray {
            length: 0,
            null_count: 0,
            offset: 0,
            n_buffers: 2,
            n_children: 1,
            buffers: list_bufs.as_mut_ptr(),
            children: ptr::null_mut(),
            dictionary: ptr::null_mut(),
            release: None,
            private_data: ptr::null_mut(),
        })
        .collect();
    let mut child_ptrs: Vec<*mut ArrowArray> = vec![ptr::null_mut(); deep_nodes.len()];
    let last_idx = deep_nodes.len() - 1;
    deep_nodes[last_idx].n_children = 0;
    let nodes_base = deep_nodes.as_mut_ptr();
    let ptrs_base = child_ptrs.as_mut_ptr();
    // SAFETY: Use raw pointer indexing into `deep_nodes` and `child_ptrs` so no loop iteration
    // creates an overlapping `&mut Vec` that would invalidate pointers stored in earlier iterations.
    unsafe {
        for i in 0..last_idx {
            ptrs_base.add(i).write(nodes_base.add(i + 1));
            (*nodes_base.add(i)).children = ptrs_base.add(i);
        }
        assert!(import_column(&deep_s, &*nodes_base).is_err());
    }
    deep_s.release_in_place();

    // 8. `stury_edit_insert` numeric-segment key-fallback retry into `{"0": {}}` via `"/0"`.
    let num_obj = br#"{"0": {}}"#;
    let mut ed: *mut SturyEdit = ptr::null_mut();
    // SAFETY: Valid pointers to stack locals / slices.
    unsafe {
        assert_eq!(
            stury_edit_open(num_obj.as_ptr(), num_obj.len(), STURY_FORMAT_JSON, &mut ed),
            STURY_OK
        );
        assert_eq!(
            stury_edit_insert(
                ed,
                c"/0".as_ptr(),
                2,
                c"k".as_ptr(),
                1,
                -1,
                b"42".as_ptr(),
                2
            ),
            STURY_OK,
            "insert err: {}",
            last_err_str()
        );
        let mut out = SturyBytes::empty();
        assert_eq!(
            stury_edit_commit(ed, STURY_FORMAT_UNKNOWN, 0, &mut out),
            STURY_OK
        );
        let s = String::from_utf8(take_bytes(out)).unwrap();
        assert!(s.contains("\"k\": 42") || s.contains("\"k\":42"), "{s}");
        stury_edit_free(ed);
    }

    // 9. `OwnedTape::parse` preserves CBOR `Bytes` natively without lossy JSON roundtrip!
    // CBOR byte string (major 2, len 3): 0x43, 0xDE, 0xAD, 0xBE
    let cbor_bytes = [0x43u8, 0xDE, 0xAD, 0xBE];
    let mut cdoc: *mut SturyDoc = ptr::null_mut();
    // SAFETY: Valid pointers to stack locals / slices.
    unsafe {
        assert_eq!(
            stury_doc_parse(
                cbor_bytes.as_ptr(),
                cbor_bytes.len(),
                STURY_FORMAT_CBOR,
                &mut cdoc
            ),
            STURY_OK,
            "cbor parse err: {}",
            last_err_str()
        );
        let mut croot: *mut StuCursorV1 = ptr::null_mut();
        assert_eq!(stury_cursor_root(cdoc, &mut croot), STURY_OK);
        assert_eq!(stury_cursor_kind(croot), STURY_KIND_BYTES);
        let mut ptr_out: *const c_char = ptr::null();
        let mut len_out = 0usize;
        assert_eq!(
            stury_cursor_str(croot, &mut ptr_out, &mut len_out),
            STURY_OK
        );
        assert_eq!(
            std::slice::from_raw_parts(ptr_out.cast::<u8>(), len_out),
            &[0xDE, 0xAD, 0xBE]
        );
        stury_cursor_free(croot);
        stury_doc_free(cdoc);
    }
}
