/*
 * Real C99 consumer smoke test for `stury.h`.
 * Compiled with: cc -std=c99 -Wall -Wextra -Werror -pedantic
 */

#include "stury.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s (last_err=%s)\n",                \
                    __FILE__, __LINE__, #cond, stury_last_error());          \
            return 1;                                                        \
        }                                                                    \
    } while (0)

static bool bytes_contains(stury_bytes_t buf, const char *needle) {
    size_t nlen = strlen(needle);
    if (buf.ptr == NULL || nlen == 0 || nlen > buf.len) {
        return false;
    }
    for (size_t i = 0; i + nlen <= buf.len; ++i) {
        if (memcmp(buf.ptr + i, needle, nlen) == 0) {
            return true;
        }
    }
    return false;
}

static int test_discovery_and_ops(void) {
    const char *ver = stury_version();
    CHECK(ver != NULL && strcmp(ver, STURY_VERSION_STRING) == 0);
    CHECK(stury_abi_version() == STURY_ABI_VERSION);

    const char *json = "{\"name\":\"stury\",\"vals\":[10,20,30],\"ok\":true,\"ratio\":2.5}";
    size_t json_len = strlen(json);

    CHECK(stury_sniff((const uint8_t *)json, json_len) == STURY_FORMAT_JSON);
    CHECK(stury_format_from_name("parquet", 7) == STURY_FORMAT_PARQUET);
    CHECK(stury_validate((const uint8_t *)json, json_len, STURY_FORMAT_JSON) == STURY_OK);

    stury_bytes_t toml = {NULL, 0, 0};
    CHECK(stury_convert((const uint8_t *)json, json_len,
                        STURY_FORMAT_JSON, STURY_FORMAT_TOML, 0, &toml) == STURY_OK);
    CHECK(toml.ptr != NULL && toml.len > 0);
    stury_bytes_free(toml);

    const char *json2 = "{\"name\":\"stury\",\"vals\":[10,20,99],\"ok\":true,\"ratio\":2.5}";
    stury_bytes_t patch = {NULL, 0, 0};
    CHECK(stury_diff((const uint8_t *)json, json_len, STURY_FORMAT_JSON,
                     (const uint8_t *)json2, strlen(json2), STURY_FORMAT_JSON,
                     &patch) == STURY_OK);
    CHECK(bytes_contains(patch, "replace"));
    stury_bytes_free(patch);

    /* Document + StuCursorV1 traversal */
    stury_doc_t *doc = NULL;
    CHECK(stury_doc_parse((const uint8_t *)json, json_len, STURY_FORMAT_JSON, &doc) == STURY_OK);
    CHECK(doc != NULL);

    StuCursorV1 *root = NULL;
    CHECK(stury_cursor_root(doc, &root) == STURY_OK);
    CHECK(stury_cursor_kind(root) == STURY_KIND_OBJECT);

    StuCursorV1 *name_cur = NULL;
    CHECK(stury_cursor_field(root, "name", 4, &name_cur) == STURY_OK);
    const char *sp = NULL;
    size_t sl = 0;
    CHECK(stury_cursor_str(name_cur, &sp, &sl) == STURY_OK);
    CHECK(sl == 5 && memcmp(sp, "stury", 5) == 0);
    stury_cursor_free(name_cur);

    StuCursorV1 *arr_cur = NULL;
    CHECK(stury_cursor_field(root, "vals", 4, &arr_cur) == STURY_OK);
    size_t arr_len = 0;
    CHECK(stury_cursor_len(arr_cur, &arr_len) == STURY_OK);
    CHECK(arr_len == 3);

    StuCursorV1 *el = NULL;
    CHECK(stury_cursor_child_at(arr_cur, 0, &el) == STURY_OK);
    int64_t sum = 0;
    for (;;) {
        int64_t v = 0;
        bool has_next = false;
        CHECK(stury_cursor_i64(el, &v) == STURY_OK);
        sum += v;
        CHECK(stury_cursor_next(el, &has_next) == STURY_OK);
        if (!has_next) {
            break;
        }
    }
    CHECK(sum == 60);
    stury_cursor_free(el);
    stury_cursor_free(arr_cur);
    stury_cursor_free(root);
    stury_doc_free(doc);

    /* Lossless CST Edit preserving JSONC comments */
    const char *jsonc = "// header\n{\n  \"port\": 8080\n}\n";
    stury_edit_t *ed = NULL;
    CHECK(stury_edit_open((const uint8_t *)jsonc, strlen(jsonc), STURY_FORMAT_JSONC, &ed) == STURY_OK);
    CHECK(stury_edit_set(ed, "/port", 5, (const uint8_t *)"9090", 4) == STURY_OK);
    CHECK(stury_edit_insert(ed, "", 0, "tls", 3, -1, (const uint8_t *)"true", 4) == STURY_OK);
    stury_bytes_t edited = {NULL, 0, 0};
    CHECK(stury_edit_commit(ed, STURY_FORMAT_UNKNOWN, 0, &edited) == STURY_OK);
    CHECK(edited.ptr != NULL && edited.len > 0);
    CHECK(bytes_contains(edited, "// header"));
    CHECK(bytes_contains(edited, "9090"));
    CHECK(bytes_contains(edited, "\"tls\": true"));
    stury_bytes_free(edited);
    stury_edit_free(ed);

    /* Schema compile, check, and infer */
    const char *sch = "{\"type\":\"object\",\"required\":[\"port\"],\"properties\":{\"port\":{\"type\":\"integer\"}}}";
    stury_schema_t *compiled = NULL;
    CHECK(stury_schema_compile((const uint8_t *)sch, strlen(sch), STURY_SCHEMA_JSON, &compiled) == STURY_OK);
    bool valid = false;
    const char *ok_inst = "{\"port\":443}";
    CHECK(stury_schema_check(compiled, (const uint8_t *)ok_inst, strlen(ok_inst),
                             STURY_FORMAT_JSON, &valid, NULL) == STURY_OK);
    CHECK(valid);
    stury_schema_free(compiled);

    stury_bytes_t inferred = {NULL, 0, 0};
    CHECK(stury_schema_infer((const uint8_t *)ok_inst, strlen(ok_inst),
                             STURY_FORMAT_JSON, &inferred) == STURY_OK);
    CHECK(inferred.ptr != NULL && inferred.len > 0);
    stury_bytes_free(inferred);

    return 0;
}

static int test_arrow_stream_and_db(const char *db_path) {
    /* Query CSV via SQL -> ArrowArrayStream */
    const char *csv = "id,label\n1,alpha\n2,beta\n3,gamma\n";
    const char *sql = "SELECT id, label FROM input WHERE id >= 2 ORDER BY id";
    struct ArrowArrayStream stream;
    memset(&stream, 0, sizeof(stream));

    CHECK(stury_query_stream((const uint8_t *)csv, strlen(csv), STURY_FORMAT_CSV,
                             STURY_LANG_SQL, sql, strlen(sql), &stream) == STURY_OK);
    CHECK(stream.get_schema != NULL && stream.get_next != NULL && stream.release != NULL);

    struct ArrowSchema schema;
    memset(&schema, 0, sizeof(schema));
    CHECK(stream.get_schema(&stream, &schema) == 0);
    CHECK(schema.n_children == 2);
    CHECK(strcmp(schema.format, "+s") == 0);
    CHECK(strcmp(schema.children[0]->format, "l") == 0);
    CHECK(strcmp(schema.children[1]->format, "vu") == 0);

    int64_t total_rows = 0;
    int64_t id_sum = 0;
    for (;;) {
        struct ArrowArray batch;
        memset(&batch, 0, sizeof(batch));
        CHECK(stream.get_next(&stream, &batch) == 0);
        if (batch.release == NULL) {
            break;
        }
        CHECK(batch.n_children == 2);
        const int64_t *ids = (const int64_t *)batch.children[0]->buffers[1];
        for (int64_t i = 0; i < batch.length; ++i) {
            id_sum += ids[i];
        }
        total_rows += batch.length;
        stury_arrow_array_release(&batch);
        CHECK(batch.release == NULL);
    }
    CHECK(total_rows == 2);
    CHECK(id_sum == 5);
    stury_arrow_schema_release(&schema);
    stury_arrow_stream_release(&stream);
    CHECK(stream.release == NULL);

    /* `.dbsty/` end-to-end: open, Busy check, put, commit, read, SQL ArrowArrayStream, close */
    stury_db_t *db = NULL;
    CHECK(stury_db_open(db_path, strlen(db_path), STURY_DB_CREATE, &db) == STURY_OK);

    stury_db_write_t *w1 = NULL;
    CHECK(stury_db_begin_write(db, &w1) == STURY_OK);

    stury_db_write_t *w_busy = NULL;
    CHECK(stury_db_try_begin_write(db, &w_busy) == STURY_ERR_BUSY);
    CHECK(w_busy == NULL);

    const char *cols = "[{\"name\":\"id\",\"type\":\"int64\",\"pk\":true},{\"name\":\"val\",\"type\":\"utf8\"}]";
    CHECK(stury_db_write_create_table(w1, "items", 5, (const uint8_t *)cols, strlen(cols)) == STURY_OK);

    const char *row1 = "{\"id\":10,\"val\":\"ten\"}";
    const char *row2 = "{\"id\":20,\"val\":\"twenty\"}";
    CHECK(stury_db_write_put(w1, "items", 5, (const uint8_t *)row1, strlen(row1)) == STURY_OK);
    CHECK(stury_db_write_put(w1, "items", 5, (const uint8_t *)row2, strlen(row2)) == STURY_OK);

    uint64_t cseq = 0;
    CHECK(stury_db_write_commit(w1, &cseq) == STURY_OK);
    CHECK(cseq >= 1);

    stury_db_read_t *rtx = NULL;
    CHECK(stury_db_begin_read(db, &rtx) == STURY_OK);
    bool found = false;
    stury_bytes_t got = {NULL, 0, 0};
    CHECK(stury_db_read_get(rtx, "items", 5, (const uint8_t *)"10", 2, &found, &got) == STURY_OK);
    CHECK(found && got.ptr != NULL && got.len > 0);
    stury_bytes_free(got);
    stury_db_read_free(rtx);

    const char *db_sql = "SELECT id FROM items ORDER BY id";
    struct ArrowArrayStream db_stream;
    memset(&db_stream, 0, sizeof(db_stream));
    CHECK(stury_db_query_stream(db, db_sql, strlen(db_sql), &db_stream) == STURY_OK);
    int64_t db_sum = 0;
    for (;;) {
        struct ArrowArray b;
        memset(&b, 0, sizeof(b));
        CHECK(db_stream.get_next(&db_stream, &b) == 0);
        if (b.release == NULL) {
            break;
        }
        const int64_t *ids = (const int64_t *)b.children[0]->buffers[1];
        for (int64_t i = 0; i < b.length; ++i) {
            db_sum += ids[i];
        }
        stury_arrow_array_release(&b);
    }
    CHECK(db_sum == 30);
    stury_arrow_stream_release(&db_stream);

    CHECK(stury_db_close(db) == STURY_OK);
    return 0;
}

int main(int argc, char **argv) {
    const char *db_path = (argc > 1 && argv[1] != NULL) ? argv[1] : "/tmp/stury_c_smoke_db";
    if (test_discovery_and_ops() != 0) {
        return 1;
    }
    if (test_arrow_stream_and_db(db_path) != 0) {
        return 1;
    }
    printf("stury C99 smoke test passed!\n");
    return 0;
}
