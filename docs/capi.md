# C99/C11 API Reference (`stury.h`)

`libstury_c` exposes a versioned, zero-global-state C99/C11 ABI (`STURY_ABI_VERSION == 1`, **52 exported symbols**) and zero-copy **Apache Arrow C Data** and **C Stream** interfaces declared in [`bindings/c/include/stury.h`](../bindings/c/include/stury.h).

## Safety, Ownership & Threading Contract

- **Zero global mutable state:** Error detail strings (`stury_last_error`) are stored per calling thread (thread-local).
- **`ffi_guard!` panic & poison contract:** Every `extern "C"` entrypoint wraps Rust execution in `ffi_guard!` (`std::panic::catch_unwind`). A Rust panic never unwinds across C FFI:
  - Fallible functions return `STURY_ERR_PANIC` (`17`) and record the panic message in `stury_last_error()`.
  - Mutable handles (`stury_doc_t`, `StuCursorV1`, `stury_edit_t`, `stury_db_t`, `stury_db_read_t`, `stury_db_write_t`) carry an atomic poison flag. If a panic occurs while operating on a handle, it is poisoned; subsequent calls fail immediately with `STURY_ERR_POISONED` (`16`) so torn state can never be observed. Poisoned handles may only be freed.
- **Owned byte buffers (`stury_bytes_t`):** Every `stury_bytes_t` populated by a `stury_*` call must be released exactly once via `stury_bytes_free`. Zeroed / `NULL` buffers are safe to free.
- **Thread safety:**
  - Immutable handles (`stury_doc_t`, `stury_schema_t`, `stury_db_t`) are thread-safe and may be shared concurrently across threads.
  - Mutable handles (`StuCursorV1`, `stury_edit_t`, `stury_db_read_t`, `stury_db_write_t`) require serialized access per handle.
- **Write-transaction consumption:** `stury_db_write_commit` and `stury_db_write_abort` both consume and free the `stury_db_write_t *` handle. Never call either more than once on the same handle.
- **Borrowed cursor strings:** Pointers returned by `stury_cursor_str` remain valid until the next mutating call on that cursor (`stury_cursor_str`, `stury_cursor_next`) or `stury_cursor_free`.

## Building & Linking

Build the shared (`cdylib`) and static (`staticlib`) libraries from the checkout:

```sh
cargo build --manifest-path bindings/c/Cargo.toml --release
```

Compile and link a strict C99 consumer against the shared library (macOS / Linux):

```sh
# macOS
cc -std=c99 -Wall -Wextra -Werror -pedantic \
   -Ibindings/c/include app.c \
   -Lbindings/c/target/release -lstury_c \
   -Wl,-rpath,"$(pwd)/bindings/c/target/release" \
   -o app

# Linux
cc -std=c99 -Wall -Wextra -Werror -pedantic \
   -Ibindings/c/include app.c \
   -Lbindings/c/target/release -lstury_c \
   -Wl,-rpath,"$(pwd)/bindings/c/target/release" \
   -lpthread -ldl -lm \
   -o app
```

For static linking, define `-DSTURY_STATIC` when compiling C sources and link `libstury_c.a` (or `stury_c.lib` on Windows) plus platform system libraries. On Windows DLL builds, `bindings/c/stury.def` exports all 52 symbols.

## Types, Constants & Enumerations

### ABI Version & Visibility

- `#define STURY_ABI_VERSION 1u`
- `STURY_API`: expands to `__declspec(dllexport)` / `__declspec(dllimport)` on Windows, `__attribute__((visibility("default")))` on GCC/Clang, or empty under `STURY_STATIC`.

### Error Codes (`stury_err_t`, `int32_t`)

| Constant | Value | Meaning |
| --- | ---: | --- |
| `STURY_OK` | `0` | Operation succeeded |
| `STURY_ERR_INVALID_ARG` | `1` | `NULL` pointer, unknown enum, invalid UTF-8, or overflow |
| `STURY_ERR_SYNTAX` | `2` | Input syntax or structural parse error |
| `STURY_ERR_UNSUPPORTED` | `3` | Unsupported format, feature, or operation |
| `STURY_ERR_TYPE_MISMATCH` | `4` | Type mismatch, dropped facts under refuse policy, or unspellable value |
| `STURY_ERR_LIMIT` | `5` | Depth, node, step, or memory limit exceeded |
| `STURY_ERR_IO` | `6` | Underlying I/O error or poisoned durability barrier |
| `STURY_ERR_CANCELLED` | `7` | Operation cancelled cooperatively |
| `STURY_ERR_DIFF` | `8` | Semantic diff or patch failure |
| `STURY_ERR_EDIT` | `9` | Lossless CST edit failure |
| `STURY_ERR_QUERY` | `10` | Query compilation or execution failure |
| `STURY_ERR_STORAGE` | `11` | `.dbsty/` storage, lock, catalog, or transaction conflict |
| `STURY_ERR_BUSY` | `12` | Another `.dbsty/` write transaction is already active (`stury_db_try_begin_write`) |
| `STURY_ERR_SCHEMA` | `13` | Schema compilation or reference resolution error |
| `STURY_ERR_SCHEMA_INVALID` | `14` | Instance failed schema validation |
| `STURY_ERR_NOT_FOUND` | `15` | Requested key, field, child index, or row not found |
| `STURY_ERR_POISONED` | `16` | Handle was poisoned by a prior caught panic |
| `STURY_ERR_PANIC` | `17` | Internal Rust panic caught cleanly at the FFI boundary |

### Format Identifiers (`stury_format_t`, `uint32_t`)

`STURY_FORMAT_JSON` (`0`), `STURY_FORMAT_JSONC` (`1`), `STURY_FORMAT_JSON5` (`2`), `STURY_FORMAT_YAML` (`3`), `STURY_FORMAT_XML` (`4`), `STURY_FORMAT_NDJSON` (`5`), `STURY_FORMAT_RFC7464` (`6`), `STURY_FORMAT_CSV` (`7`), `STURY_FORMAT_TSV` (`8`), `STURY_FORMAT_PARQUET` (`9`), `STURY_FORMAT_TOML` (`10`), `STURY_FORMAT_HTML` (`11`), `STURY_FORMAT_CBOR` (`12`), `STURY_FORMAT_MSGPACK` (`13`), `STURY_FORMAT_INI` (`14`), `STURY_FORMAT_DOTENV` (`15`), `STURY_FORMAT_HCL` (`16`), `STURY_FORMAT_PROPERTIES` (`17`), `STURY_FORMAT_LUA` (`18`), `STURY_FORMAT_XLSX` (`19`), `STURY_FORMAT_ODS` (`20`), `STURY_FORMAT_ARROW_IPC` (`21`), `STURY_FORMAT_STY` (`22`), `STURY_FORMAT_UNKNOWN` (`255`, triggers sniffing where accepted).

### Node Kinds (`stury_node_kind_t`, `uint32_t`)

`STURY_KIND_INVALID` (`0`), `STURY_KIND_NULL` (`1`), `STURY_KIND_BOOL` (`2`), `STURY_KIND_INT` (`3`), `STURY_KIND_UINT` (`4`), `STURY_KIND_FLOAT` (`5`), `STURY_KIND_STRING` (`6`), `STURY_KIND_BYTES` (`7`), `STURY_KIND_ARRAY` (`8`), `STURY_KIND_OBJECT` (`9`), `STURY_KIND_ELEMENT` (`10`), `STURY_KIND_TEXT` (`11`), `STURY_KIND_DOCUMENT` (`12`).

### Query Languages (`stury_lang_t`, `uint32_t`)

`STURY_LANG_SQ` (`0`), `STURY_LANG_JQ` (`1`), `STURY_LANG_SQL` (`2`), `STURY_LANG_JSONPATH` (`3`), `STURY_LANG_XPATH` (`4`), `STURY_LANG_CSS` (`5`), `STURY_LANG_PEG` (`6`).

### Option Flag Bitmasks

- **Write flags (`stury_convert`, `stury_arrow_to_format`):** `STURY_WRITE_COMPACT` (`1 << 0`), `STURY_WRITE_SORT_KEYS` (`1 << 1`), `STURY_WRITE_ASCII` (`1 << 2`), `STURY_WRITE_TAB` (`1 << 3`), `STURY_WRITE_REFUSE_FACTS` (`1 << 4`).
- **Edit commit flags (`stury_edit_commit`):** `STURY_EDIT_REFLOW` (`1 << 0`), `STURY_EDIT_ANCHORS` (`1 << 1`), `STURY_EDIT_VERIFY` (`1 << 2`).
- **Schema dialects (`stury_schema_dialect_t`):** `STURY_SCHEMA_JSON` (`0`), `STURY_SCHEMA_DDL` (`1`), `STURY_SCHEMA_XSD` (`2`).
- **Database open flags (`stury_db_open`):** `STURY_DB_CREATE` (`1 << 0`), `STURY_DB_READ_ONLY` (`1 << 1`).

### Opaque Handles & Owned Buffer

- `stury_bytes_t`: `{ uint8_t *ptr; size_t len; size_t cap; }`
- `stury_doc_t`, `StuCursorV1` (alias `stury_cursor_t`), `stury_edit_t`, `stury_schema_t`, `stury_db_t`, `stury_db_read_t`, `stury_db_write_t`.

---

## Exported Function Reference (All 52 Symbols)

### 1. Version, Error Detail & Buffer Management (5 symbols)

| Symbol | Signature & Contract |
| --- | --- |
| `stury_version` | `const char *stury_version(void)` — Returns the static NUL-terminated library version string. |
| `stury_abi_version` | `uint32_t stury_abi_version(void)` — Returns `STURY_ABI_VERSION` (`1`). |
| `stury_last_error` | `const char *stury_last_error(void)` — Returns the calling thread's last error detail (NUL-terminated, never `NULL`; `""` when clear). |
| `stury_last_error_clear` | `void stury_last_error_clear(void)` — Clears the calling thread's recorded error detail. |
| `stury_bytes_free` | `void stury_bytes_free(stury_bytes_t buf)` — Releases an owned byte buffer returned by a `stury_*` call. Safe on zeroed/`NULL` buffers. |

### 2. Format Discovery (2 symbols)

| Symbol | Signature & Contract |
| --- | --- |
| `stury_sniff` | `stury_format_t stury_sniff(const uint8_t *data, size_t len)` — Non-destructively detects format from `data[..len]`, returning `STURY_FORMAT_UNKNOWN` if unrecognized. |
| `stury_format_from_name` | `stury_format_t stury_format_from_name(const char *name, size_t len)` — Resolves a case-insensitive format name or alias (e.g. `"parquet"`, `"jsonl"`, `"arrow"`) into `stury_format_t`. |

### 3. Apache Arrow C Data & C Stream Helpers (3 symbols)

`stury.h` defines `struct ArrowSchema`, `struct ArrowArray`, and `struct ArrowArrayStream` guarded by `ARROW_C_DATA_INTERFACE` and `ARROW_C_STREAM_INTERFACE` so it composes cleanly when `<arrow/c/abi.h>` is also included.

| Symbol | Signature & Contract |
| --- | --- |
| `stury_arrow_schema_release` | `void stury_arrow_schema_release(struct ArrowSchema *schema)` — Null-safe helper invoking `schema->release(schema)` and setting `schema->release = NULL`. |
| `stury_arrow_array_release` | `void stury_arrow_array_release(struct ArrowArray *array)` — Null-safe helper invoking `array->release(array)` and setting `array->release = NULL`. |
| `stury_arrow_stream_release` | `void stury_arrow_stream_release(struct ArrowArrayStream *stream)` — Null-safe helper invoking `stream->release(stream)` and setting `stream->release = NULL`. |

### 4. Document & Versioned Opaque Cursor (`StuCursorV1`, 13 symbols)

| Symbol | Signature & Contract |
| --- | --- |
| `stury_doc_parse` | `stury_err_t stury_doc_parse(const uint8_t *data, size_t len, stury_format_t fmt, stury_doc_t **out_doc)` — Parses `data[..len]` in `fmt` (or sniffs if `STURY_FORMAT_UNKNOWN`) into an immutable `stury_doc_t`. |
| `stury_doc_free` | `void stury_doc_free(stury_doc_t *doc)` — Frees a parsed document handle (`NULL`-safe). |
| `stury_cursor_root` | `stury_err_t stury_cursor_root(const stury_doc_t *doc, StuCursorV1 **out_cursor)` — Creates a versioned cursor positioned at the document root. |
| `stury_cursor_kind` | `stury_node_kind_t stury_cursor_kind(const StuCursorV1 *cur)` — Returns the `stury_node_kind_t` at the cursor's current node (`STURY_KIND_INVALID` on `NULL`/poisoned). |
| `stury_cursor_bool` | `stury_err_t stury_cursor_bool(const StuCursorV1 *cur, bool *out)` — Reads a boolean scalar; returns `STURY_ERR_TYPE_MISMATCH` otherwise. |
| `stury_cursor_i64` | `stury_err_t stury_cursor_i64(const StuCursorV1 *cur, int64_t *out)` — Reads a signed 64-bit integer scalar. |
| `stury_cursor_f64` | `stury_err_t stury_cursor_f64(const StuCursorV1 *cur, double *out)` — Reads a floating-point scalar (or widens integer scalars to `double`). |
| `stury_cursor_str` | `stury_err_t stury_cursor_str(StuCursorV1 *cur, const char **out_ptr, size_t *out_len)` — Returns a borrowed UTF-8 slice (decoded/unescaped into cursor scratch if needed) for string/text nodes. |
| `stury_cursor_len` | `stury_err_t stury_cursor_len(const StuCursorV1 *cur, size_t *out_len)` — Returns element count for arrays/objects/elements/documents, or byte length for strings/bytes. |
| `stury_cursor_child_at` | `stury_err_t stury_cursor_child_at(const StuCursorV1 *cur, size_t index, StuCursorV1 **out_child)` — Opens a new cursor on child `index` (0-based); returns `STURY_ERR_NOT_FOUND` if out of bounds. |
| `stury_cursor_field` | `stury_err_t stury_cursor_field(const StuCursorV1 *cur, const char *key, size_t key_len, StuCursorV1 **out_val)` — Looks up object field `key[..key_len]`; returns `STURY_ERR_NOT_FOUND` if absent. |
| `stury_cursor_next` | `stury_err_t stury_cursor_next(StuCursorV1 *cur, bool *out_has_next)` — Advances `cur` to its next sibling in-place; sets `*out_has_next = false` at container end. |
| `stury_cursor_free` | `void stury_cursor_free(StuCursorV1 *cur)` — Frees a cursor handle (`NULL`-safe). |

### 5. Core Multi-Format Operations & Arrow Serialization (6 symbols)

| Symbol | Signature & Contract |
| --- | --- |
| `stury_validate` | `stury_err_t stury_validate(const uint8_t *data, size_t len, stury_format_t fmt)` — Validates `data[..len]` in `fmt` (or sniffs if `STURY_FORMAT_UNKNOWN`). |
| `stury_convert` | `stury_err_t stury_convert(const uint8_t *data, size_t len, stury_format_t from_fmt, stury_format_t to_fmt, uint32_t flags, stury_bytes_t *out)` — Converts between any supported source and target formats using `STURY_WRITE_*` flags. |
| `stury_diff` | `stury_err_t stury_diff(const uint8_t *old_data, size_t old_len, stury_format_t old_fmt, const uint8_t *new_data, size_t new_len, stury_format_t new_fmt, stury_bytes_t *out_patch_json)` — Computes a cross-format semantic diff serialized as RFC 6902 JSON Patch. |
| `stury_query` | `stury_err_t stury_query(const uint8_t *data, size_t len, stury_format_t fmt, stury_lang_t lang, const char *expr, size_t expr_len, stury_bytes_t *out_json)` — Executes a query in any of the 7 languages (`STURY_LANG_*`) and serializes results as JSON bytes. |
| `stury_query_stream` | `stury_err_t stury_query_stream(const uint8_t *data, size_t len, stury_format_t fmt, stury_lang_t lang, const char *expr, size_t expr_len, struct ArrowArrayStream *out_stream)` — Executes a query and exports batches zero-copy through Apache Arrow `ArrowArrayStream`. |
| `stury_arrow_to_format` | `stury_err_t stury_arrow_to_format(const struct ArrowSchema *schema, const struct ArrowArray *array, stury_format_t to_fmt, uint32_t flags, stury_bytes_t *out)` — Imports a caller-owned `ArrowSchema` + `ArrowArray` struct batch (does not consume caller's release callbacks) and serializes it into `to_fmt` (e.g. Parquet, CSV, NDJSON, Arrow IPC, `.sty`, JSON). |

### 6. Lossless CST Editing (6 symbols)

| Symbol | Signature & Contract |
| --- | --- |
| `stury_edit_open` | `stury_err_t stury_edit_open(const uint8_t *data, size_t len, stury_format_t fmt, stury_edit_t **out_edit)` — Opens a lossless CST edit session preserving comments, formatting, and encoding. |
| `stury_edit_set` | `stury_err_t stury_edit_set(stury_edit_t *edit, const char *pointer, size_t pointer_len, const uint8_t *json_val, size_t json_val_len)` — Sets the value at RFC 6901 JSON Pointer `pointer` to the parsed JSON value `json_val`. |
| `stury_edit_delete` | `stury_err_t stury_edit_delete(stury_edit_t *edit, const char *pointer, size_t pointer_len)` — Deletes the member or array element at RFC 6901 JSON Pointer `pointer`. |
| `stury_edit_insert` | `stury_err_t stury_edit_insert(stury_edit_t *edit, const char *container_pointer, size_t container_pointer_len, const char *key_opt, size_t key_len, int64_t index, const uint8_t *json_val, size_t json_val_len)` — Inserts an object member (`key_opt != NULL`) or array item (`key_opt == NULL`) at 0-based `index` (`index < 0` appends at the end). |
| `stury_edit_commit` | `stury_err_t stury_edit_commit(stury_edit_t *edit, stury_format_t target_fmt, uint32_t flags, stury_bytes_t *out)` — Commits edits (`target_fmt == STURY_FORMAT_UNKNOWN` keeps the source format) with `STURY_EDIT_*` flags and returns owned output bytes. |
| `stury_edit_free` | `void stury_edit_free(stury_edit_t *edit)` — Frees an edit session (`NULL`-safe). |

### 7. Schema Engine (4 symbols)

| Symbol | Signature & Contract |
| --- | --- |
| `stury_schema_compile` | `stury_err_t stury_schema_compile(const uint8_t *src, size_t len, stury_schema_dialect_t dialect, stury_schema_t **out_schema)` — Compiles a JSON Schema (`STURY_SCHEMA_JSON`), SQL DDL (`STURY_SCHEMA_DDL`), or XSD 1.0 (`STURY_SCHEMA_XSD`) schema offline into an immutable thread-safe `stury_schema_t`. |
| `stury_schema_check` | `stury_err_t stury_schema_check(const stury_schema_t *schema, const uint8_t *data, size_t len, stury_format_t fmt, bool *out_valid, stury_bytes_t *out_errors_json_opt)` — Validates `data[..len]` against `schema`, setting `*out_valid` and optionally populating structured JSON diagnostics when `out_errors_json_opt != NULL`. |
| `stury_schema_infer` | `stury_err_t stury_schema_infer(const uint8_t *data, size_t len, stury_format_t fmt, stury_bytes_t *out_schema_json)` — Infers a canonical JSON Schema Draft 2020-12 document from `data[..len]`. |
| `stury_schema_free` | `void stury_schema_free(stury_schema_t *schema)` — Frees a compiled schema handle (`NULL`-safe). |

### 8. `.dbsty/` ACID/MVCC Directory Database (13 symbols)

| Symbol | Signature & Contract |
| --- | --- |
| `stury_db_open` | `stury_err_t stury_db_open(const char *path, size_t path_len, uint32_t flags, stury_db_t **out_db)` — Opens or creates (`STURY_DB_CREATE`, `STURY_DB_READ_ONLY`) a `.dbsty/` directory database. |
| `stury_db_close` | `stury_err_t stury_db_close(stury_db_t *db)` — Flushes a clean-shutdown superblock slot and frees `db` (`NULL`-safe). |
| `stury_db_begin_read` | `stury_err_t stury_db_begin_read(const stury_db_t *db, stury_db_read_t **out_tx)` — Opens a lock-free MVCC snapshot read transaction. |
| `stury_db_read_get` | `stury_err_t stury_db_read_get(const stury_db_read_t *tx, const char *table, size_t table_len, const uint8_t *pk_json, size_t pk_json_len, bool *out_found, stury_bytes_t *out_row_json)` — Point-reads a row by JSON-encoded primary key (scalar or array for composite PKs). |
| `stury_db_read_free` | `void stury_db_read_free(stury_db_read_t *tx)` — Releases a read transaction snapshot (`NULL`-safe). |
| `stury_db_begin_write` | `stury_err_t stury_db_begin_write(const stury_db_t *db, stury_db_write_t **out_tx)` — Acquires the exclusive single-writer transaction handle (blocking if another write tx is active in the same process). |
| `stury_db_try_begin_write` | `stury_err_t stury_db_try_begin_write(const stury_db_t *db, stury_db_write_t **out_tx)` — Non-blocking variant: returns `STURY_ERR_BUSY` immediately without blocking if another write transaction is active. |
| `stury_db_write_create_table` | `stury_err_t stury_db_write_create_table(stury_db_write_t *tx, const char *table, size_t table_len, const uint8_t *cols_json, size_t cols_json_len)` — Creates a table from a JSON column spec array (e.g. `[{"name":"id","type":"int64","pk":true},{"name":"val","type":"utf8"}]`). |
| `stury_db_write_put` | `stury_err_t stury_db_write_put(stury_db_write_t *tx, const char *table, size_t table_len, const uint8_t *row_json, size_t row_json_len)` — Upserts a JSON-encoded row object into `table`. |
| `stury_db_write_delete` | `stury_err_t stury_db_write_delete(stury_db_write_t *tx, const char *table, size_t table_len, const uint8_t *pk_json, size_t pk_json_len)` — Deletes a row by JSON-encoded primary key. |
| `stury_db_write_commit` | `stury_err_t stury_db_write_commit(stury_db_write_t *tx, uint64_t *out_commit_seq_opt)` — Atomically commits, persists WAL/VLog, optionally writes the monotonic `CommitSeq`, and consumes/frees `tx`. |
| `stury_db_write_abort` | `void stury_db_write_abort(stury_db_write_t *tx)` — Discards staged mutations and consumes/frees `tx` (`NULL`-safe). |
| `stury_db_query_stream` | `stury_err_t stury_db_query_stream(const stury_db_t *db, const char *sql, size_t sql_len, struct ArrowArrayStream *out_stream)` — Executes SQL directly over MVCC snapshots and exports results zero-copy as an `ArrowArrayStream`. |

## Arrow C Data & C Stream Zero-Copy Contract

- `stury_query_stream` and `stury_db_query_stream` populate a caller-allocated `struct ArrowArrayStream`.
- Call `stream.get_schema(&stream, &schema)` once to inspect the top-level struct schema (`format == "+s"`, child columns using Arrow C format strings such as `"l"` for `Int64`, `"vu"` for `Utf8View`/`StringView`, `"g"` for `Float64`, `"b"` for `Bool`).
- Pull batches in a loop with `stream.get_next(&stream, &batch)`. End-of-stream is signaled by `get_next(...) == 0` with `batch.release == NULL`.
- Each non-empty `ArrowArray` holds direct pointers to `stury`'s owned columnar buffers (zero serialization copies); call `stury_arrow_array_release(&batch)` after consuming each batch, then `stury_arrow_schema_release(&schema)` and `stury_arrow_stream_release(&stream)`.

## Complete C99 Example

For a complete, CI-verified C99 program exercising discovery, `StuCursorV1`, lossless JSONC editing, schema validation/inference, SQL `ArrowArrayStream`, and `.dbsty/` transactions with `stury_db_try_begin_write`, see [`bindings/c/tests/smoke.c`](../bindings/c/tests/smoke.c).
