# Rust Library Guide

This guide covers embedding `stury` in Rust applications using the unified `stury::*` facade, typed struct codecs (`derive` and opt-in `serde`), lossless CST editing and diff/merge, the multi-dialect `QueryEngine`, the `SchemaDoc` engine, and embedded `.dbsty/` storage.

## Adding `stury` to `Cargo.toml`

The default feature set enables `std`, all 23 format IDs (20 format families), lossless CST editing/diffing, all query engines (`sq`, `jq`, `sql`, `jsonpath`, `xpath`, `css`, `peg`), the schema engine, and `.dbsty/`:

```toml
[dependencies]
stury = "1"
```

For minimal binary size or `no_std + alloc` / WebAssembly targets, disable default features and pick only the slice you need:

```toml
[dependencies]
# JSON + lossless CST editing only (no_std + alloc compatible):
stury = { version = "1", default-features = false, features = ["fmt-json", "cst"] }

# Typed JSON structs with zero-syn derive macros:
stury = { version = "1", default-features = false, features = ["std", "derive"] }

# Opt-in zero-DOM serde bridge (serde is never pulled in by default features):
stury = { version = "1", default-features = false, features = ["std", "fmt-json", "serde"] }
```

See [Architecture](architecture.md#feature-matrix-no_std--alloc--webassembly) for the complete feature matrix.

## Unified Facade (`stury::*`)

Every top-level facade function returns `Result<_, stury::Error>`. Module-specific errors (`EditError`, `DiffError`, `QueryError`, `SchemaError`, `StyError`, `DbError`, `TxError`, `BridgeError`) convert into `stury::Error` via `?` while preserving the original error in `core::error::Error::source()`.

### Format Detection & Validation

```rust
use stury::{FormatId, ReadOptions, sniff, validate, validate_with_options};

let input = br#"{"service": "api", "port": 8080}"#;

// Non-destructive format, compression, and text-encoding detection
let detected = sniff(input);
assert_eq!(detected.format, Some(FormatId::Json));

// Strict RFC 8259 validation without allocating a DOM
validate(input, FormatId::Json)?;

// Enforce explicit structural caps
let opts = ReadOptions {
    max_depth: Some(64),
    max_nodes: Some(100_000),
    ..ReadOptions::default()
};
validate_with_options(input, FormatId::Json, &opts)?;
# Ok::<(), stury::Error>(())
```

### Cross-Format Conversion & Formatting

```rust
use stury::{FactsPolicy, FormatId, WriteOptions, convert, format};

let json = br#"{"name":"ada","score":42}"#;

// Convert JSON -> TOML -> CBOR -> compact sorted JSON
let toml = convert(json, FormatId::Json, FormatId::Toml, &WriteOptions::default())?;
let cbor = convert(&toml, FormatId::Toml, FormatId::Cbor, &WriteOptions::default())?;
let back = convert(
    &cbor,
    FormatId::Cbor,
    FormatId::Json,
    &WriteOptions {
        compact: true,
        sort_keys: true,
        ..WriteOptions::default()
    },
)?;
assert_eq!(back, b"{\"name\":\"ada\",\"score\":42}\n");

// Refuse silent loss of format-native facts (e.g. YAML comments -> JSON)
let strict = WriteOptions {
    facts_policy: FactsPolicy::Refuse,
    ..WriteOptions::default()
};
assert!(convert(b"# comment\na: 1\n", FormatId::Yaml, FormatId::Json, &strict).is_err());

// Canonical formatting within a format (preserves comments for JSONC/JSON5)
let pretty = format(br#"{"b":2,"a":1}"#, FormatId::Json, &WriteOptions::default())?;
# let _ = pretty;
# Ok::<(), stury::Error>(())
```

Multi-document formats (`FormatId::Ndjson`, `FormatId::Rfc7464`, `FormatId::Yaml`, `FormatId::Cbor`, `FormatId::MsgPack`) stream directly into other multi-document or tabular targets (`FormatId::Parquet`, `FormatId::ArrowIpc`, `FormatId::Sty`, `FormatId::Csv`, `FormatId::Xlsx`), or wrap into a JSON array when converting to single-document `FormatId::Json`.

## Lossless CST Editing (`stury::edit`)

`stury::edit` parses UTF-8, UTF-8 BOM, and UTF-16 LE/BE documents into a contiguous `CstTree` and splices only the targeted spans, keeping comments, key order, quote styles, whitespace, and line endings untouched:

```rust
use stury::{EditOptions, EditStep, EditTarget, FormatId, InsertSpec, Position, ValueSpec, edit};

let src = b"// production config\n{\n  \"port\": 8080,\n  \"workers\": 4\n}\n";
let mut sess = edit(src, FormatId::Jsonc)?;

sess.set(EditTarget::Path(&[EditStep::Key("port")]), ValueSpec::Int(9090))?;
sess.insert(
    EditTarget::Path(&[]),
    Position::Last,
    InsertSpec::Member {
        key: "tls".into(),
        value: ValueSpec::Bool(true),
    },
)?;

let res = sess.commit(EditOptions::default())?;
let text = core::str::from_utf8(&res.bytes).unwrap();
assert!(text.contains("// production config"));
assert!(text.contains("\"port\": 9090"));
assert!(text.contains("\"tls\": true"));
# Ok::<(), stury::Error>(())
```

For UTF-16 or BOM inputs, `res.render_original_encoding()` re-encodes the edited bytes back into the source encoding and BOM automatically.

## Semantic Diff, Patch & 3-Way Merge

```rust
use stury::{
    DiffOptions, EditOptions, FormatId, MergeOptions, MergeResult, diff, diff_formats, merge, patch,
};

// Same-format or cross-format semantic diff (returns RFC 6902 DiffOps)
let d = diff_formats(
    br#"{"a":1,"b":"hi"}"#,
    FormatId::Json,
    b"a: 1\nb: bye\n",
    FormatId::Yaml,
    &DiffOptions::default(),
)?;
assert_eq!(d.len(), 1);
let rfc6902_json = d.to_json_patch()?;

// Apply RFC 6902 ops losslessly onto a CST-backed document
let patched = patch(br#"{"a":1,"b":"hi"}"#, FormatId::Json, &d.ops, EditOptions::default())?;

// Guarded 3-way semantic merge preserving comments
let base   = b"// cfg\n{\n  \"a\": 1,\n  \"b\": 2\n}\n";
let ours   = b"// cfg\n{\n  \"a\": 10,\n  \"b\": 2\n}\n";
let theirs = b"// cfg\n{\n  \"a\": 1,\n  \"b\": 20\n}\n";
match merge(base, ours, theirs, FormatId::Jsonc, &MergeOptions::default())? {
    MergeResult::Clean(bytes) => {
        assert!(core::str::from_utf8(&bytes).unwrap().contains("// cfg"));
    }
    MergeResult::Conflicts { conflicts, .. } => {
        eprintln!("{} merge conflict(s)", conflicts.len());
    }
}
# let _ = (rfc6902_json, patched);
# Ok::<(), stury::Error>(())
```

## Querying with `QueryEngine`

`QueryEngine` runs `sq`, `SQL`, `jq`, `JSONPath`, `XPath`, `CSS`, and `~peg` queries over any `TableSource` (`CsvTableSource`, `ParquetTableSource`, `ArrowTableSource`, `NdjsonTableSource`, `StyTableSource`, `SheetTableSource`, `BatchTableSource`, `UnionTableSource`, or `.dbsty/` tables) or structured values.

### SQL over Columnar Formats

```rust
use std::sync::Arc;
use stury::model::columnar::ScalarValue;
use stury::ops::query::{CsvTableSource, QueryEngine};

let csv = CsvTableSource::from_bytes(b"team,pts\na,10\nb,25\na,15\n".to_vec())?;
let res = QueryEngine::new()
    .with_primary(Arc::new(csv))
    .query_sql_serial("SELECT team, MAX(pts) FROM input GROUP BY team ORDER BY team")?;

assert_eq!(
    res.rows(),
    vec![
        vec![ScalarValue::Utf8("a".into()), ScalarValue::Int64(15)],
        vec![ScalarValue::Utf8("b".into()), ScalarValue::Int64(25)],
    ]
);
# Ok::<(), stury::ops::query::QueryError>(())
```

For multi-core execution, supply a `stury::host::ThreadPoolExecutor` and a `CancelToken` (such as `NeverCancel` or `AtomicCancelToken`) to `query_sql` / `SqRunOptions::with_executor`.

### `sq` & `jq` Queries

```rust
use stury::model::columnar::ScalarValue;
use stury::ops::query::{QueryEngine, SqRunOptions};

// sq over structured ScalarValue
let doc = ScalarValue::Struct(vec![
    ("user".into(), ScalarValue::Utf8("ada".into())),
    ("active".into(), ScalarValue::Bool(true)),
]);
let sq_out = QueryEngine::new().query_sq_value(
    r#"if input.active then input.user else "guest""#,
    doc,
    &SqRunOptions::default(),
)?;
assert_eq!(sq_out.values, vec![ScalarValue::Utf8("ada".into())]);

// jq 1.8.2 filter over JSON bytes
let jq_out = QueryEngine::new()
    .query_jq_json(".items | map(. * 2)", br#"{"items":[1,2,3]}"#)?;
assert!(jq_out.error.is_none());
# Ok::<(), stury::Error>(())
```

## Typed Struct Codecs (`derive` and `serde`)

### Zero-`syn` `#[derive(SturyDecode, SturyEncode)]`

Enable `features = ["derive"]` to decode and encode Rust structs and enums directly over `JsonCursor` / `JsonEncoder` with zero DOM allocation and zero `syn`/`quote` compile-time dependency:

```rust
use stury::{SturyDecode, SturyEncode, from_json_slice, to_json_vec};

#[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
struct User<'a> {
    id: u64,
    name: &'a str,
    #[stury(default)]
    active: bool,
}

let raw = br#"{"id":7,"name":"ada"}"#;
let user: User<'_> = from_json_slice(raw)?;
assert_eq!(user, User { id: 7, name: "ada", active: false });

let encoded = to_json_vec(&user);
assert_eq!(encoded, br#"{"id":7,"name":"ada","active":false}"#);
# Ok::<(), stury::model::ParseError>(())
```

### Opt-In `serde` Bridge

Enable `features = ["serde", "fmt-json"]` to use `stury::serde_bridge` (`from_json_slice`, `to_json_vec`, `from_tape`, `TapeDeserializer`) with existing `#[derive(serde::Deserialize, serde::Serialize)]` types without building an intermediate JSON DOM.

## Schema Engine (`SchemaDoc`)

Compile JSON Schema (Draft-04, Draft-07, Draft 2019-09, Draft 2020-12), SQL DDL, W3C XSD 1.0, or `.sty` metadata into a single frozen `SchemaDoc` arena:

```rust
use stury::{
    EmptyResolver, SchemaLoadOptions, ValidateOptions, ValidateScratch,
    load_json_schema, validate_json_bytes,
};

let schema_src = br#"{
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["id", "email"],
    "properties": {
        "id": { "type": "integer", "minimum": 1 },
        "email": { "type": "string", "format": "email" }
    }
}"#;

let doc = load_json_schema(schema_src, &SchemaLoadOptions::default(), &EmptyResolver)?;
let mut scratch = ValidateScratch::new();
let report = validate_json_bytes(
    &doc,
    br#"{"id": 42, "email": "ada@example.org"}"#,
    &ValidateOptions::default(),
    &mut scratch,
);
assert!(report.valid);
# Ok::<(), stury::Error>(())
```

External `$ref` / `xs:include` / `xs:import` lookups are strictly offline by default; supply a `MapResolver` or custom `SchemaResolver` to map URIs locally. For schema inference, subsumption, evolution impact, migration planning, and codegen, see [Schema Conformance](schema-conformance.md).

## Embedded `.dbsty/` Database (`DbEngine`)

Open or create a crash-safe, ACID/MVCC `.dbsty/` directory database via an explicit `StoreVfs` (e.g., `OsStoreVfs` under `std`):

```rust
use std::path::PathBuf;
use std::sync::Arc;
use stury::host::OsStoreVfs;
use stury::model::columnar::{LogicalType, ScalarValue};
use stury::ops::query::QueryEngine;
use stury::ops::store::{ColumnSpec, DbEngine, DbOptions, attach_db_tables};

let dir = PathBuf::from("/tmp/example.dbsty");
std::fs::create_dir_all(&dir).expect("create db directory");
let vfs = Arc::new(OsStoreVfs::new(dir));
let db = DbEngine::open(vfs, DbOptions::read_write())?;

let mut wtx = db.begin_write()?;
wtx.create_table(
    "users",
    vec![
        ColumnSpec { name: "id".into(), logical_type: LogicalType::Int64, nullable: false },
        ColumnSpec { name: "name".into(), logical_type: LogicalType::Utf8, nullable: false },
    ],
    vec![0],
)?;
wtx.put("users", vec![ScalarValue::Int64(1), ScalarValue::Utf8("ada".into())])?;
wtx.commit()?;

// Query directly with SQL pushdown over MVCC snapshots
let engine = attach_db_tables(QueryEngine::new(), Arc::clone(&db))?;
let res = engine.query_sql_serial("SELECT id, name FROM users WHERE id = 1")?;
assert_eq!(res.rows().len(), 1);
db.close()?;
# Ok::<(), stury::Error>(())
```

See [Native Formats & Storage](native.md) for `.sty` container options, `.dbsty/` durability/compaction, secondary B+Tree indexes, and `.sidx` BM25F/trigram full-text search.

## See Also

- [Architecture](architecture.md)
- [C API Reference](capi.md)
- [Native Formats & Storage](native.md)
- [Schema Conformance](schema-conformance.md)
- [Stury Query (`sq`) Reference](sq/README.md)
