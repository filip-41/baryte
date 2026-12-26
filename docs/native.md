# Native Storage Formats (`.sty` & `.dbsty/`)

`stury` 1.0 defines two native `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` binary formats designed for zero-panic adversarial reading, deterministic parallel writing, selective analytical pushdown, and ACID/MVCC local persistence:

1. **`.sty` (`STYF v1.0`)**: Single-file 64-byte-aligned columnar container (`src/formats/sty`) with two-stage Vortex-compatible encoding cascades, Apache Parquet VARIANT v1 auto-shredding, zone maps, Split Block Bloom Filters (`Sbbf256`), probabilistic sketches, and optional lossless CST/trivia slabs.
2. **`.dbsty/` (v1.0)**: Embedded single-writer ACID/MVCC directory database (`src/ops/store`) layered over `host::StoreVfs` and immutable `.sty` segments, adding VLog value separation, recyclable 32 KiB block-framed WAL, Copy-on-Write 16 KiB B+Tree primary & secondary indexes, `.sidx` BM25F/trigram full-text search indexes, and VOPR Deterministic Simulation Testing.

---

## Part 1: `.sty` Single-File Columnar Container (`STYF v1.0`)

### File Layout & Alignment

Every `.sty` file is strictly little-endian (`ENDIAN_TAG_LE = 0x01`), uses 64-byte SIMD-aligned page framing (`DEFAULT_PAGE_ALIGN_EXP = 6`, valid `6..=12`, i.e., `64 B..=4 KiB`), and verifies masked Castagnoli CRC32C checksums on headers, pages, footers, trailers, and CST slabs. Non-zero reserved fields are rejected with `StyError::InvalidReservedBytes`.

```text
┌────────────────────────────────────────────────────────────────┐
│ 64 B  StyHeader  (magic "STYF", v1.0, page_align_exp, flags,   │
│                   64-bit capability mask, masked CRC32C)       │
├────────────────────────────────────────────────────────────────┤
│ 64-byte aligned Page Frames ("STYP", 64 B header + payload)    │
│   Data / Dict / VarMeta / CstSlab / VariantShredded /          │
│   Sbbf / Sketch pages across deterministic parallel stripes    │
├────────────────────────────────────────────────────────────────┤
│ 8-byte aligned Footer ("STFD", 192 B header + 10 sections)     │
│   Optionally LZ4 or Zstd compressed (cap bit 3)                │
├────────────────────────────────────────────────────────────────┤
│ 64 B  StyTrailer (footer offset/len, CRC32C, magic "FYTS")     │
└────────────────────────────────────────────────────────────────┘
```

Minimum valid file size is `64 + 192 + 64 = 320` bytes. The reader enforces strict monotonic disjoint-interval validation across all stripes, pages, and footer sections before decoding any payload.

### Capability Flags & Forward Compatibility

The 64-bit capability mask splits into two 32-bit regions:

- **Required reader capabilities (bits `0..31`):** Unknown bits cause `StyError::UnsupportedCapability`:
  - Bit `0`: `HAS_SHREDDED_VARIANT`
  - Bit `1`: `HAS_ALP_FLOAT`
  - Bit `2`: `HAS_CST`
  - Bit `3`: `HAS_COMPRESSED_FOOTER`
- **Optional hints (bits `32..63`):** Safely ignored by older `1.x` readers:
  - Bit `32`: `HAS_SBBF_FILTERS`
  - Bit `33`: `HAS_SKETCHES`
  - Bit `34`: `HAS_AUX_STY_CST_SLAB`

Header flags (`header_flags`): `DETERMINISTIC_BUILD` (`1 << 0`), `SORTED_BY_PK` (`1 << 1`), `IMMUTABLE_DBSTY_SEGMENT` (`1 << 2`).

### 10-Section `STFD` Footer Directory

| Section | Contents |
| --- | --- |
| `0: STRING_POOL` | Deduplicated byte/UTF-8 pool referenced by `u32` IDs across schema and shred metadata |
| `1: SCHEMA_COLS` | Physical and `WireLogicalType` (`Null`, `Bool`, `Int32/64/128`, `UInt64`, `Float64`, `Decimal128`, `Date32`, `Time64`, `Timestamp64`, `Duration`, `Utf8`, `Binary`, `Dict`, `Variant`, `Struct`, `List`, `Cst`) + `ColumnRole` |
| `2: VARIANT_SHRED` | 24-byte `StyVariantShredNode` descriptors mapping shredded paths to typed and residual columns |
| `3: STRIPES` | Stripe row counts and column-chunk index ranges |
| `4: COL_CHUNKS` | Per-stripe, per-column chunk descriptors and dictionary page links |
| `5: PAGE_INDEX` | Monotonic disjoint `(offset, len)` page descriptors for selective `ReadAt` fetches |
| `6: ZONE_MAPS` | Typed min/max/null-count zone maps per stripe and page (`HAS_PAGE_ZONE_MAPS`) |
| `7: SKETCHES` | Serialized `UltraLogLog` (`ULL_P`) and quantile sketches |
| `8: SBBF_DIR` | Split Block Bloom Filter (`Sbbf256`) directory entries for high-cardinality equality pruning |
| `9: AUX_SLABS` | Auxiliary file-level slabs such as `"sty.cst"` (`STYC`) |

### Two-Stage Encoding Cascades (`MAX_CASCADE = 2`)

Each data page applies at most one lightweight Stage-0 logical/vectorized codec followed by at most one Stage-1 general-purpose block compressor (`cascade_depth == (s0 != Plain) + (s1 != None)`):

- **Stage 0 (`Stage0Codec`):**
  - `0: Plain` — Raw fixed-width or varbytes encoding
  - `1: BitPackFoR` — Frame-of-Reference + 32-element SIMD-aligned bit-packing (`pack32_u32` / `pack32_u64`)
  - `2: DeltaBitPackFoR` — Delta encoding + Frame-of-Reference + bit-packing (ideal for monotonic IDs/timestamps)
  - `3: Alp` — Adaptive Lossless Floating-Point (ALP) decimal-exponent encoding for `f64`
  - `4: AlpRd` — ALP-RD (Right-Digit / dictionary front-bits + residual tail) for high-entropy `f64`
  - `5: Dictionary` — Per-column dictionary page (`PageKind::Dict`, capped at `1_048_576` distinct values) + bit-packed codes
  - `6: RunEnd` — Run-End Encoding (REE) for sorted or low-transition runs
  - `7: Constant` — Single constant value across all non-null rows in the page
  - `8: VariantShredded` — `SVS1`-framed shredded Apache Parquet VARIANT subtree
- **Stage 1 (`BlockCodec`):** `0: None`, `1: Snappy`, `2: Lz4Raw`, `3: Zstd`, `4: Gzip` (footer and CST slabs permit `None`, `Lz4Raw`, or `Zstd`).

### Parquet VARIANT v1 Auto-Shredding

Columns with `LogicalType::Variant` are automatically sampled (`ShredConfig`: `sample_rows = 256`, `min_key_presence_pct = 50`, `min_type_purity_pct = 70`, `max_object_fields = 64`, `max_depth = 8`) and split into:

- **Typed leaf columns (`ShredPrimType`):** `Bool`, `Int8/16/32/64`, `Float32/64`, `Decimal4/8/16`, `Date32`, `Timestamp64`, `Utf8`, `Binary` — each with full Stage-0/Stage-1 encoding and typed zone maps.
- **Residual variant column:** Stores only heterogeneous or unshredded fields; elided entirely when `SHRED_FLAG_RESIDUAL_ALL_NULL` is set.
- **Sound predicate-skipping gate:** `StyVariantPredicate` pushes path filters directly onto shredded typed columns, consulting zone maps and `Sbbf256` filters while respecting the 4-state reconstruction semantics (missing, null, typed, residual). Segment escaping (`\` and `.`) guarantees keys containing dots never collide with nested object paths.

### Lossless CST / Trivia Slab (`STYC`)

Files carrying source formatting, comments, or original UTF-8/UTF-16/BOM bytes store a 64-byte-aligned dual-slab `"sty.cst"` section (`CST_SLAB_MAGIC = "STYC"`, v1, `CST_SLAB_HEADER_LEN = 64`, max uncompressed `128 MiB`):

- Stores fixed-width POD arrays for trees (`16 B`), nodes (`20 B`), tokens (`24 B`), children (`4 B`), trivia pieces (`12 B`), and original source UTF-8 bytes.
- Decoded through an `O(N)` non-recursive DAG, span-monotonicity, and source-coverage verifier before constructing `CstTree`.

### Adversarial Reader Budgets

`StyReader` enforces hard ceilings before any allocation:
- `MAX_FOOTER_UNCOMPRESSED_BYTES = 64 MiB`
- `MAX_PAGE_UNCOMPRESSED_BYTES = 32 MiB`
- `MAX_CST_SLAB_UNCOMPRESSED_BYTES = 128 MiB`
- `MAX_SCHEMA_COLUMNS = 16_384`, `MAX_PAGES_PER_FILE = 1_048_576`
- Decompression bomb guard: `uncompressed <= max(stored * 256, 64 KiB)`

---

## Part 2: `.dbsty/` Embedded ACID/MVCC Directory Database (v1.0)

`.dbsty/` is a crash-safe, single-writer, multi-reader MVCC directory database layered over `host::StoreVfs` (filesystem `OsStoreVfs` under `std`, or deterministic fault-injecting virtual filesystems in VOPR DST and `no_std`). All filenames obey the flat `^[A-Za-z0-9._-]{1,32}$` contract.

### Directory Layout

| File Pattern | Magic / Size | Purpose |
| --- | --- | --- |
| `LOCK` | `DBSTYLK1` (`64 B` frame) | Advisory exclusive writer lock holding `db_uuid`, holder nonce, generation, and epoch |
| `CURRENT` | `DBSTYSB1` (`8 KiB` = 2 × `4 KiB` ping-pong slots) | Atomic superblock quorum storing active `CommitSeq`, manifest ID, WAL ID, and 5 CoW B+Tree root `(PageId, CRC32C)` pairs |
| `MANIFEST-{id:016x}.mnf` | `MNFE` (32 KiB block log) | Snapshot + delta catalog log (`CreateTable`, `DropTable`, `CreateIndex`, `DropIndex`, `.sty` / `VLOG` / `.sidx` segment lifecycle, delete bitmaps, retired files) |
| `WAL-{id:016x}.wal` | `WBTX` (32 KiB recyclable block log) | Fragmented (`Full`/`First`/`Middle`/`Last`/`CheckpointBarrier`) CRC32C-checked write-ahead log supporting optional raw LZ4 batch compression |
| `VLOG-{id:016x}.vlg` | Value log segments | Separates large row payloads (`> vlog_threshold_bytes`, default `1 KiB`) out of the WAL/B+Tree; rolled over at `256 MiB` |
| `INDEX-{id:016x}.idx` | `DBPG` (`16 KiB` default pages, `4..16 KiB` configurable) | Unified Copy-on-Write slotted B+Tree with 4 domains (`Catalog`, `Pk`, `SecIdx`, `PendingFree`), fence-key common prefix compression, 4-byte big-endian key prefix hints, and parental masked CRC32C verification |
| `SEG-{id:016x}.sty` | `STYF v1.0` (`IMMUTABLE_DBSTY_SEGMENT`) | Flushed immutable columnar `.sty` table segments organized into levels (`l0_compaction_trigger = 4`) |
| `SRCH-{id:016x}.sidx` | `STYS` v1 (`64 B` header + trailer) | Immutable full-text BM25F + byte-trigram search segments bound to `.sty` segments |

### Transactions, Concurrency & Durability

- **MVCC Snapshot Isolation (`ReadTx`):** Lock-free snapshot reads pinned to a `CommitSeq` (`DbEngine::begin_read`). Multiple readers execute concurrently with each other and with the active writer without blocking.
- **Exclusive Writer (`WriteTx`) & Optimistic Writes (`OptimisticTx`):** Single active writer serialized via `LOCK` and an in-process writer guard (`begin_write` / non-blocking `try_begin_write`).
- **Durability modes (`Durability`):**
  - `Durability::Immediate` (default): `sync_data()` on VLog + WAL before acknowledging commit.
  - `Durability::Buffered`: Appends to WAL without per-commit fsync (checkpoint/close syncs).
- **Fail-closed I/O poisoning (`EngineState::IoPoisoned`):** If any durability barrier (`sync_data` / `sync_dir`) fails, the engine immediately transitions to `IoPoisoned` and rejects further mutations until reopened and recovered.

### Indexing & `.sidx` Full-Text / Trigram Search

Three `IndexKind` types are supported in the catalog (`IndexDef`):

1. **`IndexKind::Unique` (`1`):** Unique CoW B+Tree secondary index (SQL NULL-distinct semantics) using order-preserving `ByteComparable` key encoding.
2. **`IndexKind::Secondary` (`2`):** Non-unique CoW B+Tree secondary index for point and range lookups.
3. **`IndexKind::Search` (`3`):** Immutable `.sidx` (`STYS` v1) full-text and substring search index over `Utf8` and `Variant` columns:
   - Combines term postings, byte-trigram postings (Russ Cox trigram query planner for regex and `LIKE`/`contains` acceleration), optional Split Block Bloom Filters (`MODE_HAS_SBBF`), and configurable per-column BM25F weights (`col_weights`, `x16` fixed-point).
   - Unflushed writes are served seamlessly from an in-memory `MemSearchDelta` merged with on-disk `.sidx` segments under snapshot isolation.
   - Integrates directly with `QueryEngine` via `attach_db_tables(&mut engine, &db)` (`DbTableSource`), pushing predicates and text-search hints down to B+Tree / `.sty` zone maps / `.sidx`.

### Crash Recovery & VOPR Deterministic Simulation Testing

On reopen, `DbEngine::open`:
1. Validates both `4 KiB` slots of `CURRENT`, picking the highest valid generation with intact CRC32C.
2. Replays `MANIFEST-*.mnf` to reconstruct `CatalogState` and verifies live segment inventories.
3. Replays `WAL-*.wal` forward from the last checkpoint barrier up to the first torn or corrupt tail frame, preserving exact atomicity of committed batches.
4. Reclaims orphaned temporary files and advances MVCC `PendingFree` pages once no snapshot references them.

All crash-recovery, torn-write, fsync-reordering, power-loss, compaction, and concurrent-reader invariants are tested continuously by the seeded VOPR Deterministic Simulation Test suite in `tests/dbsty_dst/`:

```sh
cargo test --test dbsty_dst
```

## See Also

- [Architecture](architecture.md)
- [Rust Library Guide](guide.md)
- [C API Reference](capi.md)
- [Stability Policy](../STABILITY.md)
