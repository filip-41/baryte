# Schema Engine & Conformance

`stury::ops::schema` is a `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` unified schema engine that lowers multiple schema dialects into a single frozen, cache-aligned arena IR (`SchemaDoc`) with Tarjan SCC execution-tier classification and cross-dialect regex normalization.

## Supported Schema Dialects (`SchemaDialect`)

| Dialect | Loader | Notes |
| --- | --- | --- |
| **JSON Schema Draft-04** (`http://json-schema.org/draft-04/schema#`) | `load_json_schema` | Auto-detected from `$schema` or explicit override |
| **JSON Schema Draft-07** (`http://json-schema.org/draft-07/schema#`) | `load_json_schema` | Includes `if`/`then`/`else`, `dependencies`, `const` |
| **JSON Schema Draft 2019-09** (`https://json-schema.org/draft/2019-09/schema`) | `load_json_schema` | `$defs`, `$recursiveRef`/`$recursiveAnchor`, `unevaluatedProperties`/`unevaluatedItems`, `dependentRequired`/`dependentSchemas` |
| **JSON Schema Draft 2020-12** (`https://json-schema.org/draft/2020-12/schema`) | `load_json_schema` | Default dialect; `$dynamicRef`/`$dynamicAnchor`, `prefixItems`, `minContains`/`maxContains`, `unevaluated*` |
| **W3C XML Schema (XSD) 1.0** (`fmt-xml`) | `load_xsd_schema` | Counting Glushkov automata, compile-time Unique Particle Attribution (UPA) checking, namespaces, `xsi:nil`, `xs:include`/`xs:import`/`xs:redefine` |
| **SQL DDL** | `load_ddl_schema` / `parse_ddl_tables` | `CREATE TABLE` with folded `ALTER TABLE`, `NOT NULL`, `NUMERIC(p,s)`, `CHECK(...)` |
| **Native `.sty` Metadata** (`fmt-sty`) | `from_sty_meta` / `from_logical_columns` | Direct lowering from `StyFileMeta` / `LogicalType` columns |

### External Reference Resolution

Schema loading is **strictly offline by default** (`EmptyResolver` rejects all external URIs). Callers supply a deterministic `MapResolver` or custom `SchemaResolver` to map `$ref`, `xs:include`, `xs:import`, and `xs:redefine` URIs locally. Circular includes/imports are rejected with `SchemaError::CyclicInclude`.

Resource ceilings in `SchemaLoadOptions`:
- `max_depth`: `128` (default)
- `max_nodes`: `131_072` (default)

## 3-Tier Validation Engine

During compilation, Tarjan SCC analysis assigns each `SchemaNode` an `ExecTier`:

1. **Tier 1 — Zero-DOM Streaming JSON (`DemandSink`):** Validates RFC 8259 JSON bytes directly during the structural walk with `SinkAction::SkipSubtree`, fail-fast `SinkAction::Abort`, O(1)-per-depth frame state, and byte-by-byte DFA regex stepping (`WhiteSpaceMode` aware). Only subtrees targeting Tier 2/3 nodes are localized and spooled.
2. **Tier 2 — `TreeTape`, XSD 1.0, and Columnar `VectorBatch` Pushdown:**
   - Handles backtracking combinators (`anyOf`, `oneOf`, `not`, `if`/`then`/`else`), exact `Decimal128` numeric bounds and `multipleOf`, Unicode scalar-value string lengths, and RFC format validators (`email`, `uri`, `uuid`, `date`, `date-time`, `ipv4`, `ipv6`, etc.).
   - Executes XSD 1.0 `CountingAutomaton` content models (`validate_xml_bytes`) with namespace matching and `xsi:nil`.
   - Validates columnar Arrow-compatible batches directly without row-by-row JSON materialization (`validate_batch`, `validate_batch_named` under `__columnar`).
3. **Tier 3 — Dynamic Scope & Annotation Lattice:** Implements Draft 2019-09 / 2020-12 bookended `$dynamicRef`/`$recursiveRef` resolution and `unevaluatedProperties`/`unevaluatedItems` annotation tracking with schema-false discard and cousin isolation.

### Validation Controls (`ValidateOptions` & `ValidateScratch`)

- `max_errors`: `64` (default)
- `fail_fast`: `false` (default; `ValidateOptions::fail_fast()` sets `fail_fast = true, max_errors = 1`)
- `assert_format`: `Option<bool>` (overrides dialect default for JSON Schema `format` keywords)
- `max_steps`: `10_000_000` (DoS guard; sets `report.truncated = true` when hit)
- `max_depth`: `256` (instance nesting ceiling)
- `ValidateScratch`: caller-owned reusable regex cache and unescape scratch buffers (zero global state).

## XSD 1.0 Content Models & UPA

`parse_xsd_schema` compiles XSD 1.0 complex-type content models (`xs:sequence`, `xs:choice`, `xs:all`, bounded and unbounded `minOccurs`/`maxOccurs` counters, wildcards `xs:any` with `processContents`) into `CountingAutomaton` Glushkov automata and enforces W3C XSD 1.0 **Unique Particle Attribution (UPA)** at compile time, rejecting ambiguous models with `SchemaError::UpaViolation`. Explicitly unsupported XSD 1.1 constructs (such as `xs:assert` or `xs:alternative`) return `SchemaError::UnsupportedDialectFeature`.

## 0%-FP Refutational Schema Subsumption (`is_subschema`)

Available under feature `schema-tools` (`schema`), `is_subschema(s1, s2, opts)` decides `L(s1) ⊆ L(s2)` with a three-valued `SubsumptionVerdict`:

- **`Yes`:** Proven that every instance accepted by `s1` is accepted by `s2`.
- **`No(Counterexample)`:** Proven non-subsumption with a concrete `witness_json`, `failing_path` (RFC 6901 JSON Pointer or XML path), and `violated_rule`. Every `No` verdict passes a **mandatory dual-sided validator verification gate** (the witness must be accepted by `s1` and rejected by `s2`), guaranteeing **0% false positives**.
- **`Unknown(UnknownReason)`:** Explicit degradation outside the bounded decidable fragment (`BranchLimitExceeded`, `NonRegularRegex`, `OpaqueSqlCheck`, `FuelExhausted`, `DepthExceeded`, `UnsupportedConstraint`, `DfaProductLimitExceeded`, `MultipleOfPeriodLimitExceeded`, `WitnessVerificationInconclusive`).

Core techniques and default `SubsumptionOptions` budgets:
- Bounded DNF expansion (`max_dnf_branches = 32`), Kleene 3-valued union refutation, and guarded co-inductive `$ref` cycle assumptions (`max_depth = 64`, `max_fuel = 50_000`, `max_memo = 32_768`).
- Exact `Decimal128` interval + periodic `multipleOf` lattice (10,000-step LCM cap).
- Anchored `dense::DFA` product BFS (`max_dfa_product_states = 65_536`, 512 KiB DFA budget) for regular patterns and `CountingAutomaton` product reachability for XSD 1.0.
- Disjoint key-partition object containment and aligned tuple/list array containment.

## Evolution Impact & Phased Migration Planning (`impact`, `migrate`)

Available under features `schema-tools` + `cst`:

- `analyze_impact(old, new, mode, opts)` and `analyze_json_schema_impact(...)` evaluate compatibility under `CompatMode::Backward` (`L(old) ⊆ L(new)`), `CompatMode::Forward` (`L(new) ⊆ L(old)`), or `CompatMode::Full`.
- Classifies the overall change and each tightest enclosing container finding as `CompatVerdict::Compatible`, `CompatVerdict::ReviewRequired`, or `CompatVerdict::Breaking` (carrying VM-verified counterexamples).
- `plan_migration` synthesizes a `MigrationPlan` containing direct online-safe `ALTER TABLE` statements (`safe_ddl`) and, for breaking or review-required changes, a 3-phase expand-backfill-contract rollout (`MigrationPhase` 1: Expand, 2: Backfill & Verify, 3: Contract) with `requires_data_scan` flagged when stored data must be validated before contracting.

## Streaming MDL Schema Inference (`infer`)

Available under feature `schema-tools`:

- Entry points: `infer_json`, `infer_json_two_pass`, `infer_ndjson_two_pass`, `infer_tape`, `infer_batches`, and incremental `SchemaInferrer`.
- Accumulates an associative, commutative `PathStats` monoid over JSON/NDJSON (`DemandSink`), `TreeTape`, or `VectorBatch` using `UltraLogLog`, `FlatKll`, and `DdSketch` sketches.
- Bounds memory strictly via `InferOptions` (`DEFAULT_MAX_ACTIVE_PATHS = 4_096`, `DEFAULT_MAX_BYTES = 19_840_000`, deterministic `DEFAULT_INFER_SEED`), collapsing high-cardinality object keys into dynamic maps and using Good-Turing unseen mass (`enum_good_turing_max`) to avoid overfitting closed `enum` lists.
- Two-pass inference (`infer_json_two_pass`, `infer_ndjson_two_pass`) validates the inferred schema against the corpus on the second pass to verify coverage and refine structural bounds.

## Multi-Target Code Generation (`codegen`)

Available under feature `schema-tools`:

`codegen_lower(&schema_doc, &CodegenOptions)` lowers `SchemaDoc` to a target-independent `CodegenIr` (type hoisting, structural deduplication, discriminated tagged unions, and Tarjan SCC cycle boxing), and `codegen_emit(&ir, target, &opts)` emits 5 targets (`CodegenTarget`):

1. **`CodegenTarget::Rust`**: Structs, tagged/untagged enums, and type aliases supporting `rust_no_std` (`no_std + alloc`) and optional `rust_serde` derives/rename attributes.
2. **`CodegenTarget::TypeScript`**: Interfaces, discriminated/literal unions, tuples, and `Record` maps.
3. **`CodegenTarget::Python`**: Python 3.10+ `@dataclass` (`PythonStyle::Dataclass`) or `TypedDict` (`PythonStyle::TypedDict`) definitions with `from __future__ import annotations`.
4. **`CodegenTarget::SqlDdl`**: Standard SQL `CREATE TABLE` DDL with `NOT NULL`, `NUMERIC(p,s)`, and `CHECK(...)` constraints.
5. **`CodegenTarget::JsonSchema202012`**: Canonical sorted-key JSON Schema Draft 2020-12 output.

## Running Conformance Tests

Run the schema conformance integration test suite with:

```sh
cargo test --test it schema_conformance
```
