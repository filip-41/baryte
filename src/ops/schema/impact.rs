//! Schema evolution impact analyzer and SQL migration planner
//! (`#![no_std] + alloc`, `#![forbid(unsafe_code)]`, `#[cfg(all(feature = "schema-tools", feature = "cst"))]`).
//!
//! Correlates structural schema diffs (`crate::ops::diff::diff_tapes` and IR object/property
//! diffs) to their tightest enclosing containers, evaluates directional [`is_subschema`]
//! compatibility (`Backward`, `Forward`, `Full`), and synthesizes either direct safe DDL or a
//! 3-phase expand-backfill-contract migration plan with Tier 2 data-scan verification.

#![forbid(unsafe_code)]

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::formats::json;
use crate::ops::diff::{DiffOp, DiffOptions, diff_tapes};

use super::ir::{Constraint, ObjectSpec, SchemaDoc, SchemaNodeId, SchemaType};
use super::subsumption::{
    SubsumptionOptions, SubsumptionVerdict, is_subschema, is_subschema_nodes,
};
use super::{SchemaError, SchemaLoadOptions, SchemaResolver, load_json_schema};

/// Schema compatibility direction checked during evolution analysis.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum CompatMode {
    /// New schema accepts every instance valid under the old schema (`L(old) ⊆ L(new)`).
    Backward,
    /// Old schema accepts every instance valid under the new schema (`L(new) ⊆ L(old)`).
    Forward,
    /// Mutual equivalence (`L(old) ⊆ L(new)` and `L(new) ⊆ L(old)`).
    Full,
}

/// High-level compatibility classification for a schema change or overall evolution.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum CompatVerdict {
    /// Change is proven compatible under the requested [`CompatMode`].
    Compatible,
    /// Change could not be proven safe or unsafe within bounded decidable fragment; manual review needed.
    ReviewRequired,
    /// Change is proven breaking with a VM-verified counterexample.
    Breaking,
}

/// Per-container or per-field finding produced by schema evolution impact analysis.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ImpactFinding {
    /// RFC 6901 JSON Pointer (or column path) of the tightest enclosing changed container.
    pub pointer: String,
    /// Short machine-readable change category (e.g. `"property_added"`, `"required_added"`).
    pub change_kind: String,
    /// Compatibility classification under the analyzed [`CompatMode`].
    pub classification: CompatVerdict,
    /// Underlying directional [`SubsumptionVerdict`] (including VM-verified witness when breaking).
    pub verdict: SubsumptionVerdict,
    /// Concise human-readable summary of the change and its impact.
    pub summary: String,
}

/// One phase of a zero-downtime 3-phase expand-backfill-contract migration plan.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MigrationPhase {
    /// 1-based phase number (`1` = Expand, `2` = Backfill & Verify, `3` = Contract).
    pub phase: u8,
    /// Human-readable description of the phase goal and safety invariant.
    pub description: String,
    /// Ordered SQL DDL / verification statements for this phase.
    pub sql: Vec<String>,
}

/// Actionable SQL DDL and phased rollout plan derived from a schema [`ImpactReport`].
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct MigrationPlan {
    /// Direct online-safe `ALTER TABLE` statements applicable without downtime.
    pub safe_ddl: Vec<String>,
    /// Multi-phase expand-backfill-contract steps required for breaking or review-required changes.
    pub phases: Vec<MigrationPhase>,
    /// `true` when existing stored data must be scanned/validated (Tier 2) before contracting.
    pub requires_data_scan: bool,
}

/// Complete schema evolution report combining directional subsumption, container findings, and migration plan.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ImpactReport {
    /// Requested compatibility direction.
    pub mode: CompatMode,
    /// Aggregated compatibility verdict across the entire schema evolution.
    pub verdict: CompatVerdict,
    /// Root-level directional [`SubsumptionVerdict`].
    pub overall: SubsumptionVerdict,
    /// Granular findings correlated to tightest enclosing containers/properties.
    pub findings: Vec<ImpactFinding>,
    /// Synthesized online-safe DDL and/or 3-phase migration plan.
    pub migration: MigrationPlan,
}

/// Evaluates compatibility impact and generates a migration plan between two compiled [`SchemaDoc`]s.
#[must_use]
pub fn analyze_impact(
    old: &SchemaDoc,
    new: &SchemaDoc,
    mode: CompatMode,
    opts: &SubsumptionOptions,
) -> ImpactReport {
    let overall = check_directional(old, new, mode, opts);
    let mut findings = Vec::new();
    collect_structural_findings(old, new, mode, opts, &mut findings);

    // Ensure at least one root finding whenever overall is non-compatible and no narrower finding matched.
    if findings.is_empty() && !overall.is_yes() {
        let classification = verdict_to_compat(&overall);
        let summary = describe_verdict("root schema", mode, &overall);
        findings.push(ImpactFinding {
            pointer: String::new(),
            change_kind: String::from("root_changed"),
            classification,
            verdict: overall.clone(),
            summary,
        });
    }

    let verdict = aggregate_compat(&overall, &findings);
    let mut report = ImpactReport {
        mode,
        verdict,
        overall,
        findings,
        migration: MigrationPlan::default(),
    };
    report.migration = plan_migration(old, new, &report);
    report
}

/// Diffs two raw JSON Schema documents via [`diff_tapes`], correlates changed JSON Pointers to
/// their tightest enclosing containers, runs directional [`is_subschema`], and produces an [`ImpactReport`].
pub fn analyze_json_schema_impact(
    old_json: &[u8],
    new_json: &[u8],
    mode: CompatMode,
    load_opts: &SchemaLoadOptions,
    resolver: &dyn SchemaResolver,
    sub_opts: &SubsumptionOptions,
) -> Result<ImpactReport, SchemaError> {
    let old_doc = load_json_schema(old_json, load_opts, resolver)?;
    let new_doc = load_json_schema(new_json, load_opts, resolver)?;
    let mut report = analyze_impact(&old_doc, &new_doc, mode, sub_opts);

    // Augment with exact JSON-pointer diff correlation from `ops::diff::diff_tapes`.
    if let (Ok(t_old), Ok(t_new)) = (json::build(old_json), json::build(new_json))
        && let Ok(ops) = diff_tapes(&t_old, &t_new, &DiffOptions::default())
    {
        let mut seen_ptrs: BTreeSet<String> =
            report.findings.iter().map(|f| f.pointer.clone()).collect();
        for op in &ops {
            let raw_path = diff_op_path(op);
            let container = tightest_enclosing_container(raw_path);
            if seen_ptrs.insert(container.clone()) {
                let change_kind = classify_diff_op(op, raw_path);
                let classification = if report.overall.is_yes() {
                    CompatVerdict::Compatible
                } else {
                    verdict_to_compat(&report.overall)
                };
                report.findings.push(ImpactFinding {
                    pointer: container.clone(),
                    change_kind: String::from(change_kind),
                    classification,
                    verdict: report.overall.clone(),
                    summary: format!(
                        "schema diff `{change_kind}` at `{raw_path}` (container `{container}`)"
                    ),
                });
            }
        }
        report.verdict = aggregate_compat(&report.overall, &report.findings);
        report.migration = plan_migration(&old_doc, &new_doc, &report);
    }
    Ok(report)
}

/// Synthesizes direct safe `ALTER TABLE` statements and/or a 3-phase expand-backfill-contract
/// [`MigrationPlan`] from `old`, `new`, and an [`ImpactReport`].
#[must_use]
pub fn plan_migration(old: &SchemaDoc, new: &SchemaDoc, report: &ImpactReport) -> MigrationPlan {
    let tbl = infer_table_name(new)
        .or_else(|| infer_table_name(old))
        .unwrap_or_else(|| String::from("records"));
    let (mut safe_ddl, mut exp, mut bkf, mut ctr) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut requires_data_scan = report.verdict != CompatVerdict::Compatible;

    if let (Some(o1), Some(o2)) = (root_object_spec(old), root_object_spec(new)) {
        let (m1, m2, r1, r2) = (
            prop_map(old, o1),
            prop_map(new, o2),
            req_set(old, o1),
            req_set(new, o2),
        );
        for (name, &nid2) in &m2 {
            if m1.contains_key(name) {
                continue;
            }
            let ty = infer_sql_type(new, nid2);
            let has_def = new
                .meta
                .get(&nid2)
                .is_some_and(|m| m.default_literal.is_some());
            if !r2.contains(name) || has_def {
                safe_ddl.push(format!("ALTER TABLE {tbl} ADD COLUMN {name} {ty};"));
            } else {
                requires_data_scan = true;
                exp.push(format!(
                    "ALTER TABLE {tbl} ADD COLUMN {name} {ty}; -- nullable during expand"
                ));
                bkf.push(format!(
                    "-- Backfill `{name}` and verify with Tier 2 schema validator"
                ));
                ctr.push(format!(
                    "ALTER TABLE {tbl} ALTER COLUMN {name} SET NOT NULL;"
                ));
            }
        }
        for name in m1.keys().filter(|k| !m2.contains_key(*k)) {
            requires_data_scan = true;
            exp.push(format!(
                "-- Phase 1: stop writing `{tbl}.{name}` in producers"
            ));
            bkf.push(format!(
                "-- Phase 2: confirm no active readers depend on `{tbl}.{name}`"
            ));
            ctr.push(format!("ALTER TABLE {tbl} DROP COLUMN {name};"));
        }
        for (name, &nid1) in &m1 {
            let Some(&nid2) = m2.get(name) else { continue };
            match (r1.contains(name), r2.contains(name)) {
                (true, false) => safe_ddl.push(format!(
                    "ALTER TABLE {tbl} ALTER COLUMN {name} DROP NOT NULL;"
                )),
                (false, true) => {
                    requires_data_scan = true;
                    exp.push(format!("ALTER TABLE {tbl} ADD CONSTRAINT chk_{tbl}_{name}_nn CHECK ({name} IS NOT NULL) NOT VALID;"));
                    bkf.push(format!(
                        "-- Backfill NULLs in `{tbl}.{name}` and run Tier 2 scan"
                    ));
                    ctr.push(format!(
                        "ALTER TABLE {tbl} VALIDATE CONSTRAINT chk_{tbl}_{name}_nn;"
                    ));
                    ctr.push(format!(
                        "ALTER TABLE {tbl} ALTER COLUMN {name} SET NOT NULL;"
                    ));
                }
                _ => {}
            }
            let ptr = format!("/properties/{name}");
            if let Some(f) = report.findings.iter().find(|f| f.pointer == ptr) {
                let ty2 = infer_sql_type(new, nid2);
                if f.classification == CompatVerdict::Compatible {
                    if infer_sql_type(old, nid1) != ty2 {
                        safe_ddl.push(format!("ALTER TABLE {tbl} ALTER COLUMN {name} TYPE {ty2};"));
                    }
                } else {
                    requires_data_scan = true;
                    exp.push(format!("ALTER TABLE {tbl} ADD COLUMN {name}__v2 {ty2};"));
                    bkf.push(format!("-- Dual-write & backfill `{tbl}.{name}` -> `{name}__v2`; verify with Tier 2"));
                    ctr.push(format!("ALTER TABLE {tbl} DROP COLUMN {name}; ALTER TABLE {tbl} RENAME COLUMN {name}__v2 TO {name};"));
                }
            }
        }
    } else if requires_data_scan {
        exp.push(format!("-- Phase 1: deploy dual-schema reader for `{tbl}`"));
        bkf.push(format!(
            "-- Phase 2: backfill `{tbl}` payloads and verify via Tier 2 schema check"
        ));
        ctr.push(format!("-- Phase 3: enforce new `{tbl}` schema strictly"));
    }

    let phases = if exp.is_empty() && bkf.is_empty() && ctr.is_empty() {
        Vec::new()
    } else {
        vec![
            MigrationPhase {
                phase: 1,
                description: String::from("Expand: add nullable shadow columns/constraints"),
                sql: exp,
            },
            MigrationPhase {
                phase: 2,
                description: String::from("Backfill & Tier 2 Data Scan: migrate and verify rows"),
                sql: bkf,
            },
            MigrationPhase {
                phase: 3,
                description: String::from("Contract: validate constraints and swap/drop columns"),
                sql: ctr,
            },
        ]
    };
    MigrationPlan {
        safe_ddl,
        phases,
        requires_data_scan,
    }
}

// ============================================================================
// Internal Correlation & Classification Helpers
// ============================================================================

fn check_dir(
    mode: CompatMode,
    bwd: impl FnOnce() -> SubsumptionVerdict,
    fwd: impl FnOnce() -> SubsumptionVerdict,
) -> SubsumptionVerdict {
    match mode {
        CompatMode::Backward => bwd(),
        CompatMode::Forward => fwd(),
        CompatMode::Full => {
            let v = bwd();
            if v.is_yes() { fwd() } else { v }
        }
    }
}

fn check_directional(
    old: &SchemaDoc,
    new: &SchemaDoc,
    mode: CompatMode,
    opts: &SubsumptionOptions,
) -> SubsumptionVerdict {
    check_dir(
        mode,
        || is_subschema(old, new, opts),
        || is_subschema(new, old, opts),
    )
}

fn check_directional_nodes(
    old: &SchemaDoc,
    n1: SchemaNodeId,
    new: &SchemaDoc,
    n2: SchemaNodeId,
    mode: CompatMode,
    opts: &SubsumptionOptions,
) -> SubsumptionVerdict {
    check_dir(
        mode,
        || is_subschema_nodes(old, n1, new, n2, opts),
        || is_subschema_nodes(new, n2, old, n1, opts),
    )
}

fn collect_structural_findings(
    old: &SchemaDoc,
    new: &SchemaDoc,
    mode: CompatMode,
    opts: &SubsumptionOptions,
    out: &mut Vec<ImpactFinding>,
) {
    let (Some(o1), Some(o2)) = (root_object_spec(old), root_object_spec(new)) else {
        return;
    };
    let (map1, map2, req1, req2) = (
        prop_map(old, o1),
        prop_map(new, o2),
        req_set(old, o1),
        req_set(new, o2),
    );
    let mut push = |pointer, kind, classification, verdict, summary| {
        out.push(ImpactFinding {
            pointer,
            change_kind: String::from(kind),
            classification,
            verdict,
            summary,
        });
    };
    for (diff, kind, compat_mode, msg) in [
        (
            req2.difference(&req1).collect::<Vec<_>>(),
            "required_added",
            CompatMode::Forward,
            "became required",
        ),
        (
            req1.difference(&req2).collect::<Vec<_>>(),
            "required_removed",
            CompatMode::Backward,
            "is no longer required",
        ),
    ] {
        for name in diff {
            let v = check_directional(old, new, mode, opts);
            let cls = if mode == compat_mode {
                CompatVerdict::Compatible
            } else {
                verdict_to_compat(&v)
            };
            push(
                format!("/required/{name}"),
                kind,
                cls,
                v,
                format!("property `{name}` {msg}"),
            );
        }
    }
    for name in map2.keys().filter(|k| !map1.contains_key(*k)) {
        let is_req = req2.contains(name);
        let v = check_directional(old, new, mode, opts);
        let cls = if (is_req && mode != CompatMode::Forward)
            || (mode != CompatMode::Backward && !v.is_yes())
        {
            verdict_to_compat(&v)
        } else {
            CompatVerdict::Compatible
        };
        let adj = if is_req { "required" } else { "optional" };
        push(
            format!("/properties/{name}"),
            "property_added",
            cls,
            v,
            format!("added {adj} property `{name}`"),
        );
    }
    for name in map1.keys().filter(|k| !map2.contains_key(*k)) {
        let v = check_directional(old, new, mode, opts);
        push(
            format!("/properties/{name}"),
            "property_removed",
            verdict_to_compat(&v),
            v,
            format!("removed property `{name}`"),
        );
    }
    for (name, &nid1) in &map1 {
        let Some(&nid2) = map2.get(name) else {
            continue;
        };
        let bwd = is_subschema_nodes(old, nid1, new, nid2, opts);
        let fwd = is_subschema_nodes(new, nid2, old, nid1, opts);
        if bwd.is_yes() && fwd.is_yes() {
            continue;
        }
        let v = check_directional_nodes(old, nid1, new, nid2, mode, opts);
        let kind = match (bwd.is_yes(), fwd.is_yes()) {
            (true, false) => "constraint_widened",
            (false, true) => "constraint_tightened",
            _ => "constraint_changed",
        };
        let summary = describe_verdict(&format!("property `{name}` ({kind})"), mode, &v);
        push(
            format!("/properties/{name}"),
            kind,
            verdict_to_compat(&v),
            v,
            summary,
        );
    }
}

fn verdict_to_compat(v: &SubsumptionVerdict) -> CompatVerdict {
    match v {
        SubsumptionVerdict::Yes => CompatVerdict::Compatible,
        SubsumptionVerdict::No(_) => CompatVerdict::Breaking,
        SubsumptionVerdict::Unknown(_) => CompatVerdict::ReviewRequired,
    }
}

fn aggregate_compat(overall: &SubsumptionVerdict, findings: &[ImpactFinding]) -> CompatVerdict {
    let mut best = verdict_to_compat(overall);
    for f in findings {
        if f.classification > best {
            best = f.classification;
        }
    }
    best
}

fn describe_verdict(subject: &str, mode: CompatMode, verdict: &SubsumptionVerdict) -> String {
    match verdict {
        SubsumptionVerdict::Yes => format!("{subject} is {mode:?}-compatible"),
        SubsumptionVerdict::No(ce) => format!(
            "{subject} breaks {mode:?} compatibility (rule `{}`; witness: {})",
            ce.violated_rule, ce.witness_json
        ),
        SubsumptionVerdict::Unknown(reason) => {
            format!("{subject} requires manual review ({mode:?}): {reason:?}")
        }
    }
}

fn root_object_spec(doc: &SchemaDoc) -> Option<&ObjectSpec> {
    let mut id = doc.root;
    for _ in 0..16 {
        match doc.constraint(id) {
            Constraint::Object(o) => return Some(o),
            Constraint::StaticRef { target, .. } => id = target,
            Constraint::AllOf(list) => {
                for &cid in list {
                    if let Constraint::Object(o) = doc.constraint(cid) {
                        return Some(o);
                    }
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

fn prop_map(doc: &SchemaDoc, obj: &ObjectSpec) -> BTreeMap<String, SchemaNodeId> {
    let mut m = BTreeMap::new();
    for p in &obj.props {
        if let Some(name) = doc.sym(p.name) {
            m.insert(String::from(name), p.schema);
        }
    }
    m
}

fn req_set(doc: &SchemaDoc, obj: &ObjectSpec) -> BTreeSet<String> {
    obj.required
        .iter()
        .filter_map(|&s| doc.sym(s).map(String::from))
        .collect()
}

fn infer_table_name(doc: &SchemaDoc) -> Option<String> {
    let m = doc.meta.get(&doc.root)?;
    let sym = m.name_hint.or(m.title)?;
    doc.sym(sym).map(String::from)
}

fn infer_sql_type(doc: &SchemaDoc, mut id: SchemaNodeId) -> String {
    for _ in 0..8 {
        if let Constraint::StaticRef { target, .. } = doc.constraint(id) {
            id = target;
            continue;
        }
        break;
    }
    let Some(node) = doc.node(id) else {
        return String::from("JSONB");
    };
    let non_null = node.types.without(SchemaType::NULL);
    if non_null == SchemaType::BOOL {
        return String::from("BOOLEAN");
    }
    if non_null.without(SchemaType::SEMANTIC_INT).is_empty() && !non_null.is_empty() {
        return String::from("BIGINT");
    }
    if non_null.without(SchemaType::JSON_NUM).is_empty() && !non_null.is_empty() {
        if let Constraint::Numeric(ns) = doc.constraint(id)
            && let (Some(p), Some(s)) = (ns.max_total_digits, ns.max_fraction_digits)
        {
            return format!("NUMERIC({p}, {s})");
        }
        return String::from("DOUBLE PRECISION");
    }
    if non_null == SchemaType::STRING {
        if let Constraint::String(ss) = doc.constraint(id)
            && let Some(mx) = ss.max_len_chars
        {
            return format!("VARCHAR({mx})");
        }
        return String::from("TEXT");
    }
    if non_null == SchemaType::BINARY {
        return String::from("BYTEA");
    }
    String::from("JSONB")
}

fn diff_op_path(op: &DiffOp) -> &str {
    match op {
        DiffOp::Add { path, .. }
        | DiffOp::Remove { path }
        | DiffOp::Replace { path, .. }
        | DiffOp::Move { path, .. }
        | DiffOp::Copy { path, .. }
        | DiffOp::Test { path, .. } => path.as_str(),
    }
}

fn classify_diff_op(op: &DiffOp, path: &str) -> &'static str {
    let (a, r, c) = if path.contains("/required") {
        ("required_added", "required_removed", "required_changed")
    } else if path.contains("/properties/") {
        ("property_added", "property_removed", "constraint_changed")
    } else {
        (
            "constraint_added",
            "constraint_removed",
            "constraint_changed",
        )
    };
    match op {
        DiffOp::Add { .. } => a,
        DiffOp::Remove { .. } => r,
        _ => c,
    }
}

/// Maps a JSON Schema diff pointer like `/properties/age/minimum` to its tightest enclosing
/// schema container (`/properties/age`), or `""` for root keywords.
fn tightest_enclosing_container(path: &str) -> String {
    let mut segs = path.split('/').filter(|s| !s.is_empty());
    match (segs.next(), segs.next()) {
        (
            Some(
                s0 @ ("properties" | "$defs" | "definitions" | "patternProperties"
                | "dependentSchemas" | "prefixItems" | "allOf" | "anyOf" | "oneOf"),
            ),
            Some(s1),
        ) => format!("/{s0}/{s1}"),
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::schema::{EmptyResolver, load_ddl_schema};

    #[test]
    fn backward_forward_full_compat_and_migration_plan() {
        // Closed schema (additionalProperties: false): adding optional `email` + widening `bio` is Backward-compatible!
        let v1 = br##"{
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "users",
            "type": "object",
            "required": ["id"],
            "properties": {
                "id": { "type": "integer", "minimum": 1 },
                "bio": { "type": "string", "maxLength": 100 }
            },
            "additionalProperties": false
        }"##;
        let v2_safe = br##"{
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "users",
            "type": "object",
            "required": ["id"],
            "properties": {
                "id": { "type": "integer", "minimum": 1 },
                "bio": { "type": "string", "maxLength": 200 },
                "email": { "type": "string", "maxLength": 128 }
            },
            "additionalProperties": false
        }"##;
        let rep_bwd = analyze_json_schema_impact(
            v1,
            v2_safe,
            CompatMode::Backward,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
            &SubsumptionOptions::default(),
        )
        .unwrap();
        assert_eq!(rep_bwd.verdict, CompatVerdict::Compatible, "{rep_bwd:?}");
        assert!(rep_bwd.overall.is_yes());
        assert!(!rep_bwd.migration.requires_data_scan);
        assert!(
            rep_bwd
                .migration
                .safe_ddl
                .iter()
                .any(|s| s.contains("ADD COLUMN email VARCHAR(128)"))
        );

        // Open schema: adding a typed optional property `email` IS breaking under Backward mode
        // because old instances could carry `{"id":1,"email":null}`!
        let open_v1 =
            br##"{"type":"object","required":["id"],"properties":{"id":{"type":"integer"}}}"##;
        let open_v2 = br##"{"type":"object","required":["id"],"properties":{"id":{"type":"integer"},"email":{"type":"string"}}}"##;
        let rep_open = analyze_json_schema_impact(
            open_v1,
            open_v2,
            CompatMode::Backward,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
            &SubsumptionOptions::default(),
        )
        .unwrap();
        assert_eq!(rep_open.verdict, CompatVerdict::Breaking);
        assert!(rep_open.overall.is_no());

        // Under Forward mode, v2 -> v1 is breaking (e.g. `email` or bio length > 100 fails v1)!
        let rep_fwd = analyze_json_schema_impact(
            v1,
            v2_safe,
            CompatMode::Forward,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
            &SubsumptionOptions::default(),
        )
        .unwrap();
        assert_eq!(rep_fwd.verdict, CompatVerdict::Breaking);
        assert!(rep_fwd.overall.is_no());

        // v3 adds a REQUIRED column `tenant_id` and tightens `id` minimum -> Breaking Backward + 3-phase plan!
        let v3_break = br##"{
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "users",
            "type": "object",
            "required": ["id", "tenant_id"],
            "properties": {
                "id": { "type": "integer", "minimum": 10 },
                "bio": { "type": "string", "maxLength": 100 },
                "tenant_id": { "type": "string", "maxLength": 64 }
            },
            "additionalProperties": false
        }"##;
        let rep_full = analyze_json_schema_impact(
            v1,
            v3_break,
            CompatMode::Full,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
            &SubsumptionOptions::default(),
        )
        .unwrap();
        assert_eq!(rep_full.verdict, CompatVerdict::Breaking);
        assert!(rep_full.migration.requires_data_scan);
        assert_eq!(rep_full.migration.phases.len(), 3);
        assert!(
            rep_full.migration.phases[0]
                .sql
                .iter()
                .any(|s| s.contains("ADD COLUMN tenant_id"))
        );
        assert!(
            rep_full.migration.phases[2]
                .sql
                .iter()
                .any(|s| s.contains("SET NOT NULL"))
        );
    }

    #[test]
    fn ddl_impact_detects_safe_widening_and_opaque_review_required() {
        let d1 = load_ddl_schema(
            "CREATE TABLE orders (id BIGINT NOT NULL, qty INT NOT NULL CHECK (qty >= 1))",
        )
        .unwrap();
        let d2 = load_ddl_schema("CREATE TABLE orders (id BIGINT NOT NULL, qty INT NOT NULL CHECK (qty >= 0), note TEXT)").unwrap();
        let rep = analyze_impact(
            &d1,
            &d2,
            CompatMode::Backward,
            &SubsumptionOptions::default(),
        );
        assert_eq!(rep.verdict, CompatVerdict::Compatible);
        assert!(
            rep.migration
                .safe_ddl
                .iter()
                .any(|s| s.contains("ADD COLUMN note TEXT"))
        );

        let d3 = load_ddl_schema(
            "CREATE TABLE orders (id BIGINT NOT NULL, qty INT NOT NULL, CHECK (qty >= id))",
        )
        .unwrap();
        let rep_opq = analyze_impact(
            &d1,
            &d3,
            CompatMode::Backward,
            &SubsumptionOptions::default(),
        );
        assert_eq!(rep_opq.verdict, CompatVerdict::ReviewRequired);
        assert!(rep_opq.migration.requires_data_scan);
    }
}
