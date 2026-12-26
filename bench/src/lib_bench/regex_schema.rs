//! Regex / PEG log extraction (`stury` PEG vs `regex` crate) and JSON Schema validation
//! (Tier 1 streaming + Tier 2 complex: `stury` vs `boon` vs `jsonschema` crate).

use std::fs;
use std::path::Path;

use stury::engine::auto::{PegEngine, PegLimits, PegScratch};
use stury::lang::peg;
use stury::ops::schema::{
    EmptyResolver, SchemaLoadOptions, ValidateOptions, ValidateScratch, parse_json_schema,
    validate_json_bytes,
};

use crate::model::CaseRecord;
use crate::timing::{BenchConfig, ProbeOutcome, check_case_parity, measure_lib};

pub fn run(fixtures_dir: &Path, cfg: BenchConfig) -> Result<Vec<CaseRecord>, String> {
    let mut cases = Vec::new();
    let stury_ver = stury::VERSION;

    // 1. Regex / PEG log extraction over 35,000 HTTP access log lines
    {
        let data = fs::read(fixtures_dir.join("access.log"))
            .map_err(|e| format!("read access.log: {e}"))?;
        let text = std::str::from_utf8(&data).map_err(|e| format!("utf8 access.log: {e}"))?;
        let len = data.len() as u64;

        // Parse each line and count 5xx responses (status >= 500) + sum latency_ms.
        let grammar = r#"
            line <- { [0-9T:\-Z]+ ' ' [0-9.]+ ' ' [A-Z]+ ' ' [^ ]+ ' status=' status: num ' latency_ms=' lat: num }
            num := [0-9]+ :int
        "#;
        let prog = peg::compile(grammar).map_err(|e| format!("peg compile: {e}"))?;
        let engine = PegEngine::new(prog).map_err(|e| format!("peg engine: {e}"))?;
        let lim = PegLimits::default();

        let re = regex::Regex::new(
            r"^[0-9T:\-Z]+ [0-9.]+ [A-Z]+ [^ ]+ status=([0-9]+) latency_ms=([0-9]+)$",
        )
        .map_err(|e| format!("regex compile: {e}"))?;

        let mut entries = Vec::new();
        entries.push(measure_lib("stury-peg", Some(stury_ver), len, cfg, || {
            let mut sc = PegScratch::new();
            let mut err_count = 0u64;
            let mut lat_sum = 0u64;
            for line in data.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
                let res = engine
                    .parse_to_tape(line, true, &lim, &mut sc)
                    .expect("peg parse");
                let nodes = res.tape.nodes();
                let mut status = 0u64;
                let mut lat = 0u64;
                let mut i = 1usize;
                while i + 1 < nodes.len() {
                    let key = res.tape.raw_bytes(nodes[i]).unwrap_or_default();
                    let val_node = nodes[i + 1];
                    let n = match val_node.kind() {
                        Some(stury::model::NodeKind::Int) => val_node.lo(),
                        Some(stury::model::NodeKind::Uint) => val_node.lo(),
                        Some(stury::model::NodeKind::Number) => res
                            .tape
                            .raw_bytes(val_node)
                            .and_then(|b| std::str::from_utf8(b).ok())
                            .and_then(|s| s.parse().ok())
                            .unwrap_or(0),
                        _ => 0,
                    };
                    if key == b"status" {
                        status = n;
                    } else if key == b"lat" {
                        lat = n;
                    }
                    i += 2;
                }
                if status >= 500 {
                    err_count += 1;
                    lat_sum += lat;
                }
            }
            ProbeOutcome::checksum(err_count ^ (lat_sum << 16))
        }));
        entries.push(measure_lib("regex", Some("1"), len, cfg, || {
            let mut err_count = 0u64;
            let mut lat_sum = 0u64;
            for line in text.lines() {
                if let Some(caps) = re.captures(line) {
                    let status: u64 = caps[1].parse().unwrap_or(0);
                    if status >= 500 {
                        err_count += 1;
                        lat_sum += caps[2].parse::<u64>().unwrap_or(0);
                    }
                }
            }
            ProbeOutcome::checksum(err_count ^ (lat_sum << 16))
        }));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "regex_schema".into(),
            case_id: "log_extract_35k".into(),
            description: "Structured log extraction (status>=500 + latency sum) over 35,000 lines (stury PEG vs regex crate)".into(),
            input_bytes: len,
            parity,
            extra_note: None,
            entries,
        });
    }

    // 2. JSON Schema Validation: Tier 1 (streaming) & Tier 2 (oneOf/pattern/uniqueItems)
    let inst_raw = fs::read(fixtures_dir.join("schema/events_valid.ndjson"))
        .map_err(|e| format!("read events_valid.ndjson: {e}"))?;
    let inst_lines: Vec<&[u8]> = inst_raw
        .split(|&b| b == b'\n')
        .filter(|l| !l.is_empty())
        .collect();
    let inst_len = inst_raw.len() as u64;

    // Pre-parsed serde_json values for peers that require DOM input (and also measure end-to-end bytes!)
    for (case_id, schema_file, desc) in [
        (
            "schema_tier1_4000",
            "schema/events.schema.json",
            "JSON Schema Draft 2020-12 Tier 1 validation over 4,000 JSON docs (end-to-end bytes)",
        ),
        (
            "schema_tier2_4000",
            "schema/events_tier2.schema.json",
            "JSON Schema Draft 2020-12 Tier 2 (oneOf/pattern/uniqueItems) over 4,000 JSON docs",
        ),
    ] {
        let schema_bytes = fs::read(fixtures_dir.join(schema_file))
            .map_err(|e| format!("read {schema_file}: {e}"))?;
        let stury_doc =
            parse_json_schema(&schema_bytes, &SchemaLoadOptions::default(), &EmptyResolver)
                .map_err(|e| format!("stury parse_json_schema: {e}"))?;

        let schema_val: serde_json::Value =
            serde_json::from_slice(&schema_bytes).map_err(|e| format!("serde_json schema: {e}"))?;

        // Compile boon schema
        let mut boon_schemas = boon::Schemas::new();
        let mut boon_compiler = boon::Compiler::new();
        boon_compiler
            .add_resource("events.schema.json", schema_val.clone())
            .map_err(|e| format!("boon add_resource: {e}"))?;
        let boon_idx = boon_compiler
            .compile("events.schema.json", &mut boon_schemas)
            .map_err(|e| format!("boon compile: {e}"))?;

        // Compile jsonschema validator
        let js_validator = jsonschema::validator_for(&schema_val)
            .map_err(|e| format!("jsonschema compile: {e}"))?;

        let mut entries = Vec::new();
        entries.push(measure_lib("stury", Some(stury_ver), inst_len, cfg, || {
            let mut sc = ValidateScratch::new();
            let opts = ValidateOptions::fail_fast();
            let mut valid = 0u64;
            for line in &inst_lines {
                let rep = validate_json_bytes(&stury_doc, line, &opts, &mut sc);
                if rep.valid {
                    valid += 1;
                }
            }
            ProbeOutcome::count(valid)
        }));
        entries.push(measure_lib("boon", Some("0.6"), inst_len, cfg, || {
            let mut valid = 0u64;
            for line in &inst_lines {
                let val: serde_json::Value = serde_json::from_slice(line).expect("serde_json inst");
                if boon_schemas.validate(&val, boon_idx).is_ok() {
                    valid += 1;
                }
            }
            ProbeOutcome::count(valid)
        }));
        entries.push(measure_lib(
            "jsonschema",
            Some("0.61"),
            inst_len,
            cfg,
            || {
                let mut valid = 0u64;
                for line in &inst_lines {
                    let val: serde_json::Value =
                        serde_json::from_slice(line).expect("serde_json inst");
                    if js_validator.is_valid(&val) {
                        valid += 1;
                    }
                }
                ProbeOutcome::count(valid)
            },
        ));

        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "regex_schema".into(),
            case_id: case_id.into(),
            description: desc.into(),
            input_bytes: inst_len,
            parity,
            extra_note: None,
            entries,
        });
    }

    Ok(cases)
}
