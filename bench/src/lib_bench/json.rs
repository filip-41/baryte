//! JSON, NDJSON, typed `#[derive(SturyDecode)]`, and zero-DOM serde library benchmarks
//! comparing `stury` against `serde_json` and `sonic-rs`.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::Deserialize;
use stury::SturyDecode;
use stury::formats::json::{self, Framing, StreamOptions};
use stury::host::{InlineExecutor, NeverCancel, ThreadPoolExecutor};
use stury::model::columnar::ScalarValue;
use stury::ops::query::{NdjsonTableSource, QueryEngine};

use crate::model::CaseRecord;
use crate::timing::{BenchConfig, ProbeOutcome, check_case_parity, measure_lib};

#[derive(Debug, Deserialize, SturyDecode)]
struct LogDoc {
    cluster: String,
    records: Vec<LogRecord>,
}

#[derive(Debug, Deserialize, SturyDecode)]
struct LogRecord {
    id: i64,
    ts: i64,
    service: String,
    level: String,
    region: String,
    status: i64,
    latency_ms: f64,
    bytes: i64,
    ok: bool,
    tags: Vec<String>,
}

#[derive(Debug, Deserialize, SturyDecode)]
struct NdLogRecord {
    status: i64,
    bytes: i64,
}

fn digest_log_doc(doc: &LogDoc) -> u64 {
    let mut sum = doc.cluster.len() as u64 ^ (doc.records.len() as u64);
    for r in &doc.records {
        sum = sum
            .wrapping_add(r.id as u64)
            .wrapping_add(r.ts as u64)
            .wrapping_add(r.status as u64)
            .wrapping_add(r.bytes as u64)
            .wrapping_add(r.service.len() as u64)
            .wrapping_add(r.level.len() as u64)
            .wrapping_add(r.region.len() as u64)
            .wrapping_add(r.tags.len() as u64)
            .wrapping_add(u64::from(r.ok))
            .wrapping_add((r.latency_ms * 10.0) as u64);
    }
    sum
}

pub fn run(fixtures_dir: &Path, cfg: BenchConfig) -> Result<Vec<CaseRecord>, String> {
    let mut cases = Vec::new();
    let stury_ver = stury::VERSION;

    // 1. JSON validate & DOM build on logs.json + downloaded simdjson-data corpora if present
    let mut json_inputs: Vec<(&str, std::path::PathBuf)> =
        vec![("logs", fixtures_dir.join("logs.json"))];
    for (name, rel) in [
        ("twitter", "corpus/twitter.json"),
        ("citm_catalog", "corpus/citm_catalog.json"),
        ("canada", "corpus/canada.json"),
    ] {
        let p = fixtures_dir.join(rel);
        if p.exists() {
            json_inputs.push((name, p));
        }
    }

    for (name, path) in &json_inputs {
        let data = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let len = data.len() as u64;

        // 1a. Validate (strict RFC 8259)
        let mut entries = Vec::new();
        entries.push(measure_lib("stury", Some(stury_ver), len, cfg, || {
            json::validate(&data).expect("stury validate");
            ProbeOutcome::count(len)
        }));
        entries.push(measure_lib("sonic-rs", Some("0.5"), len, cfg, || {
            let _: serde::de::IgnoredAny = sonic_rs::from_slice(&data).expect("sonic-rs validate");
            ProbeOutcome::count(len)
        }));
        entries.push(measure_lib("serde_json", Some("1"), len, cfg, || {
            let _: serde::de::IgnoredAny =
                serde_json::from_slice(&data).expect("serde_json validate");
            ProbeOutcome::count(len)
        }));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "json".into(),
            case_id: format!("validate_{name}"),
            description: format!("Strict JSON validation on {name}.json"),
            input_bytes: len,
            parity,
            extra_note: None,
            entries,
        });

        // 1b. DOM / Tape build (exact top-level element count parity)
        let mut entries = Vec::new();
        entries.push(measure_lib("stury", Some(stury_ver), len, cfg, || {
            let tape = json::build(&data).expect("stury build");
            let top = tape.container_len(0).unwrap_or(0) as u64;
            ProbeOutcome::count(top)
        }));
        entries.push(measure_lib("sonic-rs", Some("0.5"), len, cfg, || {
            let v: sonic_rs::Value = sonic_rs::from_slice(&data).expect("sonic-rs DOM");
            let top = sonic_top_len(&v);
            ProbeOutcome::count(top)
        }));
        entries.push(measure_lib("serde_json", Some("1"), len, cfg, || {
            let v: serde_json::Value = serde_json::from_slice(&data).expect("serde_json DOM");
            let top = match &v {
                serde_json::Value::Object(m) => m.len() as u64,
                serde_json::Value::Array(a) => a.len() as u64,
                _ => 0,
            };
            ProbeOutcome::count(top)
        }));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "json".into(),
            case_id: format!("dom_build_{name}"),
            description: format!("JSON tape/DOM parse on {name}.json"),
            input_bytes: len,
            parity,
            extra_note: None,
            entries,
        });
    }

    // 2. Typed Rust struct decode: #[derive(SturyDecode)], zero-DOM serde_bridge, sonic-rs, serde_json
    {
        let data =
            fs::read(fixtures_dir.join("logs.json")).map_err(|e| format!("read logs.json: {e}"))?;
        let len = data.len() as u64;
        let mut entries = Vec::new();
        entries.push(measure_lib("stury", Some(stury_ver), len, cfg, || {
            let doc: LogDoc = stury::from_json_slice(&data).expect("SturyDecode");
            ProbeOutcome::checksum(digest_log_doc(&doc))
        }));
        entries.push(measure_lib(
            "stury-serde-bridge",
            Some(stury_ver),
            len,
            cfg,
            || {
                let doc: LogDoc =
                    stury::serde_bridge::from_json_slice(&data).expect("stury serde_bridge");
                ProbeOutcome::checksum(digest_log_doc(&doc))
            },
        ));
        entries.push(measure_lib("sonic-rs", Some("0.5"), len, cfg, || {
            let doc: LogDoc = sonic_rs::from_slice(&data).expect("sonic-rs typed");
            ProbeOutcome::checksum(digest_log_doc(&doc))
        }));
        entries.push(measure_lib("serde_json", Some("1"), len, cfg, || {
            let doc: LogDoc = serde_json::from_slice(&data).expect("serde_json typed");
            ProbeOutcome::checksum(digest_log_doc(&doc))
        }));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "json".into(),
            case_id: "typed_decode_logs".into(),
            description: "Typed struct decode of 8,000 log records (SturyDecode vs zero-DOM serde vs sonic-rs vs serde_json)".into(),
            input_bytes: len,
            parity,
            extra_note: None,
            entries,
        });
    }

    // 3. NDJSON stream validation (1t & mt) vs line-by-line sonic-rs & serde_json
    {
        let data = fs::read(fixtures_dir.join("logs.ndjson"))
            .map_err(|e| format!("read logs.ndjson: {e}"))?;
        let len = data.len() as u64;
        let pool = ThreadPoolExecutor::new(0);
        let mut entries = Vec::new();

        entries.push(measure_lib("stury-1t", Some(stury_ver), len, cfg, || {
            let stats = json::validate_stream(
                &data,
                Framing::Ndjson,
                StreamOptions::default(),
                &InlineExecutor,
                &NeverCancel,
            )
            .expect("stury ndjson validate 1t");
            ProbeOutcome::count(stats.emitted)
        }));
        entries.push(measure_lib("stury", Some(stury_ver), len, cfg, || {
            let stats = json::validate_stream(
                &data,
                Framing::Ndjson,
                StreamOptions::default(),
                &pool,
                &NeverCancel,
            )
            .expect("stury ndjson validate mt");
            ProbeOutcome::count(stats.emitted)
        }));
        entries.push(measure_lib("sonic-rs", Some("0.5"), len, cfg, || {
            let mut n = 0u64;
            for line in data.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
                let _: serde::de::IgnoredAny = sonic_rs::from_slice(line).expect("sonic-rs line");
                n += 1;
            }
            ProbeOutcome::count(n)
        }));
        entries.push(measure_lib("serde_json", Some("1"), len, cfg, || {
            let mut n = 0u64;
            for line in data.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
                let _: serde::de::IgnoredAny =
                    serde_json::from_slice(line).expect("serde_json line");
                n += 1;
            }
            ProbeOutcome::count(n)
        }));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "json".into(),
            case_id: "ndjson_validate_20k".into(),
            description: "NDJSON stream validation over 20,000 log lines (1t & parallel vs sonic-rs & serde_json)".into(),
            input_bytes: len,
            parity,
            extra_note: None,
            entries,
        });

        // 4. Columnar NDJSON aggregation (SUM(bytes) WHERE status = 503)
        let ndjson_ra: Arc<dyn stury::host::ReadAt> =
            Arc::new(stury::host::OwnedReadAt::new(Arc::from(data.as_slice())));
        let mut entries = Vec::new();
        entries.push(measure_lib("stury", Some(stury_ver), len, cfg, || {
            let src =
                NdjsonTableSource::from_read_at(Arc::clone(&ndjson_ra)).expect("ndjson source");
            let res = QueryEngine::new()
                .with_primary(Arc::new(src))
                .query_sql_serial("SELECT SUM(bytes) FROM input WHERE status = 503")
                .expect("ndjson sql");
            let sum = match res.rows().first().and_then(|r| r.first()) {
                Some(ScalarValue::Int64(v)) => *v as u64,
                Some(ScalarValue::Int128(v)) => *v as u64,
                Some(ScalarValue::UInt64(v)) => *v,
                Some(ScalarValue::Decimal128 {
                    value, scale: 0, ..
                }) => *value as u64,
                Some(ScalarValue::Float64(v)) => v.round() as u64,
                _ => 0,
            };
            ProbeOutcome::count(sum)
        }));
        entries.push(measure_lib("sonic-rs", Some("0.5"), len, cfg, || {
            let mut sum = 0i64;
            for line in data.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
                let r: NdLogRecord = sonic_rs::from_slice(line).expect("sonic-rs nd");
                if r.status == 503 {
                    sum += r.bytes;
                }
            }
            ProbeOutcome::count(sum as u64)
        }));
        entries.push(measure_lib("serde_json", Some("1"), len, cfg, || {
            let mut sum = 0i64;
            for line in data.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
                let r: NdLogRecord = serde_json::from_slice(line).expect("serde_json nd");
                if r.status == 503 {
                    sum += r.bytes;
                }
            }
            ProbeOutcome::count(sum as u64)
        }));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "json".into(),
            case_id: "ndjson_columnar_sum".into(),
            description: "Columnar NDJSON filtered aggregation SUM(bytes) WHERE status=503".into(),
            input_bytes: len,
            parity,
            extra_note: None,
            entries,
        });
    }

    Ok(cases)
}

fn sonic_top_len(v: &sonic_rs::Value) -> u64 {
    use sonic_rs::JsonContainerTrait as _;
    if let Some(o) = v.as_object() {
        o.len() as u64
    } else if let Some(a) = v.as_array() {
        a.len() as u64
    } else {
        0
    }
}
