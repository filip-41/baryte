//! Binary & spreadsheet library benchmarks (CBOR, MessagePack, XLSX, ODS) comparing
//! `stury` against `ciborium`, `rmp-serde`, and `calamine`.

use std::fs;
use std::io::Cursor;
use std::path::Path;

use calamine::{Ods, Reader as _, Xlsx, open_workbook_from_rs};
use stury::formats::cbor;
use stury::formats::msgpack;
use stury::formats::sheet::{SheetReadOptions, SheetReader};

use crate::model::CaseRecord;
use crate::timing::{BenchConfig, ProbeOutcome, check_case_parity, measure_lib};

pub fn run(fixtures_dir: &Path, cfg: BenchConfig) -> Result<Vec<CaseRecord>, String> {
    let mut cases = Vec::new();
    let stury_ver = stury::VERSION;

    // 1. CBOR decode: stury vs ciborium
    {
        let data =
            fs::read(fixtures_dir.join("logs.cbor")).map_err(|e| format!("read logs.cbor: {e}"))?;
        let len = data.len() as u64;

        let mut entries = Vec::new();
        entries.push(measure_lib("stury", Some(stury_ver), len, cfg, || {
            let doc = cbor::parse(&data).expect("stury cbor");
            let top = doc.tape.container_len(0).unwrap_or(0) as u64;
            ProbeOutcome::count(top)
        }));
        entries.push(measure_lib("ciborium", Some("0.2"), len, cfg, || {
            let val: ciborium::Value =
                ciborium::from_reader(data.as_slice()).expect("ciborium parse");
            let top = match val {
                ciborium::Value::Map(m) => m.len() as u64,
                ciborium::Value::Array(a) => a.len() as u64,
                _ => 0,
            };
            ProbeOutcome::count(top)
        }));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "binary_sheet".into(),
            case_id: "cbor_decode_4000".into(),
            description: "RFC 8949 CBOR decode of 4,000 structured records (stury vs ciborium)"
                .into(),
            input_bytes: len,
            parity,
            extra_note: None,
            entries,
        });
    }

    // 2. MessagePack decode: stury vs rmp-serde
    {
        let data = fs::read(fixtures_dir.join("logs.msgpack"))
            .map_err(|e| format!("read logs.msgpack: {e}"))?;
        let len = data.len() as u64;

        let mut entries = Vec::new();
        entries.push(measure_lib("stury", Some(stury_ver), len, cfg, || {
            let doc = msgpack::parse(&data).expect("stury msgpack");
            let top = doc.tape.container_len(0).unwrap_or(0) as u64;
            ProbeOutcome::count(top)
        }));
        entries.push(measure_lib("rmp-serde", Some("1.3"), len, cfg, || {
            let val: serde_json::Value = rmp_serde::from_slice(&data).expect("rmp-serde parse");
            let top = match &val {
                serde_json::Value::Object(m) => m.len() as u64,
                serde_json::Value::Array(a) => a.len() as u64,
                _ => 0,
            };
            ProbeOutcome::count(top)
        }));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "binary_sheet".into(),
            case_id: "msgpack_decode_4000".into(),
            description: "MessagePack decode of 4,000 structured records (stury vs rmp-serde)"
                .into(),
            input_bytes: len,
            parity,
            extra_note: None,
            entries,
        });
    }

    // 3. XLSX workbook read: stury vs calamine
    {
        let data = fs::read(fixtures_dir.join("workbook.xlsx"))
            .map_err(|e| format!("read workbook.xlsx: {e}"))?;
        let len = data.len() as u64;

        let mut entries = Vec::new();
        entries.push(measure_lib("stury", Some(stury_ver), len, cfg, || {
            let reader = SheetReader::open(&data).expect("stury xlsx open");
            let (_, batches) = reader
                .read_batches(&SheetReadOptions::default())
                .expect("stury xlsx batches");
            let rows: u64 = batches.iter().map(|b| b.len() as u64).sum();
            ProbeOutcome::count(rows)
        }));
        entries.push(measure_lib("calamine", Some("0.31"), len, cfg, || {
            let mut wb: Xlsx<_> =
                open_workbook_from_rs(Cursor::new(data.as_slice())).expect("calamine xlsx");
            let range = wb.worksheet_range_at(0).expect("sheet 0").expect("range");
            // Subtract header row to match typed table row count.
            let rows = range.height().saturating_sub(1) as u64;
            ProbeOutcome::count(rows)
        }));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "binary_sheet".into(),
            case_id: "xlsx_read_4000".into(),
            description: "OOXML .xlsx workbook read of 4,000 rows x 8 cols (stury vs calamine)"
                .into(),
            input_bytes: len,
            parity,
            extra_note: None,
            entries,
        });
    }

    // 4. ODS workbook read: stury vs calamine
    {
        let data = fs::read(fixtures_dir.join("workbook.ods"))
            .map_err(|e| format!("read workbook.ods: {e}"))?;
        let len = data.len() as u64;

        let mut entries = Vec::new();
        entries.push(measure_lib("stury", Some(stury_ver), len, cfg, || {
            let reader = SheetReader::open(&data).expect("stury ods open");
            let (_, batches) = reader
                .read_batches(&SheetReadOptions::default())
                .expect("stury ods batches");
            let rows: u64 = batches.iter().map(|b| b.len() as u64).sum();
            ProbeOutcome::count(rows)
        }));
        entries.push(measure_lib("calamine", Some("0.31"), len, cfg, || {
            let mut wb: Ods<_> =
                open_workbook_from_rs(Cursor::new(data.as_slice())).expect("calamine ods");
            let range = wb.worksheet_range_at(0).expect("sheet 0").expect("range");
            let rows = range.height().saturating_sub(1) as u64;
            ProbeOutcome::count(rows)
        }));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "binary_sheet".into(),
            case_id: "ods_read_4000".into(),
            description:
                "OpenDocument .ods workbook read of 4,000 rows x 8 cols (stury vs calamine)".into(),
            input_bytes: len,
            parity,
            extra_note: None,
            entries,
        });
    }

    Ok(cases)
}
