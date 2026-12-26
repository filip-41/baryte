//! Lossless CST edit and semantic diff/patch benchmarks across JSON, JSONC, YAML, TOML, XML.

use std::fs;
use std::path::Path;

use stury::{DiffOptions, EditOptions, EditStep, EditTarget, FormatId, ValueSpec};

use crate::model::CaseRecord;
use crate::timing::{BenchConfig, ProbeOutcome, measure_lib};

pub fn run(fixtures_dir: &Path, cfg: BenchConfig) -> Result<Vec<CaseRecord>, String> {
    let mut cases = Vec::new();
    let stury_ver = stury::VERSION;

    // 1. Lossless CST Edit across JSON, JSONC, YAML, TOML, XML
    let edit_specs: [(&str, &str, FormatId, &[&str], &str); 5] = [
        (
            "edit_json_cst",
            "edit_a.json",
            FormatId::Json,
            &["version"],
            "Lossless JSON CST edit",
        ),
        (
            "edit_jsonc_cst",
            "edit_a.jsonc",
            FormatId::Jsonc,
            &["version"],
            "Lossless JSONC CST edit (preserving comments)",
        ),
        (
            "edit_yaml_cst",
            "edit_a.yaml",
            FormatId::Yaml,
            &["replicas"],
            "Lossless YAML CST edit (preserving comments)",
        ),
        (
            "edit_toml_cst",
            "edit_a.toml",
            FormatId::Toml,
            &["version"],
            "Lossless TOML CST edit (preserving comments)",
        ),
        (
            "edit_xml_cst",
            "edit_a.xml",
            FormatId::Xml,
            &["catalog", "record", "score"],
            "Lossless XML CST edit (preserving comments and attributes)",
        ),
    ];

    for (case_id, file, fmt, path_keys, desc) in edit_specs {
        let data = fs::read(fixtures_dir.join(file)).map_err(|e| format!("read {file}: {e}"))?;
        let len = data.len() as u64;

        let entries = vec![measure_lib("stury", Some(stury_ver), len, cfg, || {
            let mut session = stury::edit(&data, fmt).expect("edit open");
            if fmt == FormatId::Xml {
                let steps = [
                    EditStep::Key("catalog"),
                    EditStep::Key("record"),
                    EditStep::Index(0),
                    EditStep::Key("score"),
                ];
                session
                    .set(EditTarget::Path(&steps), ValueSpec::Int(999))
                    .expect("xml edit set");
                let res = session.commit(EditOptions::default()).expect("xml commit");
                debug_assert!(res.bytes.windows(3).any(|w| w == b"999"));
                ProbeOutcome::count(res.bytes.len() as u64)
            } else {
                let steps: Vec<EditStep<'_>> = path_keys.iter().map(|k| EditStep::Key(k)).collect();
                session
                    .set(EditTarget::Path(&steps), ValueSpec::Int(99))
                    .expect("edit set");
                let res = session.commit(EditOptions::default()).expect("edit commit");
                ProbeOutcome::count(res.bytes.len() as u64)
            }
        })];
        cases.push(CaseRecord {
            suite: "edit_diff".into(),
            case_id: case_id.into(),
            description: desc.into(),
            input_bytes: len,
            parity: "ok".into(),
            extra_note: None,
            entries,
        });
    }

    // 2. Semantic Diff (500-item JSON pair) & RFC 6902 Patch apply
    {
        let a = fs::read(fixtures_dir.join("edit_a.json"))
            .map_err(|e| format!("read edit_a.json: {e}"))?;
        let b = fs::read(fixtures_dir.join("edit_b.json"))
            .map_err(|e| format!("read edit_b.json: {e}"))?;
        let len = (a.len() + b.len()) as u64;

        let diff_res = stury::diff(&a, &b, FormatId::Json, &DiffOptions::default())
            .map_err(|e| format!("diff: {e}"))?;
        let patch_json = diff_res
            .to_json_patch()
            .map_err(|e| format!("to_json_patch: {e}"))?;

        let _ = patch_json;
        let entries = vec![measure_lib("stury", Some(stury_ver), len, cfg, || {
            let res = stury::diff(&a, &b, FormatId::Json, &DiffOptions::default()).expect("diff");
            ProbeOutcome::count(res.len() as u64)
        })];
        cases.push(CaseRecord {
            suite: "edit_diff".into(),
            case_id: "semantic_diff_json_500".into(),
            description: "Semantic diff of 500-item JSON documents".into(),
            input_bytes: len,
            parity: "ok".into(),
            extra_note: None,
            entries,
        });

        let entries = vec![measure_lib(
            "stury",
            Some(stury_ver),
            a.len() as u64,
            cfg,
            || {
                let patched =
                    stury::patch(&a, FormatId::Json, &diff_res.ops, EditOptions::default())
                        .expect("patch");
                ProbeOutcome::count(patched.bytes.len() as u64)
            },
        )];
        cases.push(CaseRecord {
            suite: "edit_diff".into(),
            case_id: "rfc6902_patch_json_500".into(),
            description: "Lossless RFC 6902 JSON Patch application on 500-item document".into(),
            input_bytes: a.len() as u64,
            parity: "ok".into(),
            extra_note: None,
            entries,
        });
    }

    Ok(cases)
}
