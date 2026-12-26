//! Markup & config format library benchmarks (YAML, TOML, XML, HTML, HCL, INI, Dotenv,
//! Properties, Lua) comparing `stury` against `saphyr`, `serde_yaml_ng`, `toml`, `roxmltree`,
//! and `quick-xml`.

use std::fs;
use std::path::Path;

use saphyr::LoadableYamlNode as _;
use stury::FormatId;
use stury::formats::{html, toml as stury_toml, xml as stury_xml, yaml as stury_yaml};
use stury::model::cst::SourceBuf;

use crate::model::CaseRecord;
use crate::timing::{BenchConfig, ProbeOutcome, check_case_parity, measure_lib};

pub fn run(fixtures_dir: &Path, cfg: BenchConfig) -> Result<Vec<CaseRecord>, String> {
    let mut cases = Vec::new();
    let stury_ver = stury::VERSION;

    // 1. YAML parse: stury vs saphyr vs serde_yaml_ng
    {
        let data = fs::read(fixtures_dir.join("config.yaml"))
            .map_err(|e| format!("read config.yaml: {e}"))?;
        let text = std::str::from_utf8(&data).map_err(|e| format!("utf8 config.yaml: {e}"))?;
        let len = data.len() as u64;

        let mut entries = Vec::new();
        entries.push(measure_lib("stury", Some(stury_ver), len, cfg, || {
            let cst =
                stury_yaml::parse_yaml_cst(SourceBuf::from_utf8(data.clone()).expect("yaml utf8"))
                    .expect("stury yaml cst");
            let (tape, _, _) = stury_yaml::project_yaml_tape(&cst).expect("stury yaml tape");
            let top = tape.container_len(0).unwrap_or(0) as u64;
            ProbeOutcome::count(top)
        }));
        entries.push(measure_lib("saphyr", Some("0.3"), len, cfg, || {
            let docs = saphyr::Yaml::load_from_str(text).expect("saphyr yaml");
            let top = docs
                .first()
                .and_then(|d| d.as_mapping())
                .map(|m| m.len() as u64)
                .unwrap_or(0);
            ProbeOutcome::count(top)
        }));
        entries.push(measure_lib("serde_yaml_ng", Some("0.10"), len, cfg, || {
            let v: serde_yaml_ng::Value = serde_yaml_ng::from_slice(&data).expect("serde_yaml_ng");
            let top = v.as_mapping().map(|m| m.len() as u64).unwrap_or(0);
            ProbeOutcome::count(top)
        }));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "markup_config".into(),
            case_id: "yaml_parse_1500".into(),
            description:
                "YAML 1.2 parse of 1,500 service entries (stury vs saphyr vs serde_yaml_ng)".into(),
            input_bytes: len,
            parity,
            extra_note: None,
            entries,
        });
    }

    // 2. TOML parse: stury vs `toml` crate
    {
        let data = fs::read(fixtures_dir.join("config.toml"))
            .map_err(|e| format!("read config.toml: {e}"))?;
        let text = std::str::from_utf8(&data).map_err(|e| format!("utf8 config.toml: {e}"))?;
        let len = data.len() as u64;

        let mut entries = Vec::new();
        entries.push(measure_lib("stury", Some(stury_ver), len, cfg, || {
            let tape = stury_toml::parse_toml_tape(&data).expect("stury toml tape");
            let top = tape.container_len(0).unwrap_or(0) as u64;
            ProbeOutcome::count(top)
        }));
        entries.push(measure_lib("toml", Some("0.8"), len, cfg, || {
            let v: toml::Value = toml::from_str(text).expect("toml parse");
            let top = v.as_table().map(|t| t.len() as u64).unwrap_or(0);
            ProbeOutcome::count(top)
        }));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "markup_config".into(),
            case_id: "toml_parse_1500".into(),
            description: "TOML parse of 1,500 package tables (stury vs toml crate)".into(),
            input_bytes: len,
            parity,
            extra_note: None,
            entries,
        });
    }

    // 3. XML parse: stury vs roxmltree vs quick-xml
    {
        let data = fs::read(fixtures_dir.join("catalog.xml"))
            .map_err(|e| format!("read catalog.xml: {e}"))?;
        let text = std::str::from_utf8(&data).map_err(|e| format!("utf8 catalog.xml: {e}"))?;
        let len = data.len() as u64;

        let mut entries = Vec::new();
        entries.push(measure_lib("stury", Some(stury_ver), len, cfg, || {
            let (tape, _) = stury_xml::parse_xml_to_tape(&data).expect("stury xml tape");
            let mut elems = 0u64;
            for n in tape.nodes() {
                if n.kind() == Some(stury::model::NodeKind::Element) {
                    elems += 1;
                }
            }
            ProbeOutcome::count(elems)
        }));
        entries.push(measure_lib("roxmltree", Some("0.21"), len, cfg, || {
            let doc = roxmltree::Document::parse(text).expect("roxmltree");
            let elems = doc.descendants().filter(|n| n.is_element()).count() as u64;
            ProbeOutcome::count(elems)
        }));
        entries.push(measure_lib("quick-xml", Some("0.42"), len, cfg, || {
            let mut reader = quick_xml::Reader::from_reader(data.as_slice());
            let mut buf = Vec::with_capacity(256);
            let mut elems = 0u64;
            loop {
                match reader.read_event_into(&mut buf).expect("quick-xml event") {
                    quick_xml::events::Event::Start(_) | quick_xml::events::Event::Empty(_) => {
                        elems += 1;
                    }
                    quick_xml::events::Event::Eof => break,
                    _ => {}
                }
                buf.clear();
            }
            ProbeOutcome::count(elems)
        }));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "markup_config".into(),
            case_id: "xml_parse_6000".into(),
            description:
                "XML 1.0 parse + element count over 6,000 records (stury vs roxmltree vs quick-xml)"
                    .into(),
            input_bytes: len,
            parity,
            extra_note: None,
            entries,
        });
    }

    // 4. HTML5 parse
    {
        let data =
            fs::read(fixtures_dir.join("page.html")).map_err(|e| format!("read page.html: {e}"))?;
        let len = data.len() as u64;
        let entries = vec![measure_lib("stury", Some(stury_ver), len, cfg, || {
            let (tape, _) = html::parse_html(&data).expect("stury html");
            ProbeOutcome::count(tape.nodes().len() as u64)
        })];
        cases.push(CaseRecord {
            suite: "markup_config".into(),
            case_id: "html_parse_3000".into(),
            description: "WHATWG HTML5 parse over 3,000 article cards".into(),
            input_bytes: len,
            parity: "ok".into(),
            extra_note: None,
            entries,
        });
    }

    // 5. HCL, INI, Dotenv, Properties, Lua, JSONC, JSON5 validation/parse
    let config_specs = [
        (
            "hcl_validate_1000",
            "infra.hcl",
            FormatId::Hcl,
            "HCL2 validation over 1,000 resources",
        ),
        (
            "ini_validate_1500",
            "settings.ini",
            FormatId::Ini,
            "INI validation over 1,500 sections",
        ),
        (
            "dotenv_validate_3000",
            "app.env",
            FormatId::Dotenv,
            "Dotenv validation over 3,000 entries",
        ),
        (
            "properties_validate_3000",
            "messages.properties",
            FormatId::Properties,
            "Java .properties validation over 3,000 entries",
        ),
        (
            "lua_validate_1200",
            "manifest.lua",
            FormatId::Lua,
            "Lua 5.4 data table validation over 1,200 entries",
        ),
        (
            "jsonc_validate_1200",
            "logs.jsonc",
            FormatId::Jsonc,
            "JSONC validation over 1,200 entries",
        ),
        (
            "json5_validate_1200",
            "logs.json5",
            FormatId::Json5,
            "JSON5 validation over 1,200 entries",
        ),
    ];

    for (case_id, file, fmt, desc) in config_specs {
        let data = fs::read(fixtures_dir.join(file)).map_err(|e| format!("read {file}: {e}"))?;
        let len = data.len() as u64;
        let entries = vec![measure_lib("stury", Some(stury_ver), len, cfg, || {
            stury::validate(&data, fmt).expect("stury validate");
            ProbeOutcome::count(len)
        })];
        cases.push(CaseRecord {
            suite: "markup_config".into(),
            case_id: case_id.into(),
            description: desc.into(),
            input_bytes: len,
            parity: "ok".into(),
            extra_note: None,
            entries,
        });
    }

    Ok(cases)
}
