#![no_main]

use libfuzzer_sys::fuzz_target;
use stury::engine::nav::{NavOptions, eval_plan};
use stury::formats::json;
use stury::formats::xml::cst::{parse_xml_cst, project_xml_tape};
use stury::lang::{css, jsonpath, xpath};
use stury::model::cst::SourceBuf;

const FUZZ_NAV_OPTS: NavOptions = NavOptions {
    max_steps: 20_000,
    track_normalized_paths: true,
    html_mode: true,
    quirks_mode: false,
};

fuzz_target!(|data: &[u8]| {
    if data.len() < 2 || data.len() > 8192 {
        return;
    }
    let mode = data[0];
    let split = ((data[1] as usize) * (data.len() - 2)) / 256;
    let (q_bytes, doc_bytes) = data[2..].split_at(split);
    let Ok(query) = core::str::from_utf8(q_bytes) else {
        return;
    };

    match mode % 3 {
        0 => {
            if let Ok(plan) = jsonpath::compile_with_paths(query) {
                let sample = if doc_bytes.is_empty() {
                    br#"{"a":[1,2,{"b":"x"}]}"#.as_slice()
                } else {
                    doc_bytes
                };
                if let Ok(tape) = json::build(sample) {
                    let _ = eval_plan(&tape, &plan, &FUZZ_NAV_OPTS);
                }
            }
        }
        1 => {
            if let Ok(plan) = xpath::compile(query) {
                let sample = if doc_bytes.is_empty() {
                    b"<r id='1'><a k='v'>hi</a><b/></r>".as_slice()
                } else {
                    doc_bytes
                };
                if let Ok(buf) = SourceBuf::from_utf8(sample.to_vec())
                    && let Ok(tree) = parse_xml_cst(buf)
                    && let Ok((tape, _, _)) = project_xml_tape(&tree)
                {
                    let _ = eval_plan(&tape, &plan, &FUZZ_NAV_OPTS);
                }
            }
        }
        _ => {
            if let Ok(plan) = css::compile(query) {
                let sample = if doc_bytes.is_empty() {
                    b"<r><div class='c' id='x'><span/></div></r>".as_slice()
                } else {
                    doc_bytes
                };
                if let Ok(buf) = SourceBuf::from_utf8(sample.to_vec())
                    && let Ok(tree) = parse_xml_cst(buf)
                    && let Ok((tape, _, _)) = project_xml_tape(&tree)
                {
                    let _ = eval_plan(&tape, &plan, &FUZZ_NAV_OPTS);
                }
            }
        }
    }
});
