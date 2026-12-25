#![no_main]

use libfuzzer_sys::fuzz_target;
use stury::engine::nav::{NavOptions, NavResult, NavValue, eval_plan, is_vns};
use stury::formats::json;
use stury::formats::xml::cst::{parse_xml_cst, project_xml_tape};
use stury::lang::{css, jsonpath, xpath};
use stury::model::TreeTape;
use stury::model::cst::SourceBuf;

fn check_nav_result(tape: &TreeTape<'_>, res: &NavResult, expect_paths: bool) {
    let n_nodes = tape.nodes().len();
    if let NavValue::NodeSet(nodes) = &res.value {
        for &h in nodes {
            if !is_vns(h) {
                assert!(
                    (h as usize) < n_nodes,
                    "NavResult returned out-of-bounds handle {h} (tape len={n_nodes})"
                );
            }
        }
        if expect_paths {
            assert_eq!(
                res.normalized_paths.len(),
                nodes.len(),
                "normalized_paths length ({}) != nodes length ({})",
                res.normalized_paths.len(),
                nodes.len()
            );
        }
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 2 || data.len() > 8192 {
        return;
    }
    let flags = data[0];
    let split = ((data[1] as usize) * (data.len() - 2)) / 256;
    let (q_bytes, doc_bytes) = data[2..].split_at(split);
    let Ok(query) = core::str::from_utf8(q_bytes) else {
        return;
    };

    let opts = NavOptions {
        max_steps: 20_000,
        track_normalized_paths: (flags & 0x04) != 0,
        html_mode: (flags & 0x08) != 0,
        quirks_mode: (flags & 0x10) != 0,
    };

    match flags % 3 {
        0 => {
            if let Ok(plan) = jsonpath::compile_with_paths(query) {
                let sample = if doc_bytes.is_empty() {
                    br#"{"a":[1,2,{"b":"x"}]}"#.as_slice()
                } else {
                    doc_bytes
                };
                if let Ok(tape) = json::build(sample) {
                    if let Ok(res) = eval_plan(&tape, &plan, &opts) {
                        let expect_paths = !tape.nodes().is_empty()
                            && (plan.track_normalized_paths || opts.track_normalized_paths);
                        check_nav_result(&tape, &res, expect_paths);
                    }
                    // Cross-check with path tracking toggled off vs on (node handles must match!).
                    let opts_no_paths = NavOptions {
                        track_normalized_paths: false,
                        ..opts
                    };
                    if let Ok(plan_np) = jsonpath::compile(query)
                        && let (Ok(r_p), Ok(r_np)) = (
                            eval_plan(&tape, &plan, &opts),
                            eval_plan(&tape, &plan_np, &opts_no_paths),
                        )
                    {
                        assert_eq!(
                            r_p.value, r_np.value,
                            "JSONPath with-paths vs without-paths handle mismatch for {query:?}"
                        );
                    }
                }
            }
        }
        1 => {
            if let Ok(plan) = xpath::compile(query) {
                let sample = if doc_bytes.is_empty() {
                    b"<r id='1' xmlns:p='http://ex.test/p'><a k='v'>hi</a><p:b/></r>".as_slice()
                } else {
                    doc_bytes
                };
                if let Ok(buf) = SourceBuf::from_utf8(sample.to_vec())
                    && let Ok(tree) = parse_xml_cst(buf)
                    && let Ok((tape, _, _)) = project_xml_tape(&tree)
                    && let Ok(res) = eval_plan(&tape, &plan, &opts)
                {
                    check_nav_result(&tape, &res, false);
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
                    && let Ok(res) = eval_plan(&tape, &plan, &opts)
                {
                    check_nav_result(&tape, &res, false);
                }
            }
        }
    }
});
