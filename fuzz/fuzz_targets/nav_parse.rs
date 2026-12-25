#![no_main]

use libfuzzer_sys::fuzz_target;
use stury::engine::nav::{NavOptions, NavResult, NavValue, eval_plan, is_vns};
use stury::formats::json;
use stury::formats::xml::cst::{parse_xml_cst, project_xml_tape};
use stury::ir::nav::{NavOp, NavPlan};
use stury::lang::{css, jsonpath, xpath};
use stury::model::TreeTape;
use stury::model::cst::SourceBuf;

const DEEP_JSON_SAMPLE: &[u8] = br#"{"a":[{"b":"x","c":[1,2,{"b":"y","d":[3,4]}]},{"b":"z","items":[{"k":"v1"},{"k":"v2"},{"k":"v3"}]}],"meta":{"tags":["t1","t2","t3"]}}"#;

// Deep nested XML sample with repeated ancestors, classes, IDs, namespaces, and siblings so
// ancestor-bloom DFS, automata fast paths, and reverse-axis `[last()]` all execute.
const DEEP_XML_SAMPLE: &[u8] = b"<r id='root' class='wrap' xmlns:p='http://ex.test/p'><section class='c a' id='s1'><div class='c b' id='x'><div class='c'><span k='v'>one</span><span k='v'>two</span><span k='w'>three</span></div><p:b k='v'><a href='1'>hi</a><a href='2'>bye</a></p:b></div></section><section class='c' id='s2'><div class='b'><span k='v'>four</span><a k='v'>five</a></div><div class='c'><div class='c'><span class='leaf'>six</span></div></div></section></r>";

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

/// Builds an identical `NavPlan` prefixed with `[NavOp::Root, NavOp::Root]` when not a pure
/// scalar `EvalExpr`. Because `eval_plan` always starts at root handle `0`, two leading
/// `NavOp::Root` ops are a semantic no-op that bypasses both `try_automata_fast_path` and
/// `try_ancestor_bloom_fast_path`, forcing execution through naive `eval_ops_from` for
/// differential verification.
fn bypass_fast_paths(plan: &NavPlan) -> Option<NavPlan> {
    if plan.ops.is_empty() || matches!(plan.ops.as_slice(), [NavOp::EvalExpr(_)]) {
        return None;
    }
    let mut naive = plan.clone();
    let mut ops = Vec::with_capacity(plan.ops.len() + 2);
    ops.push(NavOp::Root);
    ops.push(NavOp::Root);
    ops.extend_from_slice(&plan.ops);
    naive.ops = ops;
    Some(naive)
}

fn check_fast_vs_naive_parity(tape: &TreeTape<'_>, plan: &NavPlan, opts: &NavOptions, query: &str) {
    let fast_res = eval_plan(tape, plan, opts);
    if let Ok(ref res) = fast_res {
        check_nav_result(tape, res, false);
        if let Some(naive_plan) = bypass_fast_paths(plan) {
            let naive_opts = NavOptions {
                max_steps: opts.max_steps.saturating_add(16),
                ..*opts
            };
            if let Ok(naive_res) = eval_plan(tape, &naive_plan, &naive_opts) {
                check_nav_result(tape, &naive_res, false);
                assert_eq!(
                    res.value, naive_res.value,
                    "nav fast-path vs naive eval_ops_from mismatch for query {query:?} (opts={opts:?})"
                );
            }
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
                    DEEP_JSON_SAMPLE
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
                    DEEP_XML_SAMPLE
                } else {
                    doc_bytes
                };
                if let Ok(buf) = SourceBuf::from_utf8(sample.to_vec())
                    && let Ok(tree) = parse_xml_cst(buf)
                    && let Ok((tape, _, _)) = project_xml_tape(&tree)
                {
                    check_fast_vs_naive_parity(&tape, &plan, &opts, query);
                }
            }
        }
        _ => {
            if let Ok(plan) = css::compile(query) {
                let sample = if doc_bytes.is_empty() {
                    DEEP_XML_SAMPLE
                } else {
                    doc_bytes
                };
                if let Ok(buf) = SourceBuf::from_utf8(sample.to_vec())
                    && let Ok(tree) = parse_xml_cst(buf)
                    && let Ok((tape, _, _)) = project_xml_tape(&tree)
                {
                    check_fast_vs_naive_parity(&tape, &plan, &opts, query);
                }
            }
        }
    }
});
