#![no_main]

use libfuzzer_sys::fuzz_target;
use stury::formats::json;
use stury::formats::json::cst::{JsonDialect, parse_json_cst, project_json_tape};
use stury::formats::xml::cst::{parse_xml_cst, project_xml_tape};
use stury::formats::yaml::cst::{
    DuplicateKeyPolicy, YamlProjectionLimits, document_nodes, parse_yaml_cst,
    project_yaml_document_tape_with_limits, project_yaml_tape,
};
use stury::model::cst::{
    ChildId, CommentPolicy, CstTree, FormatId, NodeId, ScalarEdit, SourceBuf, SourceEncoding,
    SyntaxKind, TapeProvenance, apply_edits,
};
use stury::model::{NodeKind, TreeTape};
use stury::ops::diff::DiffValue;
use stury::ops::edit::{
    BatchEditOp, EditError, EditOptions, EditSession, EditStep, EditTarget, FactEdit, FactSelector,
    InsertSpec, Position, ValueSpec,
};

const FUZZ_YAML_LIMITS: YamlProjectionLimits = YamlProjectionLimits {
    max_depth: 128,
    max_alias_depth: 32,
    max_alias_nodes: 4_096,
    max_alias_bytes: 512 * 1024,
    max_tag_handles: 64,
    max_tag_prefix_bytes: 1_024,
    max_expanded_tag_bytes: 256 * 1024,
};

fn parse_for_format(buf: SourceBuf, fmt: FormatId) -> Result<CstTree, EditError> {
    match fmt {
        FormatId::Json => parse_json_cst(buf, JsonDialect::Json),
        FormatId::Jsonc => parse_json_cst(buf, JsonDialect::Jsonc),
        FormatId::Json5 => parse_json_cst(buf, JsonDialect::Json5),
        FormatId::Yaml => parse_yaml_cst(buf),
        FormatId::Xml => parse_xml_cst(buf),
        _ => unreachable!(),
    }
}

/// Collects up to `max_nodes` live CST nodes in deterministic preorder.
fn collect_cst_nodes(tree: &CstTree, max_nodes: usize) -> Vec<NodeId> {
    let mut out = Vec::with_capacity(max_nodes.min(64));
    let mut stack = vec![tree.root()];
    while let Some(nid) = stack.pop() {
        out.push(nid);
        if out.len() >= max_nodes {
            break;
        }
        for &child in tree.children_of(nid).iter().rev() {
            if let Some(cn) = child.as_node() {
                stack.push(cn);
            }
        }
    }
    out
}

/// Counts direct semantic entries/items/elements inside a container node for `reorder`.
fn container_entry_count(tree: &CstTree, nid: NodeId, fmt: FormatId) -> usize {
    let Some(node) = tree.node(nid) else {
        return 0;
    };
    match fmt {
        FormatId::Xml => {
            if node.syntax_kind() != SyntaxKind::XML_ELEMENT {
                return 0;
            }
            tree.children_of(nid)
                .iter()
                .filter(|c| {
                    c.as_node()
                        .and_then(|cn| tree.node(cn))
                        .is_some_and(|n| n.syntax_kind() == SyntaxKind::XML_ELEMENT)
                })
                .count()
        }
        _ => {
            if !node.syntax_kind().is_collection() {
                return 0;
            }
            tree.children_of(nid)
                .iter()
                .filter(|c| {
                    c.as_node()
                        .and_then(|cn| tree.node(cn))
                        .is_some_and(|n| n.syntax_kind().is_entry_or_item())
                })
                .count()
        }
    }
}

/// Derives a deterministic path (up to depth 3) by walking the projected `TreeTape`.
#[derive(Clone)]
enum OwnedStep {
    Key(String),
    Index(usize),
}

fn derive_tape_path(tape: &TreeTape<'_>, mut seed: u8) -> Vec<OwnedStep> {
    let mut steps = Vec::new();
    if tape.nodes().is_empty() {
        return steps;
    }
    let mut cur = 0usize;
    let mut key_buf = Vec::new();
    for _ in 0..3 {
        let Some(&node) = tape.nodes().get(cur) else {
            break;
        };
        let Some(kind) = node.kind() else {
            break;
        };
        if !matches!(kind, NodeKind::Object | NodeKind::Array) {
            break;
        }
        let Some(len) = tape.container_len(cur as u32) else {
            break;
        };
        if len == 0 {
            break;
        }
        let pick = (seed as usize) % (len as usize);
        seed = seed.rotate_left(3).wrapping_add(17);
        let mut child_idx = cur + 1;
        for i in 0..len as usize {
            if kind == NodeKind::Object {
                let key_node = tape.nodes()[child_idx];
                let val_idx = child_idx + 1;
                if i == pick {
                    let key_str = match key_node.kind() {
                        Some(NodeKind::String) => {
                            if matches!(tape.decode_string(key_node, &mut key_buf), Some(Ok(()))) {
                                core::str::from_utf8(&key_buf).ok().map(String::from)
                            } else {
                                None
                            }
                        }
                        Some(NodeKind::Number) => tape
                            .raw_bytes(key_node)
                            .and_then(|b| core::str::from_utf8(b).ok())
                            .map(String::from),
                        Some(NodeKind::True) => Some(String::from("true")),
                        Some(NodeKind::False) => Some(String::from("false")),
                        Some(NodeKind::Null) => Some(String::from("null")),
                        _ => None,
                    };
                    if let Some(k) = key_str {
                        steps.push(OwnedStep::Key(k));
                        cur = val_idx;
                    } else {
                        return steps;
                    }
                    break;
                }
                child_idx = next_sibling(tape, val_idx);
            } else {
                if i == pick {
                    steps.push(OwnedStep::Index(i));
                    cur = child_idx;
                    break;
                }
                child_idx = next_sibling(tape, child_idx);
            }
        }
        if (seed & 1) == 0 {
            break;
        }
    }
    steps
}

#[inline]
fn next_sibling(tape: &TreeTape<'_>, idx: usize) -> usize {
    match tape.nodes().get(idx) {
        Some(n) if n.is_container() => idx + n.n() as usize,
        _ => idx + 1,
    }
}

fn make_value_spec(sel: u8) -> ValueSpec {
    match sel & 7 {
        0 => ValueSpec::Null,
        1 => ValueSpec::Bool((sel & 8) != 0),
        2 => ValueSpec::Int(if (sel & 8) != 0 { -42 } else { 1337 }),
        3 => ValueSpec::Float(if (sel & 8) != 0 { 3.5 } else { -0.25 }),
        4 => ValueSpec::String(String::from("yes")),
        5 => ValueSpec::String(String::from("hello\nworld & <tag> \"q\" 's'")),
        6 => ValueSpec::Array(vec![
            ValueSpec::Int(1),
            ValueSpec::String(String::from("x")),
        ]),
        _ => ValueSpec::Object(vec![
            (String::from("k1"), ValueSpec::Bool(true)),
            (String::from("k2"), ValueSpec::String(String::from("v"))),
        ]),
    }
}

fn make_key_name(sel: u8) -> &'static str {
    match sel & 7 {
        0 => "newKey",
        1 => "k_1",
        2 => "yes",
        3 => "null",
        4 => "a:b",
        5 => "with space",
        6 => "item",
        _ => "ns:elem",
    }
}

fn make_raw_fragment(fmt: FormatId, sel: u8) -> &'static str {
    match fmt {
        FormatId::Json => match sel & 3 {
            0 => "123",
            1 => "\"raw\"",
            2 => "[1, 2]",
            _ => "{\"r\": true}",
        },
        FormatId::Jsonc => match sel & 3 {
            0 => "42 /* c */",
            1 => "[1, 2,]",
            2 => "{\"a\": 1,}",
            _ => "\"ok\"",
        },
        FormatId::Json5 => match sel & 3 {
            0 => "0xFF",
            1 => "'single'",
            2 => "{k: 1,}",
            _ => "Infinity",
        },
        FormatId::Yaml => match sel & 3 {
            0 => "42",
            1 => "'quoted'",
            2 => "[1, 2]",
            _ => "{a: 1, b: true}",
        },
        FormatId::Xml => match sel & 3 {
            0 => "<added>ok</added>",
            1 => "<empty a=\"1\"/>",
            2 => "plain text",
            _ => "<nested><c>1</c></nested>",
        },
        _ => unreachable!(),
    }
}

fn make_position(sel: u8, anchor: Option<ChildId>) -> Position {
    match sel & 7 {
        0 => Position::First,
        1 => Position::Last,
        2 => Position::At(0),
        3 => Position::At(1),
        4 => Position::At(usize::from(sel >> 3)),
        5 => anchor.map_or(Position::First, Position::Before),
        _ => anchor.map_or(Position::Last, Position::After),
    }
}

fn make_fact_edit(fmt: FormatId, sel: u8) -> FactEdit {
    match fmt {
        FormatId::Xml => match sel & 7 {
            0 => FactEdit::HeadComment(String::from(" head note ")),
            1 => FactEdit::InlineComment(String::from(" inline note ")),
            2 => FactEdit::FooterComment(String::from(" footer note ")),
            3 => FactEdit::XmlAttr {
                name: String::from("id"),
                value: String::from("v & <1>"),
            },
            4 => FactEdit::XmlAttr {
                name: String::from("lang"),
                value: String::from("en"),
            },
            5 => FactEdit::XmlNs {
                prefix: String::from("p"),
                uri: String::from("http://example.com/p"),
            },
            6 => FactEdit::XmlNs {
                prefix: String::new(),
                uri: String::from("http://example.com/default"),
            },
            _ => FactEdit::XmlPi {
                target: String::from("stury-pi"),
                data: String::from("k=v"),
            },
        },
        FormatId::Yaml => match sel & 7 {
            0 => FactEdit::HeadComment(String::from("head comment")),
            1 => FactEdit::InlineComment(String::from("inline comment")),
            2 => FactEdit::FooterComment(String::from("footer comment")),
            3 => FactEdit::YamlTag(String::from("!!str")),
            4 => FactEdit::YamlTag(String::from("!custom")),
            5 => FactEdit::YamlAnchor(String::from("anc1")),
            _ => FactEdit::HeadComment(String::from("line1\nline2")),
        },
        _ => match sel & 3 {
            0 => FactEdit::HeadComment(String::from("head comment")),
            1 => FactEdit::InlineComment(String::from("inline comment")),
            2 => FactEdit::FooterComment(String::from("footer comment")),
            _ => FactEdit::HeadComment(String::from("multi\nline")),
        },
    }
}

fn make_fact_selector(fmt: FormatId, sel: u8) -> FactSelector {
    match fmt {
        FormatId::Xml => match sel & 7 {
            0 => FactSelector::HeadComment,
            1 => FactSelector::InlineComment,
            2 => FactSelector::FooterComment,
            3 => FactSelector::XmlAttr(String::from("id")),
            4 => FactSelector::XmlAttr(String::from("scope")),
            5 => FactSelector::XmlNs(String::from("p")),
            6 => FactSelector::XmlNs(String::new()),
            _ => FactSelector::XmlPi(String::from("stury-pi")),
        },
        FormatId::Yaml => match sel & 7 {
            0 => FactSelector::HeadComment,
            1 => FactSelector::InlineComment,
            2 => FactSelector::FooterComment,
            3 | 4 => FactSelector::YamlTag,
            _ => FactSelector::YamlAnchor,
        },
        _ => match sel & 3 {
            0 => FactSelector::HeadComment,
            1 => FactSelector::InlineComment,
            _ => FactSelector::FooterComment,
        },
    }
}

#[derive(Clone, Copy)]
struct FuzzOpParams {
    op: u8,
    b2: u8,
    b3: u8,
    anchor_cid: Option<ChildId>,
}

fn apply_single_op(
    session: &mut EditSession,
    fmt: FormatId,
    target: EditTarget<'_>,
    dst_target: EditTarget<'_>,
    params: FuzzOpParams,
) -> Result<(), EditError> {
    let FuzzOpParams {
        op,
        b2,
        b3,
        anchor_cid,
    } = params;
    match op {
        0 => session.set(target, make_value_spec(b2)),
        1 => {
            let pos = make_position(b3, anchor_cid);
            let spec = match (b2 >> 4) & 3 {
                0 => InsertSpec::Member {
                    key: String::from(make_key_name(b2)),
                    value: make_value_spec(b3),
                },
                1 => InsertSpec::Item(make_value_spec(b3)),
                2 => InsertSpec::Raw(String::from(make_raw_fragment(fmt, b2))),
                _ => InsertSpec::Member {
                    key: String::from(make_key_name(b3)),
                    value: ValueSpec::String(String::from("inserted")),
                },
            };
            session.insert(target, pos, spec).map(|_| ())
        }
        2 => {
            if (b3 & 1) == 0 {
                session.delete(target)
            } else {
                let pol = if (b3 & 2) == 0 {
                    CommentPolicy::PreserveDetached
                } else {
                    CommentPolicy::DeleteAttached
                };
                session.delete_with_policy(target, pol)
            }
        }
        3 => session.rename(target, make_key_name(b2)),
        4 => {
            let pos = make_position(b3, anchor_cid);
            session.move_node(target, dst_target, pos)
        }
        5 => {
            let count = session
                .resolve(target)
                .ok()
                .and_then(|c| c.as_node())
                .map_or(0, |nid| container_entry_count(session.tree(), nid, fmt));
            if count == 0 || count > 64 {
                return Err(EditError::InvalidTarget);
            }
            let mut order: Vec<usize> = (0..count).collect();
            if (b2 & 1) == 0 {
                order.reverse();
            } else {
                let rot = (b2 as usize) % count;
                order.rotate_left(rot);
            }
            session.reorder(target, &order)
        }
        6 => session.set_fact(target, make_fact_edit(fmt, b2)),
        7 => session.delete_fact(target, make_fact_selector(fmt, b2)),
        8 => session.flow_to_block(target, if (b2 & 1) == 0 { 2 } else { 4 }, (b2 & 2) != 0),
        9 => session.block_to_flow(target),
        10 => session.replace_raw(target, make_raw_fragment(fmt, b2)),
        11 => {
            let edit = if (b2 & 1) == 0 {
                ScalarEdit::Logical("scalar_val")
            } else {
                ScalarEdit::RawToken(make_raw_fragment(fmt, b3))
            };
            session.set_scalar(target, edit)
        }
        _ => Ok(()),
    }
}

fn check_fast_json_commit(input_bytes: &[u8], ops: &[BatchEditOp<'_>], opts: EditOptions) {
    let Ok(Some(res)) = EditSession::try_fast_json_commit(input_bytes, ops, opts) else {
        return;
    };

    let src_utf8_owned: Vec<u8>;
    let src_utf8: &[u8] = match res.encoding {
        SourceEncoding::Utf8 { has_bom: false } => input_bytes,
        enc => {
            src_utf8_owned = SourceBuf::from_encoded(input_bytes, enc)
                .expect("fast_json: result encoding must decode original input")
                .as_bytes()
                .to_vec();
            &src_utf8_owned
        }
    };

    let mut prev_end = 0usize;
    for e in &res.edits {
        assert!(
            e.start <= e.end && e.end <= src_utf8.len() && e.start >= prev_end,
            "fast_json: invalid TextEdit bounds {e:?} for src_len={}",
            src_utf8.len()
        );
        prev_end = e.end;
    }
    assert_eq!(
        apply_edits(src_utf8, &res.edits),
        res.bytes,
        "fast_json: apply_edits mismatch"
    );

    let fast_tape = json::build(&res.bytes)
        .expect("fast_json: committed bytes must be valid strict RFC 8259 JSON");
    let reparsed = parse_json_cst(
        SourceBuf::from_utf8(res.bytes.clone()).expect("fast_json: output must be UTF-8"),
        JsonDialect::Json,
    )
    .expect("fast_json: committed bytes must re-parse as JSON CST");
    assert_eq!(
        reparsed.render(),
        res.bytes,
        "fast_json: re-parsed JSON CST round-trip mismatch"
    );

    if !matches!(res.encoding, SourceEncoding::Utf8 { has_bom: false }) {
        let reencoded = res.render_original_encoding();
        let decoded = SourceBuf::from_encoded(&reencoded, res.encoding)
            .expect("fast_json: re-encoded output must decode cleanly");
        assert_eq!(
            decoded.as_bytes(),
            res.bytes.as_slice(),
            "fast_json: original-encoding round-trip mismatch"
        );
    }

    if !opts.reflow
        && let Ok(mut cst_session) =
            EditSession::parse_encoded(input_bytes, Some(res.encoding), FormatId::Json)
        && cst_session.apply_batch(ops).is_ok()
        && let Ok(cst_res) = cst_session.commit(opts)
    {
        let cst_tape = json::build(&cst_res.bytes)
            .expect("fast_json: CST commit bytes must be valid strict RFC 8259 JSON");
        assert_eq!(
            DiffValue::from_tape(&fast_tape, 0),
            DiffValue::from_tape(&cst_tape, 0),
            "fast_json: semantic mismatch vs CST EditSession"
        );
    }
}

fn fuzz_fast_json_commit(
    parse_raw: &[u8],
    utf8_input: &[u8],
    step_refs: &[EditStep<'_>],
    b1: u8,
    b2: u8,
    b3: u8,
) {
    let second_key = [EditStep::Key(make_key_name(b3))];
    let fast_ops: Vec<BatchEditOp<'_>> = match b1 & 3 {
        0 => vec![BatchEditOp::Set {
            path: step_refs,
            value: make_value_spec(b2),
        }],
        1 => vec![BatchEditOp::Rename {
            path: step_refs,
            new_key: make_key_name(b3),
        }],
        2 => vec![
            BatchEditOp::Set {
                path: step_refs,
                value: make_value_spec(b2),
            },
            BatchEditOp::Set {
                path: &second_key,
                value: make_value_spec(b3),
            },
        ],
        _ => vec![
            BatchEditOp::Set {
                path: step_refs,
                value: make_value_spec(b2),
            },
            BatchEditOp::Rename {
                path: &second_key,
                new_key: make_key_name(b2),
            },
        ],
    };

    let fast_opts = EditOptions {
        reflow: (b3 & 2) != 0,
        indent: ((b3 & 6) == 6).then_some(2),
        verify: (b3 & 7) != 7,
        ..EditOptions::default()
    };

    check_fast_json_commit(parse_raw, &fast_ops, fast_opts);
    if parse_raw != utf8_input {
        check_fast_json_commit(utf8_input, &fast_ops, fast_opts);
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 || data.len() > 16_384 {
        return;
    }

    let b0 = data[0];
    let b1 = data[1];
    let b2 = data[2];
    let b3 = data[3];
    let raw = &data[4..];

    let fmt = match b0 & 7 {
        0 => FormatId::Json,
        1 | 2 => FormatId::Jsonc,
        3 => FormatId::Json5,
        4 | 5 => FormatId::Yaml,
        _ => FormatId::Xml,
    };

    // Exercise native UTF-8 and encoded UTF-8-BOM / UTF-16LE / UTF-16BE decoding + OffsetMap.
    let enc_mode = (b0 >> 3) & 7;
    let encoded_bytes_owned: Vec<u8>;
    let (parse_raw, parse_enc): (&[u8], Option<SourceEncoding>) = match enc_mode {
        0..=4 => (raw, None),
        5 => {
            let enc = SourceEncoding::Utf8 { has_bom: true };
            if (b0 & 0x40) != 0 && core::str::from_utf8(raw).is_ok() {
                encoded_bytes_owned = SourceBuf::encode_from_utf8(raw, enc).unwrap();
                (&encoded_bytes_owned, Some(enc))
            } else {
                (raw, Some(enc))
            }
        }
        6 | 7 => {
            let has_bom = (b0 & 0x40) != 0;
            let enc = if enc_mode == 6 {
                SourceEncoding::Utf16Le { has_bom }
            } else {
                SourceEncoding::Utf16Be { has_bom }
            };
            if (b0 & 0x80) != 0 && core::str::from_utf8(raw).is_ok() {
                encoded_bytes_owned = SourceBuf::encode_from_utf8(raw, enc).unwrap();
                (&encoded_bytes_owned, Some(enc))
            } else {
                (raw, Some(enc))
            }
        }
        _ => unreachable!(),
    };

    let source_buf = match parse_enc {
        None => match SourceBuf::from_utf8(parse_raw.to_vec()) {
            Ok(b) => b,
            Err(_) => return,
        },
        Some(enc) => match SourceBuf::from_encoded(parse_raw, enc) {
            Ok(b) => b,
            Err(_) => return,
        },
    };
    let utf8_input = source_buf.as_bytes().to_vec();
    let orig_encoding = source_buf.encoding();

    // Law 1: Byte-exact lossless CST parse round-trip.
    let tree = match parse_for_format(source_buf, fmt) {
        Ok(t) => t,
        Err(_) => return,
    };
    assert_eq!(
        tree.render(),
        utf8_input,
        "Law 1: CST lossless round-trip mismatch for {fmt:?}"
    );
    assert!(tree.is_clean(), "Law 1: freshly parsed CST must be clean");
    assert!(
        tree.render_edits().is_empty(),
        "Law 1: freshly parsed CST must emit zero render_edits"
    );

    // Law 2: Tape/Facts projection safety (no panic, stack overflow, or OOM).
    let mut initial_prov: Vec<TapeProvenance> = Vec::new();
    let mut derived_path: Vec<OwnedStep> = Vec::new();
    let initial_proj_ok = match fmt {
        FormatId::Json | FormatId::Jsonc | FormatId::Json5 => match project_json_tape(&tree) {
            Ok((tape, _facts, prov)) => {
                assert_eq!(
                    tape.nodes().len(),
                    prov.len(),
                    "Law 2: JSON tape/provenance length mismatch"
                );
                derived_path = derive_tape_path(&tape, b2);
                initial_prov = prov;
                true
            }
            Err(_) => false,
        },
        FormatId::Yaml => {
            let dup = match b3 & 3 {
                0 => DuplicateKeyPolicy::Last,
                1 => DuplicateKeyPolicy::First,
                2 => DuplicateKeyPolicy::All,
                _ => DuplicateKeyPolicy::Refuse,
            };
            let docs = document_nodes(&tree);
            for doc_idx in 0..docs.len().min(4) {
                if let Ok((t, _f, p)) =
                    project_yaml_document_tape_with_limits(&tree, doc_idx, dup, FUZZ_YAML_LIMITS)
                {
                    assert_eq!(
                        t.nodes().len(),
                        p.len(),
                        "Law 2: YAML doc {doc_idx} tape/provenance length mismatch"
                    );
                }
            }
            // Check default-policy projection with tight limits first to avoid stalling on bombs.
            match project_yaml_document_tape_with_limits(
                &tree,
                0,
                DuplicateKeyPolicy::Last,
                FUZZ_YAML_LIMITS,
            ) {
                Ok((tape, _facts, prov)) => {
                    assert_eq!(tape.nodes().len(), prov.len());
                    derived_path = derive_tape_path(&tape, b2);
                    initial_prov = prov;
                    // Tight limits succeeded, so default limits must also succeed cleanly.
                    let (t_def, _, p_def) = project_yaml_tape(&tree)
                        .expect("default YAML limits must succeed when tight limits succeeded");
                    assert_eq!(t_def.nodes().len(), p_def.len());
                    // Only treat initial input as fully valid for strict verify_commit assertion
                    // if every document in the stream projects cleanly (matching YamlCstAdapter::validate_bytes)
                    // and no shadowed duplicate entry hides an undefined alias or invalid tag.
                    (0..docs.len()).all(|di| {
                        project_yaml_document_tape_with_limits(
                            &tree,
                            di,
                            DuplicateKeyPolicy::All,
                            FUZZ_YAML_LIMITS,
                        )
                        .is_ok()
                    })
                }
                Err(_) => false,
            }
        }
        FormatId::Xml => match project_xml_tape(&tree) {
            Ok((tape, _facts, prov)) => {
                assert_eq!(
                    tape.nodes().len(),
                    prov.len(),
                    "Law 2: XML tape/provenance length mismatch"
                );
                derived_path = derive_tape_path(&tape, b2);
                initial_prov = prov;
                true
            }
            Err(_) => false,
        },
        _ => unreachable!(),
    };

    // Law 3: EditSession mutations + `verify: true` invariants.
    let mut session = match parse_enc {
        None => match EditSession::parse(parse_raw, fmt) {
            Ok(s) => s,
            Err(_) => return,
        },
        Some(enc) => match EditSession::parse_encoded(parse_raw, Some(enc), fmt) {
            Ok(s) => s,
            Err(_) => return,
        },
    };
    let allow_anchors = (b1 & 0x10) != 0;
    let comment_policy = if (b1 & 0x20) == 0 {
        CommentPolicy::PreserveDetached
    } else {
        CommentPolicy::DeleteAttached
    };
    session.set_edit_anchors(allow_anchors);
    session.set_comment_policy(comment_policy);

    let cst_nodes = collect_cst_nodes(session.tree(), 64);
    if cst_nodes.is_empty() {
        return;
    }

    let step_refs: Vec<EditStep<'_>> = derived_path
        .iter()
        .map(|s| match s {
            OwnedStep::Key(k) => EditStep::Key(k.as_str()),
            OwnedStep::Index(i) => EditStep::Index(*i),
        })
        .collect();

    if fmt == FormatId::Json {
        fuzz_fast_json_commit(parse_raw, &utf8_input, &step_refs, b1, b2, b3);
    }

    let pick_node = |sel: u8| -> ChildId {
        let nid = cst_nodes[(sel as usize) % cst_nodes.len()];
        ChildId::node(nid).expect("CST node id within range")
    };

    // Choose target addressing mode: Path, TapeProvenance -> Node, or direct CST Node.
    let target_mode = (b1 >> 6) & 3;
    let target: EditTarget<'_> = match target_mode {
        0 if !step_refs.is_empty() => EditTarget::Path(&step_refs),
        1 if !initial_prov.is_empty() => {
            let p = initial_prov[(b2 as usize) % initial_prov.len()];
            match session.resolve_provenance_for_edit(p) {
                Ok(cid) => EditTarget::Node(cid),
                Err(_) => EditTarget::Node(pick_node(b2)),
            }
        }
        2 => EditTarget::Path(&[]),
        _ => EditTarget::Node(pick_node(b2)),
    };
    let dst_target = if (b3 & 0x80) != 0 && !step_refs.is_empty() {
        EditTarget::Path(&step_refs)
    } else {
        EditTarget::Node(pick_node(b3))
    };
    let anchor_cid = Some(pick_node(b2.wrapping_add(b3)));

    let op = b1 & 0x0F;
    let mut opts = EditOptions {
        reflow: false,
        edit_anchors: allow_anchors,
        comment_policy,
        indent: None,
        tab: false,
        target_format: None,
        verify: true,
    };

    match op {
        0..=11 => {
            let _ = apply_single_op(
                &mut session,
                fmt,
                target,
                dst_target,
                FuzzOpParams {
                    op,
                    b2,
                    b3,
                    anchor_cid,
                },
            );
        }
        12 => {
            // `EditSession::apply_batch` multi-op fuzzing: mixed insert/set/delete/rename,
            // descending delete dedup, and exact atomic rollback on error.
            let pre_bytes = session.tree().render();
            let pre_clean = session.tree().is_clean();

            let p0: Vec<EditStep<'_>> = step_refs.clone();
            let idx0 = [EditStep::Index(0)];
            let idx1 = [EditStep::Index(1)];
            let root_path: [EditStep<'_>; 0] = [];
            let missing_path = [EditStep::Key("__missing_rollback_probe__")];

            let mut batch_ops: Vec<BatchEditOp<'_>> = Vec::with_capacity(6);
            // Op 1: Insert or Set on root / derived path.
            if (b2 & 1) == 0 {
                batch_ops.push(BatchEditOp::Insert {
                    container: if (b2 & 2) == 0 { &root_path } else { &p0 },
                    pos: make_position(b3, None),
                    spec: match (b2 >> 2) & 3 {
                        0 => InsertSpec::Member {
                            key: String::from(make_key_name(b2)),
                            value: make_value_spec(b3),
                        },
                        1 => InsertSpec::Item(make_value_spec(b3)),
                        _ => InsertSpec::Raw(String::from(make_raw_fragment(fmt, b2))),
                    },
                });
            } else {
                batch_ops.push(BatchEditOp::Set {
                    path: &p0,
                    value: make_value_spec(b2),
                });
            }
            // Op 2 & 3: Exercise descending index-delete sorting & duplicate-index dedup.
            if (b2 & 4) != 0 {
                batch_ops.push(BatchEditOp::Delete { path: &idx0 });
                batch_ops.push(BatchEditOp::Delete { path: &idx1 });
                batch_ops.push(BatchEditOp::Delete { path: &idx0 });
            } else if !p0.is_empty() {
                match (b3 >> 2) & 3 {
                    0 => batch_ops.push(BatchEditOp::Rename {
                        path: &p0,
                        new_key: make_key_name(b3),
                    }),
                    1 => batch_ops.push(BatchEditOp::ReplaceRaw {
                        path: &p0,
                        raw: make_raw_fragment(fmt, b3),
                    }),
                    2 => batch_ops.push(BatchEditOp::SetFact {
                        path: &p0,
                        fact: make_fact_edit(fmt, b3),
                    }),
                    _ => batch_ops.push(BatchEditOp::DeleteFact {
                        path: &p0,
                        selector: make_fact_selector(fmt, b3),
                    }),
                }
            }
            // Op 4: Occasionally append an invalid tail op to verify atomic rollback!
            if (b3 & 0x40) != 0 {
                batch_ops.push(BatchEditOp::Delete {
                    path: &missing_path,
                });
            }

            if session.apply_batch(&batch_ops).is_err() {
                assert_eq!(
                    session.tree().render(),
                    pre_bytes,
                    "Law 3: apply_batch failed mid-batch without atomic rollback for {fmt:?}"
                );
                assert_eq!(
                    session.tree().is_clean(),
                    pre_clean,
                    "Law 3: apply_batch error left dirty clean-state for {fmt:?}"
                );
            }
        }
        13 => {
            // Cross-spec conversion commit (e.g., JSONC/JSON5/YAML/XML -> strict JSON).
            opts.target_format = Some(match fmt {
                FormatId::Json => FormatId::Jsonc,
                _ => FormatId::Json,
            });
        }
        14 => {
            // Reflow commit.
            opts.reflow = true;
            opts.indent = Some(if (b2 & 1) == 0 { 2 } else { 4 });
            opts.tab = (b2 & 2) != 0;
        }
        _ => {
            // Set fact then delete fact round-trip.
            let _ = session.set_fact(target, make_fact_edit(fmt, b2));
            let _ = session.delete_fact(target, make_fact_selector(fmt, b2));
        }
    }

    // Only skip commit if YAML initial projection failed (to avoid stalling on alias bombs inside verify).
    if fmt == FormatId::Yaml && !initial_proj_ok {
        return;
    }

    let eff_fmt = opts.target_format.unwrap_or(fmt);

    let commit_res = session.commit(opts);
    if initial_proj_ok && commit_res == Err(EditError::InvalidResult) {
        let rendered = session.tree().render();
        let edits = session.tree().render_edits();
        let applied = apply_edits(&utf8_input, &edits);
        let edited_proj = session.project_tape().map(|(t, _, _)| t.nodes().to_vec());
        let reparsed = parse_for_format(SourceBuf::from_utf8(rendered.clone()).unwrap(), eff_fmt);
        let reparsed_proj = reparsed.as_ref().map(|t| match eff_fmt {
            FormatId::Yaml => project_yaml_tape(t).map(|(tp, _, _)| tp.nodes().to_vec()),
            FormatId::Xml => project_xml_tape(t).map(|(tp, _, _)| tp.nodes().to_vec()),
            _ => project_json_tape(t).map(|(tp, _, _)| tp.nodes().to_vec()),
        });
        panic!(
            "Law 3: verify_commit rejected post-edit tree as InvalidResult \
             (fmt={fmt:?} op={op} target_mode={target_mode} b2={b2:#x} b3={b3:#x})\n\
             INPUT:   {:?}\n\
             OUTPUT:  {:?}\n\
             EDITS:   {:?} (applied==out: {})\n\
             ED_PROJ: {:?}\n\
             RP_PROJ: {:?}",
            String::from_utf8_lossy(&utf8_input),
            String::from_utf8_lossy(&rendered),
            edits,
            applied == rendered,
            edited_proj,
            reparsed_proj,
        );
    }

    if let Ok(res) = commit_res {
        // Verify minimal edits reproduce exact output bytes.
        let mut prev_end = 0usize;
        for e in &res.edits {
            assert!(
                e.start <= e.end && e.end <= utf8_input.len() && e.start >= prev_end,
                "Law 3: invalid TextEdit bounds {e:?} for src_len={}",
                utf8_input.len()
            );
            prev_end = e.end;
        }
        assert_eq!(
            apply_edits(&utf8_input, &res.edits),
            res.bytes,
            "Law 3: apply_edits mismatch for {fmt:?} op={op}"
        );

        // Verify re-parse + byte-exact lossless round-trip.
        let reparsed = parse_for_format(
            SourceBuf::from_utf8(res.bytes.clone()).expect("commit output must be UTF-8"),
            eff_fmt,
        )
        .expect("Law 3: committed bytes must re-parse cleanly");
        assert_eq!(
            reparsed.render(),
            res.bytes,
            "Law 3: re-parsed committed bytes round-trip mismatch"
        );

        // Verify original encoding round-trip (UTF-8 BOM / UTF-16LE / UTF-16BE).
        assert_eq!(res.encoding, orig_encoding);
        if !matches!(res.encoding, SourceEncoding::Utf8 { has_bom: false }) {
            let reencoded = res.render_original_encoding();
            let decoded = SourceBuf::from_encoded(&reencoded, res.encoding)
                .expect("Law 3: re-encoded output must decode cleanly");
            assert_eq!(
                decoded.as_bytes(),
                res.bytes.as_slice(),
                "Law 3: original-encoding round-trip mismatch"
            );
        }
    }
});
