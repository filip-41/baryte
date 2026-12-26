//! Lossless CST and in-memory `sq update { ... }` intent recording, validation, static fast-path
//! commit, and application helpers.

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;

use crate::engine::vm::{ValueHandle, ValueTag, VmStore, handle_to_scalar};
#[cfg(all(feature = "cst", any(feature = "fmt-json", feature = "fmt-config")))]
use crate::host::CancelToken;
#[cfg(all(feature = "cst", any(feature = "fmt-json", feature = "fmt-config")))]
use crate::ir::{JqProgram, Op};
#[cfg(all(feature = "cst", any(feature = "fmt-json", feature = "fmt-config")))]
use crate::lang::sq::CompiledSq;
use crate::lang::sq::ast::RelPos;
use crate::lang::sq::update::{UpdateFacet, UpdateIntent, UpdatePathStep};
use crate::model::columnar::ScalarValue;
#[cfg(feature = "cst")]
use crate::model::{NodeKind, TreeTape, format::FormatId};
#[cfg(all(feature = "cst", any(feature = "fmt-json", feature = "fmt-config")))]
use crate::ops::edit::BatchEditOp;
#[cfg(all(feature = "cst", any(feature = "fmt-json", feature = "fmt-config")))]
use crate::ops::edit::{CommitResult, EditOptions};
#[cfg(feature = "cst")]
use crate::ops::edit::{
    EditSession, EditStep, EditTarget, FactEdit, FactSelector, InsertSpec, Position, ValueSpec,
    resolve_tape_path,
};

#[cfg(feature = "cst")]
use super::QueryError;

pub(super) fn decode_path_handle(
    h: ValueHandle,
    store: &VmStore<'_>,
) -> Result<Vec<UpdatePathStep>, String> {
    let ScalarValue::List(xs) = handle_to_scalar(h, store) else {
        return Ok(Vec::new());
    };
    xs.into_iter()
        .map(|x| match x {
            ScalarValue::Utf8(s) => Ok(UpdatePathStep::Key(s)),
            ScalarValue::Int64(i) if i >= 0 => Ok(UpdatePathStep::Index(i as usize)),
            _ => Err(String::from("invalid path step in update lvalue")),
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn record_intent(
    intents: &mut Vec<UpdateIntent>,
    op_code: u8,
    path_h: ValueHandle,
    node_idx: Option<u32>,
    facet_raw: Option<&str>,
    value_h: ValueHandle,
    extra: Option<&str>,
    src_path_h: ValueHandle,
    src_node_idx: Option<u32>,
    store: &mut VmStore<'_>,
) -> Result<(), String> {
    let (order, path, absent) = (
        intents.len(),
        decode_path_handle(path_h, store)?,
        value_h.tag() == ValueTag::Absent,
    );
    let facet = facet_raw.and_then(|s| {
        s.strip_prefix('&')
            .map(|a| UpdateFacet::Attr(String::from(a)))
            .or_else(|| {
                s.strip_prefix('@')
                    .map(|f| UpdateFacet::Fact(String::from(f)))
            })
    });
    let val = || handle_to_scalar(value_h, store);
    let parent = || path[..path.len().saturating_sub(1)].to_vec();
    let rel = |after: bool| if after { RelPos::After } else { RelPos::Before };
    let intent = match op_code {
        0 if absent => {
            return Err(String::from(
                "cannot assign 'absent' with 'set' (use 'set?' to skip absent values or 'drop' to delete)",
            ));
        }
        0 | 1 if !absent => match facet {
            Some(facet) => UpdateIntent::SetFacet {
                path,
                node_idx,
                facet,
                value: val(),
            },
            None => UpdateIntent::SetValue {
                path,
                node_idx,
                value: val(),
                autovivify: true,
            },
        },
        2 => match facet {
            Some(facet) => UpdateIntent::DeleteFacet {
                path,
                node_idx,
                facet,
            },
            None if node_idx.is_some() || !path.is_empty() => UpdateIntent::Drop {
                path,
                node_idx: node_idx.unwrap_or(0),
            },
            None => return Ok(()),
        },
        3 => UpdateIntent::Rename {
            path,
            node_idx: node_idx.unwrap_or(0),
            new_key: String::from(extra.ok_or_else(|| String::from("rename missing new_key"))?),
        },
        4 | 5 if !absent => UpdateIntent::Insert {
            container_path: parent(),
            anchor_path: path,
            anchor_node_idx: node_idx.unwrap_or(0),
            pos: rel(op_code == 5),
            key: extra.map(String::from),
            value: val(),
            order,
        },
        6 | 7 => UpdateIntent::Move {
            container_path: parent(),
            target_path: decode_path_handle(src_path_h, store)?,
            target_node_idx: src_node_idx.unwrap_or(0),
            anchor_path: path,
            anchor_node_idx: node_idx.unwrap_or(0),
            pos: rel(op_code == 7),
            order,
        },
        8 if !absent => UpdateIntent::Append {
            container_path: path,
            container_node_idx: node_idx,
            value: val(),
            order,
        },
        9 if !absent => UpdateIntent::Prepend {
            container_path: path,
            container_node_idx: node_idx,
            value: val(),
            order,
        },
        10 => {
            let ScalarValue::Struct(es) = val() else {
                return Err(String::from(
                    "merge requires an object on the right-hand side",
                ));
            };
            UpdateIntent::Merge {
                path,
                node_idx,
                entries: es
                    .into_iter()
                    .map(|(k, v)| (String::from(k.as_ref()), v))
                    .collect(),
            }
        }
        _ => return Ok(()),
    };
    intents.push(intent);
    Ok(())
}

#[cfg(all(feature = "cst", any(feature = "fmt-json", feature = "fmt-config")))]
pub(super) fn try_static_root_fast_commit(
    compiled: &CompiledSq,
    bytes: &[u8],
    format: FormatId,
    edit_opts: EditOptions,
    cancel: Option<&dyn CancelToken>,
) -> Result<Option<CommitResult>, QueryError> {
    let supported = match format {
        #[cfg(feature = "fmt-json")]
        FormatId::Json => true,
        #[cfg(feature = "fmt-config")]
        FormatId::Hcl => true,
        _ => false,
    };
    if !supported {
        return Ok(None);
    }
    let Some(sets) = compiled
        .bytecode
        .as_ref()
        .and_then(extract_static_root_sets)
    else {
        return Ok(None);
    };
    if cancel.is_some_and(CancelToken::is_cancelled) {
        return Err(QueryError::SqRuntime(String::from("cancelled")));
    }
    let steps: Vec<_> = sets
        .iter()
        .map(|(k, _)| [EditStep::Key(k.as_str())])
        .collect();
    let ops: Vec<_> = steps
        .iter()
        .zip(&sets)
        .map(|(p, (_, v))| BatchEditOp::Set {
            path: p.as_slice(),
            value: v.clone(),
        })
        .collect();
    let pe = |e: crate::ops::edit::EditError| {
        QueryError::SqRuntime(alloc::format!("document parse error: {e}"))
    };
    match format {
        #[cfg(feature = "fmt-json")]
        FormatId::Json => EditSession::try_fast_json_commit(bytes, &ops, edit_opts).map_err(pe),
        #[cfg(feature = "fmt-config")]
        FormatId::Hcl => EditSession::try_fast_hcl_commit(bytes, &ops, edit_opts).map_err(pe),
        _ => Ok(None),
    }
}

#[cfg(all(feature = "cst", any(feature = "fmt-json", feature = "fmt-config")))]
fn extract_static_root_sets(prog: &JqProgram) -> Option<Vec<(String, ValueSpec)>> {
    #[rustfmt::skip]
    const PAT: [Op; 23] = [
        Op::PushConst, Op::Comma, Op::Pop, Op::PushConst, Op::StoreLocal, Op::LoadInput,
        Op::StoreLocal, Op::LoadLocal, Op::Field, Op::StoreLocal, Op::LoadLocal, Op::CallBuiltin,
        Op::StoreLocal, Op::PushConst, Op::LoadLocal, Op::LoadLocal, Op::PushConst, Op::PushConst,
        Op::PushConst, Op::PushConst, Op::PushConst, Op::CallBuiltin, Op::Pop,
    ];
    let code = &prog.code;
    if !prog.funcs.is_empty()
        || !prog.globals.is_empty()
        || !prog.embeds.is_empty()
        || !prog.patterns.is_empty()
        || code.len() < 26
        || code[0].op != Op::Jump
        || code[0].imm32 != 1
        || code[code.len() - 1].op != Op::Ret
        || code[code.len() - 2].op != Op::PushConst
    {
        return None;
    }
    let body = &code[1..code.len() - 2];
    if !body.len().is_multiple_of(23) {
        return None;
    }
    let is_null = |imm: u32| matches!(prog.consts.get(imm as usize), Some(ScalarValue::Null));
    let is_bi = |ins: crate::ir::Instr, id: u16| {
        (ins.flags & Op::BUILTIN_BY_ID) != 0 && ins.imm32 == u32::from(id)
    };
    body.as_chunks::<23>()
        .0
        .iter()
        .enumerate()
        .map(|(ci, b)| {
            if !b.iter().zip(PAT).all(|(ins, op)| ins.op == op)
                || b[1].imm32 as usize != 1 + ci * 23 + 22
                || !is_bi(b[11], Op::SQ_BI_TREE_NODE_IDX)
                || !is_bi(b[21], Op::SQ_BI_EMIT_INTENT)
                || !matches!(
                    prog.consts.get(b[13].imm32 as usize),
                    Some(ScalarValue::Int64(0))
                )
                || b[14].reg_a != b[4].reg_a
                || b[15].reg_a != b[12].reg_a
                || ![b[0], b[16], b[18], b[19], b[20]]
                    .into_iter()
                    .all(|x| is_null(x.imm32))
            {
                return None;
            }
            let Some(ScalarValue::List(ks)) = prog.consts.get(b[3].imm32 as usize) else {
                return None;
            };
            let [ScalarValue::Utf8(key)] = ks.as_slice() else {
                return None;
            };
            let val = prog.consts.get(b[17].imm32 as usize)?;
            if prog.key_consts.get(b[8].imm32 as usize).map(String::as_str) != Some(key.as_str())
                || matches!(val, ScalarValue::Absent)
                || matches!(val, ScalarValue::Float64(f) if !f.is_finite())
            {
                return None;
            }
            Some((key.clone(), ValueSpec::from_scalar(val)))
        })
        .collect()
}

pub(super) fn collect_existing_keys_scalar(
    v: &ScalarValue,
    path: &mut Vec<UpdatePathStep>,
    out: &mut BTreeMap<Vec<UpdatePathStep>, BTreeSet<String>>,
) {
    match v {
        ScalarValue::Struct(entries) => {
            out.insert(
                path.clone(),
                entries
                    .iter()
                    .map(|(k, _)| String::from(k.as_ref()))
                    .collect(),
            );
            for (k, child) in entries {
                path.push(UpdatePathStep::Key(String::from(k.as_ref())));
                collect_existing_keys_scalar(child, path, out);
                path.pop();
            }
        }
        ScalarValue::List(elems) => {
            for (i, child) in elems.iter().enumerate() {
                path.push(UpdatePathStep::Index(i));
                collect_existing_keys_scalar(child, path, out);
                path.pop();
            }
        }
        _ => {}
    }
}

#[cfg(feature = "cst")]
pub(super) fn collect_existing_keys_for_intents(
    tape: &TreeTape<'_>,
    intents: &[UpdateIntent],
) -> BTreeMap<Vec<UpdatePathStep>, BTreeSet<String>> {
    let mut out = BTreeMap::new();
    if !intents.iter().any(|it| {
        matches!(
            it,
            UpdateIntent::Rename { .. } | UpdateIntent::Insert { key: Some(_), .. }
        )
    }) {
        return out;
    }
    if tape
        .nodes()
        .first()
        .and_then(|n| n.kind())
        .is_some_and(NodeKind::is_markup)
    {
        collect_existing_keys_scalar(&tape.to_scalar(0), &mut Vec::new(), &mut out);
        return out;
    }
    let (mut buf, nodes) = (Vec::new(), tape.nodes());
    for it in intents {
        let parent_path = match it {
            UpdateIntent::Rename { path, .. } if !path.is_empty() => &path[..path.len() - 1],
            UpdateIntent::Insert {
                container_path,
                key: Some(_),
                ..
            } => container_path.as_slice(),
            _ => continue,
        };
        if out.contains_key(parent_path) {
            continue;
        }
        let Some(cidx) = resolve_tape_path(tape, &as_edit_steps(parent_path), false) else {
            continue;
        };
        if nodes[cidx].kind() != Some(NodeKind::Object) {
            continue;
        }
        let end = cidx
            .saturating_add(nodes[cidx].n() as usize)
            .min(nodes.len());
        let (mut keys, mut p) = (BTreeSet::new(), cidx + 1);
        while p + 1 < end {
            keys.insert(tape.decode_string_lossy(nodes[p], &mut buf));
            p = tape.next_sibling(p + 1);
        }
        out.insert(parent_path.to_vec(), keys);
    }
    out
}

#[cfg(feature = "cst")]
pub(super) fn apply_validated_intents(
    session: &mut EditSession,
    ordered: &[UpdateIntent],
    prov: &[crate::model::cst::editor::TapeProvenance],
    format: FormatId,
) -> Result<(), QueryError> {
    if ordered.is_empty() {
        return Ok(());
    }
    let rcid = |n: u32, s: &mut EditSession| {
        prov.get(n as usize)
            .and_then(|&p| s.resolve_provenance_for_edit(p).ok())
    };
    let rel = |p: RelPos, a| {
        if p == RelPos::Before {
            Position::Before(a)
        } else {
            Position::After(a)
        }
    };
    let me = |e: crate::ops::edit::EditError| {
        QueryError::SqRuntime(alloc::format!("CST update failed: {e}"))
    };
    let anc = |n: u32, ap: &[UpdatePathStep], s: &mut EditSession| {
        rcid(n, s).map_or_else(
            || s.resolve(EditTarget::Path(&as_edit_steps(ap))).map_err(me),
            Ok,
        )
    };
    macro_rules! on_tgt {
        ($s:expr, $nidx:expr, $path:expr, |$t:ident| $body:expr) => {{
            let cid = $nidx.and_then(|n| rcid(n, $s));
            let steps = as_edit_steps($path);
            let $t = cid.map_or(EditTarget::Path(&steps), EditTarget::Node);
            $body.map_err(me)?;
        }};
    }
    session.transaction(|s| {
        for it in ordered {
            match it {
                UpdateIntent::SetValue {
                    path,
                    node_idx,
                    value,
                    autovivify,
                } => {
                    let v = ValueSpec::from_scalar(value);
                    match node_idx.and_then(|n| rcid(n, s)) {
                        Some(cid) => s.set(EditTarget::Node(cid), v).map_err(me)?,
                        None => s
                            .set_path(&as_edit_steps(path), v, *autovivify)
                            .map_err(me)?,
                    }
                }
                UpdateIntent::Merge { path, entries, .. } => {
                    let mut steps = as_edit_steps(path);
                    for (k, val) in entries {
                        steps.push(EditStep::Key(k));
                        s.set_path(&steps, ValueSpec::from_scalar(val), true)
                            .map_err(me)?;
                        steps.pop();
                    }
                }
                UpdateIntent::SetFacet {
                    path,
                    node_idx,
                    facet,
                    value,
                } => {
                    let edit = build_fact_edit(facet, value, format)?;
                    let sel = edit
                        .is_none()
                        .then(|| build_fact_selector(facet))
                        .transpose()?;
                    on_tgt!(s, *node_idx, path, |t| match edit {
                        Some(f) => s.set_fact(t, f),
                        None => s.delete_fact(t, sel.unwrap()),
                    });
                }
                UpdateIntent::DeleteFacet {
                    path,
                    node_idx,
                    facet,
                } => {
                    let sel = build_fact_selector(facet)?;
                    on_tgt!(s, *node_idx, path, |t| s.delete_fact(t, sel));
                }
                UpdateIntent::Rename {
                    path,
                    node_idx,
                    new_key,
                } => {
                    on_tgt!(s, Some(*node_idx), path, |t| s.rename(t, new_key));
                }
                UpdateIntent::Drop { path, node_idx } => {
                    on_tgt!(s, Some(*node_idx), path, |t| s.delete(t));
                }
                UpdateIntent::Move {
                    container_path,
                    target_path,
                    target_node_idx,
                    anchor_path,
                    anchor_node_idx,
                    pos,
                    ..
                } => {
                    let (a, dp) = (
                        anc(*anchor_node_idx, anchor_path, s)?,
                        as_edit_steps(container_path),
                    );
                    on_tgt!(s, Some(*target_node_idx), target_path, |t| s.move_node(
                        t,
                        EditTarget::Path(&dp),
                        rel(*pos, a)
                    ));
                }
                UpdateIntent::Append {
                    container_path,
                    container_node_idx,
                    value,
                    ..
                }
                | UpdateIntent::Prepend {
                    container_path,
                    container_node_idx,
                    value,
                    ..
                } => {
                    let pos = if matches!(it, UpdateIntent::Append { .. }) {
                        Position::Last
                    } else {
                        Position::First
                    };
                    on_tgt!(s, *container_node_idx, container_path, |t| s.insert(
                        t,
                        pos,
                        InsertSpec::Item(ValueSpec::from_scalar(value))
                    ));
                }
                UpdateIntent::Insert {
                    container_path,
                    anchor_path,
                    anchor_node_idx,
                    pos,
                    key,
                    value,
                    ..
                } => {
                    let (a, v) = (
                        anc(*anchor_node_idx, anchor_path, s)?,
                        ValueSpec::from_scalar(value),
                    );
                    let spec = match key {
                        Some(k) => InsertSpec::Member {
                            key: k.clone(),
                            value: v,
                        },
                        None => InsertSpec::Item(v),
                    };
                    s.insert(
                        EditTarget::Path(&as_edit_steps(container_path)),
                        rel(*pos, a),
                        spec,
                    )
                    .map_err(me)?;
                }
            }
        }
        Ok(())
    })
}

#[cfg(feature = "cst")]
fn build_fact_selector(facet: &UpdateFacet) -> Result<FactSelector, QueryError> {
    match facet {
        UpdateFacet::Attr(name) => Ok(FactSelector::XmlAttr(name.clone())),
        UpdateFacet::Fact(raw) => match crate::engine::vm::canonical_fact_name(raw) {
            "comment" => Ok(FactSelector::HeadComment),
            "comment_inline" => Ok(FactSelector::InlineComment),
            "comment_foot" => Ok(FactSelector::FooterComment),
            "tag" => Ok(FactSelector::YamlTag),
            "anchor" => Ok(FactSelector::YamlAnchor),
            other => Err(QueryError::SqRuntime(alloc::format!(
                "unsupported fact selector '@{other}'"
            ))),
        },
    }
}

#[cfg(feature = "cst")]
fn build_fact_edit(
    facet: &UpdateFacet,
    val: &ScalarValue,
    format: FormatId,
) -> Result<Option<FactEdit>, QueryError> {
    let req_str = |msg: &str| match val {
        ScalarValue::Utf8(s) => Ok(s.clone()),
        _ => Err(QueryError::SqRuntime(String::from(msg))),
    };
    let err = |m: String| Err(QueryError::SqRuntime(m));
    match facet {
        UpdateFacet::Attr(name) if format != FormatId::Xml => err(alloc::format!(
            "format '{}' does not support XML attribute '&{name}'",
            format.name()
        )),
        UpdateFacet::Attr(name) => Ok(Some(FactEdit::XmlAttr {
            name: name.clone(),
            value: req_str("attribute value must be a string")?,
        })),
        UpdateFacet::Fact(raw) => match crate::engine::vm::canonical_fact_name(raw) {
            c @ ("name" | "namespace" | "content" | "pi" | "doctype" | "directives" | "merge") => {
                err(alloc::format!("fact '@{c}' is read-only"))
            }
            c @ ("comment" | "comment_inline" | "comment_foot") => {
                if format == FormatId::Json {
                    return err(String::from("plain JSON does not support comments"));
                }
                let text = match val {
                    ScalarValue::List(xs) if xs.is_empty() => return Ok(None),
                    ScalarValue::List(xs) => xs
                        .iter()
                        .map(|x| match x {
                            ScalarValue::Utf8(s) => Ok(s.as_str()),
                            _ => Err(QueryError::SqRuntime(String::from(
                                "comment array elements must be strings",
                            ))),
                        })
                        .collect::<Result<Vec<_>, _>>()?
                        .join("\n"),
                    ScalarValue::Utf8(s) => s.clone(),
                    _ => {
                        return err(String::from(
                            "comment fact must be a string or array of strings",
                        ));
                    }
                };
                Ok(Some(match c {
                    "comment" => FactEdit::HeadComment(text),
                    "comment_inline" => FactEdit::InlineComment(text),
                    _ => FactEdit::FooterComment(text),
                }))
            }
            c @ ("tag" | "anchor") if format != FormatId::Yaml => err(alloc::format!(
                "format '{}' does not support YAML {c}s",
                format.name()
            )),
            c @ ("tag" | "anchor") => {
                let s = req_str(&alloc::format!("{c} must be a string"))?;
                Ok(Some(if c == "tag" {
                    FactEdit::YamlTag(s)
                } else {
                    FactEdit::YamlAnchor(s)
                }))
            }
            c => err(alloc::format!(
                "unsupported writable fact '@{c}' for format '{}'",
                format.name()
            )),
        },
    }
}

#[cfg(feature = "cst")]
fn as_edit_steps(p: &[UpdatePathStep]) -> Vec<EditStep<'_>> {
    p.iter()
        .map(|s| match s {
            UpdatePathStep::Key(k) => EditStep::Key(k.as_str()),
            UpdatePathStep::Index(i) => EditStep::Index(*i),
        })
        .collect()
}

fn walk_mut<'a>(
    mut cur: &'a mut ScalarValue,
    path: &[UpdatePathStep],
    autovivify: bool,
) -> Option<&'a mut ScalarValue> {
    for step in path {
        cur = match (cur, step) {
            (ScalarValue::Struct(es), UpdatePathStep::Key(k)) => {
                if let Some(p) = es.iter().position(|(ek, _)| ek.as_ref() == k.as_str()) {
                    &mut es[p].1
                } else if autovivify {
                    es.push((k.clone().into_boxed_str(), ScalarValue::Struct(Vec::new())));
                    &mut es.last_mut().unwrap().1
                } else {
                    return None;
                }
            }
            (ScalarValue::List(xs), UpdatePathStep::Index(i)) if *i < xs.len() => &mut xs[*i],
            _ => return None,
        };
    }
    Some(cur)
}

fn eval_intent_steps(
    root: &mut ScalarValue,
    parent: &[UpdatePathStep],
    step: &UpdatePathStep,
    insert: Option<(RelPos, Option<Box<str>>, ScalarValue)>,
) -> Result<(Option<Box<str>>, ScalarValue), String> {
    let cont = walk_mut(root, parent, false).ok_or_else(|| String::from("container not found"))?;
    if let Some((pos, key, value)) = insert {
        let adj = |i: usize| i + usize::from(pos != RelPos::Before);
        match (cont, step, key) {
            (ScalarValue::List(xs), UpdatePathStep::Index(i), None) if *i < xs.len() => {
                xs.insert(adj(*i), value)
            }
            (ScalarValue::Struct(es), UpdatePathStep::Key(ak), Some(k)) => {
                let p = es
                    .iter()
                    .position(|(ek, _)| ek.as_ref() == ak.as_str())
                    .ok_or_else(|| String::from("anchor key not found"))?;
                es.insert(adj(p), (k, value));
            }
            _ => return Err(String::from("invalid insert/move target or anchor")),
        }
        return Ok((None, ScalarValue::Null));
    }
    match (cont, step) {
        (ScalarValue::List(xs), UpdatePathStep::Index(i)) if *i < xs.len() => {
            Ok((None, xs.remove(*i)))
        }
        (ScalarValue::Struct(es), UpdatePathStep::Key(k)) => {
            let p = es
                .iter()
                .position(|(ek, _)| ek.as_ref() == k.as_str())
                .ok_or_else(|| String::from("target key not found"))?;
            let (ek, v) = es.remove(p);
            Ok((Some(ek), v))
        }
        _ => Err(String::from("invalid target step")),
    }
}

fn upsert_struct_field(es: &mut Vec<(Box<str>, ScalarValue)>, k: &str, v: ScalarValue) {
    if let Some(p) = es.iter().position(|(ek, _)| ek.as_ref() == k) {
        es[p].1 = v;
    } else {
        es.push((Box::from(k), v));
    }
}

pub(super) fn apply_intent_in_memory(
    root: &mut ScalarValue,
    intent: &UpdateIntent,
) -> Result<(), String> {
    match intent {
        UpdateIntent::SetValue { path, value, .. } => {
            let Some((last, par)) = path.split_last() else {
                *root = value.clone();
                return Ok(());
            };
            match (
                walk_mut(root, par, true)
                    .ok_or_else(|| String::from("cannot traverse update path"))?,
                last,
            ) {
                (ScalarValue::Struct(es), UpdatePathStep::Key(k)) => {
                    upsert_struct_field(es, k, value.clone())
                }
                (ScalarValue::List(xs), UpdatePathStep::Index(i)) if *i < xs.len() => {
                    xs[*i] = value.clone()
                }
                _ => return Err(String::from("cannot assign update target")),
            }
        }
        UpdateIntent::Drop { path, .. } => {
            if let Some((last, par)) = path.split_last() {
                let _ = eval_intent_steps(root, par, last, None);
            }
        }
        UpdateIntent::Rename { path, new_key, .. } => {
            if let Some((UpdatePathStep::Key(old_k), par)) = path.split_last()
                && let Some(ScalarValue::Struct(es)) = walk_mut(root, par, false)
                && let Some(p) = es.iter().position(|(ek, _)| ek.as_ref() == old_k.as_str())
            {
                es[p].0 = new_key.clone().into_boxed_str();
            }
        }
        UpdateIntent::Append {
            container_path,
            value,
            ..
        }
        | UpdateIntent::Prepend {
            container_path,
            value,
            ..
        } => {
            let Some(ScalarValue::List(xs)) = walk_mut(root, container_path, false) else {
                return Err(String::from("target container not found"));
            };
            if matches!(intent, UpdateIntent::Append { .. }) {
                xs.push(value.clone());
            } else {
                xs.insert(0, value.clone());
            }
        }
        UpdateIntent::Merge { path, entries, .. } => {
            let Some(ScalarValue::Struct(es)) = walk_mut(root, path, false) else {
                return Err(String::from("merge target not found"));
            };
            for (k, v) in entries {
                upsert_struct_field(es, k, v.clone());
            }
        }
        UpdateIntent::Insert {
            container_path,
            anchor_path,
            pos,
            key,
            value,
            ..
        } => {
            let a = anchor_path
                .last()
                .ok_or_else(|| String::from("insert anchor missing"))?;
            eval_intent_steps(
                root,
                container_path,
                a,
                Some((
                    *pos,
                    key.as_ref().map(|k| k.clone().into_boxed_str()),
                    value.clone(),
                )),
            )?;
        }
        UpdateIntent::Move {
            container_path,
            target_path,
            anchor_path,
            pos,
            ..
        } => {
            let (Some((tl, tp)), Some(al)) = (target_path.split_last(), anchor_path.last()) else {
                return Err(String::from("invalid move path"));
            };
            let (rk, rv) = eval_intent_steps(root, tp, tl, None)?;
            let adj_a = match (tp == container_path.as_slice(), tl, al) {
                (true, UpdatePathStep::Index(ti), UpdatePathStep::Index(ai)) if ti < ai => {
                    UpdatePathStep::Index(ai - 1)
                }
                _ => al.clone(),
            };
            eval_intent_steps(root, container_path, &adj_a, Some((*pos, rk, rv)))?;
        }
        _ => {}
    }
    Ok(())
}
