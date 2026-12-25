//! INI [`CstEditDriver`] and public byte-preserving CST edit operations.

#![forbid(unsafe_code)]

use alloc::{vec, vec::Vec};

use super::parse::{
    decode_ini_value, member_key_token, member_sep_token, member_val_node, section_name_token,
};
use super::write::{fmt_ini_f64_body, fmt_ini_str_body, is_valid_ini_name};
use super::{IniCstAdapter, root_value_node};
use crate::model::TreeTape;
use crate::model::cst::driver::{
    CstEditDriver, DeleteOutcome, EditStep, FactEdit, FactSelector, InsertSpec, Position,
    ValueSpec, impl_kv_cst_adapter,
};
use crate::model::cst::editor::{BatchEditor, TapeProvenance};
use crate::model::cst::helpers::{
    apply_hoisted_comment, capture_file_prefix, collect_hws_bytes, compute_hoisted_comment,
    detect_newline_with_ancestors, has_nl, move_within_container, mutate_kv_comment,
    push_indent_trivia, reorder_slot_nodes, resolve_child_slot, resolve_entry_by_kind,
    splice_reordered_slots, synth_tok, transfer_file_prefix,
};
use crate::model::cst::layout::{EditError as EE, EditError};
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TokenId, TriviaKind as TrK, token_flags as TF,
};
use crate::model::cst::trivia::{CommentPolicy, CommentStyle};
use crate::model::cst::{SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::{FactStyle, TreeFacts};
use crate::model::write::write_i64_bytes;

const SEMI_STYLE: CommentStyle = CommentStyle {
    line_prefix: Some("; "),
    block_delims: None,
    block_forbidden: None,
    pad_block_spaces: false,
};

struct SepStyle {
    sep: &'static [u8],
    pre: Vec<u8>,
    post: Vec<u8>,
    nl: &'static [u8],
}

macro_rules! ini_fns { ($($i:item)*) => { $($i)* }; }
ini_fns! {
    fn item_slots(tree: &CstTree, c: NodeId) -> Vec<usize> { tree.children_of(c).iter().enumerate().filter_map(|(i, ch)| matches!(tree.kind_of(ch.as_node()?), Some(SK::MEMBER | SK::MAPPING)).then_some(i)).collect() }
    fn root_has_named(tree: &CstTree, root: NodeId, kind: SK, name: &[u8]) -> bool { tree.children_of(root).iter().any(|c| c.as_node().filter(|&n| tree.kind_of(n) == Some(kind)).and_then(|n| if kind == SK::MAPPING { section_name_token(tree, n) } else { member_key_token(tree, n) }).is_some_and(|t| tree.token_bytes(t) == name)) }
    fn root_order_valid(tree: &CstTree, nodes: &[NodeId]) -> bool { let mut sec = false; nodes.iter().all(|&n| match tree.kind_of(n) { Some(SK::MAPPING) => { sec = true; true } Some(SK::MEMBER) => !sec, _ => true }) }
    fn same_section_blocks(tree: &CstTree, root: NodeId, sec: NodeId) -> Vec<(usize, NodeId)> { section_name_token(tree, sec).map(|t| tree.token_bytes(t)).map_or_else(Vec::new, |name| tree.children_of(root).iter().enumerate().filter_map(|(i, c)| c.as_node().filter(|&n| tree.kind_of(n) == Some(SK::MAPPING) && section_name_token(tree, n).map(|t| tree.token_bytes(t)) == Some(name)).map(|n| (i, n))).collect()) }
    fn resolve_entry(tree: &CstTree, target: ChildId) -> Result<(NodeId, usize, NodeId), EE> { resolve_entry_by_kind(tree, target, |k| matches!(k, SK::MEMBER | SK::MAPPING), |k| k == SK::SCALAR) }
    fn resolve_slot(tree: &CstTree, c: NodeId, pos: Position) -> Result<usize, EE> { let (slots, end) = (item_slots(tree, c), tree.children_of(c).len()); resolve_child_slot(tree, c, &slots, slots.first().copied().unwrap_or(end), end, pos) }
    fn ensure_node_nl_ini(ed: &mut BatchEditor<'_>, node: NodeId, nl: &[u8]) -> Result<(), EE> { if let Some((o, lt)) = ed.tree().last_token_with_owner(node) { ensure_tok_nl(ed, o, lt, nl)?; } Ok(()) }
    fn ensure_nonfinal_ini(ed: &mut BatchEditor<'_>, nodes: &[NodeId], nl: &[u8]) -> Result<(), EE> { for &n in &nodes[..nodes.len().saturating_sub(1)] { ensure_node_nl_ini(ed, n, nl)?; } Ok(()) }
    fn ensure_prev_nl_ini(ed: &mut BatchEditor<'_>, c: NodeId, slot: usize, nl: &[u8]) -> Result<(), EE> { if let Some((o, lt)) = ed.tree().children_of(c)[..slot].iter().rev().find_map(|x| x.as_token().map(|t| (c, t)).or_else(|| x.as_node().and_then(|n| ed.tree().last_token_with_owner(n)))) { ensure_tok_nl(ed, o, lt, nl)?; } Ok(()) }
}

fn detect_style(tree: &CstTree, c: NodeId) -> SepStyle {
    let scan = |nid: NodeId| {
        tree.children_of(nid).iter().find_map(|ch| {
            let mn = ch
                .as_node()
                .filter(|&n| tree.kind_of(n) == Some(SK::MEMBER))?;
            let (kt, st) = (member_key_token(tree, mn)?, member_sep_token(tree, mn)?);
            Some((
                if tree.token_bytes(st) == b":" {
                    &b":"[..]
                } else {
                    b"="
                },
                collect_hws_bytes(tree, kt),
                collect_hws_bytes(tree, st),
            ))
        })
    };
    let (sep, pre, post) = scan(c)
        .or_else(|| root_value_node(tree).and_then(scan))
        .unwrap_or((b"=", b" ".to_vec(), b" ".to_vec()));
    SepStyle {
        sep,
        pre,
        post,
        nl: detect_newline_with_ancestors(tree, c),
    }
}

fn format_ini_scalar(value: &ValueSpec, old_flags: u8) -> Result<(TK, u8, Vec<u8>), EE> {
    let mut b = Vec::new();
    match value {
        ValueSpec::Bool(v) => Ok((
            TK::BOOL,
            0,
            if *v { &b"true"[..] } else { b"false" }.to_vec(),
        )),
        ValueSpec::Int(v) => {
            write_i64_bytes(*v, &mut b);
            Ok((TK::NUMBER, 0, b))
        }
        ValueSpec::Float(f) => Ok((
            TK::NUMBER,
            0,
            fmt_ini_f64_body(*f).ok_or(EE::UnspellableValue)?,
        )),
        ValueSpec::String(s) => {
            let st = if (old_flags & TF::SINGLE_QUOTED) != 0 {
                Some(FactStyle::Single)
            } else if (old_flags & TF::DOUBLE_QUOTED) != 0 {
                Some(FactStyle::Double)
            } else {
                None
            };
            let (fl, out) = fmt_ini_str_body(s, st, false);
            Ok((if fl != 0 { TK::STRING } else { TK::SCALAR }, fl, out))
        }
        ValueSpec::Raw(raw) => {
            if raw.ends_with(['\r', '\n']) {
                return Err(EE::SyntaxError);
            }
            b.extend_from_slice(b"k = ");
            b.extend_from_slice(raw.as_bytes());
            b.extend_from_slice(b"\nz = 1\n");
            let tree = super::parse_ini_cst(SourceBuf::from_utf8(b)?)?;
            let root = root_value_node(&tree).ok_or(EE::SyntaxError)?;
            let eof_ok = tree
                .last_child_token(tree.root())
                .is_some_and(|e| tree.leading_trivia(e).is_empty());
            let mn = (tree.children_of(root).len() == 2 && eof_ok)
                .then(|| tree.child_node(root, 0))
                .flatten()
                .ok_or(EE::SyntaxError)?;
            let vt = tree
                .first_token(member_val_node(&tree, mn).ok_or(EE::SyntaxError)?)
                .ok_or(EE::SyntaxError)?;
            let (tok, tr) = (
                tree.token(vt).ok_or(EE::SyntaxError)?,
                tree.trailing_trivia(vt),
            );
            let unq = (tok.flags & (TF::SINGLE_QUOTED | TF::DOUBLE_QUOTED)) == 0;
            if tok.span.offset() != 4
                || tok.span.len() as usize != raw.len()
                || tr.len() != 1
                || tr[0].kind() != TrK::Newline
                || (unq && raw.ends_with('\\'))
            {
                return Err(EE::SyntaxError);
            }
            Ok((tok.token_kind(), tok.flags, tree.token_bytes(vt).to_vec()))
        }
        _ => Err(EE::UnspellableValue),
    }
}

fn ensure_tok_nl(ed: &mut BatchEditor<'_>, o: NodeId, lt: TokenId, nl: &[u8]) -> Result<(), EE> {
    if has_nl(ed.tree().trailing_trivia(lt)) {
        return Ok(());
    }
    let mut tr = ed.tree().trailing_trivia(lt).to_vec();
    tr.push(ed.nl(nl)?);
    let tok_opt = ed.tree().token(lt).copied();
    let unq_bs = ed.tree().kind_of(o) == Some(SK::SCALAR)
        && tok_opt.is_some_and(|t| (t.flags & (TF::SINGLE_QUOTED | TF::DOUBLE_QUOTED)) == 0)
        && ed.tree().token_bytes(lt).ends_with(b"\\");
    if unq_bs {
        let dec = decode_ini_value(ed.tree().token_bytes(lt), tok_opt.map_or(0, |t| t.flags))?;
        let (fl, quoted) = fmt_ini_str_body(
            core::str::from_utf8(&dec).map_err(|_| EE::SyntaxError)?,
            Some(FactStyle::Double),
            false,
        );
        let lead = ed.tree().leading_trivia(lt).to_vec();
        let nt = synth_tok(ed, TK::STRING, fl, &quoted, &lead, &tr)?;
        ed.replace_subtree(o, 0, nt);
    } else {
        ed.set_trail(o, lt, tr);
    }
    Ok(())
}

fn build_member(
    ed: &mut BatchEditor<'_>,
    key: &str,
    val: &ValueSpec,
    st: &SepStyle,
) -> Result<NodeId, EE> {
    if !is_valid_ini_name(key, false) {
        return Err(EE::BadName);
    }
    let (vk, vf, vb) = format_ini_scalar(val, 0)?;
    let (mut k_tr, mut s_tr) = (Vec::new(), Vec::new());
    push_indent_trivia(ed, &st.pre, &mut k_tr)?;
    if !vb.is_empty() {
        push_indent_trivia(ed, &st.post, &mut s_tr)?;
    }
    let (kt, sep, nl) = (
        synth_tok(ed, TK::SCALAR, 0, key.as_bytes(), &[], &k_tr)?,
        synth_tok(ed, TK::PUNCT, 0, st.sep, &[], &s_tr)?,
        ed.nl(st.nl)?,
    );
    let vt = synth_tok(ed, vk, vf, &vb, &[], &[nl])?;
    let vn = ChildId::node(ed.alloc_synth_node(SK::SCALAR, 0, 0, &[vt])?)?;
    Ok(ed.alloc_synth_node(SK::MEMBER, 0, 0, &[kt, sep, vn])?)
}

fn mutate_comment(
    tree: &mut CstTree,
    target: ChildId,
    sel: FactSelector,
    body: Option<&str>,
) -> Result<(), EE> {
    let style = (0..tree.tokens().len())
        .find_map(|i| {
            let t = TokenId(i as u32);
            tree.leading_trivia(t)
                .iter()
                .chain(tree.trailing_trivia(t))
                .find(|p| p.kind().is_comment())
                .map(|&p| {
                    if tree.trivia_bytes(p).starts_with(b"#") {
                        CommentStyle::HASH_LINE
                    } else {
                        SEMI_STYLE
                    }
                })
        })
        .unwrap_or(SEMI_STYLE);
    let nid = target.as_node().ok_or(EE::InvalidTarget)?;
    let entry = if tree.kind_of(nid) == Some(SK::SCALAR) {
        tree.parent_of(nid)
    } else {
        nid
    };
    let inline = if sel == FactSelector::InlineComment {
        Some(if tree.kind_of(entry) == Some(SK::MAPPING) {
            (
                entry,
                tree.children_of(entry)
                    .get(2)
                    .and_then(|c| c.as_token())
                    .ok_or(EE::InvalidTarget)?,
            )
        } else {
            tree.last_token_with_owner(entry).ok_or(EE::InvalidTarget)?
        })
    } else {
        None
    };
    let last_tok = root_value_node(tree).and_then(|n| tree.last_token_with_owner(n));
    mutate_kv_comment(tree, entry, sel, body, style, inline, |ed, nl, _| {
        if let Some((o, lt)) = last_tok {
            ensure_tok_nl(ed, o, lt, nl)?;
        }
        Ok(())
    })
}

impl_kv_cst_adapter!(IniCstAdapter, move_node);

impl CstEditDriver for IniCstAdapter {
    ini_fns! {
        fn parse(&self, src: SourceBuf) -> Result<CstTree, EE> { super::parse_ini_cst_with_options(src, self.options()) }
        fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EE> { super::validate_with_options(bytes, self.options()) }
        fn project_tape<'t>(&self, tree: &'t CstTree) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EE> { super::project_ini_tape_with_options(tree, self.options()) }
        fn root_value_node(&self, tree: &CstTree) -> Option<NodeId> { root_value_node(tree) }
        fn delete_fact(&self, tree: &mut CstTree, target: ChildId, selector: FactSelector) -> Result<(), EE> { mutate_comment(tree, target, selector, None) }
        fn set_fact(&self, tree: &mut CstTree, target: ChildId, fact: FactEdit) -> Result<(), EE> { let (sel, text) = match &fact { FactEdit::HeadComment(s) => (FactSelector::HeadComment, s.as_str()), FactEdit::InlineComment(s) => (FactSelector::InlineComment, s.as_str()), FactEdit::FooterComment(s) => (FactSelector::FooterComment, s.as_str()), _ => return Err(EE::UnspellableValue) }; mutate_comment(tree, target, sel, Some(text)) }
        fn delete(&self, tree: &mut CstTree, target: ChildId, policy: CommentPolicy) -> Result<DeleteOutcome, EE> { let (parent, slot, entry) = resolve_entry(tree, target)?; let (deleted_first_token, hoisted, old_pfx) = (tree.first_token(entry), compute_hoisted_comment(tree, parent, slot, entry, policy), capture_file_prefix(tree, false)); let targets = if tree.kind_of(entry) == Some(SK::MAPPING) { same_section_blocks(tree, parent, entry) } else { vec![(slot, entry)] }; BatchEditor::run(tree, |ed| { for (s, e) in targets.into_iter().rev() { let h = compute_hoisted_comment(ed.tree(), parent, s, e, policy); apply_hoisted_comment(ed, h.as_ref()); ed.remove_child(parent, s); } Ok(()) })?; transfer_file_prefix(tree, old_pfx, false, b"\n")?; Ok(DeleteOutcome { deleted_first_token, hoisted }) }
        fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EE> { let (parent, _, e) = resolve_entry(tree, target)?; let sec = tree.kind_of(e) == Some(SK::MAPPING); if !is_valid_ini_name(new_key, sec) || (tree.kind_of(parent) == Some(SK::OBJECT) && root_has_named(tree, parent, if sec { SK::MEMBER } else { SK::MAPPING }, new_key.as_bytes())) { return Err(EE::BadName); } let edits: Vec<(NodeId, TokenId)> = if sec { same_section_blocks(tree, parent, e).into_iter().map(|(_, sn)| Ok((sn, section_name_token(tree, sn).ok_or(EE::InvalidTarget)?))).collect::<Result<_, EE>>()? } else { vec![(e, member_key_token(tree, e).ok_or(EE::InvalidTarget)?)] }; BatchEditor::run(tree, |ed| { for (node, tid) in edits { ed.replace_token_bytes_in(node, tid, new_key.as_bytes().to_vec()); } Ok(()) }) }
        fn reorder(&self, tree: &mut CstTree, container: ChildId, new_order: &[usize]) -> Result<(), EE> { let c = container.as_node().ok_or(EE::InvalidTarget)?; let slots = item_slots(tree, c); let reord = reorder_slot_nodes(tree, c, &slots, new_order)?; if tree.kind_of(c) == Some(SK::OBJECT) && !root_order_valid(tree, &reord) { return Err(EE::LayoutConflict); } let (nl, old_pfx) = (detect_newline_with_ancestors(tree, c), capture_file_prefix(tree, false)); BatchEditor::run(tree, |ed| { ensure_nonfinal_ini(ed, &reord, nl)?; splice_reordered_slots(ed, c, &slots, &reord) })?; transfer_file_prefix(tree, old_pfx, false, nl) }
        fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EE> { let nid = target.as_node().ok_or(EE::InvalidTarget)?; let vn = match tree.kind_of(nid) { Some(SK::SCALAR) => nid, Some(SK::MEMBER) => member_val_node(tree, nid).ok_or(EE::InvalidTarget)?, _ => return Err(EE::InvalidTarget) }; let tid = tree.first_token(vn).ok_or(EE::InvalidTarget)?; let (mut nk, mut nf, mut nb) = format_ini_scalar(&value, tree.token(tid).ok_or(EE::InvalidTarget)?.flags)?; let (lead, mut trail, pm) = (tree.leading_trivia(tid).to_vec(), tree.trailing_trivia(tid).to_vec(), tree.parent_of(vn)); let unq = (nf & (TF::SINGLE_QUOTED | TF::DOUBLE_QUOTED)) == 0; if unq && nb.is_empty() && trail.iter().find(|p| !p.kind().is_horizontal_ws()).is_some_and(|p| p.kind().is_comment() && tree.trivia_bytes(*p).starts_with(b"#")) { (nk, nf, nb) = (TK::STRING, TF::DOUBLE_QUOTED, b"\"\"".to_vec()); } let need_sp = (nf & (TF::SINGLE_QUOTED | TF::DOUBLE_QUOTED)) == 0 && trail.first().is_some_and(|p| p.kind().is_comment()); let pad = !nb.is_empty() && tree.kind_of(pm) == Some(SK::MEMBER) && member_sep_token(tree, pm).is_some_and(|st| tree.trailing_trivia(st).is_empty()); BatchEditor::run(tree, |ed| { if pad && let Some(st) = member_sep_token(ed.tree(), pm) { let sp = ed.sp()?; ed.set_trail(pm, st, vec![sp]); }; if need_sp { trail.insert(0, ed.sp()?); } let nt = synth_tok(ed, nk, nf, &nb, &lead, &trail)?; ed.replace_subtree(vn, 0, nt); Ok(()) }) }
        fn insert(&self, tree: &mut CstTree, container: ChildId, pos: Position, spec: InsertSpec) -> Result<NodeId, EE> { let (c, InsertSpec::Member { key, value }) = (container.as_node().ok_or(EE::InvalidTarget)?, spec) else { return Err(EE::InvalidTarget); }; let ck = tree.kind_of(c).filter(|&k| matches!(k, SK::OBJECT | SK::MAPPING)).ok_or(EE::InvalidTarget)?; let (mut slot, st, old_pfx) = (resolve_slot(tree, c, pos)?, detect_style(tree, c), capture_file_prefix(tree, false)); if ck == SK::OBJECT { let is_sec = matches!(value, ValueSpec::Object(_)); if root_has_named(tree, c, if is_sec { SK::MEMBER } else { SK::MAPPING }, key.as_bytes()) { return Err(EE::BadName); } else if is_sec { if tree.children_of(c).iter().rposition(|ch| ch.as_node().is_some_and(|n| tree.kind_of(n) == Some(SK::MEMBER))).is_some_and(|lg| slot <= lg) { return Err(EE::LayoutConflict); } } else if let Some(fs) = tree.children_of(c).iter().position(|ch| ch.as_node().is_some_and(|n| tree.kind_of(n) == Some(SK::MAPPING))) && slot > fs { if matches!(pos, Position::Last) { slot = fs; } else { return Err(EE::LayoutConflict); } } } let node = BatchEditor::run(tree, |ed| { ensure_prev_nl_ini(ed, c, slot, st.nl)?; let node = match (ck, value) { (SK::OBJECT, ValueSpec::Object(es)) => { if !is_valid_ini_name(&key, true) { return Err(EE::BadName); } let lead = if slot > 0 { vec![ed.nl(st.nl)?] } else { Vec::new() }; let nl = ed.nl(st.nl)?; let mut kids = vec![synth_tok(ed, TK::PUNCT, 0, b"[", &lead, &[])?, synth_tok(ed, TK::SCALAR, 0, key.as_bytes(), &[], &[])?, synth_tok(ed, TK::PUNCT, 0, b"]", &[], &[nl])?]; for (k, v) in &es { kids.push(ChildId::node(build_member(ed, k, v, &st)?)?); } ed.alloc_synth_node(SK::MAPPING, 0, 0, &kids)? } (_, val) => build_member(ed, &key, &val, &st)? }; ed.insert_child(c, slot, ChildId::node(node)?); Ok(node) })?; transfer_file_prefix(tree, old_pfx, false, st.nl)?; Ok(node) }
        fn move_node(&self, tree: &mut CstTree, src: ChildId, dst: ChildId, pos: Position, policy: CommentPolicy) -> Result<DeleteOutcome, EE> { let ((sp, sslot, entry), dn) = (resolve_entry(tree, src)?, dst.as_node().ok_or(EE::InvalidTarget)?); if !matches!(tree.kind_of(dn), Some(SK::OBJECT | SK::MAPPING)) || (tree.kind_of(entry) == Some(SK::MAPPING) && tree.kind_of(dn) != Some(SK::OBJECT)) { return Err(EE::InvalidTarget); } let (mut dslot, deleted_first_token, hoisted, nl, old_pfx) = (resolve_slot(tree, dn, pos)?, tree.first_token(entry), compute_hoisted_comment(tree, sp, sslot, entry, policy), detect_newline_with_ancestors(tree, dn), capture_file_prefix(tree, false)); if tree.kind_of(dn) == Some(SK::OBJECT) { if sp == dn { let mut kids: Vec<NodeId> = tree.children_of(sp).iter().filter_map(|c| c.as_node()).collect(); let s_pos = kids.iter().position(|&n| n == entry).ok_or(EE::InvalidTarget)?; let ins = dslot - usize::from(sslot < dslot); let it = kids.remove(s_pos); kids.insert(ins.min(kids.len()), it); if !root_order_valid(tree, &kids) { return Err(EE::LayoutConflict); } } else { let kb = member_key_token(tree, entry).map(|t| tree.token_bytes(t)).ok_or(EE::InvalidTarget)?; if root_has_named(tree, dn, SK::MAPPING, kb) { return Err(EE::BadName); } else if let Some(fs) = tree.children_of(dn).iter().position(|ch| ch.as_node().is_some_and(|n| tree.kind_of(n) == Some(SK::MAPPING))) && dslot > fs { if matches!(pos, Position::Last) { dslot = fs; } else { return Err(EE::LayoutConflict); } } } } BatchEditor::run(tree, |ed| { if sp == dn { let kids = move_within_container(ed, sp, sslot, dslot, hoisted.as_ref()); let len = kids.len(); let items: Vec<NodeId> = kids.iter().filter_map(|c| c.as_node().filter(|&n| matches!(ed.tree().kind_of(n), Some(SK::MEMBER | SK::MAPPING)))).collect(); ensure_nonfinal_ini(ed, &items, nl)?; ed.splice_children(sp, 0..len, kids); } else { apply_hoisted_comment(ed, hoisted.as_ref()); ensure_prev_nl_ini(ed, dn, dslot, nl)?; ensure_node_nl_ini(ed, entry, nl)?; ed.remove_child(sp, sslot); ed.insert_child(dn, dslot, ChildId::node(entry)?); } Ok(()) })?; transfer_file_prefix(tree, old_pfx, false, nl)?; Ok(DeleteOutcome { deleted_first_token, hoisted }) }
        fn resolve_step(&self, tree: &mut CstTree, cur: NodeId, step: EditStep<'_>) -> Result<NodeId, EE> { let EditStep::Key(k) = step else { return Err(EE::NotFound); }; let kb = k.as_bytes(); let find_m = |nid: NodeId| tree.children_of(nid).iter().find_map(|c| { let mn = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK::MEMBER) && member_key_token(tree, n).is_some_and(|t| tree.token_bytes(t) == kb))?; member_val_node(tree, mn) }); match tree.kind_of(cur) { Some(SK::OBJECT) => find_m(cur).or_else(|| tree.children_of(cur).iter().find_map(|c| c.as_node().filter(|&n| tree.kind_of(n) == Some(SK::MAPPING) && section_name_token(tree, n).is_some_and(|t| tree.token_bytes(t) == kb)))).ok_or(EE::NotFound), Some(SK::MAPPING) => { let sec = section_name_token(tree, cur).map(|t| tree.token_bytes(t).to_vec()).ok_or(EE::InvalidTarget)?; tree.children_of(tree.parent_of(cur)).iter().find_map(|sc| { let sn = sc.as_node().filter(|&n| tree.kind_of(n) == Some(SK::MAPPING) && section_name_token(tree, n).is_some_and(|t| tree.token_bytes(t) == sec.as_slice()))?; find_m(sn) }).ok_or(EE::NotFound) }, _ => Err(EE::NotFound) } }
    }
}
