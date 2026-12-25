//! HCL2 CST-to-`TreeTape`, `TreeFacts`, and `TapeProvenance` projector matching the canonical
//! HCL2 JSON specification (`no_std + alloc`, `#![forbid(unsafe_code)]`).
//!
//! Flat arena vectors + explicit heap stack ensure deep nesting never overflows the call stack.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::{vec, vec::Vec};

use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::helpers::{CstTapeProjector, LINEAR_NAME_LIMIT, NameIndex};
use crate::model::cst::layout::EditError;
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TokenId};
use crate::model::cst::{CstLimitError, SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::{FactKind as FK, FactStyle as FS, TreeFacts};
use crate::model::{DEFAULT_MAX_DEPTH, NodeKind as NK, NodeRole as NR, TreeTape};

use super::scalar::{
    HclNumber, decode_hcl_heredoc_preserving_tpl, decode_hcl_string,
    decode_hcl_string_preserving_tpl, parse_hcl_number,
};
use super::{SK_ATTR, SK_BLOCK, SK_BLOCK_SEG, SK_EXPR, SK_HEREDOC, TF_TEMPLATE};

enum BodySlot {
    Attr(NodeId),
    LabelMap(NodeId, usize, usize),
    Block(NodeId),
    BlockArr(NodeId, usize),
}

#[derive(Default)]
struct SlotMap {
    entries: Vec<(String, BodySlot)>,
    index: Option<NameIndex>,
}

impl SlotMap {
    fn find(&self, key: &str) -> Option<usize> {
        match &self.index {
            Some(ni) => ni
                .find(key.as_bytes(), |i| self.entries[i as usize].0.as_bytes())
                .map(|i| i as usize),
            None => self.entries.iter().position(|(k, _)| k == key),
        }
    }
    fn push(&mut self, key: String, slot: BodySlot) {
        let ei = self.entries.len() as u32;
        self.entries.push((key, slot));
        if let Some(ni) = &mut self.index {
            if self.entries.len() * 2 > ni.len() {
                *ni = NameIndex::build(0, self.entries.len(), |i| {
                    self.entries[i as usize].0.as_bytes()
                });
            } else {
                ni.insert_slot(ei, self.entries[ei as usize].0.as_bytes());
            }
        } else if self.entries.len() > LINEAR_NAME_LIMIT {
            self.index = Some(NameIndex::build(0, self.entries.len(), |i| {
                self.entries[i as usize].0.as_bytes()
            }));
        }
    }
}

struct SlotArena {
    maps: Vec<SlotMap>,
    arrays: Vec<Vec<NodeId>>,
}

impl SlotArena {
    fn alloc_map(&mut self) -> usize {
        let id = self.maps.len();
        self.maps.push(SlotMap::default());
        id
    }

    fn insert_block(
        &mut self,
        root_map: usize,
        btype: &str,
        labels: &[String],
        blk: NodeId,
        cur_depth: usize,
    ) -> Result<(), EditError> {
        if cur_depth.saturating_add(1).saturating_add(labels.len()) > DEFAULT_MAX_DEPTH {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        let (mut cur, mut key, mut rem) = (root_map, btype, labels);
        loop {
            if let Some(ei) = self.maps[cur].find(key) {
                if rem.is_empty() {
                    match &self.maps[cur].entries[ei].1 {
                        BodySlot::Block(f) => {
                            let (f, ai) = (*f, self.arrays.len());
                            self.arrays.push(vec![f, blk]);
                            self.maps[cur].entries[ei].1 = BodySlot::BlockArr(f, ai);
                            return Ok(());
                        }
                        BodySlot::BlockArr(_, ai) => {
                            let a = *ai;
                            self.arrays[a].push(blk);
                            return Ok(());
                        }
                        _ => return Err(EditError::SyntaxError),
                    }
                } else if let BodySlot::LabelMap(_, arity, mi) = self.maps[cur].entries[ei].1
                    && arity == rem.len()
                {
                    (cur, key, rem) = (mi, &rem[0], &rem[1..]);
                } else {
                    return Err(EditError::SyntaxError);
                }
            } else if rem.is_empty() {
                self.maps[cur].push(String::from(key), BodySlot::Block(blk));
                return Ok(());
            } else {
                let sub = self.alloc_map();
                self.maps[cur].push(String::from(key), BodySlot::LabelMap(blk, rem.len(), sub));
                (cur, key, rem) = (sub, &rem[0], &rem[1..]);
            }
        }
    }

    fn collect_body(
        &mut self,
        tree: &CstTree,
        body: NodeId,
        cur_depth: usize,
    ) -> Result<usize, EditError> {
        let mi = self.alloc_map();
        for &c in tree.children_of(body) {
            let Some(nid) = c.as_node() else { continue };
            match tree.kind_of(nid) {
                Some(SK_ATTR) => {
                    let kt = attr_name_token(tree, nid).ok_or(EditError::SyntaxError)?;
                    let name = core::str::from_utf8(tree.token_bytes(kt))
                        .map_err(|_| EditError::SyntaxError)?;
                    if self.maps[mi].find(name).is_some() {
                        return Err(EditError::SyntaxError);
                    }
                    self.maps[mi].push(String::from(name), BodySlot::Attr(nid));
                }
                Some(SK_BLOCK) => {
                    let (bt, lbls) = block_type_and_labels(tree, nid)?;
                    self.insert_block(mi, &bt, &lbls, nid, cur_depth)?;
                }
                _ => {}
            }
        }
        Ok(mi)
    }
}

/// Projects an HCL2 [`CstTree`] onto a [`TreeTape`], optional [`TreeFacts`], and [`TapeProvenance`].
pub fn project_hcl_tape(
    tree: &CstTree,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
    let mut proj = Projector {
        p: CstTapeProjector::new(tree, tree.nodes().len()),
        arena: SlotArena {
            maps: Vec::new(),
            arrays: Vec::new(),
        },
    };
    proj.emit_root()?;
    proj.p.finish(tree.source().as_bytes().len() as u64)
}

macro_rules! fns { ($($i:item)*) => { $($i)* }; }
fns! {
    impl BodySlot {
        fn owner(&self) -> NodeId {
            match *self { Self::Attr(n) | Self::Block(n) | Self::LabelMap(n, ..) | Self::BlockArr(n, _) => n }
        }
    }
    pub(crate) fn attr_name_token(t: &CstTree, n: NodeId) -> Option<TokenId> { t.children_of(n).first()?.as_token() }
    pub(crate) fn attr_value_node(t: &CstTree, n: NodeId) -> Option<NodeId> { t.children_of(n).iter().find_map(|c| c.as_node()) }
    pub(crate) fn member_key_token(t: &CstTree, n: NodeId) -> Option<TokenId> { t.children_of(n).first()?.as_token() }
    pub(crate) fn member_value_node(t: &CstTree, n: NodeId) -> Option<NodeId> { t.children_of(n).iter().find_map(|c| c.as_node()) }
    pub(crate) fn decode_hcl_key_cow<'a>(tree: &'a CstTree, tid: TokenId) -> Result<Cow<'a, str>, EditError> {
        let raw = tree.token_bytes(tid);
        if tree.is_tok_kind(tid, TK::STRING) { decode_hcl_string(raw) }
        else { Ok(Cow::Borrowed(core::str::from_utf8(raw).map_err(|_| EditError::SyntaxError)?)) }
    }
    pub(crate) fn decode_hcl_key(tree: &CstTree, tid: TokenId) -> Result<String, EditError> {
        decode_hcl_key_cow(tree, tid).map(Cow::into_owned)
    }
}

/// Extracts `(block_type, labels)` from an `SK_BLOCK` node.
pub(crate) fn block_type_and_labels(
    tree: &CstTree,
    blk: NodeId,
) -> Result<(String, Vec<String>), EditError> {
    let mut toks = Vec::new();
    for &c in tree.children_of(blk) {
        if let Some(seg) = c
            .as_node()
            .filter(|&n| tree.kind_of(n) == Some(SK_BLOCK_SEG))
        {
            if let Some(t) = tree.first_token(seg) {
                toks.push(t);
            }
        } else if let Some(t) = c.as_token() {
            if tree.is_tok_kind(t, TK::PUNCT) && tree.token_bytes(t) == b"{" {
                break;
            }
            toks.push(t);
        } else {
            break;
        }
    }
    let btype =
        core::str::from_utf8(tree.token_bytes(*toks.first().ok_or(EditError::SyntaxError)?))
            .map_err(|_| EditError::SyntaxError)?;
    let mut labels = Vec::with_capacity(toks.len().saturating_sub(1));
    for &t in &toks[1..] {
        labels.push(decode_hcl_key(tree, t)?);
    }
    Ok((String::from(btype), labels))
}

enum EmitFrame {
    Map(usize, usize, usize),
    BlkArr(usize, usize, usize),
    Tuple(Vec<NodeId>, usize),
    Obj(Vec<NodeId>, usize, BTreeSet<String>),
}

struct Projector<'t> {
    p: CstTapeProjector<'t>,
    arena: SlotArena,
}

impl<'t> Projector<'t> {
    fn emit_key(&mut self, key: &str, owner: NodeId, with_cm: bool) -> Result<(), EditError> {
        let kidx = self.p.prov.len() as u32;
        if with_cm && let Some(ft) = self.p.tree.first_token(owner) {
            self.p.trivia_comments(self.p.tree.leading_trivia(ft), kidx);
        }
        self.p
            .str_val(None, key.as_bytes(), NR::Key, 0, ChildId::node(owner)?)?;
        Ok(())
    }

    fn open_body(
        &mut self,
        body: NodeId,
        is_root: bool,
        depth: usize,
        st: &mut Vec<EmitFrame>,
    ) -> Result<(), EditError> {
        let oi = self
            .p
            .open_styled(0, NK::Object, body, (!is_root).then_some(FS::Block))?;
        if !is_root && let Some(ft) = self.p.tree.first_token(body) {
            self.p.trivia_comments(self.p.tree.leading_trivia(ft), oi);
        }
        let mi = self.arena.collect_body(self.p.tree, body, depth)?;
        st.push(EmitFrame::Map(mi, 0, depth));
        Ok(())
    }

    fn emit_value(&mut self, vn: NodeId, st: &mut Vec<EmitFrame>) -> Result<(), EditError> {
        let (idx, cid) = (self.p.prov.len() as u32, ChildId::node(vn)?);
        match self.p.tree.kind_of(vn) {
            Some(SK::SCALAR) => {
                let tid = self.p.tree.first_token(vn).ok_or(EditError::SyntaxError)?;
                let (tok, raw) = (
                    self.p.tree.token(tid).ok_or(EditError::SyntaxError)?,
                    self.p.tree.token_bytes(tid),
                );
                match tok.token_kind() {
                    TK::NULL => {
                        self.p.emit(Some(0), &[], NK::Null, NR::Value, 0, cid)?;
                    }
                    TK::BOOL => {
                        self.p.emit(
                            Some(0),
                            &[],
                            if raw == b"true" { NK::True } else { NK::False },
                            NR::Value,
                            0,
                            cid,
                        )?;
                    }
                    TK::NUMBER => match parse_hcl_number(raw)? {
                        HclNumber::Int(v) => {
                            self.p.emit_typed(v as u64, 0, NK::Int, NR::Value, 0, cid)?;
                        }
                        HclNumber::Float(f) => {
                            self.p
                                .emit_typed(f.to_bits(), 0, NK::Float, NR::Value, 0, cid)?;
                        }
                    },
                    TK::STRING => {
                        let is_tpl = tok.has_flag(TF_TEMPLATE);
                        let style = if is_tpl { FS::Template } else { FS::Double };
                        self.p.facts.push(idx, FK::Style(style));
                        let dec = decode_hcl_string_preserving_tpl(raw, is_tpl)?;
                        self.p.str_val(None, dec.as_bytes(), NR::Value, 0, cid)?;
                    }
                    _ => {
                        self.p.str_val(None, raw, NR::Value, 0, cid)?;
                    }
                }
                Ok(())
            }
            Some(SK_HEREDOC) => {
                let tid = self.p.tree.first_token(vn).ok_or(EditError::SyntaxError)?;
                let is_tpl = self
                    .p
                    .tree
                    .token(tid)
                    .is_some_and(|t| t.has_flag(TF_TEMPLATE));
                let dec = decode_hcl_heredoc_preserving_tpl(self.p.tree.token_bytes(tid), is_tpl)?;
                let style = if is_tpl { FS::Template } else { FS::Literal };
                self.p.facts.push(idx, FK::Style(style));
                self.p.str_val(None, dec.as_bytes(), NR::Value, 0, cid)?;
                Ok(())
            }
            Some(SK_EXPR) => {
                let tid = self.p.tree.first_token(vn).ok_or(EditError::SyntaxError)?;
                self.p.facts.push(idx, FK::Style(FS::RawExpr));
                self.p
                    .str_val(None, self.p.tree.token_bytes(tid), NR::Value, 0, cid)?;
                Ok(())
            }
            Some(SK::ARRAY) => {
                self.p.open_styled(0, NK::Array, vn, Some(FS::Flow))?;
                let items = self
                    .p
                    .tree
                    .children_of(vn)
                    .iter()
                    .filter_map(|c| {
                        member_value_node(
                            self.p.tree,
                            c.as_node()
                                .filter(|&n| self.p.tree.kind_of(n) == Some(SK::ITEM))?,
                        )
                    })
                    .collect();
                st.push(EmitFrame::Tuple(items, 0));
                Ok(())
            }
            Some(SK::OBJECT) => {
                self.p.open_styled(0, NK::Object, vn, Some(FS::Flow))?;
                let ms = self
                    .p
                    .tree
                    .children_of(vn)
                    .iter()
                    .filter_map(|c| {
                        c.as_node()
                            .filter(|&n| self.p.tree.kind_of(n) == Some(SK::MEMBER))
                    })
                    .collect();
                st.push(EmitFrame::Obj(ms, 0, BTreeSet::new()));
                Ok(())
            }
            _ => Err(EditError::SyntaxError),
        }
    }

    fn emit_root(&mut self) -> Result<(), EditError> {
        let mut st = Vec::new();
        self.open_body(self.p.tree.root(), true, 0, &mut st)?;
        while let Some(top) = st.last_mut() {
            match top {
                EmitFrame::Map(mi, next, depth) => {
                    let (m, ei, d) = (*mi, *next, *depth);
                    if ei < self.arena.maps[m].entries.len() {
                        *next += 1;
                        let key = self.arena.maps[m].entries[ei].0.clone();
                        let is_attr = matches!(self.arena.maps[m].entries[ei].1, BodySlot::Attr(_));
                        let owner = self.arena.maps[m].entries[ei].1.owner();
                        self.emit_key(&key, owner, is_attr)?;
                        match self.arena.maps[m].entries[ei].1 {
                            BodySlot::Attr(an) => {
                                let vn = attr_value_node(self.p.tree, an)
                                    .ok_or(EditError::SyntaxError)?;
                                if let Some(lt) = self.p.tree.last_token(an) {
                                    let vi = self.p.prov.len() as u32;
                                    self.p.trivia_comments(self.p.tree.trailing_trivia(lt), vi);
                                }
                                self.emit_value(vn, &mut st)?;
                            }
                            BodySlot::Block(bn) => self.open_body(bn, false, d + 1, &mut st)?,
                            BodySlot::BlockArr(cst, ai) => {
                                self.p.open_styled(0, NK::Array, cst, Some(FS::Implicit))?;
                                st.push(EmitFrame::BlkArr(ai, 0, d + 1));
                            }
                            BodySlot::LabelMap(cst, _, smi) => {
                                self.p.open_styled(0, NK::Object, cst, Some(FS::Implicit))?;
                                st.push(EmitFrame::Map(smi, 0, d + 1));
                            }
                        }
                    } else {
                        st.pop();
                        self.p.close(0, NK::Object)?;
                    }
                }
                EmitFrame::BlkArr(ai, next, depth) => {
                    let (a, bi, d) = (*ai, *next, *depth);
                    if bi < self.arena.arrays[a].len() {
                        *next += 1;
                        self.open_body(self.arena.arrays[a][bi], false, d + 1, &mut st)?;
                    } else {
                        st.pop();
                        self.p.close(0, NK::Array)?;
                    }
                }
                EmitFrame::Tuple(items, next) => {
                    if *next < items.len() {
                        let vn = items[*next];
                        *next += 1;
                        self.emit_value(vn, &mut st)?;
                    } else {
                        st.pop();
                        self.p.close(0, NK::Array)?;
                    }
                }
                EmitFrame::Obj(ms, next, seen) => {
                    if *next < ms.len() {
                        let mem = ms[*next];
                        *next += 1;
                        let kt =
                            member_key_token(self.p.tree, mem).ok_or(EditError::SyntaxError)?;
                        let ks = decode_hcl_key(self.p.tree, kt)?;
                        if !seen.insert(ks.clone()) {
                            return Err(EditError::SyntaxError);
                        }
                        self.emit_key(&ks, mem, true)?;
                        let vn =
                            member_value_node(self.p.tree, mem).ok_or(EditError::SyntaxError)?;
                        self.emit_value(vn, &mut st)?;
                    } else {
                        st.pop();
                        self.p.close(0, NK::Object)?;
                    }
                }
            }
        }
        Ok(())
    }
}
