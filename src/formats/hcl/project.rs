//! HCL2 CST-to-`TreeTape`, `TreeFacts`, and `TapeProvenance` projector matching the canonical
//! HCL2 JSON specification (`no_std + alloc`, `#![forbid(unsafe_code)]`).
//!
//! Flat arena vectors + explicit heap stack ensure deep nesting never overflows the call stack.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::layout::EditError;
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TokenId, TriviaPiece};
use crate::model::cst::{SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::{FactKind as FK, FactSpan, FactStyle as FS, TreeFacts};
use crate::model::{
    DemandSink, NodeKind as NK, NodeRole as NR, SinkAction, TapeSink, TreeTape,
    node_flags as tape_flags,
};

use super::scalar::{HclNumber, decode_hcl_heredoc, decode_hcl_string, parse_hcl_number};
use super::{
    SK_ATTR, SK_BLOCK, SK_BLOCK_SEG, SK_EXPR, SK_HEREDOC, TAPE_FLAG_HCL_EXPR,
    TAPE_FLAG_HCL_TEMPLATE, TF_TEMPLATE,
};

enum BodySlot {
    Attr(NodeId),
    LabelMap(NodeId, usize, usize),
    Block(NodeId),
    BlockArr(NodeId, usize),
}

#[derive(Default)]
struct SlotMap {
    entries: Vec<(String, BodySlot)>,
    index: Option<BTreeMap<String, usize>>,
}

impl SlotMap {
    fn find(&self, key: &str) -> Option<usize> {
        self.index.as_ref().map_or_else(
            || self.entries.iter().position(|(k, _)| k == key),
            |m| m.get(key).copied(),
        )
    }
    fn push(&mut self, key: String, slot: BodySlot) {
        let idx = self.entries.len();
        if let Some(m) = &mut self.index {
            m.insert(key.clone(), idx);
        }
        self.entries.push((key, slot));
        if self.index.is_none() && self.entries.len() > 16 {
            self.index = Some(
                self.entries
                    .iter()
                    .enumerate()
                    .map(|(i, (k, _))| (k.clone(), i))
                    .collect(),
            );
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
    ) -> Result<(), EditError> {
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

    fn collect_body(&mut self, tree: &CstTree, body: NodeId) -> Result<usize, EditError> {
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
                    self.insert_block(mi, &bt, &lbls, nid)?;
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
    let src = tree.source().as_bytes();
    let mut sink = TapeSink::new(src);
    let regs = sink.init_regs();
    let arena = SlotArena {
        maps: Vec::new(),
        arrays: Vec::new(),
    };
    let mut p = Projector {
        tree,
        arena,
        sink,
        regs,
        facts: TreeFacts::new(),
        prov: Vec::new(),
        idx: 0,
    };
    p.emit_root()?;
    if let Some(eof) = tree.last_child_token(tree.root()) {
        record_comments(tree, &mut p.facts, tree.leading_trivia(eof), 0);
    }
    p.sink.finish_regs(p.regs);
    let tape = p
        .sink
        .finish(src.len() as u64)
        .map_err(|_| EditError::InvalidResult)?;
    p.facts.finalize();
    Ok((tape, (!p.facts.is_empty()).then_some(p.facts), p.prov))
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
    Map(usize, usize),
    BlkArr(usize, usize),
    Tuple(Vec<NodeId>, usize),
    Obj(Vec<NodeId>, usize, BTreeSet<String>),
}

struct Projector<'t> {
    tree: &'t CstTree,
    arena: SlotArena,
    sink: TapeSink<'t>,
    regs: <TapeSink<'t> as DemandSink>::Regs,
    facts: TreeFacts,
    prov: Vec<TapeProvenance>,
    idx: u32,
}

impl<'t> Projector<'t> {
    fn step(
        &mut self,
        res: (<TapeSink<'t> as DemandSink>::Regs, SinkAction),
    ) -> Result<(), EditError> {
        self.regs = res.0;
        (res.1 != SinkAction::Abort)
            .then_some(())
            .ok_or(EditError::InvalidResult)
    }
    fn open_node(&mut self, nk: NK, cst: NodeId, st: Option<FS>) -> Result<u32, EditError> {
        let oi = self.idx;
        let r = self.sink.on_open(self.regs, 0, nk, NR::Value);
        self.step(r)?;
        if let Some(s) = st {
            self.facts.push(oi, FK::Style(s));
        }
        self.prov.push(TapeProvenance::Direct(ChildId::node(cst)?));
        self.idx += 1;
        Ok(oi)
    }
    fn close_node(&mut self, nk: NK) -> Result<(), EditError> {
        let r = self.sink.on_close(self.regs, 0, nk);
        self.step(r)
    }
    fn push_str(
        &mut self,
        bytes: &[u8],
        role: NR,
        extra: u16,
        owner: NodeId,
    ) -> Result<(), EditError> {
        let fl = extra
            | if bytes.is_ascii() {
                tape_flags::PURE_ASCII
            } else {
                0
            };
        let r = self
            .sink
            .on_scalar_bytes(self.regs, bytes, NK::String, role, fl);
        self.step(r)?;
        self.prov
            .push(TapeProvenance::Direct(ChildId::node(owner)?));
        self.idx += 1;
        Ok(())
    }
    fn emit_key(&mut self, key: &str, owner: NodeId, with_cm: bool) -> Result<(), EditError> {
        let kidx = self.idx;
        if with_cm && let Some(ft) = self.tree.first_token(owner) {
            record_comments(
                self.tree,
                &mut self.facts,
                self.tree.leading_trivia(ft),
                kidx,
            );
        }
        self.push_str(key.as_bytes(), NR::Key, 0, owner)
    }

    fn open_body(
        &mut self,
        body: NodeId,
        is_root: bool,
        st: &mut Vec<EmitFrame>,
    ) -> Result<(), EditError> {
        let oi = self.open_node(NK::Object, body, (!is_root).then_some(FS::Block))?;
        if !is_root && let Some(ft) = self.tree.first_token(body) {
            record_comments(self.tree, &mut self.facts, self.tree.leading_trivia(ft), oi);
        }
        let mi = self.arena.collect_body(self.tree, body)?;
        st.push(EmitFrame::Map(mi, 0));
        Ok(())
    }

    fn emit_value(&mut self, vn: NodeId, st: &mut Vec<EmitFrame>) -> Result<(), EditError> {
        let idx = self.idx;
        match self.tree.kind_of(vn) {
            Some(SK::SCALAR) => {
                let tid = self.tree.first_token(vn).ok_or(EditError::SyntaxError)?;
                let (tok, raw) = (
                    self.tree.token(tid).ok_or(EditError::SyntaxError)?,
                    self.tree.token_bytes(tid),
                );
                let res = match tok.token_kind() {
                    TK::NULL => self.sink.on_scalar(self.regs, 0, 0, NK::Null, NR::Value, 0),
                    TK::BOOL => {
                        let k = if raw == b"true" { NK::True } else { NK::False };
                        self.sink.on_scalar(self.regs, 0, 0, k, NR::Value, 0)
                    }
                    TK::NUMBER => match parse_hcl_number(raw)? {
                        HclNumber::Int(v) => {
                            self.sink
                                .on_typed_scalar(self.regs, v as u64, 0, NK::Int, NR::Value, 0)
                        }
                        HclNumber::Float(f) => self.sink.on_typed_scalar(
                            self.regs,
                            f.to_bits(),
                            0,
                            NK::Float,
                            NR::Value,
                            0,
                        ),
                    },
                    TK::STRING => {
                        self.facts.push(idx, FK::Style(FS::Double));
                        let dec = decode_hcl_string(raw)?;
                        let tf = if tok.has_flag(TF_TEMPLATE) {
                            TAPE_FLAG_HCL_TEMPLATE
                        } else {
                            0
                        };
                        return self.push_str(dec.as_bytes(), NR::Value, tf, vn);
                    }
                    _ => return self.push_str(raw, NR::Value, 0, vn),
                };
                self.step(res)?;
                self.prov.push(TapeProvenance::Direct(ChildId::node(vn)?));
                self.idx += 1;
                Ok(())
            }
            Some(SK_HEREDOC) => {
                let tid = self.tree.first_token(vn).ok_or(EditError::SyntaxError)?;
                let dec = decode_hcl_heredoc(self.tree.token_bytes(tid))?;
                let tf = if self
                    .tree
                    .token(tid)
                    .is_some_and(|t| t.has_flag(TF_TEMPLATE))
                {
                    TAPE_FLAG_HCL_TEMPLATE
                } else {
                    0
                };
                self.facts.push(idx, FK::Style(FS::Literal));
                self.push_str(dec.as_bytes(), NR::Value, tf, vn)
            }
            Some(SK_EXPR) => {
                let tid = self.tree.first_token(vn).ok_or(EditError::SyntaxError)?;
                self.facts.push(idx, FK::Style(FS::Plain));
                self.push_str(
                    self.tree.token_bytes(tid),
                    NR::Value,
                    TAPE_FLAG_HCL_EXPR,
                    vn,
                )
            }
            Some(SK::ARRAY) => {
                self.open_node(NK::Array, vn, Some(FS::Flow))?;
                let items = self
                    .tree
                    .children_of(vn)
                    .iter()
                    .filter_map(|c| {
                        member_value_node(
                            self.tree,
                            c.as_node()
                                .filter(|&n| self.tree.kind_of(n) == Some(SK::ITEM))?,
                        )
                    })
                    .collect();
                st.push(EmitFrame::Tuple(items, 0));
                Ok(())
            }
            Some(SK::OBJECT) => {
                self.open_node(NK::Object, vn, Some(FS::Flow))?;
                let ms = self
                    .tree
                    .children_of(vn)
                    .iter()
                    .filter_map(|c| {
                        c.as_node()
                            .filter(|&n| self.tree.kind_of(n) == Some(SK::MEMBER))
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
        self.open_body(self.tree.root(), true, &mut st)?;
        while let Some(top) = st.last_mut() {
            match top {
                EmitFrame::Map(mi, next) => {
                    let (m, ei) = (*mi, *next);
                    if ei < self.arena.maps[m].entries.len() {
                        *next += 1;
                        let key = self.arena.maps[m].entries[ei].0.clone();
                        let is_attr = matches!(self.arena.maps[m].entries[ei].1, BodySlot::Attr(_));
                        let owner = self.arena.maps[m].entries[ei].1.owner();
                        self.emit_key(&key, owner, is_attr)?;
                        match self.arena.maps[m].entries[ei].1 {
                            BodySlot::Attr(an) => {
                                let vn =
                                    attr_value_node(self.tree, an).ok_or(EditError::SyntaxError)?;
                                if let Some(lt) = self.tree.last_token(an) {
                                    record_comments(
                                        self.tree,
                                        &mut self.facts,
                                        self.tree.trailing_trivia(lt),
                                        self.idx,
                                    );
                                }
                                self.emit_value(vn, &mut st)?;
                            }
                            BodySlot::Block(bn) => self.open_body(bn, false, &mut st)?,
                            BodySlot::BlockArr(cst, ai) => {
                                self.open_node(NK::Array, cst, Some(FS::Implicit))?;
                                st.push(EmitFrame::BlkArr(ai, 0));
                            }
                            BodySlot::LabelMap(cst, _, smi) => {
                                self.open_node(NK::Object, cst, Some(FS::Implicit))?;
                                st.push(EmitFrame::Map(smi, 0));
                            }
                        }
                    } else {
                        st.pop();
                        self.close_node(NK::Object)?;
                    }
                }
                EmitFrame::BlkArr(ai, next) => {
                    let (a, bi) = (*ai, *next);
                    if bi < self.arena.arrays[a].len() {
                        *next += 1;
                        self.open_body(self.arena.arrays[a][bi], false, &mut st)?;
                    } else {
                        st.pop();
                        self.close_node(NK::Array)?;
                    }
                }
                EmitFrame::Tuple(items, next) => {
                    if *next < items.len() {
                        let vn = items[*next];
                        *next += 1;
                        self.emit_value(vn, &mut st)?;
                    } else {
                        st.pop();
                        self.close_node(NK::Array)?;
                    }
                }
                EmitFrame::Obj(ms, next, seen) => {
                    if *next < ms.len() {
                        let mem = ms[*next];
                        *next += 1;
                        let kt = member_key_token(self.tree, mem).ok_or(EditError::SyntaxError)?;
                        let ks = decode_hcl_key(self.tree, kt)?;
                        if !seen.insert(ks.clone()) {
                            return Err(EditError::SyntaxError);
                        }
                        self.emit_key(&ks, mem, true)?;
                        let vn = member_value_node(self.tree, mem).ok_or(EditError::SyntaxError)?;
                        self.emit_value(vn, &mut st)?;
                    } else {
                        st.pop();
                        self.close_node(NK::Object)?;
                    }
                }
            }
        }
        Ok(())
    }
}

fn record_comments(tree: &CstTree, facts: &mut TreeFacts, pieces: &[TriviaPiece], node_idx: u32) {
    for &p in pieces {
        if p.kind().is_comment() {
            if !p.is_synth() {
                facts.push(
                    node_idx,
                    FK::Comment(FactSpan::source(u64::from(p.offset()), p.len())),
                );
            } else if let Some(sp) = facts.push_arena(tree.trivia_bytes(p)) {
                facts.push(node_idx, FK::Comment(sp));
            }
        }
    }
}
