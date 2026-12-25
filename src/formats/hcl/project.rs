//! HCL2 CST-to-`TreeTape`, `TreeFacts`, and `TapeProvenance` projector matching the canonical
//! HCL2 JSON specification (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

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
use super::{SK_ATTR, SK_BLOCK, SK_EXPR, SK_HEREDOC};

#[derive(Debug)]
enum BodySlot {
    Attr(NodeId),
    LabelMap {
        cst_node: NodeId,
        entries: Vec<(String, BodySlot)>,
    },
    BlockSingle(NodeId),
    BlockArray {
        cst_node: NodeId,
        blocks: Vec<NodeId>,
    },
}

impl BodySlot {
    fn owner(&self) -> NodeId {
        match self {
            Self::Attr(n) | Self::BlockSingle(n) => *n,
            Self::LabelMap { cst_node, .. } | Self::BlockArray { cst_node, .. } => *cst_node,
        }
    }
}

/// Projects an HCL2 [`CstTree`] onto a [`TreeTape`], optional [`TreeFacts`], and
/// [`TapeProvenance`] handles.
pub fn project_hcl_tape(
    tree: &CstTree,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
    let src = tree.source().as_bytes();
    let mut sink = TapeSink::new(src);
    let regs = sink.init_regs();
    let mut p = Projector {
        tree,
        sink,
        regs,
        facts: TreeFacts::new(),
        prov: Vec::new(),
        idx: 0,
    };
    p.emit_body(tree.root(), true)?;
    if let Some(eof_tok) = tree.last_child_token(tree.root()) {
        record_comments(tree, &mut p.facts, tree.leading_trivia(eof_tok), 0);
    }
    p.sink.finish_regs(p.regs);
    let tape = p
        .sink
        .finish(src.len() as u64)
        .map_err(|_| EditError::InvalidResult)?;
    p.facts.finalize();
    Ok((tape, (!p.facts.is_empty()).then_some(p.facts), p.prov))
}

/// Extracts `(block_type, labels)` from an `SK_BLOCK` node.
pub(crate) fn block_type_and_labels(
    tree: &CstTree,
    block_nid: NodeId,
) -> Result<(String, Vec<String>), EditError> {
    let mut iter = tree.children_of(block_nid).iter();
    let type_tok = iter
        .next()
        .and_then(|c| c.as_token())
        .ok_or(EditError::SyntaxError)?;
    let btype =
        core::str::from_utf8(tree.token_bytes(type_tok)).map_err(|_| EditError::SyntaxError)?;
    let mut labels = Vec::new();
    for &c in iter {
        let Some(tid) = c.as_token() else { break };
        if tree.is_tok_kind(tid, TK::PUNCT) && tree.token_bytes(tid) == b"{" {
            break;
        }
        let raw = tree.token_bytes(tid);
        let decoded = if raw.starts_with(b"\"") {
            decode_hcl_string(raw)?.into_owned()
        } else {
            String::from(core::str::from_utf8(raw).map_err(|_| EditError::SyntaxError)?)
        };
        labels.push(decoded);
    }
    Ok((String::from(btype), labels))
}

#[inline]
pub(crate) fn attr_name_token(tree: &CstTree, attr_nid: NodeId) -> Option<TokenId> {
    tree.children_of(attr_nid).first()?.as_token()
}
#[inline]
pub(crate) fn attr_value_node(tree: &CstTree, attr_nid: NodeId) -> Option<NodeId> {
    tree.children_of(attr_nid).iter().find_map(|c| c.as_node())
}
#[inline]
pub(crate) fn member_key_token(tree: &CstTree, mem_nid: NodeId) -> Option<TokenId> {
    tree.children_of(mem_nid).first()?.as_token()
}
#[inline]
pub(crate) fn member_value_node(tree: &CstTree, mem_nid: NodeId) -> Option<NodeId> {
    tree.children_of(mem_nid).iter().find_map(|c| c.as_node())
}

fn collect_body_slots(
    tree: &CstTree,
    body_nid: NodeId,
) -> Result<Vec<(String, BodySlot)>, EditError> {
    let mut entries = Vec::new();
    for &c in tree.children_of(body_nid) {
        let Some(nid) = c.as_node() else { continue };
        match tree.kind_of(nid) {
            Some(SK_ATTR) => {
                let kt = attr_name_token(tree, nid).ok_or(EditError::SyntaxError)?;
                let name = core::str::from_utf8(tree.token_bytes(kt))
                    .map_err(|_| EditError::SyntaxError)?;
                entries.push((String::from(name), BodySlot::Attr(nid)));
            }
            Some(SK_BLOCK) => {
                let (btype, labels) = block_type_and_labels(tree, nid)?;
                insert_block_slot(&mut entries, &btype, &labels, nid)?;
            }
            _ => {}
        }
    }
    Ok(entries)
}

fn insert_block_slot(
    entries: &mut Vec<(String, BodySlot)>,
    key: &str,
    labels: &[String],
    block_nid: NodeId,
) -> Result<(), EditError> {
    if let Some((_, existing)) = entries.iter_mut().find(|(k, _)| k == key) {
        if labels.is_empty() {
            match existing {
                BodySlot::BlockSingle(first) => {
                    let f = *first;
                    *existing = BodySlot::BlockArray {
                        cst_node: f,
                        blocks: vec![f, block_nid],
                    };
                    Ok(())
                }
                BodySlot::BlockArray { blocks, .. } => {
                    blocks.push(block_nid);
                    Ok(())
                }
                _ => Err(EditError::SyntaxError),
            }
        } else if let BodySlot::LabelMap { entries: sub, .. } = existing {
            insert_block_slot(sub, &labels[0], &labels[1..], block_nid)
        } else {
            Err(EditError::SyntaxError)
        }
    } else if labels.is_empty() {
        entries.push((String::from(key), BodySlot::BlockSingle(block_nid)));
        Ok(())
    } else {
        let mut sub = Vec::new();
        insert_block_slot(&mut sub, &labels[0], &labels[1..], block_nid)?;
        entries.push((
            String::from(key),
            BodySlot::LabelMap {
                cst_node: block_nid,
                entries: sub,
            },
        ));
        Ok(())
    }
}

struct Projector<'t> {
    tree: &'t CstTree,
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

    fn push_str(&mut self, bytes: &[u8], role: NR, owner: NodeId) -> Result<(), EditError> {
        let fl = if bytes.is_ascii() {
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

    fn emit_key(&mut self, key: &str, owner: NodeId) -> Result<(), EditError> {
        let kidx = self.idx;
        if let Some(ft) = self.tree.first_token(owner) {
            record_comments(
                self.tree,
                &mut self.facts,
                self.tree.leading_trivia(ft),
                kidx,
            );
        }
        self.push_str(key.as_bytes(), NR::Key, owner)
    }

    fn emit_body(&mut self, body_nid: NodeId, is_root: bool) -> Result<(), EditError> {
        let open_idx = self.idx;
        let r = self.sink.on_open(self.regs, 0, NK::Object, NR::Value);
        self.step(r)?;
        self.prov
            .push(TapeProvenance::Direct(ChildId::node(body_nid)?));
        self.idx += 1;
        if !is_root {
            self.facts.push(open_idx, FK::Style(FS::Block));
            if let Some(ft) = self.tree.first_token(body_nid) {
                record_comments(
                    self.tree,
                    &mut self.facts,
                    self.tree.leading_trivia(ft),
                    open_idx,
                );
            }
        }
        for (k, slot) in collect_body_slots(self.tree, body_nid)? {
            self.emit_key(&k, slot.owner())?;
            self.emit_slot(&slot)?;
        }
        let r = self.sink.on_close(self.regs, 0, NK::Object);
        self.step(r)
    }

    fn emit_slot(&mut self, slot: &BodySlot) -> Result<(), EditError> {
        match slot {
            BodySlot::Attr(attr_nid) => {
                let vn = attr_value_node(self.tree, *attr_nid).ok_or(EditError::SyntaxError)?;
                if let Some(lt) = self.tree.last_token(*attr_nid) {
                    record_comments(
                        self.tree,
                        &mut self.facts,
                        self.tree.trailing_trivia(lt),
                        self.idx,
                    );
                }
                self.emit_value(vn)
            }
            BodySlot::BlockSingle(block_nid) => self.emit_body(*block_nid, false),
            BodySlot::BlockArray { cst_node, blocks } => {
                let arr_idx = self.idx;
                let r = self.sink.on_open(self.regs, 0, NK::Array, NR::Value);
                self.step(r)?;
                self.facts.push(arr_idx, FK::Style(FS::Implicit));
                self.prov
                    .push(TapeProvenance::Direct(ChildId::node(*cst_node)?));
                self.idx += 1;
                for &b in blocks {
                    self.emit_body(b, false)?;
                }
                let r = self.sink.on_close(self.regs, 0, NK::Array);
                self.step(r)
            }
            BodySlot::LabelMap { cst_node, entries } => {
                let map_idx = self.idx;
                let r = self.sink.on_open(self.regs, 0, NK::Object, NR::Value);
                self.step(r)?;
                self.facts.push(map_idx, FK::Style(FS::Implicit));
                self.prov
                    .push(TapeProvenance::Direct(ChildId::node(*cst_node)?));
                self.idx += 1;
                for (lbl, sub) in entries {
                    self.emit_key(lbl, sub.owner())?;
                    self.emit_slot(sub)?;
                }
                let r = self.sink.on_close(self.regs, 0, NK::Object);
                self.step(r)
            }
        }
    }

    fn emit_value(&mut self, val_nid: NodeId) -> Result<(), EditError> {
        let idx = self.idx;
        match self.tree.kind_of(val_nid) {
            Some(SK::SCALAR) => {
                let tid = self
                    .tree
                    .first_token(val_nid)
                    .ok_or(EditError::SyntaxError)?;
                let tok = self.tree.token(tid).ok_or(EditError::SyntaxError)?;
                let raw = self.tree.token_bytes(tid);
                match tok.token_kind() {
                    TK::NULL => {
                        let r = self.sink.on_scalar(self.regs, 0, 0, NK::Null, NR::Value, 0);
                        self.step(r)?;
                    }
                    TK::BOOL => {
                        let nk = if raw == b"true" { NK::True } else { NK::False };
                        let r = self.sink.on_scalar(self.regs, 0, 0, nk, NR::Value, 0);
                        self.step(r)?;
                    }
                    TK::NUMBER => match parse_hcl_number(raw)? {
                        HclNumber::Int(v) => {
                            let r = self.sink.on_typed_scalar(
                                self.regs,
                                v as u64,
                                0,
                                NK::Int,
                                NR::Value,
                                0,
                            );
                            self.step(r)?;
                        }
                        HclNumber::Float(f) => {
                            let r = self.sink.on_typed_scalar(
                                self.regs,
                                f.to_bits(),
                                0,
                                NK::Float,
                                NR::Value,
                                0,
                            );
                            self.step(r)?;
                        }
                    },
                    TK::STRING => {
                        self.facts.push(idx, FK::Style(FS::Double));
                        let dec = decode_hcl_string(raw)?;
                        return self.push_str(dec.as_bytes(), NR::Value, val_nid);
                    }
                    _ => return self.push_str(raw, NR::Value, val_nid),
                }
                self.prov
                    .push(TapeProvenance::Direct(ChildId::node(val_nid)?));
                self.idx += 1;
                Ok(())
            }
            Some(SK_HEREDOC) => {
                let tid = self
                    .tree
                    .first_token(val_nid)
                    .ok_or(EditError::SyntaxError)?;
                let dec = decode_hcl_heredoc(self.tree.token_bytes(tid))?;
                self.facts.push(idx, FK::Style(FS::Literal));
                self.push_str(dec.as_bytes(), NR::Value, val_nid)
            }
            Some(SK_EXPR) => {
                let tid = self
                    .tree
                    .first_token(val_nid)
                    .ok_or(EditError::SyntaxError)?;
                self.facts.push(idx, FK::Style(FS::Plain));
                self.push_str(self.tree.token_bytes(tid), NR::Value, val_nid)
            }
            Some(SK::ARRAY) => {
                let r = self.sink.on_open(self.regs, 0, NK::Array, NR::Value);
                self.step(r)?;
                self.facts.push(idx, FK::Style(FS::Flow));
                self.prov
                    .push(TapeProvenance::Direct(ChildId::node(val_nid)?));
                self.idx += 1;
                for &c in self.tree.children_of(val_nid) {
                    if let Some(item) = c
                        .as_node()
                        .filter(|&n| self.tree.kind_of(n) == Some(SK::ITEM))
                    {
                        let inner =
                            member_value_node(self.tree, item).ok_or(EditError::SyntaxError)?;
                        self.emit_value(inner)?;
                    }
                }
                let r = self.sink.on_close(self.regs, 0, NK::Array);
                self.step(r)
            }
            Some(SK::OBJECT) => {
                let r = self.sink.on_open(self.regs, 0, NK::Object, NR::Value);
                self.step(r)?;
                self.facts.push(idx, FK::Style(FS::Flow));
                self.prov
                    .push(TapeProvenance::Direct(ChildId::node(val_nid)?));
                self.idx += 1;
                for &c in self.tree.children_of(val_nid) {
                    if let Some(mem) = c
                        .as_node()
                        .filter(|&n| self.tree.kind_of(n) == Some(SK::MEMBER))
                    {
                        let kt = member_key_token(self.tree, mem).ok_or(EditError::SyntaxError)?;
                        let kraw = self.tree.token_bytes(kt);
                        let kstr = if kraw.starts_with(b"\"") {
                            decode_hcl_string(kraw)?.into_owned()
                        } else {
                            String::from(
                                core::str::from_utf8(kraw).map_err(|_| EditError::SyntaxError)?,
                            )
                        };
                        self.emit_key(&kstr, mem)?;
                        let vn = member_value_node(self.tree, mem).ok_or(EditError::SyntaxError)?;
                        self.emit_value(vn)?;
                    }
                }
                let r = self.sink.on_close(self.regs, 0, NK::Object);
                self.step(r)
            }
            _ => Err(EditError::SyntaxError),
        }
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
