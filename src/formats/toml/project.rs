//! Layer-2 TOML Definition-Mode DOM builder, strict spec validator, and `TreeTape`/`TreeFacts`/
//! `TapeProvenance` projector (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::layout::EditError;
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TokenId, TriviaPiece, token_flags as TF};
use crate::model::cst::{CstLimitError, SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::{FactKind as FK, FactSpan, FactStyle as FS, TreeFacts};
use crate::model::{
    DemandSink, NodeKind as NK, NodeRole as NR, SinkAction, TapeSink, TreeTape,
    node_flags as tape_flags,
};

use super::scalar::{
    TomlDateTimeKind, TomlNumber, decode_toml_key, decode_toml_string, parse_toml_datetime,
    parse_toml_number,
};
use super::{
    SK_ARRAY_TABLE_SECTION, SK_HEADER, SK_KEY_PATH, SK_TABLE_SECTION, TF_MULTILINE, TF_TEMPORAL,
    TK_DATETIME, TomlLimits, TomlSpec,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TableMode {
    ImplicitSuper,
    ExplicitHeader,
    DottedDefined,
    InlineSealed,
}

#[derive(Debug)]
pub(crate) enum DomValue {
    Table(DomTable),
    ArrayOfTables {
        header_node: NodeId,
        elems: Vec<DomTable>,
    },
    StaticArray {
        cst_node: NodeId,
        elems: Vec<DomValue>,
    },
    Scalar {
        cst_node: NodeId,
        token: TokenId,
    },
}

#[derive(Debug)]
pub(crate) struct DomTable {
    pub(crate) mode: TableMode,
    pub(crate) cst_node: NodeId,
    pub(crate) entries: Vec<(String, DomValue, Option<NodeId>)>,
}

impl DomTable {
    fn new(mode: TableMode, cst_node: NodeId) -> Self {
        Self {
            mode,
            cst_node,
            entries: Vec::new(),
        }
    }
    fn find_mut(&mut self, key: &str) -> Option<&mut DomValue> {
        self.entries
            .iter_mut()
            .find(|(k, _, _)| k == key)
            .map(|(_, v, _)| v)
    }
    fn contains(&self, key: &str) -> bool {
        self.entries.iter().any(|(k, _, _)| k == key)
    }
}

struct DomBuilder<'a> {
    tree: &'a CstTree,
    spec: TomlSpec,
    limits: TomlLimits,
    node_count: usize,
}

impl<'a> DomBuilder<'a> {
    fn new(tree: &'a CstTree, spec: TomlSpec, limits: TomlLimits) -> Self {
        Self {
            tree,
            spec,
            limits,
            node_count: 1,
        }
    }
    fn bump(&mut self) -> Result<(), EditError> {
        self.node_count += 1;
        if self.limits.max_nodes > 0 && self.node_count > self.limits.max_nodes {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        Ok(())
    }
    fn check_depth(&self, depth: usize) -> Result<(), EditError> {
        if depth > self.limits.max_depth {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        Ok(())
    }

    fn build(&mut self) -> Result<DomTable, EditError> {
        let root_id = self.tree.root();
        let mut root = DomTable::new(TableMode::ExplicitHeader, root_id);
        for &child in self.tree.children_of(root_id) {
            let Some(nid) = child.as_node() else { continue };
            match self.tree.kind_of(nid) {
                Some(SK::ENTRY) => self.insert_entry(&mut root, nid, 0)?,
                Some(kind @ (SK_TABLE_SECTION | SK_ARRAY_TABLE_SECTION)) => {
                    let path = self.header_key_path(nid)?;
                    self.check_depth(path.len())?;
                    let target = self.open_header_table(
                        &mut root,
                        &path,
                        nid,
                        kind == SK_ARRAY_TABLE_SECTION,
                    )?;
                    for &sc in self.tree.children_of(nid) {
                        if let Some(en) = sc
                            .as_node()
                            .filter(|&n| self.tree.kind_of(n) == Some(SK::ENTRY))
                        {
                            self.insert_entry(target, en, path.len())?;
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(root)
    }

    fn header_key_path(&self, section: NodeId) -> Result<Vec<String>, EditError> {
        let hdr = self
            .tree
            .children_of(section)
            .iter()
            .find_map(|c| {
                c.as_node()
                    .filter(|&n| self.tree.kind_of(n) == Some(SK_HEADER))
            })
            .ok_or(EditError::SyntaxError)?;
        let kp = self
            .tree
            .children_of(hdr)
            .iter()
            .find_map(|c| {
                c.as_node()
                    .filter(|&n| self.tree.kind_of(n) == Some(SK_KEY_PATH))
            })
            .ok_or(EditError::SyntaxError)?;
        decode_key_path(self.tree, kp, self.spec)
    }

    fn open_header_table<'t>(
        &mut self,
        root: &'t mut DomTable,
        path: &[String],
        sec_node: NodeId,
        is_array: bool,
    ) -> Result<&'t mut DomTable, EditError> {
        let (last, parents) = path.split_last().ok_or(EditError::SyntaxError)?;
        let mut cur = root;
        for seg in parents {
            if !cur.contains(seg) {
                self.bump()?;
                cur.entries.push((
                    seg.clone(),
                    DomValue::Table(DomTable::new(TableMode::ImplicitSuper, sec_node)),
                    Some(sec_node),
                ));
            }
            cur = match cur.find_mut(seg).ok_or(EditError::SyntaxError)? {
                DomValue::Table(t) if t.mode != TableMode::InlineSealed => t,
                DomValue::ArrayOfTables { elems, .. } => {
                    elems.last_mut().ok_or(EditError::SyntaxError)?
                }
                _ => return Err(EditError::SyntaxError),
            };
        }
        if is_array {
            if !cur.contains(last) {
                self.bump()?;
                cur.entries.push((
                    last.clone(),
                    DomValue::ArrayOfTables {
                        header_node: sec_node,
                        elems: Vec::new(),
                    },
                    Some(sec_node),
                ));
            }
            match cur.find_mut(last).ok_or(EditError::SyntaxError)? {
                DomValue::ArrayOfTables { elems, .. } => {
                    self.bump()?;
                    elems.push(DomTable::new(TableMode::ExplicitHeader, sec_node));
                    elems.last_mut().ok_or(EditError::SyntaxError)
                }
                _ => Err(EditError::SyntaxError),
            }
        } else {
            if cur.contains(last) {
                return match cur.find_mut(last).ok_or(EditError::SyntaxError)? {
                    DomValue::Table(t) if t.mode == TableMode::ImplicitSuper => {
                        t.mode = TableMode::ExplicitHeader;
                        t.cst_node = sec_node;
                        Ok(t)
                    }
                    _ => Err(EditError::SyntaxError),
                };
            }
            self.bump()?;
            cur.entries.push((
                last.clone(),
                DomValue::Table(DomTable::new(TableMode::ExplicitHeader, sec_node)),
                Some(sec_node),
            ));
            match cur.find_mut(last).ok_or(EditError::SyntaxError)? {
                DomValue::Table(t) => Ok(t),
                _ => Err(EditError::SyntaxError),
            }
        }
    }

    fn insert_entry(
        &mut self,
        table: &mut DomTable,
        entry_nid: NodeId,
        base_depth: usize,
    ) -> Result<(), EditError> {
        let kp = entry_key_path_node(self.tree, entry_nid).ok_or(EditError::SyntaxError)?;
        let val_nid = entry_value_node(self.tree, entry_nid).ok_or(EditError::SyntaxError)?;
        let path = decode_key_path(self.tree, kp, self.spec)?;
        self.check_depth(base_depth + path.len())?;
        let (leaf, parents) = path.split_last().ok_or(EditError::SyntaxError)?;
        let mut cur = table;
        for seg in parents {
            if !cur.contains(seg) {
                self.bump()?;
                cur.entries.push((
                    seg.clone(),
                    DomValue::Table(DomTable::new(TableMode::DottedDefined, entry_nid)),
                    Some(entry_nid),
                ));
            }
            cur = match cur.find_mut(seg).ok_or(EditError::SyntaxError)? {
                DomValue::Table(t) if t.mode == TableMode::DottedDefined => t,
                _ => return Err(EditError::SyntaxError),
            };
        }
        if cur.contains(leaf) {
            return Err(EditError::SyntaxError);
        }
        let dom_val = self.build_value(val_nid, base_depth + path.len())?;
        self.bump()?;
        cur.entries.push((leaf.clone(), dom_val, Some(entry_nid)));
        Ok(())
    }

    fn build_value(&mut self, val_nid: NodeId, depth: usize) -> Result<DomValue, EditError> {
        self.check_depth(depth)?;
        match self.tree.kind_of(val_nid) {
            Some(SK::SCALAR) => Ok(DomValue::Scalar {
                cst_node: val_nid,
                token: self
                    .tree
                    .first_token(val_nid)
                    .ok_or(EditError::SyntaxError)?,
            }),
            Some(SK::ARRAY) => {
                let mut elems = Vec::new();
                for &c in self.tree.children_of(val_nid) {
                    if let Some(item) = c
                        .as_node()
                        .filter(|&n| self.tree.kind_of(n) == Some(SK::ITEM))
                    {
                        let inner =
                            entry_value_node(self.tree, item).ok_or(EditError::SyntaxError)?;
                        elems.push(self.build_value(inner, depth + 1)?);
                    }
                }
                Ok(DomValue::StaticArray {
                    cst_node: val_nid,
                    elems,
                })
            }
            Some(SK::OBJECT) => {
                let mut tbl = DomTable::new(TableMode::InlineSealed, val_nid);
                for &c in self.tree.children_of(val_nid) {
                    if let Some(en) = c
                        .as_node()
                        .filter(|&n| self.tree.kind_of(n) == Some(SK::ENTRY))
                    {
                        self.insert_entry(&mut tbl, en, depth)?;
                    }
                }
                seal_all_tables(&mut tbl);
                Ok(DomValue::Table(tbl))
            }
            _ => Err(EditError::SyntaxError),
        }
    }
}

fn seal_all_tables(tbl: &mut DomTable) {
    tbl.mode = TableMode::InlineSealed;
    for (_, v, _) in &mut tbl.entries {
        if let DomValue::Table(sub) = v {
            seal_all_tables(sub);
        }
    }
}

pub(crate) fn decode_key_path(
    tree: &CstTree,
    kp: NodeId,
    spec: TomlSpec,
) -> Result<Vec<String>, EditError> {
    let mut out = Vec::new();
    for &c in tree.children_of(kp) {
        if let Some(tid) = c.as_token()
            && matches!(
                tree.token(tid).map(|t| t.token_kind()),
                Some(TK::IDENT | TK::STRING)
            )
        {
            out.push(decode_toml_key(tree.token_bytes(tid), spec)?.into_owned());
        }
    }
    (!out.is_empty())
        .then_some(out)
        .ok_or(EditError::SyntaxError)
}

#[inline]
pub(crate) fn entry_key_path_node(tree: &CstTree, entry: NodeId) -> Option<NodeId> {
    tree.children_of(entry).iter().find_map(|c| {
        c.as_node()
            .filter(|&n| tree.kind_of(n) == Some(SK_KEY_PATH))
    })
}

#[inline]
pub(crate) fn entry_value_node(tree: &CstTree, entry: NodeId) -> Option<NodeId> {
    tree.children_of(entry).iter().find_map(|c| {
        c.as_node()
            .filter(|&n| matches!(tree.kind_of(n), Some(SK::SCALAR | SK::ARRAY | SK::OBJECT)))
    })
}

pub(crate) fn validate_toml_semantics(
    tree: &CstTree,
    spec: TomlSpec,
    limits: TomlLimits,
) -> Result<(), EditError> {
    let _ = DomBuilder::new(tree, spec, limits).build()?;
    Ok(())
}

struct Projector<'t> {
    tree: &'t CstTree,
    spec: TomlSpec,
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

    fn emit_table(&mut self, tbl: &DomTable, is_root: bool) -> Result<(), EditError> {
        let open_idx = self.idx;
        let r = self.sink.on_open(self.regs, 0, NK::Object, NR::Value);
        self.step(r)?;
        self.prov
            .push(TapeProvenance::Direct(ChildId::node(tbl.cst_node)?));
        self.idx += 1;
        if !is_root {
            let st = match tbl.mode {
                TableMode::InlineSealed => FS::Flow,
                TableMode::DottedDefined => FS::Dotted,
                TableMode::ImplicitSuper => FS::Implicit,
                TableMode::ExplicitHeader => FS::Block,
            };
            self.facts.push(open_idx, FK::Style(st));
            if let Some(ft) = self.tree.first_token(tbl.cst_node) {
                record_comments(
                    self.tree,
                    &mut self.facts,
                    self.tree.leading_trivia(ft),
                    open_idx,
                );
            }
        }
        for (key, val, owner_entry) in &tbl.entries {
            let key_idx = self.idx;
            let kflags = if key.is_ascii() {
                tape_flags::PURE_ASCII
            } else {
                0
            };
            let r =
                self.sink
                    .on_scalar_bytes(self.regs, key.as_bytes(), NK::String, NR::Key, kflags);
            self.step(r)?;
            self.prov.push(TapeProvenance::Direct(ChildId::node(
                owner_entry.unwrap_or(tbl.cst_node),
            )?));
            self.idx += 1;
            if let Some(en) = *owner_entry {
                if let Some(ft) = self.tree.first_token(en) {
                    record_comments(
                        self.tree,
                        &mut self.facts,
                        self.tree.leading_trivia(ft),
                        key_idx,
                    );
                }
                if let Some(lt) = self.tree.last_token(en) {
                    record_comments(
                        self.tree,
                        &mut self.facts,
                        self.tree.trailing_trivia(lt),
                        self.idx,
                    );
                }
            }
            self.emit_value(val)?;
        }
        let r = self.sink.on_close(self.regs, 0, NK::Object);
        self.step(r)
    }

    fn emit_value(&mut self, val: &DomValue) -> Result<(), EditError> {
        match val {
            DomValue::Table(t) => self.emit_table(t, false),
            DomValue::ArrayOfTables { header_node, elems } => {
                let arr_idx = self.idx;
                let r = self.sink.on_open(self.regs, 0, NK::Array, NR::Value);
                self.step(r)?;
                self.prov
                    .push(TapeProvenance::Direct(ChildId::node(*header_node)?));
                self.facts.push(arr_idx, FK::Style(FS::Block));
                self.idx += 1;
                for elem in elems {
                    self.emit_table(elem, false)?;
                }
                let r = self.sink.on_close(self.regs, 0, NK::Array);
                self.step(r)
            }
            DomValue::StaticArray { cst_node, elems } => {
                let arr_idx = self.idx;
                let r = self.sink.on_open(self.regs, 0, NK::Array, NR::Value);
                self.step(r)?;
                self.prov
                    .push(TapeProvenance::Direct(ChildId::node(*cst_node)?));
                self.facts.push(arr_idx, FK::Style(FS::Flow));
                self.idx += 1;
                for elem in elems {
                    self.emit_value(elem)?;
                }
                let r = self.sink.on_close(self.regs, 0, NK::Array);
                self.step(r)
            }
            DomValue::Scalar { cst_node, token } => self.emit_scalar(*cst_node, *token),
        }
    }

    fn emit_scalar(&mut self, cst_node: NodeId, token: TokenId) -> Result<(), EditError> {
        let tok = self.tree.token(token).ok_or(EditError::InvalidTarget)?;
        let raw = self.tree.token_bytes(token);
        let idx = self.idx;
        let res = match tok.token_kind() {
            TK::BOOL => {
                let nk = if raw == b"true" { NK::True } else { NK::False };
                self.sink.on_scalar(self.regs, 0, 0, nk, NR::Value, 0)
            }
            TK::NUMBER => match parse_toml_number(raw)? {
                TomlNumber::Int(v, style) => {
                    if let Some(st) = style {
                        self.facts.push(idx, FK::Style(st));
                    }
                    self.sink
                        .on_typed_scalar(self.regs, v as u64, 0, NK::Int, NR::Value, 0)
                }
                TomlNumber::Float(f) => {
                    self.sink
                        .on_typed_scalar(self.regs, f.to_bits(), 0, NK::Float, NR::Value, 0)
                }
            },
            TK::STRING => {
                let st = match (tok.has_flag(TF::SINGLE_QUOTED), tok.has_flag(TF_MULTILINE)) {
                    (true, true) => FS::MultilineSingle,
                    (true, false) => FS::Single,
                    (false, true) => FS::MultilineDouble,
                    (false, false) => FS::Double,
                };
                self.facts.push(idx, FK::Style(st));
                let decoded = decode_toml_string(raw, self.spec)?;
                let fl = if decoded.is_ascii() {
                    tape_flags::PURE_ASCII
                } else {
                    0
                };
                self.sink
                    .on_scalar_bytes(self.regs, decoded.as_bytes(), NK::String, NR::Value, fl)
            }
            TK_DATETIME if tok.has_flag(TF_TEMPORAL) => {
                let dt = parse_toml_datetime(raw, self.spec)?;
                self.facts.push(idx, FK::Style(FS::Plain));
                match dt.kind {
                    TomlDateTimeKind::LocalDate => self.sink.on_typed_scalar(
                        self.regs,
                        i64::from(dt.days) as u64,
                        0,
                        NK::Date32,
                        NR::Value,
                        0,
                    ),
                    TomlDateTimeKind::OffsetDateTime | TomlDateTimeKind::LocalDateTime => {
                        let meta = (u32::from(dt.unit) << 16) | u32::from(dt.tz_id);
                        self.sink.on_typed_scalar(
                            self.regs,
                            dt.ticks as u64,
                            meta,
                            NK::Timestamp64,
                            NR::Value,
                            0,
                        )
                    }
                    TomlDateTimeKind::LocalTime => self.sink.on_scalar_bytes(
                        self.regs,
                        raw,
                        NK::String,
                        NR::Value,
                        tape_flags::PURE_ASCII,
                    ),
                }
            }
            _ => return Err(EditError::SyntaxError),
        };
        self.step(res)?;
        record_comments(
            self.tree,
            &mut self.facts,
            self.tree.leading_trivia(token),
            idx,
        );
        self.prov
            .push(TapeProvenance::Direct(ChildId::node(cst_node)?));
        self.idx += 1;
        Ok(())
    }
}

/// Projects a TOML [`CstTree`] onto a [`TreeTape`], optional [`TreeFacts`], and [`TapeProvenance`].
pub fn project_toml_tape(
    tree: &CstTree,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
    let spec = if tree.node(tree.root()).is_some_and(|n| n.meta != 0) {
        TomlSpec::V1_1
    } else {
        TomlSpec::V1_0
    };
    let dom = DomBuilder::new(tree, spec, TomlLimits::default()).build()?;
    let src = tree.source().as_bytes();
    let mut sink = TapeSink::new(src);
    let regs = sink.init_regs();
    let mut p = Projector {
        tree,
        spec,
        sink,
        regs,
        facts: TreeFacts::new(),
        prov: Vec::new(),
        idx: 0,
    };
    p.emit_table(&dom, true)?;
    if let Some(eof_tok) = tree.last_child_token(tree.root()) {
        record_comments(tree, &mut p.facts, tree.leading_trivia(eof_tok), 0);
    }
    p.sink.finish_regs(p.regs);
    let tape = p
        .sink
        .finish(src.len() as u64)
        .map_err(|_| EditError::InvalidResult)?;
    p.facts.finalize();
    let opt_facts = (!p.facts.is_empty()).then_some(p.facts);
    Ok((tape, opt_facts, p.prov))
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
