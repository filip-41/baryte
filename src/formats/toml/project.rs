//! Layer-2 TOML Definition-Mode DOM builder, strict spec validator, and `TreeTape`/`TreeFacts`/
//! `TapeProvenance` projector (`no_std + alloc`, `#![forbid(unsafe_code)]`).
//!
//! Flat arena vectors + explicit heap stacks ensure deep nesting never overflows the call stack.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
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
    SK_ARRAY_TABLE_SECTION, SK_HEADER, SK_KEY_PATH, SK_KEY_SEG, SK_TABLE_SECTION, TF_MULTILINE,
    TF_TEMPORAL, TK_DATETIME, TomlLimits, TomlSpec,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum TableMode {
    ImplicitSuper,
    ExplicitHeader,
    DottedDefined,
    InlineSealed,
}

enum DomVal {
    Table(usize),
    Aot(NodeId, Vec<usize>),
    Array(NodeId, usize),
    Scalar(NodeId, TokenId),
}

struct DomEntry {
    key: String,
    val: DomVal,
    owner: Option<NodeId>,
}

struct DomTable {
    mode: TableMode,
    cst_node: NodeId,
    entries: Vec<DomEntry>,
    index: Option<BTreeMap<String, usize>>,
}

impl DomTable {
    fn new(mode: TableMode, cst_node: NodeId) -> Self {
        Self {
            mode,
            cst_node,
            entries: Vec::new(),
            index: None,
        }
    }
    fn find(&self, key: &str) -> Option<usize> {
        self.index.as_ref().map_or_else(
            || self.entries.iter().position(|e| e.key == key),
            |m| m.get(key).copied(),
        )
    }
    fn push(&mut self, key: String, val: DomVal, owner: Option<NodeId>) -> usize {
        let idx = self.entries.len();
        if let Some(m) = &mut self.index {
            m.insert(key.clone(), idx);
        }
        self.entries.push(DomEntry { key, val, owner });
        if self.index.is_none() && self.entries.len() > 16 {
            self.index = Some(
                self.entries
                    .iter()
                    .enumerate()
                    .map(|(i, e)| (e.key.clone(), i))
                    .collect(),
            );
        }
        idx
    }
}

struct DomArena {
    tables: Vec<DomTable>,
    arrays: Vec<Vec<DomVal>>,
}

impl DomArena {
    fn alloc_tbl(&mut self, mode: TableMode, cst: NodeId) -> usize {
        let id = self.tables.len();
        self.tables.push(DomTable::new(mode, cst));
        id
    }
    fn seal_all(&mut self, root_tbl: usize) {
        let mut st = vec![root_tbl];
        while let Some(tid) = st.pop() {
            self.tables[tid].mode = TableMode::InlineSealed;
            for e in &self.tables[tid].entries {
                if let DomVal::Table(sub) = e.val
                    && self.tables[sub].mode != TableMode::InlineSealed
                {
                    st.push(sub);
                }
            }
        }
    }
}

enum BuildFrame {
    Arr(NodeId, usize, Vec<NodeId>, usize, usize),
    Tbl(
        usize,
        Vec<NodeId>,
        usize,
        usize,
        Option<(usize, String, NodeId)>,
    ),
}

struct DomBuilder<'a> {
    tree: &'a CstTree,
    spec: TomlSpec,
    limits: TomlLimits,
    arena: DomArena,
    nodes: usize,
}

impl<'a> DomBuilder<'a> {
    fn new(tree: &'a CstTree, spec: TomlSpec, limits: TomlLimits) -> Self {
        let arena = DomArena {
            tables: Vec::new(),
            arrays: Vec::new(),
        };
        Self {
            tree,
            spec,
            limits,
            arena,
            nodes: 1,
        }
    }
    fn bump(&mut self) -> Result<(), EditError> {
        self.nodes += 1;
        if self.limits.max_nodes > 0 && self.nodes > self.limits.max_nodes {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        Ok(())
    }
    fn check_depth(&self, d: usize) -> Result<(), EditError> {
        if d > self.limits.max_depth {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        Ok(())
    }

    fn build(mut self) -> Result<(DomArena, usize), EditError> {
        let root_id = self.tree.root();
        let root = self.arena.alloc_tbl(TableMode::ExplicitHeader, root_id);
        for &c in self.tree.children_of(root_id) {
            let Some(nid) = c.as_node() else { continue };
            match self.tree.kind_of(nid) {
                Some(SK::ENTRY) => self.insert_entry(root, nid, 0)?,
                Some(kind @ (SK_TABLE_SECTION | SK_ARRAY_TABLE_SECTION)) => {
                    let hdr =
                        child_of_kind(self.tree, nid, SK_HEADER).ok_or(EditError::SyntaxError)?;
                    let kp =
                        child_of_kind(self.tree, hdr, SK_KEY_PATH).ok_or(EditError::SyntaxError)?;
                    let path = decode_key_path(self.tree, kp, self.spec)?;
                    self.check_depth(path.len())?;
                    let target =
                        self.open_header(root, &path, nid, kind == SK_ARRAY_TABLE_SECTION)?;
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
        Ok((self.arena, root))
    }

    fn open_header(
        &mut self,
        root: usize,
        path: &[String],
        sec: NodeId,
        is_arr: bool,
    ) -> Result<usize, EditError> {
        let (last, parents) = path.split_last().ok_or(EditError::SyntaxError)?;
        let mut cur = root;
        for seg in parents {
            let ei = match self.arena.tables[cur].find(seg) {
                Some(i) => i,
                None => {
                    self.bump()?;
                    let sub = self.arena.alloc_tbl(TableMode::ImplicitSuper, sec);
                    self.arena.tables[cur].push(seg.clone(), DomVal::Table(sub), None)
                }
            };
            cur = match &self.arena.tables[cur].entries[ei].val {
                DomVal::Table(t) if self.arena.tables[*t].mode != TableMode::InlineSealed => *t,
                DomVal::Aot(_, elems) => *elems.last().ok_or(EditError::SyntaxError)?,
                _ => return Err(EditError::SyntaxError),
            };
        }
        if is_arr {
            let ei = match self.arena.tables[cur].find(last) {
                Some(i) => i,
                None => {
                    self.bump()?;
                    self.arena.tables[cur].push(last.clone(), DomVal::Aot(sec, Vec::new()), None)
                }
            };
            if !matches!(self.arena.tables[cur].entries[ei].val, DomVal::Aot(..)) {
                return Err(EditError::SyntaxError);
            }
            self.bump()?;
            let elem = self.arena.alloc_tbl(TableMode::ExplicitHeader, sec);
            if let DomVal::Aot(_, elems) = &mut self.arena.tables[cur].entries[ei].val {
                elems.push(elem);
            }
            return Ok(elem);
        }
        if let Some(ei) = self.arena.tables[cur].find(last) {
            let DomVal::Table(t) = self.arena.tables[cur].entries[ei].val else {
                return Err(EditError::SyntaxError);
            };
            if self.arena.tables[t].mode != TableMode::ImplicitSuper {
                return Err(EditError::SyntaxError);
            }
            self.arena.tables[t].mode = TableMode::ExplicitHeader;
            self.arena.tables[t].cst_node = sec;
            self.arena.tables[cur].entries[ei].owner = Some(sec);
            return Ok(t);
        }
        self.bump()?;
        let t = self.arena.alloc_tbl(TableMode::ExplicitHeader, sec);
        self.arena.tables[cur].push(last.clone(), DomVal::Table(t), Some(sec));
        Ok(t)
    }

    fn resolve_dotted(
        &mut self,
        table: usize,
        entry: NodeId,
        base_d: usize,
    ) -> Result<(usize, String, NodeId, usize), EditError> {
        let kp = entry_key_path_node(self.tree, entry).ok_or(EditError::SyntaxError)?;
        let vn = entry_value_node(self.tree, entry).ok_or(EditError::SyntaxError)?;
        let path = decode_key_path(self.tree, kp, self.spec)?;
        let d = base_d + path.len();
        self.check_depth(d)?;
        let (leaf, parents) = path.split_last().ok_or(EditError::SyntaxError)?;
        let mut cur = table;
        for seg in parents {
            let ei = match self.arena.tables[cur].find(seg) {
                Some(i) => i,
                None => {
                    self.bump()?;
                    let sub = self.arena.alloc_tbl(TableMode::DottedDefined, entry);
                    self.arena.tables[cur].push(seg.clone(), DomVal::Table(sub), None)
                }
            };
            cur = match self.arena.tables[cur].entries[ei].val {
                DomVal::Table(t) if self.arena.tables[t].mode == TableMode::DottedDefined => t,
                _ => return Err(EditError::SyntaxError),
            };
        }
        if self.arena.tables[cur].find(leaf).is_some() {
            return Err(EditError::SyntaxError);
        }
        Ok((cur, leaf.clone(), vn, d))
    }

    fn insert_entry(
        &mut self,
        table: usize,
        entry: NodeId,
        base_d: usize,
    ) -> Result<(), EditError> {
        let (tgt, leaf, vn, d) = self.resolve_dotted(table, entry, base_d)?;
        let val = self.build_value(vn, d)?;
        self.bump()?;
        self.arena.tables[tgt].push(leaf, val, Some(entry));
        Ok(())
    }

    fn start_val(
        &mut self,
        vn: NodeId,
        d: usize,
        st: &mut Vec<BuildFrame>,
    ) -> Result<Option<DomVal>, EditError> {
        self.check_depth(d)?;
        match self.tree.kind_of(vn) {
            Some(SK::SCALAR) => Ok(Some(DomVal::Scalar(
                vn,
                self.tree.first_token(vn).ok_or(EditError::SyntaxError)?,
            ))),
            Some(SK::ARRAY) => {
                let items = self
                    .tree
                    .children_of(vn)
                    .iter()
                    .filter_map(|c| {
                        let it = c
                            .as_node()
                            .filter(|&n| self.tree.kind_of(n) == Some(SK::ITEM))?;
                        entry_value_node(self.tree, it)
                    })
                    .collect();
                let ai = self.arena.arrays.len();
                self.arena.arrays.push(Vec::new());
                st.push(BuildFrame::Arr(vn, ai, items, 0, d));
                Ok(None)
            }
            Some(SK::OBJECT) => {
                let ens = self
                    .tree
                    .children_of(vn)
                    .iter()
                    .filter_map(|c| {
                        c.as_node()
                            .filter(|&n| self.tree.kind_of(n) == Some(SK::ENTRY))
                    })
                    .collect();
                let ti = self.arena.alloc_tbl(TableMode::InlineSealed, vn);
                st.push(BuildFrame::Tbl(ti, ens, 0, d, None));
                Ok(None)
            }
            _ => Err(EditError::SyntaxError),
        }
    }

    fn build_value(&mut self, root_vn: NodeId, root_d: usize) -> Result<DomVal, EditError> {
        let mut st = Vec::new();
        let mut done = self.start_val(root_vn, root_d, &mut st)?;
        loop {
            if let Some(val) = done.take() {
                match st.last_mut() {
                    None => return Ok(val),
                    Some(BuildFrame::Arr(_, ai, ..)) => self.arena.arrays[*ai].push(val),
                    Some(BuildFrame::Tbl(_, _, _, _, pend)) => {
                        let (tgt, leaf, en) = pend.take().ok_or(EditError::SyntaxError)?;
                        self.bump()?;
                        self.arena.tables[tgt].push(leaf, val, Some(en));
                    }
                }
            }
            match st.last_mut().ok_or(EditError::SyntaxError)? {
                BuildFrame::Arr(cst, ai, items, next, d) => {
                    if *next < items.len() {
                        let (inner, nd) = (items[*next], *d + 1);
                        *next += 1;
                        done = self.start_val(inner, nd, &mut st)?;
                    } else {
                        let (cst, ai) = (*cst, *ai);
                        st.pop();
                        done = Some(DomVal::Array(cst, ai));
                    }
                }
                BuildFrame::Tbl(tid, ens, next, d, pend) => {
                    if *next < ens.len() {
                        let (en, t, dd) = (ens[*next], *tid, *d);
                        *next += 1;
                        let (tgt, leaf, vn, vd) = self.resolve_dotted(t, en, dd)?;
                        *pend = Some((tgt, leaf, en));
                        done = self.start_val(vn, vd, &mut st)?;
                    } else {
                        let t = *tid;
                        st.pop();
                        self.arena.seal_all(t);
                        done = Some(DomVal::Table(t));
                    }
                }
            }
        }
    }
}

macro_rules! fns { ($($i:item)*) => { $($i)* }; }
fns! {
    fn child_of_kind(t: &CstTree, n: NodeId, k: SK) -> Option<NodeId> {
        t.children_of(n).iter().find_map(|c| c.as_node().filter(|&x| t.kind_of(x) == Some(k)))
    }
    pub(crate) fn entry_key_path_node(t: &CstTree, e: NodeId) -> Option<NodeId> { child_of_kind(t, e, SK_KEY_PATH) }
    pub(crate) fn entry_value_node(t: &CstTree, e: NodeId) -> Option<NodeId> {
        t.children_of(e).iter().find_map(|c| {
            c.as_node().filter(|&n| matches!(t.kind_of(n), Some(SK::SCALAR | SK::ARRAY | SK::OBJECT)))
        })
    }
    pub(crate) fn validate_toml_semantics(tree: &CstTree, spec: TomlSpec, limits: TomlLimits) -> Result<(), EditError> {
        DomBuilder::new(tree, spec, limits).build().map(|_| ())
    }
}

pub(crate) fn decode_key_path(
    tree: &CstTree,
    kp: NodeId,
    spec: TomlSpec,
) -> Result<Vec<String>, EditError> {
    let mut out = Vec::new();
    for &c in tree.children_of(kp) {
        let tid = c
            .as_node()
            .filter(|&n| tree.kind_of(n) == Some(SK_KEY_SEG))
            .and_then(|n| tree.first_token(n))
            .or_else(|| {
                c.as_token().filter(|&t| {
                    matches!(
                        tree.token(t).map(|tk| tk.token_kind()),
                        Some(TK::IDENT | TK::STRING)
                    )
                })
            });
        if let Some(t) = tid {
            out.push(decode_toml_key(tree.token_bytes(t), spec)?.into_owned());
        }
    }
    (!out.is_empty())
        .then_some(out)
        .ok_or(EditError::SyntaxError)
}

enum EmitFrame {
    Tbl(usize, usize),
    Aot(usize, usize, usize),
    Arr(usize, usize),
}

struct Projector<'t, 'a> {
    tree: &'t CstTree,
    spec: TomlSpec,
    arena: &'a DomArena,
    sink: TapeSink<'t>,
    regs: <TapeSink<'t> as DemandSink>::Regs,
    facts: TreeFacts,
    prov: Vec<TapeProvenance>,
    idx: u32,
}

impl<'t, 'a> Projector<'t, 'a> {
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
        self.prov.push(TapeProvenance::Direct(ChildId::node(cst)?));
        if let Some(s) = st {
            self.facts.push(oi, FK::Style(s));
        }
        self.idx += 1;
        Ok(oi)
    }
    fn close_node(&mut self, nk: NK) -> Result<(), EditError> {
        let r = self.sink.on_close(self.regs, 0, nk);
        self.step(r)
    }

    fn open_tbl(&mut self, tid: usize, is_root: bool) -> Result<(), EditError> {
        let tbl = &self.arena.tables[tid];
        let st = (!is_root).then_some(match tbl.mode {
            TableMode::InlineSealed => FS::Flow,
            TableMode::DottedDefined => FS::Dotted,
            TableMode::ImplicitSuper => FS::Implicit,
            TableMode::ExplicitHeader => FS::Block,
        });
        let oi = self.open_node(NK::Object, tbl.cst_node, st)?;
        if !is_root
            && tbl.mode == TableMode::ExplicitHeader
            && let Some(ft) = self.tree.first_token(tbl.cst_node)
        {
            record_comments(self.tree, &mut self.facts, self.tree.leading_trivia(ft), oi);
        }
        Ok(())
    }

    fn emit_val(
        &mut self,
        val: &DomVal,
        pe: Option<(usize, usize)>,
        st: &mut Vec<EmitFrame>,
    ) -> Result<(), EditError> {
        match *val {
            DomVal::Table(t) => {
                self.open_tbl(t, false)?;
                st.push(EmitFrame::Tbl(t, 0));
                Ok(())
            }
            DomVal::Aot(hdr, _) => {
                let (ti, ei) = pe.ok_or(EditError::InvalidResult)?;
                self.open_node(NK::Array, hdr, Some(FS::Block))?;
                st.push(EmitFrame::Aot(ti, ei, 0));
                Ok(())
            }
            DomVal::Array(cst, ai) => {
                self.open_node(NK::Array, cst, Some(FS::Flow))?;
                st.push(EmitFrame::Arr(ai, 0));
                Ok(())
            }
            DomVal::Scalar(cst, tok) => self.emit_scalar(cst, tok),
        }
    }

    fn emit_root(&mut self, root_tbl: usize) -> Result<(), EditError> {
        self.open_tbl(root_tbl, true)?;
        let mut st = vec![EmitFrame::Tbl(root_tbl, 0)];
        while let Some(top) = st.last_mut() {
            match top {
                EmitFrame::Tbl(tid, next) => {
                    let (ti, ei) = (*tid, *next);
                    if ei < self.arena.tables[ti].entries.len() {
                        *next += 1;
                        let e = &self.arena.tables[ti].entries[ei];
                        let (kidx, kf) = (
                            self.idx,
                            if e.key.is_ascii() {
                                tape_flags::PURE_ASCII
                            } else {
                                0
                            },
                        );
                        let r = self.sink.on_scalar_bytes(
                            self.regs,
                            e.key.as_bytes(),
                            NK::String,
                            NR::Key,
                            kf,
                        );
                        self.step(r)?;
                        let own = e.owner.unwrap_or(self.arena.tables[ti].cst_node);
                        self.prov.push(TapeProvenance::Direct(ChildId::node(own)?));
                        self.idx += 1;
                        if let Some(en) = e.owner
                            && self.tree.kind_of(en) == Some(SK::ENTRY)
                        {
                            if let Some(ft) = self.tree.first_token(en) {
                                record_comments(
                                    self.tree,
                                    &mut self.facts,
                                    self.tree.leading_trivia(ft),
                                    kidx,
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
                        self.emit_val(&e.val, Some((ti, ei)), &mut st)?;
                    } else {
                        st.pop();
                        self.close_node(NK::Object)?;
                    }
                }
                EmitFrame::Aot(ti, ei, next) => {
                    let DomVal::Aot(_, elems) = &self.arena.tables[*ti].entries[*ei].val else {
                        return Err(EditError::InvalidResult);
                    };
                    if *next < elems.len() {
                        let et = elems[*next];
                        *next += 1;
                        self.open_tbl(et, false)?;
                        st.push(EmitFrame::Tbl(et, 0));
                    } else {
                        st.pop();
                        self.close_node(NK::Array)?;
                    }
                }
                EmitFrame::Arr(ai, next) => {
                    let (a, i) = (*ai, *next);
                    if i < self.arena.arrays[a].len() {
                        *next += 1;
                        self.emit_val(&self.arena.arrays[a][i], None, &mut st)?;
                    } else {
                        st.pop();
                        self.close_node(NK::Array)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn emit_scalar(&mut self, cst: NodeId, token: TokenId) -> Result<(), EditError> {
        let tok = self.tree.token(token).ok_or(EditError::InvalidTarget)?;
        let (raw, idx) = (self.tree.token_bytes(token), self.idx);
        let res = match tok.token_kind() {
            TK::BOOL => {
                let k = if raw == b"true" { NK::True } else { NK::False };
                self.sink.on_scalar(self.regs, 0, 0, k, NR::Value, 0)
            }
            TK::NUMBER => match parse_toml_number(raw)? {
                TomlNumber::Int(v, st) => {
                    if let Some(s) = st {
                        self.facts.push(idx, FK::Style(s));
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
                let dec = decode_toml_string(raw, self.spec)?;
                let fl = if dec.is_ascii() {
                    tape_flags::PURE_ASCII
                } else {
                    0
                };
                self.sink
                    .on_scalar_bytes(self.regs, dec.as_bytes(), NK::String, NR::Value, fl)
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
        self.prov.push(TapeProvenance::Direct(ChildId::node(cst)?));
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
    let (arena, root_tbl) = DomBuilder::new(tree, spec, TomlLimits::default()).build()?;
    let src = tree.source().as_bytes();
    let mut sink = TapeSink::new(src);
    let regs = sink.init_regs();
    let mut p = Projector {
        tree,
        spec,
        arena: &arena,
        sink,
        regs,
        facts: TreeFacts::new(),
        prov: Vec::new(),
        idx: 0,
    };
    p.emit_root(root_tbl)?;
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
