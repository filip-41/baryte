//! Layer-2 TOML CST-to-`TreeTape`/`TreeFacts`/`TapeProvenance` projector (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`), sharing [`super::tape::DomArena`] with the direct tape parser.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::layout::EditError;
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TokenId, TriviaPiece, token_flags as TF};
use crate::model::cst::{SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::{FactKind as FK, FactSpan, FactStyle as FS, TreeFacts};
use crate::model::{
    DemandSink, NodeKind as NK, NodeRole as NR, SinkAction, TapeSink, TreeTape,
    node_flags as tape_flags,
};

use super::scalar::{
    TomlDateTimeKind, TomlNumber, decode_toml_key, decode_toml_string, parse_toml_datetime,
    parse_toml_number,
};
use super::tape::{
    DomArena, F_KEY_ASCII, K_AOT, K_ARRAY, K_SCALAR_CST, K_TABLE, KeyRef, MODE_DOTTED, MODE_HEADER,
    MODE_IMPLICIT, MODE_MASK, MODE_SEALED, NIL,
};
use super::{
    SK_ARRAY_TABLE_SECTION, SK_HEADER, SK_KEY_PATH, SK_KEY_SEG, SK_TABLE_SECTION, TF_MULTILINE,
    TF_TEMPORAL, TK_DATETIME, TomlLimits, TomlSpec,
};

#[derive(Clone, Copy)]
struct CstMeta {
    cst: NodeId,
    owner: Option<NodeId>,
}

enum BuildFrame {
    Arr(u32, Vec<NodeId>, usize, usize),
    Tbl(u32, Vec<NodeId>, usize, usize),
}

struct CstDomBuilder<'a> {
    tree: &'a CstTree,
    spec: TomlSpec,
    arena: DomArena<'static>,
    meta: Vec<CstMeta>,
    key_buf: Vec<KeyRef>,
    seal_scratch: Vec<u32>,
}

macro_rules! fns { ($($i:item)*) => { $($i)* }; }

impl<'a> CstDomBuilder<'a> {
    fns! {
        fn decode_keys(&mut self, kp: NodeId) -> Result<(), EditError> {
            self.key_buf.clear();
            for_each_key_tok(self.tree, kp, |t| { let d = decode_toml_key(self.tree.token_bytes(t), self.spec)?; self.key_buf.push(self.arena.push_owned_key(d.as_bytes())?); Ok(()) })?;
            (!self.key_buf.is_empty()).then_some(()).ok_or(EditError::SyntaxError)
        }
        fn resolve_entry(&mut self, table: u32, entry: NodeId, base_d: usize) -> Result<(u32, NodeId, usize), EditError> {
            let (kp, vn) = (entry_key_path_node(self.tree, entry).ok_or(EditError::SyntaxError)?, entry_value_node(self.tree, entry).ok_or(EditError::SyntaxError)?);
            self.decode_keys(kp)?;
            let (slot, depth) = self.arena.resolve_dotted(table, &self.key_buf, base_d)?;
            self.meta.resize(self.arena.nodes.len(), CstMeta { cst: entry, owner: None });
            self.meta[slot as usize].owner = Some(entry);
            Ok((slot, vn, depth))
        }
    }

    fn build(mut self) -> Result<(DomArena<'static>, Vec<CstMeta>), EditError> {
        for &c in self.tree.children_of(self.tree.root()) {
            let Some(nid) = c.as_node() else { continue };
            match self.tree.kind_of(nid) {
                Some(SK::ENTRY) => self.insert_entry(0, nid, 0)?,
                Some(kind @ (SK_TABLE_SECTION | SK_ARRAY_TABLE_SECTION)) => {
                    let hdr =
                        child_of_kind(self.tree, nid, SK_HEADER).ok_or(EditError::SyntaxError)?;
                    let kp =
                        child_of_kind(self.tree, hdr, SK_KEY_PATH).ok_or(EditError::SyntaxError)?;
                    self.decode_keys(kp)?;
                    let (plen, is_arr) = (self.key_buf.len(), kind == SK_ARRAY_TABLE_SECTION);
                    let target = self.arena.open_header(&self.key_buf, is_arr)?;
                    self.meta.resize(
                        self.arena.nodes.len(),
                        CstMeta {
                            cst: nid,
                            owner: None,
                        },
                    );
                    if !is_arr {
                        self.meta[target as usize] = CstMeta {
                            cst: nid,
                            owner: Some(nid),
                        };
                    }
                    for &sc in self.tree.children_of(nid) {
                        if let Some(en) = sc
                            .as_node()
                            .filter(|&n| self.tree.kind_of(n) == Some(SK::ENTRY))
                        {
                            self.insert_entry(target, en, plen)?;
                        }
                    }
                }
                _ => {}
            }
        }
        Ok((self.arena, self.meta))
    }

    fn attach_val(
        &mut self,
        slot: u32,
        vn: NodeId,
        depth: usize,
        st: &mut Vec<BuildFrame>,
    ) -> Result<(), EditError> {
        self.arena.check_depth(depth)?;
        self.meta[slot as usize].cst = vn;
        match self.tree.kind_of(vn) {
            Some(SK::SCALAR) => {
                let tok = self.tree.first_token(vn).ok_or(EditError::SyntaxError)?;
                let n = &mut self.arena.nodes[slot as usize];
                (n.kind, n.val) = (K_SCALAR_CST, u64::from(tok.0));
                Ok(())
            }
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
                self.arena.nodes[slot as usize].kind = K_ARRAY;
                st.push(BuildFrame::Arr(slot, items, 0, depth));
                Ok(())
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
                let n = &mut self.arena.nodes[slot as usize];
                n.kind = K_TABLE;
                n.flags = (n.flags & !MODE_MASK) | MODE_HEADER;
                st.push(BuildFrame::Tbl(slot, ens, 0, depth));
                Ok(())
            }
            _ => Err(EditError::SyntaxError),
        }
    }

    fn insert_entry(&mut self, table: u32, entry: NodeId, base_d: usize) -> Result<(), EditError> {
        let (slot, vn, depth) = self.resolve_entry(table, entry, base_d)?;
        let mut st = Vec::new();
        self.attach_val(slot, vn, depth, &mut st)?;
        while let Some(top) = st.last_mut() {
            match top {
                BuildFrame::Arr(aid, items, next, d) if *next < items.len() => {
                    let (a, inner, nd) = (*aid, items[*next], *d + 1);
                    *next += 1;
                    let s = self.arena.alloc_node(a, None, K_SCALAR_CST, 0)?;
                    self.meta.push(CstMeta {
                        cst: inner,
                        owner: None,
                    });
                    self.attach_val(s, inner, nd, &mut st)?;
                }
                BuildFrame::Tbl(tid, ens, next, d) if *next < ens.len() => {
                    let (t, en, dd) = (*tid, ens[*next], *d);
                    *next += 1;
                    let (es, evn, ed) = self.resolve_entry(t, en, dd)?;
                    self.attach_val(es, evn, ed, &mut st)?;
                }
                BuildFrame::Arr(..) => {
                    st.pop();
                }
                BuildFrame::Tbl(tid, ..) => {
                    let t = *tid;
                    st.pop();
                    self.arena.seal_table(t, &mut self.seal_scratch);
                }
            }
        }
        Ok(())
    }
}

fns! {
    fn child_of_kind(t: &CstTree, n: NodeId, k: SK) -> Option<NodeId> { t.children_of(n).iter().find_map(|c| c.as_node().filter(|&x| t.kind_of(x) == Some(k))) }
    pub(crate) fn entry_key_path_node(t: &CstTree, e: NodeId) -> Option<NodeId> { child_of_kind(t, e, SK_KEY_PATH) }
    pub(crate) fn entry_value_node(t: &CstTree, e: NodeId) -> Option<NodeId> { t.children_of(e).iter().find_map(|c| c.as_node().filter(|&n| matches!(t.kind_of(n), Some(SK::SCALAR | SK::ARRAY | SK::OBJECT)))) }
    fn for_each_key_tok(tree: &CstTree, kp: NodeId, mut f: impl FnMut(TokenId) -> Result<(), EditError>) -> Result<(), EditError> {
        for &c in tree.children_of(kp) {
            let tid = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK_KEY_SEG)).and_then(|n| tree.first_token(n)).or_else(|| c.as_token().filter(|&t| matches!(tree.token(t).map(|tk| tk.token_kind()), Some(TK::IDENT | TK::STRING))));
            if let Some(t) = tid { f(t)?; }
        }
        Ok(())
    }
    pub(crate) fn decode_key_path(tree: &CstTree, kp: NodeId, spec: TomlSpec) -> Result<Vec<String>, EditError> {
        let mut out = Vec::new();
        for_each_key_tok(tree, kp, |t| { out.push(decode_toml_key(tree.token_bytes(t), spec)?.into_owned()); Ok(()) })?;
        (!out.is_empty()).then_some(out).ok_or(EditError::SyntaxError)
    }
    fn record_comments(tree: &CstTree, facts: &mut TreeFacts, pieces: &[TriviaPiece], node_idx: u32) {
        for &p in pieces {
            if p.kind().is_comment() {
                if !p.is_synth() { facts.push(node_idx, FK::Comment(FactSpan::source(u64::from(p.offset()), p.len()))); }
                else if let Some(sp) = facts.push_arena(tree.trivia_bytes(p)) { facts.push(node_idx, FK::Comment(sp)); }
            }
        }
    }
}

struct Projector<'t, 'a> {
    tree: &'t CstTree,
    spec: TomlSpec,
    arena: &'a DomArena<'static>,
    meta: &'a [CstMeta],
    sink: TapeSink<'t>,
    regs: <TapeSink<'t> as DemandSink>::Regs,
    facts: TreeFacts,
    prov: Vec<TapeProvenance>,
    idx: u32,
}

impl<'t, 'a> Projector<'t, 'a> {
    fns! {
        fn step(&mut self, res: (<TapeSink<'t> as DemandSink>::Regs, SinkAction)) -> Result<(), EditError> { self.regs = res.0; (res.1 != SinkAction::Abort).then_some(()).ok_or(EditError::InvalidResult) }
        fn open_node(&mut self, nk: NK, cst: NodeId, st: Option<FS>) -> Result<u32, EditError> {
            let oi = self.idx; let r = self.sink.on_open(self.regs, 0, nk, NR::Value); self.step(r)?;
            self.prov.push(TapeProvenance::Direct(ChildId::node(cst)?));
            if let Some(s) = st { self.facts.push(oi, FK::Style(s)); }
            self.idx += 1; Ok(oi)
        }
        fn open_tbl(&mut self, tid: u32, is_root: bool) -> Result<(), EditError> {
            let (mode, cst) = (self.arena.nodes[tid as usize].flags & MODE_MASK, self.meta[tid as usize].cst);
            let st = (!is_root).then_some(match mode { MODE_SEALED => FS::Flow, MODE_DOTTED => FS::Dotted, MODE_IMPLICIT => FS::Implicit, _ => FS::Block });
            let oi = self.open_node(NK::Object, cst, st)?;
            if !is_root && mode == MODE_HEADER && let Some(ft) = self.tree.first_token(cst) { record_comments(self.tree, &mut self.facts, self.tree.leading_trivia(ft), oi); }
            Ok(())
        }
    }

    fn emit_root(&mut self) -> Result<(), EditError> {
        self.open_tbl(0, true)?;
        let mut st = vec![(0u32, self.arena.nodes[0].first)];
        while let Some(&mut (cid, ref mut next)) = st.last_mut() {
            let cur = *next;
            if cur == NIL {
                let nk = if self.arena.nodes[cid as usize].kind == K_TABLE {
                    NK::Object
                } else {
                    NK::Array
                };
                st.pop();
                let r = self.sink.on_close(self.regs, 0, nk);
                self.step(r)?;
                continue;
            }
            let n = self.arena.nodes[cur as usize];
            *next = n.next;
            if self.arena.nodes[cid as usize].kind == K_TABLE {
                let kidx = self.idx;
                let kf = if (n.flags & F_KEY_ASCII) != 0 {
                    tape_flags::PURE_ASCII
                } else {
                    0
                };
                let kb = self.arena.key_bytes(cur);
                let r = self
                    .sink
                    .on_scalar_bytes(self.regs, kb, NK::String, NR::Key, kf);
                self.step(r)?;
                let m = self.meta[cur as usize];
                let own = m.owner.unwrap_or(self.meta[cid as usize].cst);
                self.prov.push(TapeProvenance::Direct(ChildId::node(own)?));
                self.idx += 1;
                if let Some(en) = m.owner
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
            }
            let cst = self.meta[cur as usize].cst;
            match n.kind {
                K_TABLE => {
                    self.open_tbl(cur, false)?;
                    st.push((cur, n.first));
                }
                K_AOT => {
                    self.open_node(NK::Array, cst, Some(FS::Block))?;
                    st.push((cur, n.first));
                }
                K_ARRAY => {
                    self.open_node(NK::Array, cst, Some(FS::Flow))?;
                    st.push((cur, n.first));
                }
                K_SCALAR_CST => self.emit_scalar(cst, TokenId(n.val as u32))?,
                _ => return Err(EditError::InvalidResult),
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
                    TomlDateTimeKind::LocalDate => {
                        let d = i64::from(dt.days) as u64;
                        self.sink
                            .on_typed_scalar(self.regs, d, 0, NK::Date32, NR::Value, 0)
                    }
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
    let root_meta = CstMeta {
        cst: tree.root(),
        owner: None,
    };
    let (arena, meta) = CstDomBuilder {
        tree,
        spec,
        arena: DomArena::new(&[], TomlLimits::default()),
        meta: vec![root_meta],
        key_buf: Vec::with_capacity(4),
        seal_scratch: Vec::new(),
    }
    .build()?;
    let src = tree.source().as_bytes();
    let mut sink = TapeSink::new(src);
    let regs = sink.init_regs();
    let (facts, prov) = (TreeFacts::new(), Vec::new());
    let mut p = Projector {
        tree,
        spec,
        arena: &arena,
        meta: &meta,
        sink,
        regs,
        facts,
        prov,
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
