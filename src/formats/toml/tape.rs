//! Direct single-pass, zero-CST TOML 1.0/1.1 parser producing a zero-copy [`TreeTape`]
//! (`no_std + alloc`, `#![forbid(unsafe_code)]`) via a flat `DomNode` arena and explicit stacks.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::model::cst::CstLimitError;
use crate::model::cst::layout::EditError as EE;
use crate::model::{
    DemandSink, NodeKind as NK, NodeRole as NR, SinkAction, TapeSink, TreeTape,
    node_flags as tape_flags,
};

use super::scalar::{
    TomlDateTimeKind, TomlNumber, decode_toml_string, looks_like_datetime, next_utf8_char,
    parse_toml_number, scan_toml_datetime, scan_toml_string,
};
use super::{TomlLimits, TomlParseOptions, TomlSpec};

pub(crate) const NIL: u32 = u32::MAX;
const INDEXED_AFTER: u8 = 16;

pub(crate) const MODE_MASK: u8 = 0x03;
pub(crate) const MODE_IMPLICIT: u8 = 0;
pub(crate) const MODE_HEADER: u8 = 1;
pub(crate) const MODE_DOTTED: u8 = 2;
pub(crate) const MODE_SEALED: u8 = 3;
pub(crate) const F_KEY_OWNED: u8 = 1 << 2;
pub(crate) const F_KEY_ASCII: u8 = 1 << 3;
const F_VAL_ASCII: u8 = 1 << 4;

pub(crate) const K_TABLE: u8 = 0;
pub(crate) const K_ARRAY: u8 = 1;
pub(crate) const K_AOT: u8 = 2;
pub(crate) const K_SCALAR_CST: u8 = 3;
const K_TRUE: u8 = 4;
const K_FALSE: u8 = 5;
const K_INT: u8 = 6;
const K_FLOAT: u8 = 7;
const K_STR_SRC: u8 = 8;
const K_STR_OWN: u8 = 9;
const K_DATE: u8 = 10;
const K_TS: u8 = 11;

const C_BARE: u8 = 1;
const C_BASIC: u8 = 2;
const C_LIT: u8 = 4;
const C_TERM: u8 = 8;

const BYTE_CLS: [u8; 256] = {
    let (mut t, mut i) = ([0u8; 256], 0usize);
    while i < 256 {
        let b = i as u8;
        let plain = (b >= 0x20 && b < 0x7F) || b == b'\t';
        t[i] = ((b.is_ascii_alphanumeric() || b == b'_' || b == b'-') as u8 * C_BARE)
            | ((plain && b != b'"' && b != b'\\') as u8 * C_BASIC)
            | ((plain && b != b'\'') as u8 * C_LIT)
            | (matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b'#' | b',' | b']' | b'}') as u8
                * C_TERM);
        i += 1;
    }
    t
};

macro_rules! fns { ($($i:item)*) => { $($i)* }; }
fns! {
    /// Parses a TOML 1.1 document directly into a zero-copy [`TreeTape`] without building a CST.
    pub fn parse_toml_tape(src: &[u8]) -> Result<TreeTape<'_>, EE> { parse_toml_tape_with_options(src, &TomlParseOptions::default()) }
    /// Parses a TOML document directly into a zero-copy [`TreeTape`] under explicit [`TomlParseOptions`].
    pub fn parse_toml_tape_with_options<'a>(src: &'a [u8], opts: &TomlParseOptions) -> Result<TreeTape<'a>, EE> { emit_tape(src, &parse_dom(src, opts)?) }
    /// Strictly validates raw UTF-8 TOML bytes under explicit [`TomlParseOptions`] without building a CST.
    pub fn validate_with_options(src: &[u8], opts: &TomlParseOptions) -> Result<(), EE> { parse_dom(src, opts).map(|_| ()) }
    #[inline(always)] const fn pack_span(lo: usize, len: usize) -> u64 { (lo as u64) | ((len as u64) << 32) }
    #[inline(always)] const fn ascii_fl(a: bool) -> u16 { if a { tape_flags::PURE_ASCII } else { 0 } }
    #[inline(always)] const fn bloom_mask_bytes(bytes: &[u8]) -> u64 {
        let len = bytes.len();
        if len == 0 { return 1; }
        let (b0, b1, bm) = (bytes[0] as usize, bytes[len - 1] as usize, bytes[len >> 1] as usize);
        (1u64 << ((b0 ^ (len << 2) ^ (bm >> 1)) & 63)) | (1u64 << ((b1.wrapping_mul(31) ^ bm ^ len) & 63))
    }
    #[inline(always)] const fn slot_hash(p: u32, kh: u64) -> u64 { let h = kh ^ (p as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15); (h ^ (h >> 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15) }
    #[inline(always)] const fn swar_basic_bad(w: u64) -> u64 { const HI: u64 = 0x8080_8080_8080_8080; const LO: u64 = 0x0101_0101_0101_0101; let (q, bs) = (w ^ (LO * b'"' as u64), w ^ (LO * b'\\' as u64)); (w | w.wrapping_sub(LO * 0x20) | w.wrapping_add(LO) | (q.wrapping_sub(LO) & !q) | (bs.wrapping_sub(LO) & !bs)) & HI }
    #[inline(always)] const fn dom_node(parent: u32, key_lo: u32, key_len: u32, kind: u8, flags: u8) -> DomNode { DomNode { val: 0, key_lo, key_len, parent, first: NIL, last: NIL, next: NIL, kind, flags, count: 0, _pad: 0 } }
    #[inline(always)] fn hash_key(bytes: &[u8]) -> u64 {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64);
        let (chunks, rem) = bytes.as_chunks::<8>();
        for c in chunks { h = (h.rotate_left(5) ^ u64::from_le_bytes(*c)).wrapping_mul(K); }
        for &b in rem { h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(K); }
        h ^= h >> 33; h = h.wrapping_mul(0xff51_afd7_ed55_8ccd); h ^ (h >> 33)
    }
    #[inline(always)] fn place_slot(index: &mut [u64], sh: u64, cid: u32) {
        let mask = index.len() - 1; let mut i = (sh as usize) & mask;
        while index[i] != 0 { i = (i + 1) & mask; }
        index[i] = (sh & 0xFFFF_FFFF_0000_0000) | u64::from(cid + 1);
    }
    fn parse_dom<'a>(src: &'a [u8], opts: &TomlParseOptions) -> Result<DomArena<'a>, EE> {
        if src.len() > u32::MAX as usize { return Err(EE::Limit(CstLimitError::SourceTooLarge)); }
        let mut p = DirectTomlParser { src, pos: 0, spec: opts.spec, arena: DomArena::new(src, opts.limits), cur_table: 0, cur_depth: 0, hdr_cache: None, key_path: Vec::with_capacity(4), stack: Vec::with_capacity(8), seal_scratch: Vec::new() };
        p.parse_document()?; Ok(p.arena)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct DomNode {
    pub(crate) val: u64,
    pub(crate) key_lo: u32,
    pub(crate) key_len: u32,
    pub(crate) parent: u32,
    pub(crate) first: u32,
    pub(crate) last: u32,
    pub(crate) next: u32,
    pub(crate) kind: u8,
    pub(crate) flags: u8,
    pub(crate) count: u8,
    _pad: u8,
}

#[derive(Clone, Copy)]
pub(crate) struct KeyRef {
    lo: u32,
    len: u32,
    owned: bool,
    ascii: bool,
    bloom: u64,
}

#[derive(Clone, Copy)]
struct ValFrame {
    node: u32,
    is_array: bool,
    expect_comma: bool,
    depth: usize,
}

pub(crate) struct DomArena<'a> {
    src: &'a [u8],
    pub(crate) nodes: Vec<DomNode>,
    pub(crate) str_buf: Vec<u8>,
    index: Vec<u64>,
    indexed: usize,
    pub(crate) limits: TomlLimits,
}

impl<'a> DomArena<'a> {
    fns! {
        pub(crate) fn new(src: &'a [u8], limits: TomlLimits) -> Self {
            let mut cap = (src.len() / 24).clamp(16, 1 << 20);
            if limits.max_nodes > 0 { cap = cap.min(limits.max_nodes.saturating_add(1)); }
            let mut nodes = Vec::with_capacity(cap);
            nodes.push(dom_node(NIL, 0, 0, K_TABLE, MODE_HEADER));
            Self { src, nodes, str_buf: Vec::new(), index: Vec::new(), indexed: 0, limits }
        }
        #[inline(always)] pub(crate) fn check_depth(&self, d: usize) -> Result<(), EE> { (d <= self.limits.max_depth).then_some(()).ok_or(EE::Limit(CstLimitError::NodeLimitExceeded)) }
        #[inline(always)] fn slice(&self, lo: u32, len: u32, owned: bool) -> &[u8] { let (s, e) = (lo as usize, lo as usize + len as usize); if owned { &self.str_buf[s..e] } else { &self.src[s..e] } }
        #[inline(always)] pub(crate) fn key_bytes(&self, nid: u32) -> &[u8] { let n = &self.nodes[nid as usize]; self.slice(n.key_lo, n.key_len, (n.flags & F_KEY_OWNED) != 0) }
        pub(crate) fn push_owned_key(&mut self, bytes: &[u8]) -> Result<KeyRef, EE> {
            let lo = self.str_buf.len();
            if lo.saturating_add(bytes.len()) > u32::MAX as usize { return Err(EE::Limit(CstLimitError::SourceTooLarge)); }
            self.str_buf.extend_from_slice(bytes);
            Ok(KeyRef { lo: lo as u32, len: bytes.len() as u32, owned: true, ascii: bytes.is_ascii(), bloom: bloom_mask_bytes(bytes) })
        }
        #[inline] fn insert_index(&mut self, parent: u32, cid: u32, kh: u64) {
            if (self.indexed + 1) * 10 >= self.index.len() * 7 {
                let new_len = if self.index.is_empty() {
                    (self.src.len() / 64).next_power_of_two().clamp(64, 1 << 18)
                } else {
                    self.index.len() * 2
                };
                let old = core::mem::replace(&mut self.index, alloc::vec![0u64; new_len]);
                for slot in old.into_iter().filter(|&s| s != 0) {
                    let id = (slot as u32) - 1;
                    let sh = slot_hash(self.nodes[id as usize].parent, hash_key(self.key_bytes(id)));
                    place_slot(&mut self.index, sh, id);
                }
            }
            place_slot(&mut self.index, slot_hash(parent, kh), cid);
            self.indexed += 1;
        }
        pub(crate) fn seal_table(&mut self, root_tbl: u32, scratch: &mut Vec<u32>) {
            scratch.push(root_tbl);
            while let Some(tid) = scratch.pop() {
                let n = &mut self.nodes[tid as usize];
                n.flags = (n.flags & !MODE_MASK) | MODE_SEALED;
                let mut ch = n.first;
                while ch != NIL {
                    let c = self.nodes[ch as usize];
                    if c.kind == K_TABLE && (c.flags & MODE_MASK) != MODE_SEALED { scratch.push(ch); }
                    ch = c.next;
                }
            }
        }
        #[inline] fn find_child_with_hash(&self, parent: u32, key: KeyRef) -> (Option<u32>, u64) {
            let (p, kb) = (&self.nodes[parent as usize], self.slice(key.lo, key.len, key.owned));
            if p.count <= INDEXED_AFTER {
                if (p.val & key.bloom) != key.bloom { return (None, 0); }
                let mut c = p.first;
                while c != NIL { if self.key_bytes(c) == kb { return (Some(c), 0); } c = self.nodes[c as usize].next; }
                return (None, 0);
            }
            let kh = hash_key(kb);
            let sh = slot_hash(parent, kh);
            let (hi, mask, mut i) = (sh & 0xFFFF_FFFF_0000_0000, self.index.len() - 1, (sh as usize) & (self.index.len() - 1));
            loop {
                let slot = self.index[i];
                if slot == 0 { return (None, kh); }
                if (slot & 0xFFFF_FFFF_0000_0000) == hi {
                    let cid = (slot as u32) - 1;
                    if self.nodes[cid as usize].parent == parent && self.key_bytes(cid) == kb { return (Some(cid), kh); }
                }
                i = (i + 1) & mask;
            }
        }
        pub(crate) fn resolve_dotted(&mut self, table: u32, path: &[KeyRef], base_d: usize) -> Result<(u32, usize), EE> {
            let (&leaf, parents) = path.split_last().ok_or(EE::SyntaxError)?;
            let depth = base_d + path.len();
            self.check_depth(depth)?;
            let mut cur = table;
            for &seg in parents {
                let (found, kh) = self.find_child_with_hash(cur, seg);
                cur = match found {
                    Some(cid) => { let n = self.nodes[cid as usize]; if n.kind != K_TABLE || (n.flags & MODE_MASK) != MODE_DOTTED { return Err(EE::SyntaxError); } cid }
                    None => self.alloc_node_hashed(cur, Some(seg), kh, K_TABLE, MODE_DOTTED)?,
                };
            }
            let (found, kh) = self.find_child_with_hash(cur, leaf);
            if found.is_some() { return Err(EE::SyntaxError); }
            Ok((self.alloc_node_hashed(cur, Some(leaf), kh, K_FALSE, 0)?, depth))
        }
    }

    #[inline]
    pub(crate) fn alloc_node(
        &mut self,
        parent: u32,
        key: Option<KeyRef>,
        kind: u8,
        flags: u8,
    ) -> Result<u32, EE> {
        self.alloc_node_hashed(parent, key, 0, kind, flags)
    }

    #[inline]
    fn alloc_node_hashed(
        &mut self,
        parent: u32,
        key: Option<KeyRef>,
        known_hash: u64,
        kind: u8,
        flags: u8,
    ) -> Result<u32, EE> {
        let id = self.nodes.len();
        if (self.limits.max_nodes > 0 && id >= self.limits.max_nodes) || id >= NIL as usize {
            return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
        }
        let (klo, klen, kf) = key.map_or((0, 0, 0), |k| {
            (
                k.lo,
                k.len,
                (u8::from(k.owned) * F_KEY_OWNED) | (u8::from(k.ascii) * F_KEY_ASCII),
            )
        });
        let id = id as u32;
        self.nodes
            .push(dom_node(parent, klo, klen, kind, flags | kf));
        let p = &mut self.nodes[parent as usize];
        let prev = p.last;
        p.last = id;
        let cnt = p.count;
        if prev == NIL {
            p.first = id;
        } else {
            self.nodes[prev as usize].next = id;
        }
        if let Some(k) = key {
            if cnt < INDEXED_AFTER {
                let p = &mut self.nodes[parent as usize];
                p.count = cnt + 1;
                p.val |= k.bloom;
            } else if cnt == INDEXED_AFTER {
                self.nodes[parent as usize].count = INDEXED_AFTER + 1;
                let mut c = self.nodes[parent as usize].first;
                while c != NIL {
                    let kh = hash_key(self.key_bytes(c));
                    self.insert_index(parent, c, kh);
                    c = self.nodes[c as usize].next;
                }
            } else {
                let kh = if known_hash != 0 {
                    known_hash
                } else {
                    hash_key(self.key_bytes(id))
                };
                self.insert_index(parent, id, kh);
            }
        }
        Ok(id)
    }

    #[inline]
    fn open_table_child(&mut self, parent: u32, leaf: KeyRef, depth: usize) -> Result<u32, EE> {
        self.check_depth(depth)?;
        let (found, kh) = self.find_child_with_hash(parent, leaf);
        if let Some(cid) = found {
            let n = &mut self.nodes[cid as usize];
            if n.kind != K_TABLE || (n.flags & MODE_MASK) != MODE_IMPLICIT {
                return Err(EE::SyntaxError);
            }
            n.flags = (n.flags & !MODE_MASK) | MODE_HEADER;
            return Ok(cid);
        }
        self.alloc_node_hashed(parent, Some(leaf), kh, K_TABLE, MODE_HEADER)
    }

    fn open_header_with_parent(
        &mut self,
        path: &[KeyRef],
        is_arr: bool,
    ) -> Result<(u32, Option<u32>), EE> {
        let (&last, parents) = path.split_last().ok_or(EE::SyntaxError)?;
        self.check_depth(path.len())?;
        let (mut cur, mut all_tables) = (0u32, true);
        for &seg in parents {
            let (found, kh) = self.find_child_with_hash(cur, seg);
            cur = match found {
                Some(cid) => match self.nodes[cid as usize] {
                    n if n.kind == K_TABLE && (n.flags & MODE_MASK) != MODE_SEALED => cid,
                    n if n.kind == K_AOT && n.last != NIL => {
                        all_tables = false;
                        n.last
                    }
                    _ => return Err(EE::SyntaxError),
                },
                None => self.alloc_node_hashed(cur, Some(seg), kh, K_TABLE, MODE_IMPLICIT)?,
            };
        }
        if is_arr {
            let (found, kh) = self.find_child_with_hash(cur, last);
            let aot = match found {
                Some(cid) if self.nodes[cid as usize].kind == K_AOT => cid,
                Some(_) => return Err(EE::SyntaxError),
                None => self.alloc_node_hashed(cur, Some(last), kh, K_AOT, 0)?,
            };
            return Ok((self.alloc_node(aot, None, K_TABLE, MODE_HEADER)?, None));
        }
        let cache_parent = (all_tables && !parents.is_empty()).then_some(cur);
        Ok((self.open_table_child(cur, last, path.len())?, cache_parent))
    }

    pub(crate) fn open_header(&mut self, path: &[KeyRef], is_arr: bool) -> Result<u32, EE> {
        self.open_header_with_parent(path, is_arr).map(|(id, _)| id)
    }
}

struct DirectTomlParser<'a> {
    src: &'a [u8],
    pos: usize,
    spec: TomlSpec,
    arena: DomArena<'a>,
    cur_table: u32,
    cur_depth: usize,
    hdr_cache: Option<(usize, usize, usize, u32)>,
    key_path: Vec<KeyRef>,
    stack: Vec<ValFrame>,
    seal_scratch: Vec<u32>,
}

impl<'a> DirectTomlParser<'a> {
    fns! {
        #[inline(always)] fn skip_hws(&mut self) { while self.pos < self.src.len() && matches!(self.src[self.pos], b' ' | b'\t') { self.pos += 1; } }
        #[cold] fn skip_comment(&mut self) -> Result<(), EE> {
            let (s, mut i) = (self.src, self.pos + 1);
            while i < s.len() {
                match s[i] {
                    b'\n' => break,
                    b'\r' if s.get(i + 1) == Some(&b'\n') => break,
                    b if b >= 0x80 => i += next_utf8_char(s, i).ok_or(EE::SyntaxError)?.len_utf8(),
                    b if (b >= 0x20 && b != 0x7F) || b == b'\t' => i += 1,
                    _ => return Err(EE::SyntaxError),
                }
            }
            self.pos = i; Ok(())
        }
        #[inline] fn eat_eol(&mut self) -> Result<bool, EE> {
            match self.src.get(self.pos) {
                Some(&b'\n') => { self.pos += 1; Ok(true) }
                Some(&b'\r') if self.src.get(self.pos + 1) == Some(&b'\n') => { self.pos += 2; Ok(true) }
                Some(&b'\r') => Err(EE::SyntaxError),
                _ => Ok(false),
            }
        }
        #[inline] fn skip_ws(&mut self, allow_nl: bool) -> Result<(), EE> {
            loop {
                self.skip_hws();
                if !allow_nl || self.pos >= self.src.len() { return Ok(()); }
                if self.src[self.pos] == b'#' { self.skip_comment()?; } else if !self.eat_eol()? { return Ok(()); }
            }
        }
        #[inline] fn expect_eol(&mut self) -> Result<(), EE> {
            if self.src.get(self.pos) == Some(&b'\n') {
                self.pos += 1;
                return Ok(());
            }
            self.skip_hws();
            if self.src.get(self.pos) == Some(&b'#') { self.skip_comment()?; }
            (self.pos >= self.src.len() || self.eat_eol()?).then_some(()).ok_or(EE::SyntaxError)
        }
        fn scan_rest_key_path(&mut self, first: KeyRef) -> Result<usize, EE> {
            self.key_path.clear(); self.key_path.push(first); self.skip_hws();
            let mut last_dot_end = 0usize;
            while self.src.get(self.pos) == Some(&b'.') { self.pos += 1; self.skip_hws(); last_dot_end = self.pos; let k = self.scan_key_seg()?; self.key_path.push(k); self.skip_hws(); }
            Ok(last_dot_end)
        }
        #[cold] fn decode_to_buf(&mut self, start: usize, end: usize) -> Result<(u8, u64, u8), EE> {
            let dec = decode_toml_string(&self.src[start..end], self.spec)?;
            let (bytes, lo) = (dec.as_bytes(), self.arena.str_buf.len());
            if lo.saturating_add(bytes.len()) > u32::MAX as usize { return Err(EE::Limit(CstLimitError::SourceTooLarge)); }
            self.arena.str_buf.extend_from_slice(bytes);
            Ok((K_STR_OWN, pack_span(lo, bytes.len()), u8::from(bytes.is_ascii()) * F_VAL_ASCII))
        }
        #[cold] fn scan_single_line_slow(&mut self, start: usize, cs: usize, mut i: usize, lit: bool, q: u8, mask: u8) -> Result<(u8, u64, u8), EE> {
            let (s, mut ascii) = (self.src, true);
            while i < s.len() {
                match s[i] {
                    b if b == q => { self.pos = i + 1; return Ok((K_STR_SRC, pack_span(cs, i - cs), u8::from(ascii) * F_VAL_ASCII)); }
                    b'\\' if !lit => { let end = scan_toml_string(s, start, false, false, self.spec)?; self.pos = end; return self.decode_to_buf(start, end); }
                    b if b >= 0x80 => { ascii = false; i += next_utf8_char(s, i).ok_or(EE::SyntaxError)?.len_utf8(); }
                    b if (BYTE_CLS[b as usize] & mask) != 0 => i += 1,
                    _ => return Err(EE::SyntaxError),
                }
            }
            Err(EE::SyntaxError)
        }
        fn scan_number_slow(&mut self, slot: u32, start: usize) -> Result<(), EE> {
            let (s, mut e) = (self.src, start);
            while e < s.len() && (BYTE_CLS[s[e] as usize] & C_TERM) == 0 { e += 1; }
            let n = &mut self.arena.nodes[slot as usize];
            match parse_toml_number(&s[start..e])? {
                TomlNumber::Int(v, _) => (n.kind, n.val) = (K_INT, v as u64),
                TomlNumber::Float(f) => (n.kind, n.val) = (K_FLOAT, f.to_bits()),
            }
            self.pos = e; Ok(())
        }
        #[cold] fn scan_datetime_into(&mut self, slot: u32, start: usize) -> Result<(), EE> {
            let (end, dt) = scan_toml_datetime(self.src, start, self.spec)?;
            self.pos = end;
            let n = &mut self.arena.nodes[slot as usize];
            match dt.kind {
                TomlDateTimeKind::LocalDate => (n.kind, n.val) = (K_DATE, i64::from(dt.days) as u64),
                TomlDateTimeKind::OffsetDateTime | TomlDateTimeKind::LocalDateTime => { (n.kind, n.val, n.first) = (K_TS, dt.ticks as u64, (u32::from(dt.unit) << 16) | u32::from(dt.tz_id)); }
                TomlDateTimeKind::LocalTime => { (n.kind, n.val) = (K_STR_SRC, pack_span(start, end - start)); n.flags |= F_VAL_ASCII; }
            }
            Ok(())
        }
        #[inline] fn scan_key_seg(&mut self) -> Result<KeyRef, EE> {
            let (s, start) = (self.src, self.pos);
            let b = *s.get(start).ok_or(EE::SyntaxError)?;
            if (BYTE_CLS[b as usize] & C_BARE) != 0 {
                let mut i = start + 1;
                while i < s.len() && (BYTE_CLS[s[i] as usize] & C_BARE) != 0 { i += 1; }
                self.pos = i;
                return Ok(KeyRef { lo: start as u32, len: (i - start) as u32, owned: false, ascii: true, bloom: bloom_mask_bytes(&s[start..i]) });
            }
            if b == b'"' || b == b'\'' {
                let lit = b == b'\'';
                if s.get(start..start + 3) == Some(if lit { b"'''" } else { b"\"\"\"" }) { return Err(EE::SyntaxError); }
                let (kind, val, fl) = self.scan_single_line_string(start, lit)?;
                let (lo, len, owned) = (val as u32, (val >> 32) as u32, kind == K_STR_OWN);
                return Ok(KeyRef { lo, len, owned, ascii: (fl & F_VAL_ASCII) != 0, bloom: bloom_mask_bytes(self.arena.slice(lo, len, owned)) });
            }
            Err(EE::SyntaxError)
        }
        #[inline] fn parse_entry_head(&mut self, table: u32, base_d: usize) -> Result<(u32, usize), EE> {
            let first = self.scan_key_seg()?;
            self.skip_hws();
            if self.src.get(self.pos) == Some(&b'=') {
                self.pos += 1; self.skip_hws();
                let depth = base_d + 1;
                self.arena.check_depth(depth)?;
                let (found, kh) = self.arena.find_child_with_hash(table, first);
                if found.is_some() { return Err(EE::SyntaxError); }
                return Ok((self.arena.alloc_node_hashed(table, Some(first), kh, K_FALSE, 0)?, depth));
            }
            let _ = self.scan_rest_key_path(first)?;
            if self.src.get(self.pos) != Some(&b'=') { return Err(EE::SyntaxError); }
            self.pos += 1; self.skip_hws();
            self.arena.resolve_dotted(table, &self.key_path, base_d)
        }
        #[inline] fn scan_single_line_string(&mut self, start: usize, lit: bool) -> Result<(u8, u64, u8), EE> {
            let (s, cs, q, mask) = (self.src, start + 1, if lit { b'\'' } else { b'"' }, if lit { C_LIT } else { C_BASIC });
            let mut i = cs;
            if !lit && let Some(head) = s.get(cs..cs + 16) {
                let bad0 = swar_basic_bad(u64::from_le_bytes(head[..8].try_into().unwrap()));
                if bad0 != 0 {
                    i = cs + (bad0.trailing_zeros() >> 3) as usize;
                    if s[i] == b'"' { self.pos = i + 1; return Ok((K_STR_SRC, pack_span(cs, i - cs), F_VAL_ASCII)); }
                    return self.scan_single_line_slow(start, cs, i, false, b'"', C_BASIC);
                }
                let bad1 = swar_basic_bad(u64::from_le_bytes(head[8..16].try_into().unwrap()));
                if bad1 != 0 {
                    i = cs + 8 + (bad1.trailing_zeros() >> 3) as usize;
                    if s[i] == b'"' { self.pos = i + 1; return Ok((K_STR_SRC, pack_span(cs, i - cs), F_VAL_ASCII)); }
                    return self.scan_single_line_slow(start, cs, i, false, b'"', C_BASIC);
                }
                i = cs + 16 + crate::kern::write::find_json_escape_ascii(&s[cs + 16..], b'"');
                if i < s.len() && s[i] == b'"' { self.pos = i + 1; return Ok((K_STR_SRC, pack_span(cs, i - cs), F_VAL_ASCII)); }
                return self.scan_single_line_slow(start, cs, i, false, b'"', C_BASIC);
            }
            while i < s.len() && (BYTE_CLS[s[i] as usize] & mask) != 0 { i += 1; }
            if i < s.len() && s[i] == q { self.pos = i + 1; return Ok((K_STR_SRC, pack_span(cs, i - cs), F_VAL_ASCII)); }
            self.scan_single_line_slow(start, cs, i, lit, q, mask)
        }
    }

    fn parse_document(&mut self) -> Result<(), EE> {
        loop {
            if self.pos < self.src.len()
                && matches!(self.src[self.pos], b' ' | b'\t' | b'\n' | b'\r' | b'#')
            {
                self.skip_ws(true)?;
            }
            if self.pos >= self.src.len() {
                return Ok(());
            }
            if self.src[self.pos] == b'[' {
                let is_arr = self.src.get(self.pos + 1) == Some(&b'[');
                self.pos += 1 + usize::from(is_arr);
                let hdr_start = self.pos;
                if !is_arr
                    && let Some((plo, plen, pdepth, pid)) = self.hdr_cache
                    && self.src.get(hdr_start..hdr_start + plen) == Some(&self.src[plo..plo + plen])
                {
                    let seg_start = hdr_start + plen;
                    if let Some(&b0) = self.src.get(seg_start)
                        && (BYTE_CLS[b0 as usize] & C_BARE) != 0
                    {
                        let mut seg_end = seg_start + 1;
                        while seg_end < self.src.len()
                            && (BYTE_CLS[self.src[seg_end] as usize] & C_BARE) != 0
                        {
                            seg_end += 1;
                        }
                        if self.src.get(seg_end) == Some(&b']') {
                            self.pos = seg_end + 1;
                            self.expect_eol()?;
                            let leaf = KeyRef {
                                lo: seg_start as u32,
                                len: (seg_end - seg_start) as u32,
                                owned: false,
                                ascii: true,
                                bloom: bloom_mask_bytes(&self.src[seg_start..seg_end]),
                            };
                            self.cur_table = self.arena.open_table_child(pid, leaf, pdepth + 1)?;
                            self.cur_depth = pdepth + 1;
                            continue;
                        }
                    }
                }
                self.skip_hws();
                let first = self.scan_key_seg()?;
                let last_dot_end = self.scan_rest_key_path(first)?;
                let want: &[u8] = if is_arr { b"]]" } else { b"]" };
                if self.src.get(self.pos..self.pos + want.len()) != Some(want) {
                    return Err(EE::SyntaxError);
                }
                self.pos += want.len();
                self.expect_eol()?;
                let (tbl, cache_parent) =
                    self.arena.open_header_with_parent(&self.key_path, is_arr)?;
                self.cur_table = tbl;
                self.cur_depth = self.key_path.len();
                if let Some(pid) = cache_parent
                    && last_dot_end > hdr_start
                {
                    self.hdr_cache = Some((
                        hdr_start,
                        last_dot_end - hdr_start,
                        self.key_path.len() - 1,
                        pid,
                    ));
                }
            } else {
                let (slot, depth) = self.parse_entry_head(self.cur_table, self.cur_depth)?;
                let b = *self.src.get(self.pos).ok_or(EE::SyntaxError)?;
                if b != b'[' && b != b'{' {
                    self.scan_scalar_into(slot)?;
                    self.expect_eol()?;
                } else {
                    self.parse_container_value(slot, depth)?;
                }
            }
        }
    }

    fn parse_container_value(&mut self, mut slot: u32, mut depth: usize) -> Result<(), EE> {
        self.stack.clear();
        loop {
            let b = *self.src.get(self.pos).ok_or(EE::SyntaxError)?;
            if b == b'[' || b == b'{' {
                let is_array = b == b'[';
                self.arena.check_depth(depth.max(self.stack.len() + 1))?;
                self.pos += 1;
                let n = &mut self.arena.nodes[slot as usize];
                n.kind = if is_array { K_ARRAY } else { K_TABLE };
                if !is_array {
                    n.flags = (n.flags & !MODE_MASK) | MODE_HEADER;
                }
                self.stack.push(ValFrame {
                    node: slot,
                    is_array,
                    expect_comma: false,
                    depth,
                });
            } else {
                self.arena.check_depth(depth)?;
                self.scan_scalar_into(slot)?;
                self.stack.last_mut().unwrap().expect_comma = true;
            }
            loop {
                let Some(&top) = self.stack.last() else {
                    return self.expect_eol();
                };
                let allow_nl = top.is_array || self.spec.is_v11();
                let close_ch = if top.is_array { b']' } else { b'}' };
                self.skip_ws(allow_nl)?;
                let mut c = *self.src.get(self.pos).ok_or(EE::SyntaxError)?;
                if top.expect_comma {
                    if c == b',' {
                        self.pos += 1;
                        self.skip_ws(allow_nl)?;
                        c = *self.src.get(self.pos).ok_or(EE::SyntaxError)?;
                        if c == b',' || (c == close_ch && !top.is_array && !self.spec.is_v11()) {
                            return Err(EE::SyntaxError);
                        }
                    } else if c != close_ch {
                        return Err(EE::SyntaxError);
                    }
                } else if c == b',' {
                    return Err(EE::SyntaxError);
                }
                if c == close_ch {
                    self.pos += 1;
                    if !top.is_array {
                        self.arena.seal_table(top.node, &mut self.seal_scratch);
                    }
                    self.stack.pop();
                    if let Some(p) = self.stack.last_mut() {
                        p.expect_comma = true;
                    }
                    continue;
                }
                (slot, depth) = if top.is_array {
                    (
                        self.arena.alloc_node(top.node, None, K_FALSE, 0)?,
                        top.depth + 1,
                    )
                } else {
                    self.parse_entry_head(top.node, top.depth)?
                };
                break;
            }
        }
    }

    #[inline]
    fn scan_scalar_into(&mut self, slot: u32) -> Result<(), EE> {
        let (s, start) = (self.src, self.pos);
        let b = *s.get(start).ok_or(EE::SyntaxError)?;
        match b {
            b'"' | b'\'' => {
                let lit = b == b'\'';
                let tri: &[u8] = if lit { b"'''" } else { b"\"\"\"" };
                let (kind, val, fl) = if s.get(start..start + 3) == Some(tri) {
                    let end = scan_toml_string(s, start, lit, true, self.spec)?;
                    self.pos = end;
                    self.decode_to_buf(start, end)?
                } else {
                    self.scan_single_line_string(start, lit)?
                };
                if self.pos < s.len() && (BYTE_CLS[s[self.pos] as usize] & C_TERM) == 0 {
                    return Err(EE::SyntaxError);
                }
                let n = &mut self.arena.nodes[slot as usize];
                (n.kind, n.val) = (kind, val);
                n.flags |= fl;
                Ok(())
            }
            b't' | b'f' => {
                let w: &[u8] = if b == b't' { b"true" } else { b"false" };
                let end = start + w.len();
                if s.get(start..end) != Some(w)
                    || (end < s.len() && (BYTE_CLS[s[end] as usize] & C_TERM) == 0)
                {
                    return Err(EE::SyntaxError);
                }
                self.pos = end;
                self.arena.nodes[slot as usize].kind = if b == b't' { K_TRUE } else { K_FALSE };
                Ok(())
            }
            b'0'..=b'9' => {
                let (mut i, mut acc) = (start + 1, u64::from(b - b'0'));
                if b > b'0' {
                    while i < s.len() && s[i].is_ascii_digit() && i - start < 18 {
                        acc = acc * 10 + u64::from(s[i] - b'0');
                        i += 1;
                    }
                }
                if i >= s.len() || (BYTE_CLS[s[i] as usize] & C_TERM) != 0 {
                    self.pos = i;
                    let n = &mut self.arena.nodes[slot as usize];
                    (n.kind, n.val) = (K_INT, acc);
                    return Ok(());
                }
                if s[i] == b'.' && i - start <= 15 {
                    let (mut j, mut digits, mut mant) = (i + 1, i - start, acc);
                    while j < s.len() && s[j].is_ascii_digit() && digits < 15 {
                        mant = mant * 10 + u64::from(s[j] - b'0');
                        j += 1;
                        digits += 1;
                    }
                    let frac = j - (i + 1);
                    if frac > 0 && (j >= s.len() || (BYTE_CLS[s[j] as usize] & C_TERM) != 0) {
                        const POW10: [f64; 16] = [
                            1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12,
                            1e13, 1e14, 1e15,
                        ];
                        self.pos = j;
                        let n = &mut self.arena.nodes[slot as usize];
                        (n.kind, n.val) = (K_FLOAT, ((mant as f64) / POW10[frac]).to_bits());
                        return Ok(());
                    }
                }
                if looks_like_datetime(s, start) {
                    return self.scan_datetime_into(slot, start);
                }
                self.scan_number_slow(slot, start)
            }
            b'+' | b'-' | b'i' | b'n' => self.scan_number_slow(slot, start),
            _ => Err(EE::SyntaxError),
        }
    }
}

fn emit_tape<'a>(src: &'a [u8], arena: &DomArena<'a>) -> Result<TreeTape<'a>, EE> {
    let (nodes, sb) = (&arena.nodes, &arena.str_buf);
    let mut sink = TapeSink::with_capacity(src, nodes.len().saturating_mul(2));
    let mut r = sink.init_regs();
    macro_rules! step {
        ($e:expr) => {{
            let (nr, a) = $e;
            r = nr;
            if a == SinkAction::Abort {
                return Err(EE::InvalidResult);
            }
        }};
    }
    step!(sink.on_open(r, 0, NK::Object, NR::Value));
    let mut st: Vec<(bool, u32)> = Vec::with_capacity(16);
    st.push((true, nodes[0].first));
    while let Some(&mut (is_tbl, ref mut next)) = st.last_mut() {
        let cur = *next;
        if cur == NIL {
            let nk = if is_tbl { NK::Object } else { NK::Array };
            st.pop();
            step!(sink.on_close(r, 0, nk));
            continue;
        }
        let n = &nodes[cur as usize];
        *next = n.next;
        if is_tbl {
            let (kf, lo, len) = (ascii_fl((n.flags & F_KEY_ASCII) != 0), n.key_lo, n.key_len);
            if (n.flags & F_KEY_OWNED) == 0 {
                step!(sink.on_scalar(r, u64::from(lo), len, NK::String, NR::Key, kf));
            } else {
                let ks = &sb[lo as usize..lo as usize + len as usize];
                step!(sink.on_scalar_bytes(r, ks, NK::String, NR::Key, kf));
            }
        }
        let vf = ascii_fl((n.flags & F_VAL_ASCII) != 0);
        match n.kind {
            K_TABLE => {
                step!(sink.on_open(r, 0, NK::Object, NR::Value));
                st.push((true, n.first));
            }
            K_ARRAY | K_AOT => {
                step!(sink.on_open(r, 0, NK::Array, NR::Value));
                st.push((false, n.first));
            }
            K_TRUE => step!(sink.on_scalar(r, 0, 0, NK::True, NR::Value, 0)),
            K_FALSE => step!(sink.on_scalar(r, 0, 0, NK::False, NR::Value, 0)),
            K_INT => step!(sink.on_typed_scalar(r, n.val, 0, NK::Int, NR::Value, 0)),
            K_FLOAT => step!(sink.on_typed_scalar(r, n.val, 0, NK::Float, NR::Value, 0)),
            K_STR_SRC => {
                let (lo, len) = (n.val & 0xFFFF_FFFF, (n.val >> 32) as u32);
                step!(sink.on_scalar(r, lo, len, NK::String, NR::Value, vf));
            }
            K_STR_OWN => {
                let (lo, len) = ((n.val & 0xFFFF_FFFF) as usize, (n.val >> 32) as usize);
                step!(sink.on_scalar_bytes(r, &sb[lo..lo + len], NK::String, NR::Value, vf));
            }
            K_DATE => step!(sink.on_typed_scalar(r, n.val, 0, NK::Date32, NR::Value, 0)),
            K_TS => step!(sink.on_typed_scalar(r, n.val, n.first, NK::Timestamp64, NR::Value, 0)),
            _ => return Err(EE::InvalidResult),
        }
    }
    sink.finish_regs(r);
    sink.finish(src.len() as u64).map_err(|_| EE::InvalidResult)
}
