//! Pointer-free `u32`-indexed doubly-linked staging arena and single-pass iterative
//! `TreeTape` + `TreeFacts` preorder finalizer (`no_std + alloc`, zero `unsafe`).

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use super::HtmlError;
use super::atoms::{AttrNs, MATHML_NS_URI, Namespace, SVG_NS_URI, TagAtom, XLINK_NS_URI};
use super::tokenizer::is_html_ws;
use crate::model::facts::{
    FactKind, FactSpan, NamespaceId, NsBinding, NsScope, PrefixId, TreeFacts,
};
use crate::model::{
    DemandSink as _, NodeKind, NodeRole, ParseErrorKind, SinkAction, TapeSink, TreeTape,
    hash_name16, node_flags, node_ns, pack_span_meta,
};

pub(crate) const NONE: u32 = u32::MAX;
const NAME_INDEX_LINEAR: usize = 16;
const NAME_INDEX_MAX_PROBE: usize = 64;

/// Open-addressed hash index for O(1) amortized attribute-name deduplication and lookup above
/// `NAME_INDEX_LINEAR` entries, with automatic `BTreeMap` fallback if probe chains exceed
/// `NAME_INDEX_MAX_PROBE` to prevent hash-flooding DoS (`no_std + alloc`, zero `unsafe`).
#[inline]
fn reserve<T>(v: &mut Vec<T>, n: usize) -> Result<(), HtmlError> {
    v.try_reserve(n).map_err(|_| HtmlError::OutOfMemory)
}

#[derive(Default)]
pub(crate) struct NameIndex {
    slots: Vec<u32>,
    fallback: Option<BTreeMap<Box<[u8]>, u32>>,
    count: usize,
}

impl NameIndex {
    #[inline]
    pub(crate) const fn with_initial_count(count: usize) -> Self {
        Self {
            slots: Vec::new(),
            fallback: None,
            count,
        }
    }

    #[inline]
    fn hash_ci(bytes: &[u8]) -> u64 {
        let mut h =
            0x243f_6a88_85a3_08d3u64 ^ (bytes.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for &b in bytes {
            h ^= u64::from(b.to_ascii_lowercase());
            h = h.rotate_left(13).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        }
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^ (h >> 31)
    }

    fn lower_box(bytes: &[u8]) -> Result<Box<[u8]>, HtmlError> {
        let mut v = Vec::new();
        reserve(&mut v, bytes.len())?;
        v.extend(bytes.iter().map(u8::to_ascii_lowercase));
        Ok(v.into_boxed_slice())
    }

    #[inline]
    fn probe<'a>(&self, key: &[u8], get: &impl Fn(u32) -> &'a [u8]) -> (usize, Option<u32>, usize) {
        let mask = self.slots.len() - 1;
        let mut pos = (Self::hash_ci(key) as usize) & mask;
        let mut probes = 0usize;
        while self.slots[pos] != NONE {
            let s = self.slots[pos];
            if get(s).eq_ignore_ascii_case(key) {
                return (pos, Some(s), probes);
            }
            pos = (pos + 1) & mask;
            probes += 1;
        }
        (pos, None, probes)
    }

    #[cold]
    fn promote_to_fallback<'a>(&mut self, get: &impl Fn(u32) -> &'a [u8]) -> Result<(), HtmlError> {
        let mut map = BTreeMap::new();
        for i in 0..self.count as u32 {
            let key = Self::lower_box(get(i))?;
            map.entry(key).or_insert(i);
        }
        self.slots = Vec::new();
        self.fallback = Some(map);
        Ok(())
    }

    fn ensure_table<'a>(&mut self, get: &impl Fn(u32) -> &'a [u8]) -> Result<(), HtmlError> {
        if self.fallback.is_some() {
            return Ok(());
        }
        if !self.slots.is_empty() && (self.count + 1) * 2 <= self.slots.len() {
            return Ok(());
        }
        let min_cap = self
            .count
            .checked_add(1)
            .and_then(usize::checked_next_power_of_two)
            .and_then(|n| n.checked_mul(2))
            .ok_or(HtmlError::OutOfMemory)?
            .max(64);
        let new_cap = (self.slots.len().saturating_mul(2)).max(min_cap);
        let mut slots = Vec::new();
        reserve(&mut slots, new_cap)?;
        slots.resize(new_cap, NONE);
        let mask = new_cap - 1;
        for i in 0..self.count as u32 {
            let mut pos = (Self::hash_ci(get(i)) as usize) & mask;
            let mut probes = 0usize;
            while slots[pos] != NONE {
                pos = (pos + 1) & mask;
                probes += 1;
                if probes > NAME_INDEX_MAX_PROBE {
                    return self.promote_to_fallback(get);
                }
            }
            slots[pos] = i;
        }
        self.slots = slots;
        Ok(())
    }

    fn insert_fallback(&mut self, idx: u32, key: &[u8]) -> Result<bool, HtmlError> {
        let low = Self::lower_box(key)?;
        let map = self.fallback.as_mut().expect("fallback");
        if map.contains_key(low.as_ref()) {
            return Ok(false);
        }
        map.insert(low, idx);
        self.count += 1;
        Ok(true)
    }

    pub(crate) fn insert_if_absent<'a>(
        &mut self,
        idx: u32,
        key: &[u8],
        get: impl Fn(u32) -> &'a [u8],
    ) -> Result<bool, HtmlError> {
        if self.fallback.is_some() {
            return self.insert_fallback(idx, key);
        }
        if self.slots.is_empty() && self.count < NAME_INDEX_LINEAR {
            if (0..self.count as u32).any(|i| get(i).eq_ignore_ascii_case(key)) {
                return Ok(false);
            }
            self.count += 1;
            return Ok(true);
        }
        self.ensure_table(&get)?;
        if self.fallback.is_some() {
            return self.insert_fallback(idx, key);
        }
        let (pos, found, probes) = self.probe(key, &get);
        if found.is_some() {
            return Ok(false);
        }
        if probes > NAME_INDEX_MAX_PROBE {
            self.promote_to_fallback(&get)?;
            return self.insert_fallback(idx, key);
        }
        self.slots[pos] = idx;
        self.count += 1;
        Ok(true)
    }

    pub(crate) fn find<'a>(&self, key: &[u8], get: impl Fn(u32) -> &'a [u8]) -> Option<u32> {
        if let Some(map) = &self.fallback {
            if key.len() <= 64 {
                let mut stack = [0u8; 64];
                for (dst, &b) in stack.iter_mut().zip(key.iter()) {
                    *dst = b.to_ascii_lowercase();
                }
                return map.get(&stack[..key.len()]).copied();
            }
            let low: Vec<u8> = key.iter().map(u8::to_ascii_lowercase).collect();
            return map.get(low.as_slice()).copied();
        }
        if self.slots.is_empty() {
            return (0..self.count as u32).find(|&i| get(i).eq_ignore_ascii_case(key));
        }
        self.probe(key, &get).1
    }
}

const SPAN_ARENA_BIT: u32 = 1 << 31;
const SPAN_NS_SHIFT: u32 = 29;
const SPAN_LEN_MASK: u32 = (1 << SPAN_NS_SHIFT) - 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct StrSpan {
    pub(crate) lo: u32,
    len_flag: u32,
}

impl StrSpan {
    #[inline(always)]
    pub(crate) const fn src(lo: usize, len: usize) -> Self {
        Self {
            lo: lo as u32,
            len_flag: (len as u32) & SPAN_LEN_MASK,
        }
    }
    #[inline(always)]
    pub(crate) const fn arena(lo: usize, len: usize) -> Self {
        Self {
            lo: lo as u32,
            len_flag: ((len as u32) & SPAN_LEN_MASK) | SPAN_ARENA_BIT,
        }
    }
    #[inline(always)]
    pub(crate) const fn with_ns(self, ns: AttrNs) -> Self {
        Self {
            lo: self.lo,
            len_flag: self.len_flag | ((ns as u8 as u32) << SPAN_NS_SHIFT),
        }
    }
    #[inline(always)]
    pub(crate) const fn ns(self) -> AttrNs {
        match (self.len_flag >> SPAN_NS_SHIFT) & 3 {
            1 => AttrNs::Xlink,
            2 => AttrNs::Xml,
            3 => AttrNs::Xmlns,
            _ => AttrNs::None,
        }
    }
    #[inline(always)]
    pub(crate) const fn len(self) -> u32 {
        self.len_flag & SPAN_LEN_MASK
    }
    #[inline(always)]
    pub(crate) const fn in_arena(self) -> bool {
        (self.len_flag & SPAN_ARENA_BIT) != 0
    }
    #[inline(always)]
    pub(crate) fn as_bytes<'a>(self, src: &'a [u8], arena: &'a [u8]) -> &'a [u8] {
        let s = self.lo as usize;
        if self.in_arena() { arena } else { src }
            .get(s..s + self.len() as usize)
            .unwrap_or(&[])
    }
}

/// 16-byte staged attribute (`name` packs `AttrNs` in bits 29..=30 of `len_flag`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct StagingAttr {
    pub(crate) name: StrSpan,
    pub(crate) value: StrSpan,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum StagingKind {
    Document,
    Doctype(StrSpan),
    Element {
        atom: TagAtom,
        ns: Namespace,
        name: StrSpan,
        attr_lo: u32,
        attr_len: u16,
    },
    Text(StrSpan),
    Comment(StrSpan),
    Pi(StrSpan, StrSpan),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct StagingNode {
    pub(crate) parent: u32,
    pub(crate) first_child: u32,
    pub(crate) last_child: u32,
    pub(crate) prev_sib: u32,
    pub(crate) next_sib: u32,
    pub(crate) kind: StagingKind,
}

impl StagingNode {
    #[inline]
    const fn new(kind: StagingKind) -> Self {
        Self {
            parent: NONE,
            first_child: NONE,
            last_child: NONE,
            prev_sib: NONE,
            next_sib: NONE,
            kind,
        }
    }
}

struct MergedAttrBag {
    extra: Vec<StagingAttr>,
    index: NameIndex,
}

const MIN_ARENA_BYTE_BUDGET: usize = 16 * 1024 * 1024;
const MAX_ARENA_BYTE_BUDGET: usize = 256 * 1024 * 1024;

pub(crate) struct StagingArena {
    pub(crate) nodes: Vec<StagingNode>,
    pub(crate) attrs: Vec<StagingAttr>,
    merged_attrs: Vec<(u32, MergedAttrBag)>,
    pub(crate) utf8: Vec<u8>,
    pub(crate) max_nodes: usize,
    pub(crate) projected_tape_nodes: usize,
    pub(crate) projected_arena_bytes: usize,
    pub(crate) max_arena_bytes: usize,
    pub(crate) any_attr_colon: bool,
}

impl StagingArena {
    pub(crate) fn new(src_len: usize, max_nodes: usize) -> Self {
        let cap = max_nodes.clamp(1, 524_288);
        let (mut nodes, mut attrs) = (Vec::new(), Vec::new());
        let _ = nodes.try_reserve((src_len / 24).clamp(16, 524_288).min(cap));
        let _ = attrs.try_reserve((src_len / 32).clamp(16, 524_288).min(cap));
        nodes.push(StagingNode::new(StagingKind::Document));
        let max_arena_bytes = src_len
            .saturating_mul(8)
            .clamp(MIN_ARENA_BYTE_BUDGET, MAX_ARENA_BYTE_BUDGET)
            .max(src_len.saturating_mul(2));
        Self {
            nodes,
            attrs,
            merged_attrs: Vec::new(),
            utf8: Vec::new(),
            max_nodes,
            projected_tape_nodes: 1,
            projected_arena_bytes: 0,
            max_arena_bytes,
            any_attr_colon: false,
        }
    }

    #[inline(always)]
    pub(crate) fn check_additional_tape_nodes(&self, delta: usize) -> Result<(), HtmlError> {
        let next = self
            .projected_tape_nodes
            .checked_add(delta)
            .ok_or(HtmlError::NodeLimitExceeded)?;
        if next > self.max_nodes || next >= (u32::MAX as usize) - 1 {
            return Err(HtmlError::NodeLimitExceeded);
        }
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn charge_tape_nodes(&mut self, delta: usize) -> Result<(), HtmlError> {
        let next = self
            .projected_tape_nodes
            .checked_add(delta)
            .ok_or(HtmlError::NodeLimitExceeded)?;
        if next > self.max_nodes || next >= (u32::MAX as usize) - 1 {
            return Err(HtmlError::NodeLimitExceeded);
        }
        self.projected_tape_nodes = next;
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn charge_arena_bytes(&mut self, delta: usize) -> Result<(), HtmlError> {
        let next = self
            .projected_arena_bytes
            .checked_add(delta)
            .ok_or(HtmlError::NodeLimitExceeded)?;
        if next > self.max_arena_bytes {
            return Err(HtmlError::NodeLimitExceeded);
        }
        self.projected_arena_bytes = next;
        Ok(())
    }

    #[inline]
    pub(crate) fn push_utf8(&mut self, bytes: &[u8]) -> Result<StrSpan, HtmlError> {
        let lo = self.utf8.len();
        if bytes.len() > (SPAN_LEN_MASK as usize)
            || lo
                .checked_add(bytes.len())
                .is_none_or(|e| e > u32::MAX as usize)
        {
            return Err(HtmlError::NodeLimitExceeded);
        }
        self.charge_arena_bytes(bytes.len())?;
        reserve(&mut self.utf8, bytes.len())?;
        self.utf8.extend_from_slice(bytes);
        Ok(StrSpan::arena(lo, bytes.len()))
    }

    #[inline(always)]
    pub(crate) fn alloc_node(&mut self, kind: StagingKind) -> Result<u32, HtmlError> {
        if self.nodes.len() >= self.max_nodes || self.nodes.len() >= (u32::MAX as usize) - 1 {
            return Err(HtmlError::NodeLimitExceeded);
        }
        let tape_delta = match kind {
            StagingKind::Document
            | StagingKind::Doctype(_)
            | StagingKind::Text(_)
            | StagingKind::Comment(_) => 1,
            StagingKind::Pi(..) => 2,
            StagingKind::Element { attr_len, .. } => 2 + 2 * usize::from(attr_len),
        };
        self.charge_tape_nodes(tape_delta)?;
        let id = self.nodes.len() as u32;
        if self.nodes.len() == self.nodes.capacity() {
            reserve(&mut self.nodes, 1)?;
        }
        self.nodes.push(StagingNode::new(kind));
        Ok(id)
    }

    #[inline(always)]
    pub(crate) fn append_child(&mut self, parent: u32, child: u32) {
        self.insert_before(parent, NONE, child);
    }

    #[inline(always)]
    pub(crate) fn insert_before(&mut self, parent: u32, before: u32, child: u32) {
        if self.nodes[child as usize].parent != NONE {
            self.remove_from_parent(child);
        }
        let prev = if before == NONE {
            self.nodes[parent as usize].last_child
        } else {
            self.nodes[before as usize].prev_sib
        };
        let cn = &mut self.nodes[child as usize];
        (cn.parent, cn.prev_sib, cn.next_sib) = (parent, prev, before);
        if prev == NONE {
            self.nodes[parent as usize].first_child = child;
        } else {
            self.nodes[prev as usize].next_sib = child;
        }
        if before == NONE {
            self.nodes[parent as usize].last_child = child;
        } else {
            self.nodes[before as usize].prev_sib = child;
        }
    }

    pub(crate) fn remove_from_parent(&mut self, child: u32) {
        let p = self.nodes[child as usize].parent;
        if p == NONE {
            return;
        }
        let (prev, next) = (
            self.nodes[child as usize].prev_sib,
            self.nodes[child as usize].next_sib,
        );
        if prev == NONE {
            self.nodes[p as usize].first_child = next;
        } else {
            self.nodes[prev as usize].next_sib = next;
        }
        if next == NONE {
            self.nodes[p as usize].last_child = prev;
        } else {
            self.nodes[next as usize].prev_sib = prev;
        }
        let cn = &mut self.nodes[child as usize];
        (cn.parent, cn.prev_sib, cn.next_sib) = (NONE, NONE, NONE);
    }

    pub(crate) fn reparent_children(&mut self, from: u32, to: u32) {
        let mut cur = self.nodes[from as usize].first_child;
        while cur != NONE {
            let next = self.nodes[cur as usize].next_sib;
            self.append_child(to, cur);
            cur = next;
        }
    }

    pub(crate) fn append_text(
        &mut self,
        parent: u32,
        before: u32,
        text: &[u8],
        src_span: Option<(usize, usize)>,
    ) -> Result<(), HtmlError> {
        if text.is_empty() {
            return Ok(());
        }
        let prev = if before == NONE {
            self.nodes[parent as usize].last_child
        } else {
            self.nodes[before as usize].prev_sib
        };
        if prev != NONE
            && let StagingKind::Text(span) = self.nodes[prev as usize].kind
            && span.in_arena()
            && (span.lo as usize + span.len() as usize) == self.utf8.len()
        {
            let new_len = (span.len() as usize).checked_add(text.len());
            if new_len.is_none_or(|l| l > SPAN_LEN_MASK as usize)
                || self
                    .utf8
                    .len()
                    .checked_add(text.len())
                    .is_none_or(|e| e > u32::MAX as usize)
            {
                return Err(HtmlError::NodeLimitExceeded);
            }
            self.charge_arena_bytes(text.len())?;
            reserve(&mut self.utf8, text.len())?;
            self.utf8.extend_from_slice(text);
            self.nodes[prev as usize].kind =
                StagingKind::Text(StrSpan::arena(span.lo as usize, new_len.unwrap()));
            return Ok(());
        }
        let span = if let Some((s, len)) = src_span
            && len <= SPAN_LEN_MASK as usize
            && s.checked_add(len).is_some_and(|e| e <= u32::MAX as usize)
        {
            StrSpan::src(s, len)
        } else {
            self.push_utf8(text)?
        };
        let nid = self.alloc_node(StagingKind::Text(span))?;
        self.insert_before(parent, before, nid);
        Ok(())
    }

    pub(crate) fn clone_element(&mut self, orig: u32) -> Result<u32, HtmlError> {
        let kind = self.nodes[orig as usize].kind;
        if !self.utf8.is_empty()
            && let StagingKind::Element {
                name,
                attr_lo,
                attr_len,
                ..
            } = kind
        {
            let mut extra_arena = if name.in_arena() {
                name.len() as usize
            } else {
                0
            };
            let lo = attr_lo as usize;
            for a in &self.attrs[lo..lo + usize::from(attr_len)] {
                if a.name.in_arena() {
                    extra_arena = extra_arena
                        .checked_add(a.name.len() as usize)
                        .ok_or(HtmlError::NodeLimitExceeded)?;
                }
                if a.value.in_arena() {
                    extra_arena = extra_arena
                        .checked_add(a.value.len() as usize)
                        .ok_or(HtmlError::NodeLimitExceeded)?;
                }
            }
            if extra_arena > 0 {
                self.charge_arena_bytes(extra_arena)?;
            }
        }
        self.alloc_node(kind)
    }

    #[inline]
    fn merged_extra(&self, elem_id: u32) -> &[StagingAttr] {
        self.merged_attrs
            .iter()
            .find(|(id, _)| *id == elem_id)
            .map_or(&[], |(_, bag)| bag.extra.as_slice())
    }

    /// Checks whether `elem_id` already has an attribute matching `key` (ASCII case-insensitive),
    /// initializing its merge index if needed so callers can skip interning duplicate attributes.
    pub(crate) fn has_elem_attr_indexed(
        &mut self,
        elem_id: u32,
        key: &[u8],
        src: &[u8],
    ) -> Result<bool, HtmlError> {
        let StagingKind::Element {
            attr_lo, attr_len, ..
        } = self.nodes[elem_id as usize].kind
        else {
            return Ok(true);
        };
        let (base_lo, base_len) = (attr_lo as usize, attr_len as usize);
        let bag_pos = match self.merged_attrs.iter().position(|(id, _)| *id == elem_id) {
            Some(p) => p,
            None => {
                reserve(&mut self.merged_attrs, 1)?;
                self.merged_attrs.push((
                    elem_id,
                    MergedAttrBag {
                        extra: Vec::new(),
                        index: NameIndex::with_initial_count(base_len),
                    },
                ));
                self.merged_attrs.len() - 1
            }
        };
        let (attrs, utf8) = (&self.attrs, &self.utf8);
        let bag = &self.merged_attrs[bag_pos].1;
        Ok(bag
            .index
            .find(key, |i| {
                let i = i as usize;
                let a = if i < base_len {
                    attrs[base_lo + i]
                } else {
                    bag.extra[i - base_len]
                };
                a.name.as_bytes(src, utf8)
            })
            .is_some())
    }

    pub(crate) fn merge_attrs_onto(
        &mut self,
        elem_id: u32,
        extra: &[StagingAttr],
        src: &[u8],
    ) -> Result<(), HtmlError> {
        if extra.is_empty() {
            return Ok(());
        }
        let StagingKind::Element {
            attr_lo, attr_len, ..
        } = self.nodes[elem_id as usize].kind
        else {
            return Ok(());
        };
        let (base_lo, base_len) = (attr_lo as usize, attr_len as usize);
        let bag_pos = match self.merged_attrs.iter().position(|(id, _)| *id == elem_id) {
            Some(p) => p,
            None => {
                reserve(&mut self.merged_attrs, 1)?;
                self.merged_attrs.push((
                    elem_id,
                    MergedAttrBag {
                        extra: Vec::new(),
                        index: NameIndex::with_initial_count(base_len),
                    },
                ));
                self.merged_attrs.len() - 1
            }
        };
        let mut added = 0usize;
        {
            let (attrs, utf8) = (&self.attrs, &self.utf8);
            let bag = &mut self.merged_attrs[bag_pos].1;
            for &cand in extra {
                let total = base_len + bag.extra.len();
                if total >= u16::MAX as usize {
                    return Err(HtmlError::NodeLimitExceeded);
                }
                let cn = cand.name.as_bytes(src, utf8);
                let inserted = bag.index.insert_if_absent(total as u32, cn, |i| {
                    let i = i as usize;
                    let a = if i < base_len {
                        attrs[base_lo + i]
                    } else {
                        bag.extra[i - base_len]
                    };
                    a.name.as_bytes(src, utf8)
                })?;
                if inserted {
                    reserve(&mut bag.extra, 1)?;
                    bag.extra.push(cand);
                    added += 1;
                }
            }
        }
        if added > 0 {
            self.charge_tape_nodes(added.saturating_mul(2))?;
        }
        Ok(())
    }

    pub(crate) fn attr_value<'a>(
        &'a self,
        elem_id: u32,
        name_lower: &[u8],
        src: &'a [u8],
    ) -> Option<&'a [u8]> {
        let StagingKind::Element {
            attr_lo, attr_len, ..
        } = self.nodes[elem_id as usize].kind
        else {
            return None;
        };
        let lo = attr_lo as usize;
        self.attrs[lo..lo + attr_len as usize]
            .iter()
            .chain(self.merged_extra(elem_id))
            .find(|a| {
                a.name
                    .as_bytes(src, &self.utf8)
                    .eq_ignore_ascii_case(name_lower)
            })
            .map(|a| a.value.as_bytes(src, &self.utf8))
    }

    pub(crate) fn finalize<'src>(
        self,
        src: &'src [u8],
        root_id: u32,
    ) -> Result<(TreeTape<'src>, Option<TreeFacts>), HtmlError> {
        let mut facts = TreeFacts::new();
        let (has_merged, any_colon) = (!self.merged_attrs.is_empty(), self.any_attr_colon);
        let mut out = TapeOut::new(
            src,
            src.is_ascii(),
            self.utf8.is_ascii(),
            self.max_nodes,
            self.max_arena_bytes,
        );
        let mut pending_scopes: Vec<(u32, u32, Vec<NsBinding>)> = Vec::new();
        let close_off = src.len() as u64;
        let (mut svg_ns, mut math_ns, mut xlink_ns) = (None, None, None);

        let get_ns = |slot: &mut Option<(NamespaceId, u8)>, uri: &[u8], f: &mut TreeFacts| {
            *slot.get_or_insert_with(|| {
                let u = f.namespaces_mut().intern_uri(uri);
                (u, u.compact_u8())
            })
        };
        let get_xlink = |slot: &mut Option<(PrefixId, NamespaceId, u8)>, f: &mut TreeFacts| {
            *slot.get_or_insert_with(|| {
                let nst = f.namespaces_mut();
                let (p, u) = (nst.intern_prefix(b"xlink"), nst.intern_uri(XLINK_NS_URI));
                (p, u, u.compact_u8())
            })
        };

        type FinFrame = (u32, u32, NodeKind, Namespace, bool, Option<Vec<NsBinding>>);
        let mut stack: Vec<FinFrame> = Vec::with_capacity(32);
        let doc_idx = out.open(0, NodeKind::Document)?;
        stack.push((
            doc_idx,
            self.nodes[root_id as usize].first_child,
            NodeKind::Document,
            Namespace::Html,
            false,
            None,
        ));

        let mut scratch_text = Vec::new();
        let (nodes, attrs, utf8) = (&self.nodes[..], &self.attrs[..], &self.utf8[..]);
        while let Some(top) = stack.last_mut() {
            let cur = top.1;
            if cur == NONE {
                let (tape_idx, _, kind, _, _, ns_bindings) = stack.pop().expect("non-empty frame");
                out.close(close_off, kind)?;
                if let Some(bindings) = ns_bindings {
                    pending_scopes.push((tape_idx, out.count, bindings));
                }
                continue;
            }
            let node = &nodes[cur as usize];
            let next_sib = node.next_sib;
            top.1 = next_sib;
            let (parent_ns, parent_xlink) = (top.3, top.4);

            match node.kind {
                StagingKind::Document => {}
                StagingKind::Doctype(span) | StagingKind::Comment(span) => {
                    let is_dt = matches!(node.kind, StagingKind::Doctype(_));
                    let b = span.as_bytes(src, utf8);
                    let nk = if is_dt {
                        NodeKind::Doctype
                    } else {
                        NodeKind::Comment
                    };
                    let idx = out.scalar(span, b, nk, NodeRole::Value, 0, (0, 0))?;
                    let fs = to_fact_span(span, b, &mut facts);
                    facts.push(
                        idx,
                        if is_dt {
                            FactKind::XmlDoctype(fs)
                        } else {
                            FactKind::Comment(fs)
                        },
                    );
                }
                StagingKind::Pi(target, data) => {
                    out.scalar(
                        target,
                        target.as_bytes(src, utf8),
                        NodeKind::String,
                        NodeRole::Key,
                        0,
                        (0, 0),
                    )?;
                    out.scalar(
                        data,
                        data.as_bytes(src, utf8),
                        NodeKind::Pi,
                        NodeRole::Value,
                        0,
                        (0, 0),
                    )?;
                }
                StagingKind::Text(span) => {
                    let mut last_sib = next_sib;
                    let (t_span, bytes) = if last_sib != NONE
                        && matches!(nodes[last_sib as usize].kind, StagingKind::Text(_))
                    {
                        scratch_text.clear();
                        let first_b = span.as_bytes(src, utf8);
                        reserve(&mut scratch_text, first_b.len())?;
                        scratch_text.extend_from_slice(first_b);
                        while last_sib != NONE {
                            let StagingKind::Text(s2) = nodes[last_sib as usize].kind else {
                                break;
                            };
                            let b2 = s2.as_bytes(src, utf8);
                            reserve(&mut scratch_text, b2.len())?;
                            scratch_text.extend_from_slice(b2);
                            last_sib = nodes[last_sib as usize].next_sib;
                        }
                        top.1 = last_sib;
                        (
                            StrSpan::arena(0, scratch_text.len()),
                            scratch_text.as_slice(),
                        )
                    } else {
                        (span, span.as_bytes(src, utf8))
                    };
                    let ws = if bytes.iter().all(|&b| is_html_ws(b)) {
                        node_flags::IS_WS_ONLY
                    } else {
                        0
                    };
                    out.scalar(t_span, bytes, NodeKind::Text, NodeRole::Value, ws, (0, 0))?;
                }
                StagingKind::Element {
                    atom,
                    ns,
                    name,
                    attr_lo,
                    attr_len,
                } => {
                    let alo = attr_lo as usize;
                    let base_attrs = &attrs[alo..alo + attr_len as usize];
                    let extra_attrs = if has_merged {
                        self.merged_extra(cur)
                    } else {
                        &[]
                    };
                    let total_attrs =
                        (base_attrs.len() + extra_attrs.len()).min(u16::MAX as usize) as u16;
                    let h16 = if ns == Namespace::Html && atom != TagAtom::Other {
                        atom.hash16()
                    } else {
                        hash_name16(name.as_bytes(src, utf8))
                    };
                    let (mut ns_u8, mut has_xlink, mut bindings) =
                        (node_ns::NONE, false, Vec::new());
                    if ns != Namespace::Html || parent_ns != Namespace::Html {
                        has_xlink = ns != Namespace::Html
                            && base_attrs
                                .iter()
                                .chain(extra_attrs)
                                .any(|a| a.name.ns() == AttrNs::Xlink);
                        let (default_uri, nsu) = match ns {
                            // HTML elements emit node_ns::NONE so unprefixed XPath NameTest (ns_uri = None) matches; CSS html_mode folds NONE.
                            Namespace::Html => (NamespaceId::EMPTY, node_ns::NONE),
                            Namespace::Svg => get_ns(&mut svg_ns, SVG_NS_URI, &mut facts),
                            Namespace::MathMl => get_ns(&mut math_ns, MATHML_NS_URI, &mut facts),
                        };
                        ns_u8 = nsu;
                        if ns != parent_ns {
                            bindings.push(NsBinding {
                                prefix: PrefixId::DEFAULT,
                                uri: default_uri,
                            });
                        }
                        if has_xlink && !parent_xlink {
                            let (p, u, _) = get_xlink(&mut xlink_ns, &mut facts);
                            bindings.push(NsBinding { prefix: p, uri: u });
                        }
                    }
                    let elem_lo = pack_elem_lo(total_attrs, bindings.len() as u16, ns_u8, h16);
                    let elem_idx = out.open(elem_lo, NodeKind::Element)?;
                    out.scalar(
                        name,
                        name.as_bytes(src, utf8),
                        NodeKind::String,
                        NodeRole::Key,
                        0,
                        (ns_u8, h16),
                    )?;
                    for slice in [base_attrs, extra_attrs] {
                        for &a in slice {
                            let kb = a.name.as_bytes(src, utf8);
                            let ans = match a.name.ns() {
                                AttrNs::None | AttrNs::Xmlns => node_ns::NONE,
                                AttrNs::Xml => node_ns::XML,
                                AttrNs::Xlink => get_xlink(&mut xlink_ns, &mut facts).2,
                            };
                            let local = if any_colon || ans != node_ns::NONE {
                                memchr::memchr(b':', kb).map_or(kb, |p| &kb[p + 1..])
                            } else {
                                kb
                            };
                            let meta = (ans, hash_name16(local));
                            out.scalar(a.name, kb, NodeKind::String, NodeRole::Key, 0, meta)?;
                            out.scalar(
                                a.value,
                                a.value.as_bytes(src, utf8),
                                NodeKind::Attr,
                                NodeRole::Value,
                                0,
                                meta,
                            )?;
                        }
                    }
                    stack.push((
                        elem_idx,
                        node.first_child,
                        NodeKind::Element,
                        ns,
                        parent_xlink || has_xlink,
                        (!bindings.is_empty()).then_some(bindings),
                    ));
                }
            }
        }

        if !pending_scopes.is_empty() {
            pending_scopes.sort_by_key(|(node, _, _)| *node);
            for (node, end, bindings) in pending_scopes {
                facts.push_namespace_scope(node, end, NsScope::NO_PARENT, &bindings);
            }
            facts.namespaces_mut().recompute_parents();
        }
        let tape = out.finish(close_off, &mut facts)?;
        facts.finalize();
        Ok((tape, (!facts.is_empty()).then_some(facts)))
    }
}

struct TapeOut<'src> {
    sink: TapeSink<'src>,
    regs: <TapeSink<'src> as crate::model::DemandSink>::Regs,
    count: u32,
    max_nodes: usize,
    arena_bytes: usize,
    max_arena_bytes: usize,
    src_is_ascii: bool,
    arena_is_ascii: bool,
}

impl<'src> TapeOut<'src> {
    fn new(
        src: &'src [u8],
        src_is_ascii: bool,
        arena_is_ascii: bool,
        max_nodes: usize,
        max_arena_bytes: usize,
    ) -> Self {
        let mut sink = TapeSink::new(src);
        let regs = sink.init_regs();
        Self {
            sink,
            regs,
            count: 0,
            max_nodes,
            arena_bytes: 0,
            max_arena_bytes,
            src_is_ascii,
            arena_is_ascii,
        }
    }

    #[inline(always)]
    fn map_err(kind: Option<ParseErrorKind>) -> HtmlError {
        match kind {
            Some(ParseErrorKind::OutOfMemory) => HtmlError::OutOfMemory,
            _ => HtmlError::NodeLimitExceeded,
        }
    }

    #[inline(always)]
    fn check(&self, act: SinkAction) -> Result<(), HtmlError> {
        if act == SinkAction::Continue {
            Ok(())
        } else {
            Err(Self::map_err(self.sink.failure_kind()))
        }
    }

    #[inline(always)]
    fn open(&mut self, lo: u64, kind: NodeKind) -> Result<u32, HtmlError> {
        let idx = self.count;
        if (idx as usize) >= self.max_nodes {
            return Err(HtmlError::NodeLimitExceeded);
        }
        let (r, act) = self.sink.on_open(self.regs, lo, kind, NodeRole::Value);
        self.regs = r;
        self.check(act)?;
        self.count = idx + 1;
        Ok(idx)
    }

    #[inline(always)]
    fn close(&mut self, off: u64, kind: NodeKind) -> Result<(), HtmlError> {
        let (r, act) = self.sink.on_close(self.regs, off, kind);
        self.regs = r;
        self.check(act)
    }

    #[inline(always)]
    fn scalar(
        &mut self,
        span: StrSpan,
        bytes: &[u8],
        kind: NodeKind,
        role: NodeRole,
        extra_fl: u16,
        (ns_id, h16): (u8, u16),
    ) -> Result<u32, HtmlError> {
        let idx = self.count;
        if (idx as usize) >= self.max_nodes {
            return Err(HtmlError::NodeLimitExceeded);
        }
        let in_arena = span.in_arena();
        if in_arena {
            self.arena_bytes = self
                .arena_bytes
                .checked_add(bytes.len())
                .ok_or(HtmlError::NodeLimitExceeded)?;
            if self.arena_bytes > self.max_arena_bytes {
                return Err(HtmlError::NodeLimitExceeded);
            }
        }
        let is_ascii =
            (self.src_is_ascii && (!in_arena || self.arena_is_ascii)) || bytes.is_ascii();
        let fl = extra_fl | if is_ascii { node_flags::PURE_ASCII } else { 0 };
        let (r, act) = if !in_arena {
            let lo = if ns_id != 0 || h16 != 0 {
                pack_span_meta(u64::from(span.lo), ns_id, h16)
            } else {
                u64::from(span.lo)
            };
            self.sink
                .on_scalar(self.regs, lo, span.len(), kind, role, fl)
        } else {
            self.sink.on_scalar_bytes(self.regs, bytes, kind, role, fl)
        };
        self.regs = r;
        self.check(act)?;
        #[cfg(feature = "fmt-xml")]
        if in_arena && (ns_id != 0 || h16 != 0) {
            self.sink.set_node_meta(self.regs, idx, ns_id, h16);
        }
        self.count = idx + 1;
        Ok(idx)
    }

    fn finish(
        mut self,
        close_off: u64,
        _facts: &mut TreeFacts,
    ) -> Result<TreeTape<'src>, HtmlError> {
        self.sink.finish_regs(self.regs);
        #[cfg(feature = "fmt-xml")]
        if let Some(scopes) = _facts.share_ns_scopes() {
            self.sink.set_ns_scopes(scopes);
        }
        self.sink
            .finish(close_off)
            .map_err(|e| Self::map_err(Some(e.kind)))
    }
}

#[cfg(feature = "fmt-xml")]
#[inline(always)]
const fn pack_elem_lo(attr_count: u16, ns_decl_count: u16, ns_id: u8, name_hash16: u16) -> u64 {
    crate::model::pack_element_lo(attr_count, ns_decl_count, ns_id, name_hash16)
}

#[cfg(not(feature = "fmt-xml"))]
#[inline(always)]
const fn pack_elem_lo(attr_count: u16, ns_decl_count: u16, ns_id: u8, name_hash16: u16) -> u64 {
    let elem_flags = (if attr_count > 0 || ns_decl_count > 0 {
        1u64
    } else {
        0
    }) | (if ns_id == node_ns::HTML { 2u64 } else { 0 });
    (attr_count as u64)
        | ((ns_decl_count as u64) << 16)
        | (elem_flags << 32)
        | ((ns_id as u64) << 40)
        | ((name_hash16 as u64) << 48)
}

#[inline]
fn to_fact_span(span: StrSpan, bytes: &[u8], facts: &mut TreeFacts) -> FactSpan {
    if !span.in_arena() {
        FactSpan::source(u64::from(span.lo), span.len())
    } else {
        facts.push_arena(bytes).unwrap_or(FactSpan::EMPTY)
    }
}
