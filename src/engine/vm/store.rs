//! Persistent [`VmStore`] unifying backing storage onto `Vec<BufferBacking<'src>>` plus an
//! active scratch slab and [`ValueArena`] for `O(writes + allocs)` detach and O(1) remap.

use alloc::borrow::Cow;
#[cfg(feature = "fmt-json")]
use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::sync::Arc;
use alloc::{vec, vec::Vec};

use crate::engine::EngineError;
use crate::engine::budget::MemoryReservation;
use crate::host::Rng;
use crate::ir::NumMode;
use crate::model::columnar::{
    BudgetAccount, BufIdxRemap, BufferBacking, ColumnData, ColumnVector, LogicalType,
    MAX_BUFFER_CHUNK_BYTES, ScalarValue, StringView, TimeUnit, TrackedBuf, VARIANT_EMPTY_METADATA,
    VariantRef, decode_variant_framed,
};
#[cfg(feature = "fmt-json")]
use crate::model::{ChildCount, DemandSink, SinkAction};
use crate::model::{
    Node, NodeKind as NK, NodeRole, SPAN_OFFSET_MASK, TreeTape, node_flags,
    unescape_json_string_append,
};

use super::value::{
    ARENA_FLAG_OLD, ARENA_FLAG_SHARED, ArenaSlotKind as ASK, BigIntVal, ValueArena,
    ValueHandle as VH, ValueHandle, ValueTag as VT,
};

pub(crate) const DEFAULT_COMPACTION_THRESHOLD_BYTES: usize = 64 * 1024;
pub(crate) const MAX_JSON_DEPTH: usize = 10_000;
/// Sentinel `tape_id` addressing [`VmStore`]'s reusable warm single-line tape buffer.
pub(crate) const LINE_TAPE_ID: u32 = u32::MAX;
const MIN_SCRATCH_CAP: usize = 8 * 1024;
const MAX_SCRATCH_GROW_CAP: usize = 2 * 1024 * 1024;

#[derive(Clone, Copy)]
enum TapeCounts<'a> {
    Tape(&'a TreeTape<'a>),
    #[cfg(feature = "fmt-json")]
    Slice(&'a [ChildCount]),
}

/// Zero-overhead borrowed view over either a persistent [`TreeTape`] or [`VmStore`]'s reusable
/// warm single-line tape buffer (`LINE_TAPE_ID`).
#[derive(Clone, Copy)]
pub(crate) struct TapeView<'a> {
    pub(crate) nodes: &'a [Node],
    pub(crate) src: &'a [u8],
    pub(crate) arena: &'a [u8],
    counts: TapeCounts<'a>,
}

impl<'a> TapeView<'a> {
    #[inline]
    pub(crate) fn from_tape(tape: &'a TreeTape<'_>) -> Self {
        Self {
            nodes: tape.nodes(),
            src: tape.src(),
            arena: tape.arena(),
            counts: TapeCounts::Tape(tape),
        }
    }

    #[inline]
    pub(crate) fn raw_bytes(&self, node: Node) -> Option<&'a [u8]> {
        let kind = node.kind()?;
        if kind.is_container() || kind.is_inline_typed() {
            return None;
        }
        let start = usize::try_from(node.lo() & SPAN_OFFSET_MASK).ok()?;
        let end = start.checked_add(usize::try_from(node.n()).ok()?)?;
        if (node.flags() & node_flags::IN_ARENA) != 0 {
            self.arena.get(start..end)
        } else {
            self.src.get(start..end)
        }
    }

    #[inline]
    pub(crate) fn key_bytes<'b>(&'b self, kn: Node, tmp: &'b mut Vec<u8>) -> &'b [u8]
    where
        'a: 'b,
    {
        if kn.kind() == Some(NK::String) {
            if (kn.flags() & node_flags::NEEDS_DECODE) == 0 {
                return self.raw_bytes(kn).unwrap_or(&[]);
            }
            tmp.clear();
            return if let Some(raw) = self.raw_bytes(kn)
                && unescape_json_string_append(raw, tmp).is_ok()
            {
                tmp.as_slice()
            } else {
                &[]
            };
        }
        if kn.is_typed_key() {
            return kn.format_typed_key(tmp);
        }
        if (kn.flags() & node_flags::NEEDS_DECODE) == 0 {
            self.raw_bytes(kn).unwrap_or(&[])
        } else {
            tmp.clear();
            if let Some(raw) = self.raw_bytes(kn)
                && unescape_json_string_append(raw, tmp).is_ok()
            {
                tmp.as_slice()
            } else {
                &[]
            }
        }
    }

    #[inline]
    fn key_cow(&self, kn: Node) -> Cow<'a, [u8]> {
        if kn.kind() == Some(NK::String) {
            if (kn.flags() & node_flags::NEEDS_DECODE) == 0 {
                return Cow::Borrowed(self.raw_bytes(kn).unwrap_or(&[]));
            }
            let mut tmp = Vec::new();
            if let Some(raw) = self.raw_bytes(kn) {
                let _ = unescape_json_string_append(raw, &mut tmp);
            }
            return Cow::Owned(tmp);
        }
        if let Some(typed) = kn.format_typed_key_cow() {
            return typed;
        }
        if (kn.flags() & node_flags::NEEDS_DECODE) == 0 {
            Cow::Borrowed(self.raw_bytes(kn).unwrap_or(&[]))
        } else {
            let mut tmp = Vec::new();
            if let Some(raw) = self.raw_bytes(kn) {
                let _ = unescape_json_string_append(raw, &mut tmp);
            }
            Cow::Owned(tmp)
        }
    }

    #[inline]
    fn keys_eq(&self, a: Node, b: Node, ta: &mut Vec<u8>, tb: &mut Vec<u8>) -> bool {
        if a.kind() == Some(NK::String)
            && b.kind() == Some(NK::String)
            && ((a.flags() | b.flags()) & node_flags::NEEDS_DECODE) == 0
        {
            return self.raw_bytes(a) == self.raw_bytes(b);
        }
        self.key_bytes(a, ta) == self.key_bytes(b, tb)
    }

    #[inline]
    pub(crate) fn container_len(&self, idx: u32) -> Option<u32> {
        let node = *self.nodes.get(idx as usize)?;
        if !node.is_container() {
            return None;
        }
        let inline = node.flags() & node_flags::CONTAINER_MAX_CHILDREN;
        if inline < node_flags::CONTAINER_MAX_CHILDREN {
            return Some(u32::from(inline));
        }
        match self.counts {
            TapeCounts::Tape(t) => t.container_len(idx),
            #[cfg(feature = "fmt-json")]
            TapeCounts::Slice(cs) => cs
                .binary_search_by_key(&idx, |c| c.node)
                .ok()
                .map(|p| cs[p].count),
        }
    }

    #[inline]
    pub(crate) fn container_len_jq(&self, idx: usize) -> Option<usize> {
        let &node = self.nodes.get(idx)?;
        match node.kind() {
            Some(NK::Array) => self.container_len(idx as u32).map(|c| c as usize),
            Some(NK::Object) => self.object_len_and_dups(idx).map(|(len, _)| len),
            _ => None,
        }
    }

    /// Fast zero-alloc `Object` field lookup with length pre-check before byte comparison
    /// (last-key wins on duplicates, matching jq semantics).
    #[inline(always)]
    pub(crate) fn field_node(&self, obj_idx: u32, kb: &[u8]) -> Option<u32> {
        let node = *self.nodes.get(obj_idx as usize)?;
        if node.kind() != Some(NK::Object) {
            return None;
        }
        let end = (obj_idx as usize)
            .saturating_add(node.n() as usize)
            .min(self.nodes.len());
        let klen = kb.len();
        let (mut cur, mut found) = (obj_idx as usize + 1, None);
        let mut tmp = Vec::new();
        while cur + 1 < end {
            let kn = self.nodes[cur];
            let hit = if kn.kind() == Some(NK::String)
                && (kn.flags() & (node_flags::NEEDS_DECODE | node_flags::IN_ARENA)) == 0
            {
                if kn.n() as usize == klen {
                    let off = (kn.lo() & SPAN_OFFSET_MASK) as usize;
                    self.src.get(off..off + klen) == Some(kb)
                } else {
                    false
                }
            } else {
                self.key_bytes(kn, &mut tmp) == kb
            };
            if hit {
                found = Some((cur + 1) as u32);
            }
            cur = tape_next_sibling(self.nodes, cur + 1);
        }
        found
    }

    #[inline]
    pub(crate) fn decode_scalar_inline(&self, node: Node) -> Option<VH> {
        Some(match node.kind()? {
            NK::Null => VH::NULL,
            NK::False => VH::from_bool(false),
            NK::True => VH::from_bool(true),
            NK::Int => VH::from_i64(node.lo() as i64),
            NK::Uint => VH::from_u64(node.lo()),
            NK::Float => VH::from_f64(f64::from_bits(node.lo())),
            NK::Date32 => VH::from_date32(node.lo() as i32),
            NK::Timestamp64 => {
                let unit = match (node.n() >> 16) as u8 {
                    0 => TimeUnit::Second,
                    1 => TimeUnit::Millisecond,
                    3 => TimeUnit::Nanosecond,
                    _ => TimeUnit::Microsecond,
                };
                VH::from_timestamp64(node.lo() as i64, (node.n() & 0xFFFF) as u16, unit)
            }
            NK::Decimal64 => VH::from_decimal64(
                node.lo() as i64,
                (node.n() & 0xFF) as u8,
                ((node.n() >> 8) & 0xFF) as i8,
            ),
            NK::Number => {
                let raw = self.raw_bytes(node)?;
                if (node.flags() & node_flags::HAS_FRAC_OR_EXP) == 0 {
                    return fast_parse_i64(raw).map(VH::from_i64);
                }
                let f = crate::model::columnar::parse_num::parse_f64_fast(raw)?;
                (!f.is_infinite()).then_some(VH::from_f64(f))?
            }
            NK::String if (node.flags() & node_flags::NEEDS_DECODE) == 0 => {
                VH::try_str_inline(self.raw_bytes(node)?)?
            }
            _ => return None,
        })
    }

    /// Deduplicated `(key_idx, val_idx)` pairs for an object (first-key order, last-key wins).
    pub(crate) fn object_pairs(&self, obj_idx: usize) -> Vec<(u32, u32)> {
        const SMALL: usize = 16;
        let Some(&node) = self
            .nodes
            .get(obj_idx)
            .filter(|n| n.kind() == Some(NK::Object))
        else {
            return Vec::new();
        };
        let end = obj_idx
            .saturating_add(node.n() as usize)
            .min(self.nodes.len());
        let (mut cur, mut out) = (obj_idx + 1, Vec::<(u32, u32)>::new());
        let (mut ta, mut tb) = (Vec::new(), Vec::new());
        let mut seen: Option<BTreeMap<Cow<'a, [u8]>, usize>> = None;
        while cur + 1 < end {
            let (ki, vi) = (cur as u32, (cur + 1) as u32);
            if let Some(map) = &mut seen {
                let k = self.key_cow(self.nodes[cur]);
                if let Some(&pos) = map.get(&k) {
                    out[pos].1 = vi;
                } else {
                    map.insert(k, out.len());
                    out.push((ki, vi));
                }
            } else if let Some((_, ov)) = out.iter_mut().find(|(ok, _)| {
                self.keys_eq(self.nodes[*ok as usize], self.nodes[cur], &mut ta, &mut tb)
            }) {
                *ov = vi;
            } else {
                out.push((ki, vi));
                if out.len() > SMALL {
                    let mut map = BTreeMap::new();
                    for (pos, &(ok, _)) in out.iter().enumerate() {
                        map.insert(self.key_cow(self.nodes[ok as usize]), pos);
                    }
                    seen = Some(map);
                }
            }
            cur = tape_next_sibling(self.nodes, cur + 1);
        }
        out
    }

    /// Returns `(unique_len, has_dups)` for an object (zero-alloc for `<= 16` unique keys).
    pub(crate) fn object_len_and_dups(&self, obj_idx: usize) -> Option<(usize, bool)> {
        const SMALL: usize = 16;
        let &node = self
            .nodes
            .get(obj_idx)
            .filter(|n| n.kind() == Some(NK::Object))?;
        let end = obj_idx
            .saturating_add(node.n() as usize)
            .min(self.nodes.len());
        let (mut cur, mut count, mut has_dups) = (obj_idx + 1, 0usize, false);
        let mut small = [0u32; SMALL];
        let (mut ta, mut tb) = (Vec::new(), Vec::new());
        let mut seen: Option<BTreeSet<Cow<'a, [u8]>>> = None;
        while cur + 1 < end {
            if let Some(set) = &mut seen {
                if !set.insert(self.key_cow(self.nodes[cur])) {
                    has_dups = true;
                }
            } else if small[..count]
                .iter()
                .any(|&ok| self.keys_eq(self.nodes[ok as usize], self.nodes[cur], &mut ta, &mut tb))
            {
                has_dups = true;
            } else if count < SMALL {
                small[count] = cur as u32;
                count += 1;
            } else {
                let mut set = BTreeSet::new();
                for &ok in &small[..count] {
                    set.insert(self.key_cow(self.nodes[ok as usize]));
                }
                if !set.insert(self.key_cow(self.nodes[cur])) {
                    has_dups = true;
                }
                seen = Some(set);
            }
            cur = tape_next_sibling(self.nodes, cur + 1);
        }
        Some((seen.map_or(count, |s| s.len()), has_dups))
    }
}

/// Zero-alloc streaming [`DemandSink`] writing strict JSON lines into [`VmStore`]'s reusable
/// `line_nodes` / `line_frames` / `line_counts` buffers (eliminates per-line `TapeSink` allocs
/// and 8 KB stack frame initialization across NDJSON rows).
#[cfg(feature = "fmt-json")]
struct WarmLineSink<'a> {
    nodes: &'a mut Vec<Node>,
    frames: &'a mut Vec<u64>,
    counts: &'a mut Vec<ChildCount>,
}

#[cfg(feature = "fmt-json")]
impl DemandSink for WarmLineSink<'_> {
    const CAN_SKIP: bool = false;
    type Regs = u64;

    #[inline(always)]
    fn init_regs(&mut self) -> u64 {
        self.nodes.clear();
        self.frames.clear();
        self.counts.clear();
        0
    }

    #[inline(always)]
    fn finish_regs(&mut self, _regs: u64) {}

    #[inline(always)]
    fn on_scalar(
        &mut self,
        regs: u64,
        lo: u64,
        len: u32,
        kind: NK,
        role: NodeRole,
        flags: u16,
    ) -> (u64, SinkAction) {
        let regs = if role == NodeRole::Value {
            regs.wrapping_add(1)
        } else {
            regs
        };
        self.nodes.push(Node::new_raw(lo, len, kind, role, flags));
        (regs, SinkAction::Continue)
    }

    #[inline(always)]
    fn on_open(&mut self, regs: u64, lo: u64, kind: NK, role: NodeRole) -> (u64, SinkAction) {
        let regs = if role == NodeRole::Value {
            regs.wrapping_add(1)
        } else {
            regs
        };
        self.frames.push(regs);
        let idx = self.nodes.len() as u32;
        self.nodes.push(Node::new_raw(lo, 1, kind, role, 0));
        (u64::from(idx) << 32, SinkAction::Continue)
    }

    #[inline(always)]
    fn on_close(&mut self, regs: u64, _close_offset: u64, kind: NK) -> (u64, SinkAction) {
        let open_idx = (regs >> 32) as u32;
        let children = regs as u32;
        let cur_idx = self.nodes.len() as u32;
        let flags = if children < u32::from(node_flags::CONTAINER_MAX_CHILDREN) {
            children as u16
        } else {
            self.counts.push(ChildCount {
                node: open_idx,
                count: children,
            });
            node_flags::CONTAINER_MAX_CHILDREN
        };
        let n = &mut self.nodes[open_idx as usize];
        n.n = cur_idx - open_idx;
        n.kind = kind as u8;
        n.flags = flags;
        (self.frames.pop().unwrap_or(0), SinkAction::Continue)
    }
}

#[derive(Clone)]
pub(crate) enum AttachedTape<'src> {
    Borrowed(&'src TreeTape<'src>),
    #[cfg(feature = "fmt-json")]
    Owned(Arc<TreeTape<'src>>),
    #[cfg(feature = "fmt-json")]
    Inline(TreeTape<'src>),
}

impl<'src> AttachedTape<'src> {
    #[inline]
    pub(crate) fn as_tape(&self) -> &TreeTape<'src> {
        match self {
            Self::Borrowed(t) => t,
            #[cfg(feature = "fmt-json")]
            Self::Owned(t) => t,
            #[cfg(feature = "fmt-json")]
            Self::Inline(t) => t,
        }
    }
}

/// Snapshot of constant/global storage watermarks in a [`VmStore`], allowing O(1) per-row reset
/// via [`VmStore::reset_row_keeping_consts`] without reallocating the store or re-interning
/// program constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmConstWatermark {
    arena_len: usize,
    buffers_len: usize,
    tapes_len: usize,
    untracked_flushed: usize,
    tracked_flushed: usize,
    compactions_run: u64,
}

/// Persistent VM memory store unifying `Vec<BufferBacking<'src>>` + active scratch + [`ValueArena`].
pub struct VmStore<'src> {
    /// Unified backing buffers shared with `VectorBatch` via O(1) [`BufIdxRemap`].
    pub buffers: Vec<BufferBacking<'src>>,
    active_scratch: Vec<u8>,
    active_scratch_id: Option<u32>,
    next_scratch_cap: usize,
    untracked_flushed_scratch_bytes: usize,
    tracked_flushed_scratch_bytes: usize,
    pub(crate) allocs_since_check: u32,
    /// Cold container and wide-scalar arena with `SHARED` COW and `dirty_old_slots`.
    pub arena: ValueArena,
    tapes: Vec<AttachedTape<'src>>,
    tape_facts: Vec<Option<&'src crate::model::facts::TreeFacts>>,
    #[cfg(feature = "fmt-json")]
    warm_gaps: Option<Box<crate::formats::json::MemberGaps>>,
    #[cfg(feature = "fmt-json")]
    json_tier: crate::kern::IsaTier,
    #[cfg(feature = "fmt-json")]
    line_src: &'src [u8],
    #[cfg(feature = "fmt-json")]
    line_nodes: Vec<Node>,
    #[cfg(feature = "fmt-json")]
    line_frames: Vec<u64>,
    #[cfg(feature = "fmt-json")]
    line_counts: Vec<ChildCount>,
    #[cfg(feature = "fmt-json")]
    line_root_close: u64,
    #[cfg(feature = "fmt-json")]
    line_active: bool,
    #[cfg(feature = "fmt-json")]
    line_materialized_tid: Option<u32>,
    chunk_base_buf: u32,
    chunk_buf_count: u32,
    chunk_src: &'src [u8],
    /// Fast-path flag: `false` on pure-scalar pipelines so chunk-boundary detach runs in O(1).
    pub has_live_containers: bool,
    /// Mid-chunk copying compaction threshold in owned scratch bytes.
    pub compaction_threshold_bytes: usize,
    /// Total mid-chunk copying compactions executed.
    pub compactions_run: u64,
    pub(crate) consts_gen: u64,
    pub(crate) row_resets: u64,
    pub(crate) num_mode: NumMode,
}

#[cfg(feature = "fmt-json")]
#[cold]
fn format_json_parse_err(bytes: &[u8], e: crate::model::ParseError) -> alloc::string::String {
    let (mut line, mut col) = (1usize, 1usize);
    for &b in &bytes[..(e.offset as usize).min(bytes.len())] {
        if b == b'\n' {
            (line, col) = (line + 1, 1);
        } else {
            col += 1;
        }
    }
    if matches!(e.kind, crate::model::ParseErrorKind::DepthExceeded) {
        alloc::format!("line {line}, column {col}: Exceeds the depth limit")
    } else {
        alloc::format!("line {line}, column {col}: {:?}", e.kind)
    }
}

#[cfg(feature = "fmt-json")]
#[inline]
fn strict_json_opts() -> crate::formats::json::ParseOptions {
    crate::formats::json::ParseOptions {
        max_depth: MAX_JSON_DEPTH,
        ..crate::formats::json::ParseOptions::default()
    }
}

#[inline]
fn resolve_span<'a>(
    buffers: &'a [BufferBacking<'_>],
    scratch: &'a [u8],
    sid: Option<u32>,
    bid: u32,
    off: u32,
    len: u32,
) -> Option<&'a [u8]> {
    let slice = if Some(bid) == sid {
        scratch
    } else {
        buffers.get(bid as usize)?.as_slice()
    };
    slice.get(off as usize..(off as usize).checked_add(len as usize)?)
}

#[inline]
fn resolve_handle_bytes<'a>(
    buffers: &'a [BufferBacking<'_>],
    scratch: &'a [u8],
    sid: Option<u32>,
    h: &'a VH,
) -> &'a [u8] {
    h.inline_bytes()
        .or_else(|| {
            h.as_span()
                .and_then(|(b, o, l)| resolve_span(buffers, scratch, sid, b, o, l))
        })
        .unwrap_or(&[])
}

#[inline]
pub(super) fn fast_parse_i64(b: &[u8]) -> Option<i64> {
    let (&first, rest) = b.split_first()?;
    let (neg, digits) = if first == b'-' {
        (true, rest)
    } else {
        (false, b)
    };
    if digits.is_empty() || digits.len() > 18 {
        return core::str::from_utf8(b).ok()?.parse::<i64>().ok();
    }
    let mut acc = 0i64;
    for &d in digits {
        let v = d.wrapping_sub(b'0');
        if v > 9 {
            return None;
        }
        acc = acc * 10 + i64::from(v);
    }
    Some(if neg { -acc } else { acc })
}

#[inline]
pub(super) fn tape_key_bytes<'a>(
    tape: &'a TreeTape<'_>,
    kn: Node,
    tmp: &'a mut Vec<u8>,
) -> &'a [u8] {
    tape.decode_key_bytes(kn, tmp)
}

#[inline]
pub(super) fn tape_next_sibling(nodes: &[Node], idx: usize) -> usize {
    idx + if idx < nodes.len() && nodes[idx].is_container() {
        nodes[idx].n().max(1) as usize
    } else {
        1
    }
}

/// Decodes scalar [`TreeTape`] nodes that fit directly into an inline [`ValueHandle`].
#[inline]
pub(super) fn decode_tree_scalar_inline(tape: &TreeTape<'_>, node: Node) -> Option<VH> {
    TapeView::from_tape(tape).decode_scalar_inline(node)
}

#[inline]
pub(super) fn subslice_offset(outer: &[u8], sub: &[u8]) -> Option<usize> {
    let (os, ss) = (outer.as_ptr() as usize, sub.as_ptr() as usize);
    (ss >= os && ss.saturating_add(sub.len()) <= os + outer.len()).then(|| ss - os)
}

macro_rules! store_alloc {
    ($(#[doc = $d:expr] $fn_name:ident($($arg:ident : $ty:ty),*)),* $(,)?) => {
        $(#[doc = $d] #[inline] pub fn $fn_name(&mut self, $($arg: $ty),*) -> ValueHandle {
            self.allocs_since_check = self.allocs_since_check.saturating_add(1);
            self.has_live_containers = true;
            self.arena.$fn_name($($arg),*)
        })*
    };
}

impl<'src> VmStore<'src> {
    /// Creates a new [`VmStore`] bound to `chunk_src`.
    #[must_use]
    pub fn new(chunk_src: &'src [u8]) -> Self {
        let mut buffers = Vec::new();
        let (chunk_base_buf, chunk_buf_count) = Self::push_chunked_slice(&mut buffers, chunk_src);
        Self {
            buffers,
            active_scratch: Vec::new(),
            active_scratch_id: None,
            next_scratch_cap: MIN_SCRATCH_CAP,
            untracked_flushed_scratch_bytes: 0,
            tracked_flushed_scratch_bytes: 0,
            allocs_since_check: 0,
            arena: ValueArena::new(),
            tapes: Vec::new(),
            tape_facts: Vec::new(),
            #[cfg(feature = "fmt-json")]
            warm_gaps: None,
            #[cfg(feature = "fmt-json")]
            json_tier: crate::kern::detect_tier(),
            #[cfg(feature = "fmt-json")]
            line_src: &[],
            #[cfg(feature = "fmt-json")]
            line_nodes: Vec::new(),
            #[cfg(feature = "fmt-json")]
            line_frames: Vec::new(),
            #[cfg(feature = "fmt-json")]
            line_counts: Vec::new(),
            #[cfg(feature = "fmt-json")]
            line_root_close: 0,
            #[cfg(feature = "fmt-json")]
            line_active: false,
            #[cfg(feature = "fmt-json")]
            line_materialized_tid: None,
            chunk_base_buf,
            chunk_buf_count,
            chunk_src,
            has_live_containers: false,
            compaction_threshold_bytes: DEFAULT_COMPACTION_THRESHOLD_BYTES,
            compactions_run: 0,
            consts_gen: 0,
            row_resets: 0,
            num_mode: NumMode::JqBigInt,
        }
    }

    /// Seals currently interned constant strings into a tight immutable owned buffer and captures
    /// a [`VmConstWatermark`] marking all interned program constants, globals, and backing buffers
    /// so [`Self::reset_row_keeping_consts`] can rewind per-row allocations in O(1) across NDJSON
    /// rows.
    #[inline]
    #[must_use]
    pub fn const_watermark(&mut self) -> VmConstWatermark {
        if !self.active_scratch.is_empty() {
            self.active_scratch.shrink_to_fit();
        }
        self.flush_active_scratch();
        VmConstWatermark {
            arena_len: self.arena.len(),
            buffers_len: self.buffers.len(),
            tapes_len: self.tapes.len(),
            untracked_flushed: self.untracked_flushed_scratch_bytes,
            tracked_flushed: self.tracked_flushed_scratch_bytes,
            compactions_run: self.compactions_run,
        }
    }

    #[inline]
    fn reset_scratch_buffers(&mut self, keep_bufs: usize, untracked: usize, tracked: usize) {
        self.untracked_flushed_scratch_bytes = untracked;
        self.tracked_flushed_scratch_bytes = tracked;
        let expected_sid = Some(keep_bufs as u32);
        if self.active_scratch_id == expected_sid && self.buffers.len() == keep_bufs + 1 {
            self.active_scratch.clear();
            return;
        }
        if self.buffers.len() > keep_bufs {
            self.buffers.truncate(keep_bufs);
        }
        self.active_scratch.clear();
        let cap = self.active_scratch.capacity();
        if cap > 0 && cap <= MAX_SCRATCH_GROW_CAP && self.buffers.len() == keep_bufs {
            let id = self.push_buf_checked(BufferBacking::Borrowed(&[]));
            self.active_scratch_id = Some(id);
        } else {
            if cap > MAX_SCRATCH_GROW_CAP {
                self.active_scratch = Vec::new();
                self.next_scratch_cap = MIN_SCRATCH_CAP;
            }
            self.active_scratch_id = None;
        }
    }

    /// Rewinds per-row arena slots, scratch bytes, and attached line tapes back to `wm` in O(1)
    /// while preserving all interned constants, heap capacities, and warm JSON `MemberGaps`.
    ///
    /// Returns `true` if interned constants survived intact at `wm`, or `false` if a mid-row
    /// compaction invalidated `wm` (in which case the store is safely cleared and any
    /// [`super::JqSession`] automatically re-interns constants on the next row or on a fresh
    /// [`super::JqSession::prepare`]).
    #[inline]
    pub fn reset_row_keeping_consts(&mut self, wm: VmConstWatermark) -> bool {
        #[cfg(feature = "fmt-json")]
        {
            self.line_active = false;
            self.line_materialized_tid = None;
        }
        if self.tapes.len() > wm.tapes_len {
            self.tapes.truncate(wm.tapes_len);
            self.tape_facts.truncate(wm.tapes_len);
        }
        self.row_resets = self.row_resets.wrapping_add(1);
        self.allocs_since_check = 0;

        if self.compactions_run != wm.compactions_run {
            let chunk_end = (self.chunk_base_buf + self.chunk_buf_count) as usize;
            self.reset_scratch_buffers(chunk_end, 0, 0);
            if !self.arena.is_empty() {
                self.arena.replace_compacted(Vec::new());
            }
            self.has_live_containers = false;
            self.consts_gen = self.consts_gen.wrapping_add(1);
            return false;
        }

        self.reset_scratch_buffers(wm.buffers_len, wm.untracked_flushed, wm.tracked_flushed);
        if self.arena.len() > wm.arena_len {
            if wm.arena_len == 0 {
                self.arena.replace_compacted(Vec::new());
                self.has_live_containers = false;
            } else {
                let kept = (0..wm.arena_len)
                    .filter_map(|i| self.arena.slot(i as u32).cloned())
                    .collect();
                self.arena.replace_compacted(kept);
                self.has_live_containers = self.arena.has_live_containers;
            }
        }
        true
    }

    /// Seeds [`ArenaObject`](super::ArenaObject) indices from a caller-provided [`Rng`].
    #[inline]
    pub fn seed_from_rng(&mut self, rng: &mut impl Rng) {
        self.arena.seed_from_rng(rng);
    }

    /// Attaches a zero-copy [`TreeTape`] to this store and returns its `tape_id`.
    #[inline]
    pub fn attach_tape(&mut self, tape: &'src TreeTape<'src>) -> u32 {
        self.attach_tape_with_facts(tape, None)
    }

    /// Attaches a zero-copy [`TreeTape`] paired with optional semantic [`crate::model::facts::TreeFacts`].
    #[inline]
    pub fn attach_tape_with_facts(
        &mut self,
        tape: &'src TreeTape<'src>,
        facts: Option<&'src crate::model::facts::TreeFacts>,
    ) -> u32 {
        let id = u32::try_from(self.tapes.len()).expect("VmStore tapes exceeded u32::MAX");
        self.tapes.push(AttachedTape::Borrowed(tape));
        self.tape_facts.push(facts);
        id
    }

    #[cfg(feature = "fmt-json")]
    #[inline]
    pub(crate) fn attach_inline_tape(&mut self, tape: TreeTape<'src>) -> u32 {
        let id = u32::try_from(self.tapes.len()).expect("VmStore tapes exceeded u32::MAX");
        self.tapes.push(AttachedTape::Inline(tape));
        self.tape_facts.push(None);
        id
    }

    /// Parses one strict RFC 8259 JSON line into this store's reusable warm tape buffer
    /// (zero per-line heap allocation when `src` borrows from `chunk_src`).
    ///
    /// The returned `TreeNode` handle remains valid until the next call to
    /// [`Self::parse_json_line_into_tape`] or [`Self::reset_row_keeping_consts`].
    #[cfg(feature = "fmt-json")]
    pub fn parse_json_line_into_tape(
        &mut self,
        src: &[u8],
    ) -> Result<ValueHandle, alloc::string::String> {
        let bytes = src.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(src);
        if bytes.len() < (1 << 28)
            && let Some(rec_lo) = subslice_offset(self.chunk_src, bytes)
        {
            let rec_hi = rec_lo + bytes.len();
            if self.line_nodes.capacity() == 0 {
                self.line_nodes.reserve((bytes.len() >> 3).max(32));
                self.line_frames.reserve(16);
            }
            let tier = self.json_tier;
            let gaps = self
                .warm_gaps
                .get_or_insert_with(|| Box::new(crate::formats::json::MemberGaps::new()));
            let mut sink = WarmLineSink {
                nodes: &mut self.line_nodes,
                frames: &mut self.line_frames,
                counts: &mut self.line_counts,
            };
            return match crate::formats::json::parse_with_gaps(
                self.chunk_src,
                rec_lo,
                rec_hi,
                gaps,
                &mut sink,
                tier,
                strict_json_opts(),
            ) {
                Ok(root_close) => {
                    if self.line_counts.len() > 1 {
                        self.line_counts.sort_unstable_by_key(|c| c.node);
                    }
                    self.line_src = &self.chunk_src[rec_lo..rec_hi];
                    self.line_root_close = root_close;
                    self.line_active = true;
                    self.line_materialized_tid = None;
                    Ok(VH::from_tree_node(LINE_TAPE_ID, 0))
                }
                Err(e) => {
                    self.line_active = false;
                    self.line_materialized_tid = None;
                    self.line_nodes.clear();
                    Err(format_json_parse_err(bytes, e))
                }
            };
        }
        self.parse_json_persistent_tape(src)
    }

    /// Parses strict RFC 8259 JSON into a persistent attached tape or owned arena value
    /// (safe when multiple parsed documents coexist simultaneously, e.g. `fromjson`).
    #[cfg(feature = "fmt-json")]
    pub(crate) fn parse_json_persistent_tape(
        &mut self,
        src: &[u8],
    ) -> Result<ValueHandle, alloc::string::String> {
        let bytes = src.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(src);
        let opts = strict_json_opts();
        if let Some(rec_lo) = subslice_offset(self.chunk_src, bytes) {
            let rec_hi = rec_lo + bytes.len();
            let mut sink = crate::model::TapeSink::new(&self.chunk_src[rec_lo..rec_hi]);
            let tier = self.json_tier;
            let gaps = self
                .warm_gaps
                .get_or_insert_with(|| Box::new(crate::formats::json::MemberGaps::new()));
            let parsed = crate::formats::json::parse_with_gaps(
                self.chunk_src,
                rec_lo,
                rec_hi,
                gaps,
                &mut sink,
                tier,
                opts,
            );
            let tape = match parsed {
                Ok(root_close) => sink.finish(root_close),
                Err(e) if e.kind == crate::model::ParseErrorKind::SinkAborted => Err(sink
                    .failure_kind()
                    .map_or(e, |k| crate::model::ParseError::from_u64(e.offset, k))),
                Err(e) => Err(e),
            }
            .map_err(|e| format_json_parse_err(bytes, e))?;
            let tid = self.attach_inline_tape(tape);
            return Ok(VH::from_tree_node(tid, 0));
        }
        let tape = crate::formats::json::build_with_tier(bytes, self.json_tier, opts)
            .map_err(|e| format_json_parse_err(bytes, e))?;
        self.promote_tape_node_owned(&tape, 0)
            .map_err(alloc::string::String::from)
    }

    #[inline]
    pub(crate) fn has_active_line_tape(&self) -> bool {
        #[cfg(feature = "fmt-json")]
        {
            self.line_active
        }
        #[cfg(not(feature = "fmt-json"))]
        {
            false
        }
    }

    /// Returns a zero-overhead [`TapeView`] for either a persistent attached tape or the active
    /// warm single-line tape (`LINE_TAPE_ID`).
    #[inline]
    pub(crate) fn tape_view(&self, tape_id: u32) -> Option<TapeView<'_>> {
        #[cfg(feature = "fmt-json")]
        if tape_id == LINE_TAPE_ID {
            return self.line_active.then_some(TapeView {
                nodes: &self.line_nodes,
                src: self.line_src,
                arena: &[],
                counts: TapeCounts::Slice(&self.line_counts),
            });
        }
        self.tapes
            .get(tape_id as usize)
            .map(|a| TapeView::from_tape(a.as_tape()))
    }

    /// Materializes the warm single-line tape into a persistent [`AttachedTape`] on cold paths
    /// that require `&TreeTape` (cached per line so repeated calls materialize at most once).
    #[cold]
    pub(crate) fn materialize_line_tape(&mut self) -> Option<u32> {
        #[cfg(feature = "fmt-json")]
        {
            if !self.line_active {
                return None;
            }
            if let Some(tid) = self.line_materialized_tid {
                return Some(tid);
            }
            let tape = TreeTape::from_parallel_parts(
                self.line_src,
                self.line_nodes.clone(),
                Vec::new(),
                self.line_counts.clone(),
                self.line_root_close,
            );
            let tid = self.attach_inline_tape(tape);
            self.line_materialized_tid = Some(tid);
            Some(tid)
        }
        #[cfg(not(feature = "fmt-json"))]
        {
            None
        }
    }

    #[inline]
    pub(crate) fn materialize_line_handle(&mut self, h: VH) -> VH {
        if let Some((tid, nidx)) = h.as_tree_node()
            && tid == LINE_TAPE_ID
        {
            return self
                .materialize_line_tape()
                .map_or(VH::NULL, |real| VH::from_tree_node(real, nidx));
        }
        h
    }

    /// Returns the attached [`TreeTape`] for `tape_id`, if present.
    #[inline]
    #[must_use]
    pub fn tape(&self, tape_id: u32) -> Option<&TreeTape<'src>> {
        self.tapes.get(tape_id as usize).map(AttachedTape::as_tape)
    }

    #[inline]
    pub(crate) fn clone_attached_tape(&mut self, mut tape_id: u32) -> Option<AttachedTape<'src>> {
        if tape_id == LINE_TAPE_ID {
            tape_id = self.materialize_line_tape()?;
        }
        let slot = self.tapes.get_mut(tape_id as usize)?;
        #[cfg(feature = "fmt-json")]
        if matches!(slot, AttachedTape::Inline(_)) {
            let prev = core::mem::replace(slot, AttachedTape::Inline(TreeTape::new(&[])));
            if let AttachedTape::Inline(t) = prev {
                *slot = AttachedTape::Owned(Arc::new(t));
            }
        }
        Some(slot.clone())
    }

    /// Returns the optional attached [`crate::model::facts::TreeFacts`] for `tape_id`.
    #[inline]
    #[must_use]
    pub fn tape_facts(&self, tape_id: u32) -> Option<&'src crate::model::facts::TreeFacts> {
        self.tape_facts.get(tape_id as usize).copied().flatten()
    }

    fn decode_tape_scalar(&mut self, tape: &TreeTape<'_>, node: Node, tmp: &mut Vec<u8>) -> VH {
        if let Some(h) = decode_tree_scalar_inline(tape, node) {
            return h;
        }
        match node.kind() {
            Some(NK::Number) => core::str::from_utf8(tape.raw_bytes(node).unwrap_or(&[]))
                .ok()
                .map_or(VH::NULL, |s| {
                    if (node.flags() & node_flags::HAS_FRAC_OR_EXP) == 0 {
                        if let Ok(v) = s.parse::<i64>() {
                            return VH::from_i64(v);
                        }
                        if self.num_mode != NumMode::JqBigInt {
                            if let Ok(v) = s.parse::<u64>() {
                                return VH::from_u64(v);
                            }
                            if let Ok(v) = s.parse::<i128>() {
                                return self.alloc_decimal128(v, 38, 0);
                            }
                        } else if let Some(bi) = BigIntVal::parse_decimal_ascii(s) {
                            return self.alloc_bigint(bi);
                        }
                    }
                    s.parse::<f64>().map_or(VH::NULL, |f| {
                        VH::from_f64(if self.num_mode == NumMode::JqBigInt && f.is_infinite() {
                            if f.is_sign_negative() {
                                -f64::MAX
                            } else {
                                f64::MAX
                            }
                        } else {
                            f
                        })
                    })
                }),
            Some(NK::Bytes) => self.alloc_owned_bytes(tape.raw_bytes(node).unwrap_or(&[])),
            _ => {
                if !self.chunk_src.is_empty()
                    && (node.flags() & node_flags::NEEDS_DECODE) == 0
                    && let Some(raw) = tape.raw_bytes(node)
                    && let Some(off) = subslice_offset(self.chunk_src, raw)
                    && let (Ok(o), Ok(l)) = (u32::try_from(off), u32::try_from(raw.len()))
                {
                    return self.alloc_chunk_str(o, l);
                }
                let bytes = tape_key_bytes(tape, node, tmp).to_vec();
                self.alloc_owned_str(&bytes)
            }
        }
    }

    #[inline]
    pub(crate) fn tree_node_to_handle(&mut self, tid: u32, nidx: u32) -> VH {
        let mut owned_key: Option<Vec<u8>> = None;
        let chunk_span = if let Some(tv) = self.tape_view(tid) {
            let Some(&node) = tv.nodes.get(nidx as usize) else {
                return VH::NULL;
            };
            if node.role() == Some(NodeRole::Key) && node.kind() != Some(NK::String) {
                let mut tmp = Vec::new();
                let kb = tv.key_bytes(node, &mut tmp);
                if let Some(h) = VH::try_str_inline(kb) {
                    return h;
                }
                owned_key = Some(kb.to_vec());
                None
            } else if node.is_container() {
                return VH::from_tree_node(tid, nidx);
            } else if let Some(h) = tv.decode_scalar_inline(node) {
                return h;
            } else if node.kind() == Some(NK::String)
                && (node.flags() & node_flags::NEEDS_DECODE) == 0
                && !self.chunk_src.is_empty()
                && let Some(raw) = tv.raw_bytes(node)
                && let Some(off) = subslice_offset(self.chunk_src, raw)
                && let (Ok(o), Ok(l)) = (u32::try_from(off), u32::try_from(raw.len()))
            {
                Some((o, l))
            } else {
                None
            }
        } else {
            return VH::NULL;
        };
        if let Some(kb) = owned_key {
            return self.alloc_owned_str(&kb);
        }
        if let Some((o, l)) = chunk_span {
            return self.alloc_chunk_str(o, l);
        }
        let Some(att) = self.clone_attached_tape(tid) else {
            return VH::NULL;
        };
        let tape = att.as_tape();
        let Some(&node) = tape.nodes().get(nidx as usize) else {
            return VH::NULL;
        };
        self.decode_tape_scalar(tape, node, &mut Vec::new())
    }

    #[inline]
    pub(crate) fn unbox_tree_scalar(&mut self, h: VH) -> VH {
        if let Some((tid, nidx)) = h.as_tree_node()
            && self
                .tape_view(tid)
                .and_then(|tv| tv.nodes.get(nidx as usize))
                .is_some_and(|n| !n.is_container())
        {
            return self.tree_node_to_handle(tid, nidx);
        }
        h
    }

    pub(crate) fn promote_tape_node_owned(
        &mut self,
        tape: &TreeTape<'_>,
        root_idx: usize,
    ) -> Result<VH, &'static str> {
        enum Frame {
            Arr(usize, usize, Vec<VH>),
            Obj(
                usize,
                usize,
                Vec<(VH, VH)>,
                BTreeMap<Vec<u8>, usize>,
                Option<(Vec<u8>, VH)>,
            ),
        }
        let nodes = tape.nodes();
        let Some(&root) = nodes.get(root_idx) else {
            return Ok(VH::NULL);
        };
        let mut tmp = Vec::new();
        if !matches!(root.kind(), Some(NK::Array | NK::Object)) {
            return Ok(self.decode_tape_scalar(tape, root, &mut tmp));
        }
        let mk = |idx: usize| {
            let end = idx.saturating_add(nodes[idx].n() as usize).min(nodes.len());
            if nodes[idx].kind() == Some(NK::Array) {
                Frame::Arr(idx + 1, end, Vec::new())
            } else {
                Frame::Obj(idx + 1, end, Vec::new(), BTreeMap::new(), None)
            }
        };
        let mut stack = vec![mk(root_idx)];
        loop {
            let next_child = match stack.last_mut().unwrap() {
                Frame::Arr(cur, end, _) if *cur < *end => {
                    let c = *cur;
                    *cur = tape_next_sibling(nodes, c);
                    Some(c)
                }
                Frame::Obj(cur, end, _, _, pending) if *cur + 1 < *end => {
                    let (ki, vi) = (*cur, *cur + 1);
                    *cur = tape_next_sibling(nodes, vi);
                    let kb = tape_key_bytes(tape, nodes[ki], &mut tmp).to_vec();
                    let kh = self.alloc_owned_str(&kb);
                    *pending = Some((kb, kh));
                    Some(vi)
                }
                _ => None,
            };
            let produced = if let Some(ci) = next_child {
                if matches!(nodes[ci].kind(), Some(NK::Array | NK::Object)) {
                    if stack.len() >= MAX_JSON_DEPTH {
                        return Err("Exceeds the depth limit");
                    }
                    stack.push(mk(ci));
                    continue;
                }
                self.decode_tape_scalar(tape, nodes[ci], &mut tmp)
            } else {
                let h = match stack.pop().unwrap() {
                    Frame::Arr(_, _, es) => self.alloc_array(es),
                    Frame::Obj(_, _, es, _, _) => self.alloc_object(es),
                };
                if stack.is_empty() {
                    return Ok(h);
                }
                h
            };
            match stack.last_mut().unwrap() {
                Frame::Arr(_, _, es) => es.push(produced),
                Frame::Obj(_, _, es, seen, pending) => {
                    let (kb, kh) = pending.take().unwrap();
                    if let Some(&pos) = seen.get(&kb) {
                        es[pos].1 = produced;
                    } else {
                        seen.insert(kb, es.len());
                        es.push((kh, produced));
                    }
                }
            }
        }
    }

    pub(crate) fn promote_tree_node_owned(&mut self, h: VH) -> Result<VH, &'static str> {
        let Some((tid, nidx)) = h.as_tree_node() else {
            return Ok(h);
        };
        let Some(att) = self.clone_attached_tape(tid) else {
            return Ok(h);
        };
        self.promote_tape_node_owned(att.as_tape(), nidx as usize)
    }

    fn push_chunked_slice(buffers: &mut Vec<BufferBacking<'src>>, slice: &'src [u8]) -> (u32, u32) {
        let base = buffers.len() as u32;
        if slice.is_empty() {
            buffers.push(BufferBacking::Borrowed(slice));
        } else {
            buffers.extend(
                slice
                    .chunks(MAX_BUFFER_CHUNK_BYTES)
                    .map(BufferBacking::Borrowed),
            );
        }
        (base, buffers.len() as u32 - base)
    }

    fn push_buf_checked(&mut self, buf: BufferBacking<'src>) -> u32 {
        let idx = u32::try_from(self.buffers.len()).expect("VmStore buffers exceeded u32::MAX");
        assert!(idx <= i32::MAX as u32, "VmStore buffers exceeded i32::MAX");
        self.buffers.push(buf);
        idx
    }

    /// Registers every [`BufferBacking`] from a `VectorBatch` into `self.buffers` zero-copy.
    pub fn register_batch_buffers(&mut self, batch_bufs: &[BufferBacking<'src>]) -> BufIdxRemap {
        let mut remap = BufIdxRemap::new();
        for buf in batch_bufs {
            let idx = self.push_buf_checked(buf.clone());
            remap.push(idx);
        }
        remap
    }

    /// Converts a [`StringView`] from a registered batch into a [`ValueHandle`] zero-copy.
    #[inline]
    #[must_use]
    pub fn from_string_view(
        &self,
        sv: StringView,
        remap: &BufIdxRemap,
        is_binary: bool,
    ) -> ValueHandle {
        VH::from_inline_string_view(sv, is_binary).unwrap_or_else(|| {
            Self::make_span(
                if is_binary {
                    VT::BytesSpan
                } else {
                    VT::StrSpan
                },
                remap.get(sv.buf_idx().unwrap_or(0)),
                sv.offset().unwrap_or(0),
                sv.len() as u32,
            )
        })
    }

    /// Flushes `active_scratch` into `self.buffers[id]` as a shared `BufferBacking::Owned`.
    pub fn flush_active_scratch_with_budget(
        &mut self,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Result<(), EngineError> {
        let Some(id) = self.active_scratch_id.take() else {
            return Ok(());
        };
        let flushed = core::mem::take(&mut self.active_scratch);
        let len = flushed.len();
        if let Some(acct) = budget
            && len > 0
        {
            if !acct.try_reserve(len) {
                (self.active_scratch, self.active_scratch_id) = (flushed, Some(id));
                return Err(EngineError::OutOfMemory);
            }
            self.tracked_flushed_scratch_bytes =
                self.tracked_flushed_scratch_bytes.saturating_add(len);
            self.buffers[id as usize] = BufferBacking::from_tracked(Arc::new(
                TrackedBuf::with_budget(flushed, len, Arc::clone(acct)),
            ));
        } else {
            self.untracked_flushed_scratch_bytes =
                self.untracked_flushed_scratch_bytes.saturating_add(len);
            self.buffers[id as usize] = BufferBacking::from_vec(flushed);
        }
        Ok(())
    }

    /// Flushes any open `active_scratch` into an untracked `BufferBacking::Owned`.
    #[inline]
    pub fn flush_active_scratch(&mut self) {
        let _ = self.flush_active_scratch_with_budget(None);
    }

    fn ensure_scratch_slab(&mut self, needed: usize, forbid_realloc_id: Option<u32>) -> u32 {
        self.allocs_since_check = self.allocs_since_check.saturating_add(1);
        let fit = self.active_scratch_id.is_some_and(|id| {
            let (len, cap) = (self.active_scratch.len(), self.active_scratch.capacity());
            len.saturating_add(needed) <= MAX_BUFFER_CHUNK_BYTES
                && (len + needed <= cap
                    || (cap < MAX_SCRATCH_GROW_CAP && Some(id) != forbid_realloc_id))
        });
        if !fit {
            self.flush_active_scratch();
            let cap = self
                .next_scratch_cap
                .max(needed)
                .min(MAX_BUFFER_CHUNK_BYTES);
            self.next_scratch_cap = self
                .next_scratch_cap
                .saturating_mul(2)
                .min(MAX_SCRATCH_GROW_CAP);
            let id = self.push_buf_checked(BufferBacking::Borrowed(&[]));
            (self.active_scratch, self.active_scratch_id) = (Vec::with_capacity(cap), Some(id));
        }
        self.active_scratch_id.unwrap()
    }

    fn alloc_scratch(&mut self, bytes: &[u8]) -> (u32, u32) {
        let id = self.ensure_scratch_slab(bytes.len(), None);
        let off = self.active_scratch.len() as u32;
        self.active_scratch.extend_from_slice(bytes);
        (id, off)
    }

    /// Returns `offset..offset + len` within `buf_id`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get_span(&self, buf_id: u32, offset: u32, len: u32) -> Option<&[u8]> {
        resolve_span(
            &self.buffers,
            &self.active_scratch,
            self.active_scratch_id,
            buf_id,
            offset,
            len,
        )
    }

    /// Resolves any string, binary, or variant-ref [`ValueHandle`] to its byte slice.
    #[inline]
    #[must_use]
    pub fn str_bytes<'a>(&'a self, h: &'a ValueHandle) -> &'a [u8] {
        resolve_handle_bytes(
            &self.buffers,
            &self.active_scratch,
            self.active_scratch_id,
            h,
        )
    }

    /// Zero-allocation borrow of a UTF-8 string handle (`StrInline` or `StrSpan`).
    #[inline]
    #[must_use]
    pub fn str_ref<'a>(&'a self, h: &'a ValueHandle) -> Option<&'a str> {
        matches!(h.tag(), VT::StrInline | VT::StrSpan)
            .then(|| core::str::from_utf8(self.str_bytes(h)).ok())
            .flatten()
    }

    /// Total byte length across all owned scratch slabs (flushed + active).
    #[inline]
    #[must_use]
    pub fn scratch_bytes(&self) -> usize {
        self.untracked_flushed_scratch_bytes
            .saturating_add(self.tracked_flushed_scratch_bytes)
            .saturating_add(self.active_scratch.len())
    }

    fn alloc_owned_slice(&mut self, bytes: &[u8], bin: bool) -> VH {
        let inl = if bin {
            VH::try_bytes_inline(bytes)
        } else {
            VH::try_str_inline(bytes)
        };
        inl.unwrap_or_else(|| {
            let (id, off) = self.alloc_scratch(bytes);
            Self::make_span(
                if bin { VT::BytesSpan } else { VT::StrSpan },
                id,
                off,
                bytes.len() as u32,
            )
        })
    }

    /// Interns owned UTF-8 bytes into an inline `<= 12 B` handle or scratch span.
    #[inline]
    pub fn alloc_owned_str(&mut self, bytes: &[u8]) -> ValueHandle {
        self.alloc_owned_slice(bytes, false)
    }

    /// Interns owned binary bytes into an inline `<= 12 B` handle or scratch span.
    #[inline]
    pub fn alloc_owned_bytes(&mut self, bytes: &[u8]) -> ValueHandle {
        self.alloc_owned_slice(bytes, true)
    }

    /// Interns Parquet VARIANT v1 encoded bytes into a `ValueTag::VariantRef` handle.
    #[inline]
    pub fn alloc_variant_ref(&mut self, bytes: &[u8]) -> ValueHandle {
        let (id, off) = self.alloc_scratch(bytes);
        VH::from_variant_ref(id, off, bytes.len() as u32)
    }

    /// Interns Parquet VARIANT v1 `(metadata, value)` in length-prefixed framing.
    pub fn alloc_variant_ref_framed(&mut self, metadata: &[u8], value: &[u8]) -> ValueHandle {
        let meta = if metadata.is_empty() {
            &VARIANT_EMPTY_METADATA[..]
        } else {
            metadata
        };
        let total = 4 + meta.len() + value.len();
        let id = self.ensure_scratch_slab(total, None);
        let off = self.active_scratch.len() as u32;
        self.active_scratch
            .extend_from_slice(&(meta.len() as u32).to_le_bytes());
        self.active_scratch.extend_from_slice(meta);
        self.active_scratch.extend_from_slice(value);
        VH::from_variant_ref(id, off, total as u32)
    }

    /// Creates a zero-copy string handle referencing `off..off + len` inside the active chunk.
    #[inline]
    pub fn alloc_chunk_str(&mut self, off: u32, len: u32) -> ValueHandle {
        let start = off as usize;
        let Some(slice) = self
            .chunk_src
            .get(start..start.saturating_add(len as usize))
        else {
            return VH::NULL;
        };
        if let Some(inl) = VH::try_str_inline(slice) {
            return inl;
        }
        let (win, local) = (
            start / MAX_BUFFER_CHUNK_BYTES,
            start % MAX_BUFFER_CHUNK_BYTES,
        );
        if local.saturating_add(len as usize) <= MAX_BUFFER_CHUNK_BYTES
            && (win as u32) < self.chunk_buf_count
        {
            VH::from_str_span(self.chunk_base_buf + win as u32, local as u32, len)
        } else {
            self.alloc_owned_str(slice)
        }
    }

    store_alloc! {
        /// Allocates an array container in [`ValueArena`].
        alloc_array(elems: Vec<ValueHandle>),
        /// Allocates an object container in [`ValueArena`].
        alloc_object(entries: Vec<(ValueHandle, ValueHandle)>),
        /// Allocates a 128-bit scaled decimal in [`ValueArena`].
        alloc_decimal128(value: i128, precision: u8, scale: i8),
        /// Allocates an arbitrary-precision signed integer in [`ValueArena`].
        alloc_bigint(value: BigIntVal),
    }

    pub(crate) fn alloc_variant_subvalue_from_buf(
        &mut self,
        bid: u32,
        mo: u32,
        ml: u32,
        ro: u32,
        rl: u32,
    ) -> VH {
        let total = 4usize
            .saturating_add(ml as usize)
            .saturating_add(rl as usize);
        let dst_id = self.ensure_scratch_slab(total, Some(bid));
        let dst_off = self.active_scratch.len() as u32;
        self.active_scratch.extend_from_slice(&ml.to_le_bytes());
        let (mr, rr) = (
            mo as usize..mo as usize + ml as usize,
            ro as usize..ro as usize + rl as usize,
        );
        if Some(bid) == self.active_scratch_id {
            self.active_scratch.extend_from_within(mr);
            self.active_scratch.extend_from_within(rr);
        } else {
            let src = self.buffers[bid as usize].as_slice();
            self.active_scratch.extend_from_slice(&src[mr]);
            self.active_scratch.extend_from_slice(&src[rr]);
        }
        VH::from_variant_ref(dst_id, dst_off, total as u32)
    }

    #[inline]
    pub(super) fn decode_inline_variant_prim(vref: VariantRef<'_>) -> Option<VH> {
        Some(match vref {
            VariantRef::Null => VH::NULL,
            VariantRef::Bool(v) => VH::from_bool(v),
            VariantRef::Int8(v) => VH::from_i64(i64::from(v)),
            VariantRef::Int16(v) => VH::from_i64(i64::from(v)),
            VariantRef::Int32(v) => VH::from_i64(i64::from(v)),
            VariantRef::Int64(v) => VH::from_i64(v),
            VariantRef::Float64(v) => VH::from_f64(v),
            VariantRef::Decimal4 { value, scale } => VH::from_decimal64(i64::from(value), 9, scale),
            VariantRef::Decimal8 { value, scale } => VH::from_decimal64(value, 18, scale),
            VariantRef::Date32(d) => VH::from_date32(d),
            VariantRef::Timestamp64 { ticks, tz_id, unit } => {
                VH::from_timestamp64(ticks, tz_id, unit)
            }
            _ => return None,
        })
    }

    pub(crate) fn intern_variant_decoded(
        &mut self,
        meta: &[u8],
        raw: &[u8],
        framed: Option<&[u8]>,
    ) -> VH {
        let Some(vref) = VariantRef::decode(meta, raw) else {
            return VH::NULL;
        };
        if let Some(h) = Self::decode_inline_variant_prim(vref) {
            return h;
        }
        match vref {
            VariantRef::Decimal16 { value, scale } => self.alloc_decimal128(value, 38, scale),
            VariantRef::Str(s) => self.alloc_owned_str(s),
            VariantRef::Binary(s) => self.alloc_owned_bytes(s),
            VariantRef::Array(_) | VariantRef::Object(_) => match framed {
                Some(f) => self.alloc_variant_ref(f),
                None => self.alloc_variant_ref_framed(meta, raw),
            },
            _ => VH::NULL,
        }
    }

    /// Reads physical row `row` directly from `col` into a [`ValueHandle`].
    pub fn from_column_row(&mut self, col: &ColumnVector<'src>, row: usize) -> ValueHandle {
        if !col.is_valid(row) {
            return if col.is_absent(row) {
                VH::ABSENT
            } else {
                VH::NULL
            };
        }
        match &col.data {
            ColumnData::FlatU64(v) => VH::from_u64(v[row]),
            ColumnData::StringView { views, buffers } => self.alloc_owned_slice(
                views[row].as_bytes(buffers),
                matches!(col.logical_type, LogicalType::Binary),
            ),
            ColumnData::Dictionary { keys, values } => self.from_column_row(values, keys.get(row)),
            ColumnData::Variant(vc) => {
                self.intern_variant_decoded(vc.meta_for_row(row), vc.raw_value(row), None)
            }
            ColumnData::Struct { fields, .. } => {
                let es = fields
                    .iter()
                    .map(|(n, fc)| {
                        (
                            self.alloc_owned_str(n.as_bytes()),
                            self.from_column_row(fc, row),
                        )
                    })
                    .collect();
                self.alloc_object(es)
            }
            ColumnData::List { offsets, values } => {
                let es = (offsets[row] as usize..offsets[row + 1] as usize)
                    .map(|i| self.from_column_row(values, i))
                    .collect();
                self.alloc_array(es)
            }
            ColumnData::Constant { value, .. } => self.from_scalar(value),
            _ => self.from_scalar(&col.slice_row_typed_scalar(row)),
        }
    }

    /// Marks an arena slot handle as `ARENA_FLAG_SHARED`.
    #[inline]
    pub fn mark_shared(&mut self, val: ValueHandle) {
        self.arena.mark_shared(val);
    }

    /// Converts an owned [`ScalarValue`] into a [`ValueHandle`] losslessly.
    pub fn from_scalar(&mut self, val: &ScalarValue) -> ValueHandle {
        match val {
            ScalarValue::Null => VH::NULL,
            ScalarValue::Absent => VH::ABSENT,
            &ScalarValue::Bool(b) => VH::from_bool(b),
            &ScalarValue::Int32(n) => VH::from_i64(i64::from(n)),
            &ScalarValue::Int64(n) => VH::from_i64(n),
            &ScalarValue::UInt64(n) => VH::from_u64(n),
            &ScalarValue::Date32(d) => VH::from_date32(d),
            &ScalarValue::Timestamp64 { ticks, tz_id, unit } => {
                VH::from_timestamp64(ticks, tz_id, unit)
            }
            &ScalarValue::Int128(n) => i64::try_from(n)
                .map_or_else(|_| self.alloc_bigint(BigIntVal::from_i128(n)), VH::from_i64),
            &ScalarValue::Decimal128 {
                value,
                precision,
                scale,
            } => {
                if precision <= 18
                    && let Ok(v) = i64::try_from(value)
                {
                    VH::from_decimal64(v, precision, scale)
                } else {
                    self.alloc_decimal128(value, precision, scale)
                }
            }
            &ScalarValue::Float64(f) => VH::from_f64(f),
            ScalarValue::Utf8(s) => self.alloc_owned_str(s.as_bytes()),
            ScalarValue::Binary(b) => self.alloc_owned_bytes(b),
            ScalarValue::Variant(b) => decode_variant_framed(b).map_or(VH::NULL, |(m, r)| {
                self.intern_variant_decoded(m, r, Some(b))
            }),
            ScalarValue::Struct(fs) => {
                let es = fs
                    .iter()
                    .map(|(n, v)| (self.alloc_owned_str(n.as_bytes()), self.from_scalar(v)))
                    .collect();
                self.alloc_object(es)
            }
            ScalarValue::List(items) => {
                let es = items.iter().map(|v| self.from_scalar(v)).collect();
                self.alloc_array(es)
            }
        }
    }

    /// Looks up `key` in object slot `obj_slot` in O(1) once indexed (`> 16` entries).
    pub fn get_object_field(&mut self, obj_slot: u32, key: &[u8]) -> Option<ValueHandle> {
        let (bufs, sc, sid, seed) = (
            &self.buffers,
            &self.active_scratch,
            self.active_scratch_id,
            self.arena.hash_seed(),
        );
        let (shared, before, after, val) = {
            let slot = self.arena.slot_mut(obj_slot)?;
            let ASK::Object(obj) = &mut slot.kind else {
                return None;
            };
            let before = obj.estimated_bytes();
            let pos = obj.lookup_or_index(key, seed, |b, o, l| {
                resolve_span(bufs, sc, sid, b, o, l).unwrap_or(&[])
            });
            (
                (slot.flags & ARENA_FLAG_SHARED) != 0,
                before,
                obj.estimated_bytes(),
                pos.map(|p| obj.entries[p].1),
            )
        };
        if after != before {
            self.arena.note_bytes_delta(before, after);
        }
        let val = val?;
        if shared {
            self.arena.mark_shared(val);
        }
        Some(val)
    }

    #[inline]
    pub(crate) fn get_array_elem(&mut self, arr_slot: u32, idx: usize) -> Option<VH> {
        let (shared, val) = {
            let slot = self.arena.slot(arr_slot)?;
            let ASK::Array(v) = &slot.kind else {
                return None;
            };
            ((slot.flags & ARENA_FLAG_SHARED) != 0, *v.get(idx)?)
        };
        if shared {
            self.arena.mark_shared(val);
        }
        Some(val)
    }

    fn mutate_array(&mut self, s: u32, f: impl FnOnce(&mut Vec<VH>) -> usize) -> VH {
        self.allocs_since_check = self.allocs_since_check.saturating_add(1);
        let t = self.arena.prepare_array_write(s);
        let added = match self.arena.slot_mut(t).map(|sl| &mut sl.kind) {
            Some(ASK::Array(v)) => f(v),
            _ => 0,
        };
        if added > 0 {
            self.arena.note_bytes_delta(0, added);
        }
        VH::from_arena_array(t)
    }

    pub(crate) fn array_push(&mut self, s: u32, e: VH) -> VH {
        self.mutate_array(s, |v| {
            v.push(e);
            16
        })
    }
    pub(crate) fn array_extend(&mut self, s: u32, extra: &[VH]) -> VH {
        self.mutate_array(s, |v| {
            v.extend_from_slice(extra);
            extra.len().saturating_mul(16)
        })
    }
    pub(crate) fn array_set(&mut self, s: u32, idx: usize, val: VH) -> VH {
        self.mutate_array(s, |v| {
            let b = v.len();
            if idx >= b {
                v.resize(idx + 1, VH::NULL);
            }
            v[idx] = val;
            v.len().saturating_sub(b).saturating_mul(16)
        })
    }

    pub(crate) fn array_remove(&mut self, s: u32, idx: usize) -> VH {
        self.mutate_array(s, |v| {
            if idx < v.len() {
                v.remove(idx);
            }
            0
        })
    }

    pub(crate) fn set_object_field_bytes(&mut self, obj_slot: u32, kb: &[u8], val: VH) -> VH {
        let key = self.alloc_owned_str(kb);
        self.set_object_field(obj_slot, key, val)
    }

    /// Sets `key` to `new_val` on object slot `obj_slot` with `SHARED` COW and lazy indexing.
    pub fn set_object_field(
        &mut self,
        obj_slot: u32,
        key: ValueHandle,
        new_val: ValueHandle,
    ) -> ValueHandle {
        self.allocs_since_check = self.allocs_since_check.saturating_add(1);
        let t = self.arena.prepare_object_write(obj_slot);
        let (bufs, sc, sid, seed) = (
            &self.buffers,
            &self.active_scratch,
            self.active_scratch_id,
            self.arena.hash_seed(),
        );
        let delta = self.arena.slot_mut(t).and_then(|s| match &mut s.kind {
            ASK::Object(obj) => {
                let before = obj.estimated_bytes();
                let kb = resolve_handle_bytes(bufs, sc, sid, &key);
                obj.set_entry(kb, key, new_val, seed, |b, o, l| {
                    resolve_span(bufs, sc, sid, b, o, l).unwrap_or(&[])
                });
                Some((before, obj.estimated_bytes()))
            }
            _ => None,
        });
        if let Some((b, a)) = delta {
            self.arena.note_bytes_delta(b, a);
        }
        VH::from_arena_object(t)
    }

    pub(crate) fn remove_object_field_bytes(&mut self, obj_slot: u32, kb: &[u8]) -> VH {
        self.allocs_since_check = self.allocs_since_check.saturating_add(1);
        let t = self.arena.prepare_object_write(obj_slot);
        let (bufs, sc, sid) = (&self.buffers, &self.active_scratch, self.active_scratch_id);
        let delta = self.arena.slot_mut(t).and_then(|s| match &mut s.kind {
            ASK::Object(obj) => {
                let (before, old) = (obj.estimated_bytes(), obj.entries.len());
                obj.entries
                    .retain(|(k, _)| resolve_handle_bytes(bufs, sc, sid, k) != kb);
                if obj.entries.len() != old {
                    obj.invalidate_index();
                }
                Some((before, obj.estimated_bytes()))
            }
            _ => None,
        });
        if let Some((b, a)) = delta {
            self.arena.note_bytes_delta(b, a);
        }
        VH::from_arena_object(t)
    }

    pub(crate) fn concat_str_handles(&mut self, lhs: VH, rhs: VH) -> VH {
        let (l_len, r_len) = (self.str_bytes(&lhs).len(), self.str_bytes(&rhs).len());
        if r_len == 0 {
            return lhs;
        }
        if l_len == 0 {
            return rhs;
        }
        if lhs.tag() == VT::StrSpan
            && let Some(sid) = self.active_scratch_id
            && let Some((bid, off, len)) = lhs.as_span()
            && bid == sid
            && (off as usize).saturating_add(len as usize) == self.active_scratch.len()
            && self.active_scratch.len().saturating_add(r_len) <= MAX_BUFFER_CHUNK_BYTES
            && (len as usize).saturating_add(r_len) <= u32::MAX as usize
        {
            if r_len <= 64 {
                let mut buf = [0u8; 64];
                buf[..r_len].copy_from_slice(self.str_bytes(&rhs));
                self.active_scratch.extend_from_slice(&buf[..r_len]);
            } else {
                let rb = self.str_bytes(&rhs).to_vec();
                self.active_scratch.extend_from_slice(&rb);
            }
            return Self::make_span(VT::StrSpan, bid, off, len + r_len as u32);
        }
        let mut out = Vec::with_capacity(l_len + r_len);
        out.extend_from_slice(self.str_bytes(&lhs));
        out.extend_from_slice(self.str_bytes(&rhs));
        self.alloc_owned_str(&out)
    }

    /// Reports estimated untracked heap bytes owned by this store (arena + untracked scratch).
    #[inline]
    #[must_use]
    pub fn estimated_owned_bytes(&self) -> usize {
        self.arena
            .estimated_bytes()
            .saturating_add(self.untracked_flushed_scratch_bytes)
            .saturating_add(self.active_scratch.len())
    }

    /// Updates a persistent [`MemoryReservation`] with this store's current owned memory footprint.
    #[inline]
    pub fn sync_reservation(&self, res: &mut MemoryReservation) -> Result<(), EngineError> {
        res.set_usage(self.estimated_owned_bytes())
    }

    #[inline]
    pub(super) fn make_span(tag: VT, bid: u32, off: u32, len: u32) -> VH {
        match tag {
            VT::BytesSpan => VH::from_bytes_span(bid, off, len),
            VT::VariantRef => VH::from_variant_ref(bid, off, len),
            _ => VH::from_str_span(bid, off, len),
        }
    }

    /// Allocates an immutable fact-annotated value slot in the arena.
    #[inline]
    pub fn alloc_annotated(&mut self, overlay: super::value::FactOverlay) -> VH {
        self.has_live_containers = true;
        self.allocs_since_check = self.allocs_since_check.saturating_add(1);
        self.arena.alloc_annotated(overlay)
    }

    /// Unwraps a [`super::ValueTag::Annotated`] handle to its underlying value handle.
    #[inline]
    #[must_use]
    pub fn unwrap_annotated(&self, h: VH) -> VH {
        if h.tag() == VT::Annotated
            && let Some(slot) = h.arena_slot()
            && let Some(ASK::Annotated(ov)) = self.arena.slot(slot).map(|s| &s.kind)
        {
            return ov.inner;
        }
        h
    }

    fn for_each_slot_handle(kind: &mut ASK, mut f: impl FnMut(&mut VH)) {
        match kind {
            ASK::Array(es) => es.iter_mut().for_each(&mut f),
            ASK::Object(o) => {
                o.entries.iter_mut().for_each(|(k, v)| {
                    f(k);
                    f(v);
                });
                o.invalidate_index();
            }
            ASK::Annotated(ov) => {
                f(&mut ov.inner);
                ov.facts.iter_mut().for_each(|(_, v)| f(v));
                ov.attrs.iter_mut().for_each(|(_, v)| f(v));
            }
            _ => {}
        }
    }

    fn detach_handle_in(&mut self, base: u32, count: u32, h: &mut VH) {
        if h.tag() == VT::TreeNode && (!self.tapes.is_empty() || self.has_active_line_tape()) {
            *h = self.promote_tree_node_owned(*h).unwrap_or(VH::NULL);
        } else if let Some((bid, off, len)) = h.as_span()
            && (base..base + count).contains(&bid)
        {
            let bytes = self.get_span(bid, off, len).unwrap_or(&[]).to_vec();
            let (nb, noff) = self.alloc_scratch(&bytes);
            *h = Self::make_span(h.tag(), nb, noff, len);
        }
    }

    fn detach_slot(&mut self, slot_idx: usize) {
        let Some(slot) = self.arena.slot_mut(slot_idx as u32) else {
            return;
        };
        let mut kind = core::mem::replace(&mut slot.kind, ASK::Array(Vec::new()));
        let (base, count) = (self.chunk_base_buf, self.chunk_buf_count);
        Self::for_each_slot_handle(&mut kind, |h| self.detach_handle_in(base, count, h));
        if let Some(slot) = self.arena.slot_mut(slot_idx as u32) {
            (slot.kind, slot.flags) = (kind, slot.flags | ARENA_FLAG_OLD);
        }
    }

    /// Linear `O(writes + allocs)` chunk-boundary detach driving all live roots through a visitor.
    pub fn detach_and_rebind_with_visitor<'next>(
        mut self,
        next_chunk: &'next [u8],
        mut visit_roots: impl FnMut(&mut dyn FnMut(&mut ValueHandle)),
    ) -> VmStore<'next> {
        // Detaching clears chunk_src first so promoted TreeNode strings > 12 B always copy
        // into owned scratch instead of borrowing dying chunk buffers.
        self.chunk_src = &[];
        let (base, count) = (self.chunk_base_buf, self.chunk_buf_count);
        if self.has_live_containers {
            for id in self.arena.take_dirty_old_slots() {
                self.detach_slot(id as usize);
            }
            for id in self.arena.alloc_watermark()..self.arena.len() {
                self.detach_slot(id);
            }
        }
        visit_roots(&mut |h| self.detach_handle_in(base, count, h));
        if self.has_live_containers {
            self.arena.seal_chunk();
        }
        let old_end = (base + count) as usize;
        let mut next_bufs: Vec<BufferBacking<'next>> = self
            .buffers
            .into_iter()
            .enumerate()
            .map(|(i, bk)| match bk {
                _ if (base as usize..old_end).contains(&i) => BufferBacking::Borrowed(&[]),
                BufferBacking::Owned { buf, offset, len } => {
                    BufferBacking::Owned { buf, offset, len }
                }
                BufferBacking::Borrowed([]) => BufferBacking::Borrowed(&[]),
                BufferBacking::Borrowed(s) => BufferBacking::from_vec(s.to_vec()),
            })
            .collect();
        let mut new_chunks = Vec::new();
        let (_, new_count) = VmStore::push_chunked_slice(&mut new_chunks, next_chunk);
        let new_base = if new_count <= count && old_end <= next_bufs.len() {
            next_bufs[base as usize..base as usize + new_count as usize]
                .clone_from_slice(&new_chunks);
            if old_end == next_bufs.len() {
                next_bufs.truncate((base + new_count) as usize);
            }
            base
        } else {
            if old_end == next_bufs.len() {
                next_bufs.truncate(base as usize);
            }
            let b = u32::try_from(next_bufs.len()).expect("VmStore buffers exceeded u32::MAX");
            assert!(
                b.saturating_add(new_count) <= i32::MAX as u32,
                "VmStore buffers exceeded i32::MAX"
            );
            next_bufs.extend(new_chunks);
            b
        };
        VmStore {
            buffers: next_bufs,
            active_scratch: self.active_scratch,
            active_scratch_id: self.active_scratch_id,
            next_scratch_cap: self.next_scratch_cap,
            untracked_flushed_scratch_bytes: self.untracked_flushed_scratch_bytes,
            tracked_flushed_scratch_bytes: self.tracked_flushed_scratch_bytes,
            allocs_since_check: self.allocs_since_check,
            arena: self.arena,
            tapes: Vec::new(),
            tape_facts: Vec::new(),
            #[cfg(feature = "fmt-json")]
            warm_gaps: None,
            #[cfg(feature = "fmt-json")]
            json_tier: self.json_tier,
            #[cfg(feature = "fmt-json")]
            line_src: &[],
            #[cfg(feature = "fmt-json")]
            line_nodes: Vec::new(),
            #[cfg(feature = "fmt-json")]
            line_frames: Vec::new(),
            #[cfg(feature = "fmt-json")]
            line_counts: Vec::new(),
            #[cfg(feature = "fmt-json")]
            line_root_close: 0,
            #[cfg(feature = "fmt-json")]
            line_active: false,
            #[cfg(feature = "fmt-json")]
            line_materialized_tid: None,
            chunk_base_buf: new_base,
            chunk_buf_count: new_count,
            chunk_src: next_chunk,
            has_live_containers: self.has_live_containers,
            compaction_threshold_bytes: self.compaction_threshold_bytes,
            compactions_run: self.compactions_run,
            consts_gen: self.consts_gen,
            row_resets: self.row_resets,
            num_mode: self.num_mode,
        }
    }

    /// Mid-chunk copying compaction tracing all live roots through a single unified visitor.
    pub fn compact_if_needed_with_visitor(
        &mut self,
        force: bool,
        mut visit_roots: impl FnMut(&mut dyn FnMut(&mut ValueHandle)),
    ) -> bool {
        if !force && self.scratch_bytes() < self.compaction_threshold_bytes {
            return false;
        }
        self.compactions_run += 1;
        let (mut remap, mut new_slots, mut worklist) =
            (vec![None; self.arena.len()], Vec::new(), Vec::new());
        let mut new_bufs: Vec<BufferBacking<'src>> = Vec::new();
        let (new_base, new_count) = Self::push_chunked_slice(&mut new_bufs, self.chunk_src);
        let (mut new_sc, mut new_sid, mut new_flushed) = (Vec::new(), None, 0usize);
        let (old_base, old_count) = (self.chunk_base_buf, self.chunk_buf_count);
        let (old_bufs, old_sc, old_sid) =
            (&self.buffers, &self.active_scratch, self.active_scratch_id);

        let mut rewrite = |val: &mut VH, remap: &mut [Option<u32>], wl: &mut Vec<u32>| {
            if let Some(os) = val.arena_slot()
                && let Some(ent) = remap.get_mut(os as usize)
            {
                let id = *ent.get_or_insert_with(|| {
                    let n = wl.len() as u32;
                    wl.push(os);
                    n
                });
                *val = val.with_arena_slot(id);
            } else if let Some((bid, off, len)) = val.as_span() {
                let (db, doff) = if (old_base..old_base + old_count).contains(&bid) {
                    (new_base + (bid - old_base), off)
                } else {
                    let bytes =
                        resolve_span(old_bufs, old_sc, old_sid, bid, off, len).unwrap_or(&[]);
                    if let Some(sid) = new_sid
                        && !new_sc.is_empty()
                        && new_sc.len().saturating_add(bytes.len()) > MAX_BUFFER_CHUNK_BYTES
                    {
                        let flushed = core::mem::take(&mut new_sc);
                        new_flushed = new_flushed.saturating_add(flushed.len());
                        new_bufs[sid as usize] = BufferBacking::from_vec(flushed);
                        new_sid = None;
                    }
                    let sid = *new_sid.get_or_insert_with(|| {
                        let id = new_bufs.len() as u32;
                        new_bufs.push(BufferBacking::Borrowed(&[]));
                        id
                    });
                    let noff = new_sc.len() as u32;
                    new_sc.extend_from_slice(bytes);
                    (sid, noff)
                };
                *val = Self::make_span(val.tag(), db, doff, len);
            }
        };

        visit_roots(&mut |v| rewrite(v, &mut remap, &mut worklist));
        let mut cur = 0;
        while cur < worklist.len() {
            let old_id = worklist[cur];
            cur += 1;
            if let Some(mut slot) = self.arena.slot(old_id).cloned() {
                Self::for_each_slot_handle(&mut slot.kind, |v| {
                    rewrite(v, &mut remap, &mut worklist)
                });
                slot.flags &= ARENA_FLAG_SHARED;
                new_slots.push(slot);
            }
        }
        self.arena.replace_compacted(new_slots);
        (self.buffers, self.active_scratch, self.active_scratch_id) = (new_bufs, new_sc, new_sid);
        (
            self.untracked_flushed_scratch_bytes,
            self.tracked_flushed_scratch_bytes,
            self.allocs_since_check,
        ) = (new_flushed, 0, 0);
        (
            self.chunk_base_buf,
            self.chunk_buf_count,
            self.has_live_containers,
        ) = (new_base, new_count, self.arena.has_live_containers);
        true
    }
}
