//! Persistent [`VmStore`] unifying backing storage onto `Vec<BufferBacking<'src>>` plus an
//! active scratch slab and [`ValueArena`] for `O(writes + allocs)` detach and O(1) remap.

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::engine::EngineError;
use crate::engine::budget::MemoryReservation;
use crate::host::Rng;
use crate::ir::NumMode;
use crate::model::columnar::{
    BudgetAccount, BufIdxRemap, BufferBacking, ColumnData, ColumnVector, LogicalType,
    MAX_BUFFER_CHUNK_BYTES, ScalarValue, StringView, TimeUnit, TrackedBuf, VARIANT_EMPTY_METADATA,
    VariantRef, decode_variant_framed,
};
use crate::model::{NodeKind, TreeTape, node_flags};

use super::value::{
    ARENA_FLAG_OLD, ARENA_FLAG_SHARED, ArenaSlot, ArenaSlotKind, BigIntVal, ValueArena,
    ValueHandle, ValueTag,
};

pub(crate) const DEFAULT_COMPACTION_THRESHOLD_BYTES: usize = 64 * 1024;
pub(crate) const MAX_JSON_DEPTH: usize = 10_000;
const MIN_SCRATCH_CAP: usize = 8 * 1024;
const MAX_SCRATCH_GROW_CAP: usize = 2 * 1024 * 1024;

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
    tapes: Vec<&'src TreeTape<'src>>,
    tape_facts: Vec<Option<&'src crate::model::facts::TreeFacts>>,
    chunk_base_buf: u32,
    chunk_buf_count: u32,
    chunk_src: &'src [u8],
    /// Fast-path flag: `false` on pure-scalar pipelines so chunk-boundary detach runs in O(1).
    pub has_live_containers: bool,
    /// Mid-chunk copying compaction threshold in owned scratch bytes.
    pub compaction_threshold_bytes: usize,
    /// Total mid-chunk copying compactions executed.
    pub compactions_run: u64,
    pub(crate) num_mode: NumMode,
}

#[inline]
fn resolve_span<'a>(
    buffers: &'a [BufferBacking<'_>],
    scratch: &'a [u8],
    scratch_id: Option<u32>,
    buf_id: u32,
    off: u32,
    len: u32,
) -> Option<&'a [u8]> {
    let slice = if Some(buf_id) == scratch_id {
        scratch
    } else {
        buffers.get(buf_id as usize)?.as_slice()
    };
    let s = off as usize;
    slice.get(s..s.checked_add(len as usize)?)
}

#[inline]
fn resolve_handle_bytes<'a>(
    buffers: &'a [BufferBacking<'_>],
    scratch: &'a [u8],
    scratch_id: Option<u32>,
    h: &'a ValueHandle,
) -> &'a [u8] {
    if let Some(inl) = h.inline_bytes() {
        inl
    } else if let Some((b, o, l)) = h.as_span() {
        resolve_span(buffers, scratch, scratch_id, b, o, l).unwrap_or(&[])
    } else {
        &[]
    }
}

pub(super) fn tape_key_bytes<'a>(
    tape: &'a TreeTape<'_>,
    kn: crate::model::Node,
    tmp: &'a mut Vec<u8>,
) -> &'a [u8] {
    if (kn.flags() & node_flags::NEEDS_DECODE) == 0 {
        tape.raw_bytes(kn).unwrap_or(&[])
    } else if let Some(Ok(())) = tape.decode_string(kn, tmp) {
        tmp.as_slice()
    } else {
        &[]
    }
}

#[inline]
pub(super) fn tape_next_sibling(nodes: &[crate::model::Node], idx: usize) -> usize {
    idx + if idx < nodes.len() && nodes[idx].is_container() {
        nodes[idx].n().max(1) as usize
    } else {
        1
    }
}

/// Decodes scalar [`TreeTape`] nodes that fit directly into an inline [`ValueHandle`] without
/// allocating into [`VmStore`] (`None` for containers, strings/bytes > 12B, or >u64 integers).
pub(super) fn decode_tree_scalar_inline(
    tape: &TreeTape<'_>,
    node: crate::model::Node,
) -> Option<ValueHandle> {
    Some(match node.kind()? {
        NodeKind::Null => ValueHandle::NULL,
        NodeKind::False => ValueHandle::from_bool(false),
        NodeKind::True => ValueHandle::from_bool(true),
        NodeKind::Int => ValueHandle::from_i64(node.lo() as i64),
        NodeKind::Uint => ValueHandle::from_u64(node.lo()),
        NodeKind::Float => ValueHandle::from_f64(f64::from_bits(node.lo())),
        NodeKind::Date32 => ValueHandle::from_date32(node.lo() as i32),
        NodeKind::Timestamp64 => {
            let unit = match (node.n() >> 16) as u8 {
                0 => TimeUnit::Second,
                1 => TimeUnit::Millisecond,
                3 => TimeUnit::Nanosecond,
                _ => TimeUnit::Microsecond,
            };
            ValueHandle::from_timestamp64(node.lo() as i64, (node.n() & 0xFFFF) as u16, unit)
        }
        NodeKind::Decimal64 => ValueHandle::from_decimal64(
            node.lo() as i64,
            (node.n() & 0xFF) as u8,
            ((node.n() >> 8) & 0xFF) as i8,
        ),
        NodeKind::Number => {
            let s = core::str::from_utf8(tape.raw_bytes(node)?).ok()?;
            if (node.flags() & node_flags::HAS_FRAC_OR_EXP) == 0 {
                if let Ok(v) = s.parse::<i64>() {
                    return Some(ValueHandle::from_i64(v));
                }
                if let Ok(v) = s.parse::<u64>() {
                    return Some(ValueHandle::from_u64(v));
                }
                return None;
            }
            ValueHandle::from_f64(s.parse::<f64>().ok()?)
        }
        _ => return None,
    })
}

#[inline]
pub(super) fn subslice_offset(outer: &[u8], sub: &[u8]) -> Option<usize> {
    let (os, ss) = (outer.as_ptr() as usize, sub.as_ptr() as usize);
    (ss >= os && ss.saturating_add(sub.len()) <= os + outer.len()).then_some(ss - os)
}

macro_rules! store_alloc {
    ($(#[doc = $d:expr] $fn_name:ident($($arg:ident : $ty:ty),*)),* $(,)?) => {
        $(
            #[doc = $d]
            #[inline]
            pub fn $fn_name(&mut self, $($arg: $ty),*) -> ValueHandle {
                self.allocs_since_check = self.allocs_since_check.saturating_add(1);
                self.has_live_containers = true;
                self.arena.$fn_name($($arg),*)
            }
        )*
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
            chunk_base_buf,
            chunk_buf_count,
            chunk_src,
            has_live_containers: false,
            compaction_threshold_bytes: DEFAULT_COMPACTION_THRESHOLD_BYTES,
            compactions_run: 0,
            num_mode: NumMode::JqBigInt,
        }
    }

    /// Configures an explicit 64-bit hash seed for [`ArenaObject`](super::ArenaObject) indices.
    #[inline]
    #[must_use]
    pub fn with_hash_seed(mut self, seed: u64) -> Self {
        self.arena.set_hash_seed(seed);
        self
    }

    /// Seeds [`ArenaObject`](super::ArenaObject) indices from a caller-provided [`Rng`].
    #[inline]
    pub fn seed_from_rng(&mut self, rng: &mut impl Rng) {
        self.arena.seed_from_rng(rng);
    }

    /// Attaches a zero-copy [`TreeTape`] to this store and returns its `tape_id` for
    /// [`ValueHandle::from_tree_node`].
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
        self.tapes.push(tape);
        self.tape_facts.push(facts);
        id
    }

    /// Returns the attached [`TreeTape`] for `tape_id`, if present.
    #[inline]
    #[must_use]
    pub fn tape(&self, tape_id: u32) -> Option<&'src TreeTape<'src>> {
        self.tapes.get(tape_id as usize).copied()
    }

    /// Returns the optional attached [`crate::model::facts::TreeFacts`] for `tape_id`.
    #[inline]
    #[must_use]
    pub fn tape_facts(&self, tape_id: u32) -> Option<&'src crate::model::facts::TreeFacts> {
        self.tape_facts.get(tape_id as usize).copied().flatten()
    }

    /// Decodes a scalar [`TreeTape`] node (non-container) directly into an owned [`ValueHandle`].
    fn decode_tape_scalar(
        &mut self,
        tape: &TreeTape<'_>,
        node: crate::model::Node,
        tmp: &mut Vec<u8>,
    ) -> ValueHandle {
        if node.kind() != Some(NodeKind::Number)
            && let Some(h) = decode_tree_scalar_inline(tape, node)
        {
            return h;
        }
        match node.kind() {
            Some(NodeKind::Number) => core::str::from_utf8(tape.raw_bytes(node).unwrap_or(&[]))
                .ok()
                .map_or(ValueHandle::NULL, |s| {
                    if (node.flags() & node_flags::HAS_FRAC_OR_EXP) == 0 {
                        if let Ok(v) = s.parse::<i64>() {
                            return ValueHandle::from_i64(v);
                        }
                        if self.num_mode != NumMode::JqBigInt {
                            if let Ok(v) = s.parse::<u64>() {
                                return ValueHandle::from_u64(v);
                            }
                            if let Ok(v) = s.parse::<i128>() {
                                return self.alloc_decimal128(v, 38, 0);
                            }
                        } else if let Some(bi) = BigIntVal::parse_decimal_ascii(s) {
                            return self.alloc_bigint(bi);
                        }
                    }
                    if let Ok(f) = s.parse::<f64>() {
                        let f = if self.num_mode == NumMode::JqBigInt && f.is_infinite() {
                            if f.is_sign_negative() {
                                -f64::MAX
                            } else {
                                f64::MAX
                            }
                        } else {
                            f
                        };
                        ValueHandle::from_f64(f)
                    } else {
                        ValueHandle::NULL
                    }
                }),
            Some(NodeKind::Bytes) => self.alloc_owned_bytes(tape.raw_bytes(node).unwrap_or(&[])),
            _ => {
                let bytes = tape_key_bytes(tape, node, tmp).to_vec();
                self.alloc_owned_str(&bytes)
            }
        }
    }

    /// Decodes a [`TreeTape`] node at `(tape_id, node_idx)` into a [`ValueHandle`]: scalar nodes
    /// decode directly to inline/scratch handles while `Array`/`Object` containers stay zero-copy
    /// [`ValueTag::TreeNode`] handles.
    pub(crate) fn tree_node_to_handle(&mut self, tape_id: u32, node_idx: u32) -> ValueHandle {
        let Some(tape) = self.tape(tape_id) else {
            return ValueHandle::NULL;
        };
        let Some(&node) = tape.nodes().get(node_idx as usize) else {
            return ValueHandle::NULL;
        };
        if matches!(
            node.kind(),
            Some(NodeKind::Array | NodeKind::Object | NodeKind::Element | NodeKind::Document)
        ) {
            return ValueHandle::from_tree_node(tape_id, node_idx);
        }
        let mut tmp = Vec::new();
        self.decode_tape_scalar(tape, node, &mut tmp)
    }

    /// Unboxes scalar [`ValueTag::TreeNode`] handles while keeping attached container nodes
    /// zero-copy.
    #[inline]
    pub(crate) fn unbox_tree_scalar(&mut self, h: ValueHandle) -> ValueHandle {
        if let Some((tid, nidx)) = h.as_tree_node()
            && let Some(tape) = self.tape(tid)
            && tape
                .nodes()
                .get(nidx as usize)
                .is_some_and(|n| !n.is_container())
        {
            return self.tree_node_to_handle(tid, nidx);
        }
        h
    }

    /// Iteratively promotes a [`TreeTape`] subtree into owned [`ValueArena`] containers (up to
    /// [`MAX_JSON_DEPTH`], deduplicating object keys keeping last per RFC 8259 / jq 1.8.2).
    pub(crate) fn promote_tape_node_owned(
        &mut self,
        tape: &TreeTape<'_>,
        root_idx: usize,
    ) -> Result<ValueHandle, &'static str> {
        enum BuildFrame {
            Arr {
                cur: usize,
                end: usize,
                elems: Vec<ValueHandle>,
            },
            Obj {
                cur: usize,
                end: usize,
                entries: Vec<(ValueHandle, ValueHandle)>,
                seen: Option<BTreeMap<Vec<u8>, usize>>,
                pending_key: Option<(Vec<u8>, ValueHandle)>,
            },
        }
        let nodes = tape.nodes();
        let Some(&root) = nodes.get(root_idx) else {
            return Ok(ValueHandle::NULL);
        };
        let mut tmp = Vec::new();
        if !matches!(root.kind(), Some(NodeKind::Array | NodeKind::Object)) {
            return Ok(self.decode_tape_scalar(tape, root, &mut tmp));
        }
        let make_frame = |idx: usize| -> BuildFrame {
            let n = nodes[idx];
            let end = idx.saturating_add(n.n() as usize).min(nodes.len());
            if n.kind() == Some(NodeKind::Array) {
                BuildFrame::Arr {
                    cur: idx + 1,
                    end,
                    elems: Vec::new(),
                }
            } else {
                BuildFrame::Obj {
                    cur: idx + 1,
                    end,
                    entries: Vec::new(),
                    seen: None,
                    pending_key: None,
                }
            }
        };
        let mut stack = vec![make_frame(root_idx)];
        loop {
            let next_child: Option<usize> = match stack.last_mut().unwrap() {
                BuildFrame::Arr { cur, end, .. } => {
                    if *cur < *end {
                        let c = *cur;
                        *cur = tape_next_sibling(nodes, c);
                        Some(c)
                    } else {
                        None
                    }
                }
                BuildFrame::Obj {
                    cur,
                    end,
                    pending_key,
                    ..
                } => {
                    if *cur + 1 < *end {
                        let kidx = *cur;
                        let vidx = kidx + 1;
                        *cur = tape_next_sibling(nodes, vidx);
                        let kb = tape_key_bytes(tape, nodes[kidx], &mut tmp).to_vec();
                        let kh = self.alloc_owned_str(&kb);
                        *pending_key = Some((kb, kh));
                        Some(vidx)
                    } else {
                        None
                    }
                }
            };

            let produced = if let Some(cidx) = next_child {
                let cn = nodes[cidx];
                if matches!(cn.kind(), Some(NodeKind::Array | NodeKind::Object)) {
                    if stack.len() >= MAX_JSON_DEPTH {
                        return Err("Exceeds the depth limit");
                    }
                    stack.push(make_frame(cidx));
                    continue;
                }
                self.decode_tape_scalar(tape, cn, &mut tmp)
            } else {
                let done = stack.pop().unwrap();
                let h = match done {
                    BuildFrame::Arr { elems, .. } => self.alloc_array(elems),
                    BuildFrame::Obj { entries, .. } => self.alloc_object(entries),
                };
                if stack.is_empty() {
                    return Ok(h);
                }
                h
            };

            match stack.last_mut().unwrap() {
                BuildFrame::Arr { elems, .. } => elems.push(produced),
                BuildFrame::Obj {
                    entries,
                    seen,
                    pending_key,
                    ..
                } => {
                    let (kb, kh) = pending_key.take().unwrap();
                    if let Some(map) = seen.as_mut() {
                        if let Some(&pos) = map.get(&kb) {
                            entries[pos].1 = produced;
                        } else {
                            let pos = entries.len();
                            entries.push((kh, produced));
                            map.insert(kb, pos);
                        }
                    } else if let Some(pos) = entries
                        .iter()
                        .position(|(ek, _)| self.str_bytes(ek) == kb.as_slice())
                    {
                        entries[pos].1 = produced;
                    } else {
                        entries.push((kh, produced));
                        if entries.len() > 16 {
                            let mut m = BTreeMap::new();
                            for (i, (ek, _)) in entries.iter().enumerate() {
                                m.insert(self.str_bytes(ek).to_vec(), i);
                            }
                            *seen = Some(m);
                        }
                    }
                }
            }
        }
    }

    /// Promotes an attached [`ValueTag::TreeNode`] handle into owned [`ValueArena`] storage.
    pub(crate) fn promote_tree_node_owned(
        &mut self,
        h: ValueHandle,
    ) -> Result<ValueHandle, &'static str> {
        let Some((tid, nidx)) = h.as_tree_node() else {
            return Ok(h);
        };
        let Some(tape) = self.tape(tid) else {
            return Ok(h);
        };
        self.promote_tape_node_owned(tape, nidx as usize)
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
        ValueHandle::from_inline_string_view(sv, is_binary).unwrap_or_else(|| {
            Self::make_span(
                if is_binary {
                    ValueTag::BytesSpan
                } else {
                    ValueTag::StrSpan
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
        let fit = match self.active_scratch_id {
            Some(id) => {
                let len = self.active_scratch.len();
                let cap = self.active_scratch.capacity();
                len.saturating_add(needed) <= MAX_BUFFER_CHUNK_BYTES
                    && (len + needed <= cap
                        || (cap < MAX_SCRATCH_GROW_CAP && Some(id) != forbid_realloc_id))
            }
            None => false,
        };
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
            self.active_scratch = Vec::with_capacity(cap);
            self.active_scratch_id = Some(id);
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
        matches!(h.tag(), ValueTag::StrInline | ValueTag::StrSpan)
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

    fn alloc_owned_slice(&mut self, bytes: &[u8], bin: bool) -> ValueHandle {
        let inl = if bin {
            ValueHandle::try_bytes_inline(bytes)
        } else {
            ValueHandle::try_str_inline(bytes)
        };
        inl.unwrap_or_else(|| {
            let (id, off) = self.alloc_scratch(bytes);
            Self::make_span(
                if bin {
                    ValueTag::BytesSpan
                } else {
                    ValueTag::StrSpan
                },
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

    /// Interns Parquet VARIANT v1 encoded bytes into a [`ValueTag::VariantRef`] handle.
    #[inline]
    pub fn alloc_variant_ref(&mut self, bytes: &[u8]) -> ValueHandle {
        let (id, off) = self.alloc_scratch(bytes);
        ValueHandle::from_variant_ref(id, off, bytes.len() as u32)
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
        ValueHandle::from_variant_ref(id, off, total as u32)
    }

    /// Creates a zero-copy string handle referencing `off..off + len` inside the active chunk.
    #[inline]
    pub fn alloc_chunk_str(&mut self, off: u32, len: u32) -> ValueHandle {
        let start = off as usize;
        let Some(slice) = self
            .chunk_src
            .get(start..start.saturating_add(len as usize))
        else {
            return ValueHandle::NULL;
        };
        if let Some(inl) = ValueHandle::try_str_inline(slice) {
            return inl;
        }
        let (win, local) = (
            start / MAX_BUFFER_CHUNK_BYTES,
            start % MAX_BUFFER_CHUNK_BYTES,
        );
        if local.saturating_add(len as usize) <= MAX_BUFFER_CHUNK_BYTES
            && (win as u32) < self.chunk_buf_count
        {
            ValueHandle::from_str_span(self.chunk_base_buf + win as u32, local as u32, len)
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
        buf_id: u32,
        meta_off: u32,
        meta_len: u32,
        raw_off: u32,
        raw_len: u32,
    ) -> ValueHandle {
        let total = 4usize
            .saturating_add(meta_len as usize)
            .saturating_add(raw_len as usize);
        let dst_id = self.ensure_scratch_slab(total, Some(buf_id));
        let dst_off = self.active_scratch.len() as u32;
        self.active_scratch
            .extend_from_slice(&meta_len.to_le_bytes());
        let (ms, me) = (meta_off as usize, meta_off as usize + meta_len as usize);
        let (rs, re) = (raw_off as usize, raw_off as usize + raw_len as usize);
        if Some(buf_id) == self.active_scratch_id {
            self.active_scratch.extend_from_within(ms..me);
            self.active_scratch.extend_from_within(rs..re);
        } else {
            let src = self.buffers[buf_id as usize].as_slice();
            self.active_scratch.extend_from_slice(&src[ms..me]);
            self.active_scratch.extend_from_slice(&src[rs..re]);
        }
        ValueHandle::from_variant_ref(dst_id, dst_off, total as u32)
    }

    #[inline]
    pub(super) fn decode_inline_variant_prim(vref: VariantRef<'_>) -> Option<ValueHandle> {
        Some(match vref {
            VariantRef::Null => ValueHandle::NULL,
            VariantRef::Bool(v) => ValueHandle::from_bool(v),
            VariantRef::Int8(v) => ValueHandle::from_i64(i64::from(v)),
            VariantRef::Int16(v) => ValueHandle::from_i64(i64::from(v)),
            VariantRef::Int32(v) => ValueHandle::from_i64(i64::from(v)),
            VariantRef::Int64(v) => ValueHandle::from_i64(v),
            VariantRef::Float64(v) => ValueHandle::from_f64(v),
            VariantRef::Decimal4 { value, scale } => {
                ValueHandle::from_decimal64(i64::from(value), 9, scale)
            }
            VariantRef::Decimal8 { value, scale } => ValueHandle::from_decimal64(value, 18, scale),
            VariantRef::Date32(d) => ValueHandle::from_date32(d),
            VariantRef::Timestamp64 { ticks, tz_id, unit } => {
                ValueHandle::from_timestamp64(ticks, tz_id, unit)
            }
            _ => return None,
        })
    }

    pub(crate) fn intern_variant_decoded(
        &mut self,
        meta: &[u8],
        raw: &[u8],
        framed_bytes: Option<&[u8]>,
    ) -> ValueHandle {
        let Some(vref) = VariantRef::decode(meta, raw) else {
            return ValueHandle::NULL;
        };
        if let Some(h) = Self::decode_inline_variant_prim(vref) {
            return h;
        }
        match vref {
            VariantRef::Decimal16 { value, scale } => self.alloc_decimal128(value, 38, scale),
            VariantRef::Str(s) => self.alloc_owned_str(s),
            VariantRef::Binary(s) => self.alloc_owned_bytes(s),
            VariantRef::Array(_) | VariantRef::Object(_) => {
                if let Some(f) = framed_bytes {
                    self.alloc_variant_ref(f)
                } else {
                    self.alloc_variant_ref_framed(meta, raw)
                }
            }
            _ => ValueHandle::NULL,
        }
    }

    /// Reads physical row `row` directly from `col` into a [`ValueHandle`].
    pub fn from_column_row(&mut self, col: &ColumnVector<'src>, row: usize) -> ValueHandle {
        if !col.is_valid(row) {
            return if col.is_absent(row) {
                ValueHandle::ABSENT
            } else {
                ValueHandle::NULL
            };
        }
        match &col.data {
            ColumnData::FlatU64(v) => ValueHandle::from_u64(v[row]),
            ColumnData::StringView { views, buffers } => {
                let bytes = views[row].as_bytes(buffers);
                if matches!(col.logical_type, LogicalType::Binary) {
                    self.alloc_owned_bytes(bytes)
                } else {
                    self.alloc_owned_str(bytes)
                }
            }
            ColumnData::Dictionary { keys, values } => self.from_column_row(values, keys.get(row)),
            ColumnData::Variant(vc) => {
                self.intern_variant_decoded(vc.meta_for_row(row), vc.raw_value(row), None)
            }
            ColumnData::Struct { fields, .. } => {
                let entries = fields
                    .iter()
                    .map(|(name, fc)| {
                        let k = self.alloc_owned_str(name.as_bytes());
                        let v = self.from_column_row(fc, row);
                        (k, v)
                    })
                    .collect();
                self.alloc_object(entries)
            }
            ColumnData::List { offsets, values } => {
                let lo = offsets[row] as usize;
                let hi = offsets[row + 1] as usize;
                let elems = (lo..hi)
                    .map(|idx| self.from_column_row(values, idx))
                    .collect();
                self.alloc_array(elems)
            }
            ColumnData::Constant { value, .. } => self.from_scalar(value),
            _ => self.from_scalar(&col.slice_row_typed_scalar(row)),
        }
    }

    #[inline]
    fn intern_decimal128(&mut self, value: i128, precision: u8, scale: i8) -> ValueHandle {
        if precision <= 18
            && let Ok(v64) = i64::try_from(value)
        {
            ValueHandle::from_decimal64(v64, precision, scale)
        } else {
            self.alloc_decimal128(value, precision, scale)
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
            ScalarValue::Null => ValueHandle::NULL,
            ScalarValue::Absent => ValueHandle::ABSENT,
            &ScalarValue::Bool(b) => ValueHandle::from_bool(b),
            &ScalarValue::Int32(n) => ValueHandle::from_i64(i64::from(n)),
            &ScalarValue::Int64(n) => ValueHandle::from_i64(n),
            &ScalarValue::UInt64(n) => ValueHandle::from_u64(n),
            &ScalarValue::Date32(d) => ValueHandle::from_date32(d),
            &ScalarValue::Timestamp64 { ticks, tz_id, unit } => {
                ValueHandle::from_timestamp64(ticks, tz_id, unit)
            }
            &ScalarValue::Int128(n) => i64::try_from(n).map_or_else(
                |_| self.alloc_bigint(BigIntVal::from_i128(n)),
                ValueHandle::from_i64,
            ),
            &ScalarValue::Decimal128 {
                value,
                precision,
                scale,
            } => self.intern_decimal128(value, precision, scale),
            &ScalarValue::Float64(f) => ValueHandle::from_f64(f),
            ScalarValue::Utf8(s) => self.alloc_owned_str(s.as_bytes()),
            ScalarValue::Binary(b) => self.alloc_owned_bytes(b),
            ScalarValue::Variant(b) => match decode_variant_framed(b) {
                Some((meta, raw)) => self.intern_variant_decoded(meta, raw, Some(b)),
                None => ValueHandle::NULL,
            },
            ScalarValue::Struct(fields) => {
                let entries = fields
                    .iter()
                    .map(|(name, v)| (self.alloc_owned_str(name.as_bytes()), self.from_scalar(v)))
                    .collect();
                self.alloc_object(entries)
            }
            ScalarValue::List(items) => {
                let elems = items.iter().map(|v| self.from_scalar(v)).collect();
                self.alloc_array(elems)
            }
        }
    }

    /// Looks up `key` in object slot `obj_slot` in O(1) once indexed (`> 16` entries),
    /// propagating `ARENA_FLAG_SHARED` onto the returned child when the parent slot is shared.
    pub fn get_object_field(&mut self, obj_slot: u32, key: &[u8]) -> Option<ValueHandle> {
        let (bufs, scratch, sid, seed) = (
            &self.buffers,
            &self.active_scratch,
            self.active_scratch_id,
            self.arena.hash_seed(),
        );
        let (is_shared, before, after, val) = {
            let slot = self.arena.slot_mut(obj_slot)?;
            let is_shared = (slot.flags & ARENA_FLAG_SHARED) != 0;
            let ArenaSlotKind::Object(obj) = &mut slot.kind else {
                return None;
            };
            let before = obj.estimated_bytes();
            let pos = obj.lookup_or_index(key, seed, |b, o, l| {
                resolve_span(bufs, scratch, sid, b, o, l).unwrap_or(&[])
            });
            let after = obj.estimated_bytes();
            let val = pos.map(|p| obj.entries[p].1);
            (is_shared, before, after, val)
        };
        if after != before {
            self.arena.note_bytes_delta(before, after);
        }
        let val = val?;
        if is_shared {
            self.arena.mark_shared(val);
        }
        Some(val)
    }

    /// Reads element `idx` from array slot `arr_slot`, propagating `ARENA_FLAG_SHARED` when shared.
    #[inline]
    pub(crate) fn get_array_elem(&mut self, arr_slot: u32, idx: usize) -> Option<ValueHandle> {
        let (is_shared, val) = {
            let slot = self.arena.slot(arr_slot)?;
            let ArenaSlotKind::Array(v) = &slot.kind else {
                return None;
            };
            ((slot.flags & ARENA_FLAG_SHARED) != 0, *v.get(idx)?)
        };
        if is_shared {
            self.arena.mark_shared(val);
        }
        Some(val)
    }

    /// Pushes `elem` onto array slot `arr_slot` using COW `prepare_array_write` + dirty tracking.
    pub(crate) fn array_push(&mut self, arr_slot: u32, elem: ValueHandle) -> ValueHandle {
        self.allocs_since_check = self.allocs_since_check.saturating_add(1);
        let target = self.arena.prepare_array_write(arr_slot);
        if let Some(ArenaSlotKind::Array(v)) = self.arena.slot_mut(target).map(|s| &mut s.kind) {
            v.push(elem);
            self.arena.note_bytes_delta(0, 16);
        }
        ValueHandle::from_arena_array(target)
    }

    /// Appends `extra` onto array slot `arr_slot` using COW `prepare_array_write` + dirty tracking.
    pub(crate) fn array_extend(&mut self, arr_slot: u32, extra: &[ValueHandle]) -> ValueHandle {
        self.allocs_since_check = self.allocs_since_check.saturating_add(1);
        let target = self.arena.prepare_array_write(arr_slot);
        if let Some(ArenaSlotKind::Array(v)) = self.arena.slot_mut(target).map(|s| &mut s.kind) {
            v.extend_from_slice(extra);
            self.arena
                .note_bytes_delta(0, extra.len().saturating_mul(16));
        }
        ValueHandle::from_arena_array(target)
    }

    /// Sets `arr[idx] = val` (zero-filling with `null` if needed) via COW `prepare_array_write`.
    pub(crate) fn array_set(&mut self, arr_slot: u32, idx: usize, val: ValueHandle) -> ValueHandle {
        self.allocs_since_check = self.allocs_since_check.saturating_add(1);
        let target = self.arena.prepare_array_write(arr_slot);
        let added = if let Some(ArenaSlotKind::Array(v)) =
            self.arena.slot_mut(target).map(|s| &mut s.kind)
        {
            let before = v.len();
            if idx >= before {
                v.resize(idx + 1, ValueHandle::NULL);
            }
            v[idx] = val;
            v.len().saturating_sub(before).saturating_mul(16)
        } else {
            0
        };
        if added > 0 {
            self.arena.note_bytes_delta(0, added);
        }
        ValueHandle::from_arena_array(target)
    }

    pub(crate) fn set_object_field_bytes(
        &mut self,
        obj_slot: u32,
        key_bytes: &[u8],
        new_val: ValueHandle,
    ) -> ValueHandle {
        let key = self.alloc_owned_str(key_bytes);
        self.set_object_field(obj_slot, key, new_val)
    }

    /// Concatenates two string handles, using O(1) immutable tail-extension in `active_scratch`
    /// when `lhs` sits at the end of `active_scratch` (existing slices of `lhs` remain valid).
    pub(crate) fn concat_str_handles(&mut self, lhs: ValueHandle, rhs: ValueHandle) -> ValueHandle {
        let r_len = self.str_bytes(&rhs).len();
        if r_len == 0 {
            return lhs;
        }
        let l_len = self.str_bytes(&lhs).len();
        if l_len == 0 {
            return rhs;
        }
        if lhs.tag() == ValueTag::StrSpan
            && let Some(sid) = self.active_scratch_id
            && let Some((buf_id, off, len)) = lhs.as_span()
            && buf_id == sid
            && (off as usize).saturating_add(len as usize) == self.active_scratch.len()
            && self.active_scratch.len().saturating_add(r_len) <= MAX_BUFFER_CHUNK_BYTES
            && (len as usize).saturating_add(r_len) <= u32::MAX as usize
        {
            if r_len <= 64 {
                let mut stack_buf = [0u8; 64];
                stack_buf[..r_len].copy_from_slice(self.str_bytes(&rhs));
                self.active_scratch.extend_from_slice(&stack_buf[..r_len]);
            } else {
                let rb = self.str_bytes(&rhs).to_vec();
                self.active_scratch.extend_from_slice(&rb);
            }
            return Self::make_span(ValueTag::StrSpan, buf_id, off, len + r_len as u32);
        }
        let mut out = Vec::with_capacity(l_len + r_len);
        out.extend_from_slice(self.str_bytes(&lhs));
        out.extend_from_slice(self.str_bytes(&rhs));
        self.alloc_owned_str(&out)
    }

    /// Sets `key` to `new_val` on object slot `obj_slot` with `SHARED` COW and lazy indexing.
    pub fn set_object_field(
        &mut self,
        obj_slot: u32,
        key: ValueHandle,
        new_val: ValueHandle,
    ) -> ValueHandle {
        self.allocs_since_check = self.allocs_since_check.saturating_add(1);
        let target = self.arena.prepare_object_write(obj_slot);
        let (bufs, scratch, sid, seed) = (
            &self.buffers,
            &self.active_scratch,
            self.active_scratch_id,
            self.arena.hash_seed(),
        );
        let kb = resolve_handle_bytes(bufs, scratch, sid, &key);
        let delta = if let Some(ArenaSlot {
            kind: ArenaSlotKind::Object(obj),
            ..
        }) = self.arena.slot_mut(target)
        {
            let before = obj.estimated_bytes();
            obj.set_entry(kb, key, new_val, seed, |b, o, l| {
                resolve_span(bufs, scratch, sid, b, o, l).unwrap_or(&[])
            });
            Some((before, obj.estimated_bytes()))
        } else {
            None
        };
        if let Some((before, after)) = delta {
            self.arena.note_bytes_delta(before, after);
        }
        ValueHandle::from_arena_object(target)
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
    pub(super) fn make_span(tag: ValueTag, buf_id: u32, off: u32, len: u32) -> ValueHandle {
        match tag {
            ValueTag::BytesSpan => ValueHandle::from_bytes_span(buf_id, off, len),
            ValueTag::VariantRef => ValueHandle::from_variant_ref(buf_id, off, len),
            _ => ValueHandle::from_str_span(buf_id, off, len),
        }
    }

    fn for_each_slot_handle(kind: &mut ArenaSlotKind, mut f: impl FnMut(&mut ValueHandle)) {
        match kind {
            ArenaSlotKind::Array(elems) => elems.iter_mut().for_each(&mut f),
            ArenaSlotKind::Object(obj) => {
                obj.entries.iter_mut().for_each(|(k, v)| {
                    f(k);
                    f(v);
                });
                obj.invalidate_index();
            }
            ArenaSlotKind::Decimal128 { .. } | ArenaSlotKind::BigInt(_) => {}
        }
    }

    fn detach_handle_in(&mut self, base: u32, count: u32, h: &mut ValueHandle) -> bool {
        if h.tag() == ValueTag::TreeNode && !self.tapes.is_empty() {
            *h = self
                .promote_tree_node_owned(*h)
                .unwrap_or(ValueHandle::NULL);
            return true;
        }
        if let Some((bid, off, len)) = h.as_span()
            && bid >= base
            && bid < base + count
        {
            let bytes = self.get_span(bid, off, len).unwrap_or(&[]).to_vec();
            let (nb, noff) = self.alloc_scratch(&bytes);
            *h = Self::make_span(h.tag(), nb, noff, len);
            return true;
        }
        false
    }

    fn detach_slot(&mut self, slot_idx: usize) {
        let Some(slot) = self.arena.slot_mut(slot_idx as u32) else {
            return;
        };
        let mut kind = core::mem::replace(&mut slot.kind, ArenaSlotKind::Array(Vec::new()));
        let (base, count) = (self.chunk_base_buf, self.chunk_buf_count);
        Self::for_each_slot_handle(&mut kind, |h| {
            self.detach_handle_in(base, count, h);
        });
        if let Some(slot) = self.arena.slot_mut(slot_idx as u32) {
            slot.kind = kind;
            slot.flags |= ARENA_FLAG_OLD;
        }
    }

    /// Linear `O(writes + allocs)` chunk-boundary detach driving all live roots through a single
    /// unified visitor callback.
    pub fn detach_and_rebind_with_visitor<'next>(
        mut self,
        next_chunk: &'next [u8],
        mut visit_roots: impl FnMut(&mut dyn FnMut(&mut ValueHandle)),
    ) -> VmStore<'next> {
        if self.has_live_containers {
            for id in self.arena.take_dirty_old_slots() {
                self.detach_slot(id as usize);
            }
            for id in self.arena.alloc_watermark()..self.arena.len() {
                self.detach_slot(id);
            }
            self.arena.seal_chunk();
        }
        let (base, count) = (self.chunk_base_buf, self.chunk_buf_count);
        let mut cb = |h: &mut ValueHandle| {
            self.detach_handle_in(base, count, h);
        };
        visit_roots(&mut cb);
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
            for (k, c) in new_chunks.into_iter().enumerate() {
                next_bufs[base as usize + k] = c;
            }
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
            chunk_base_buf: new_base,
            chunk_buf_count: new_count,
            chunk_src: next_chunk,
            has_live_containers: self.has_live_containers,
            compaction_threshold_bytes: self.compaction_threshold_bytes,
            compactions_run: self.compactions_run,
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
        let (mut new_scratch, mut new_scratch_id, mut new_flushed) = (Vec::new(), None, 0usize);
        let (old_base, old_count) = (self.chunk_base_buf, self.chunk_buf_count);
        let (old_bufs, old_scratch, old_sid) =
            (&self.buffers, &self.active_scratch, self.active_scratch_id);

        let mut rewrite = |val: &mut ValueHandle, remap: &mut [Option<u32>], wl: &mut Vec<u32>| {
            if let Some(old_slot) = val.arena_slot()
                && let Some(entry) = remap.get_mut(old_slot as usize)
            {
                let id = *entry.get_or_insert_with(|| {
                    let n = wl.len() as u32;
                    wl.push(old_slot);
                    n
                });
                *val = val.with_arena_slot(id);
            } else if let Some((bid, off, len)) = val.as_span() {
                let (db, doff) = if bid >= old_base && bid < old_base + old_count {
                    (new_base + (bid - old_base), off)
                } else {
                    let bytes =
                        resolve_span(old_bufs, old_scratch, old_sid, bid, off, len).unwrap_or(&[]);
                    if let Some(sid) = new_scratch_id
                        && !new_scratch.is_empty()
                        && new_scratch.len().saturating_add(bytes.len()) > MAX_BUFFER_CHUNK_BYTES
                    {
                        let flushed = core::mem::take(&mut new_scratch);
                        new_flushed = new_flushed.saturating_add(flushed.len());
                        new_bufs[sid as usize] = BufferBacking::from_vec(flushed);
                        new_scratch_id = None;
                    }
                    let sid = *new_scratch_id.get_or_insert_with(|| {
                        let id = new_bufs.len() as u32;
                        new_bufs.push(BufferBacking::Borrowed(&[]));
                        id
                    });
                    let noff = new_scratch.len() as u32;
                    new_scratch.extend_from_slice(bytes);
                    (sid, noff)
                };
                *val = Self::make_span(val.tag(), db, doff, len);
            }
        };

        {
            let mut root_cb = |v: &mut ValueHandle| rewrite(v, &mut remap, &mut worklist);
            visit_roots(&mut root_cb);
        }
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
        self.buffers = new_bufs;
        self.active_scratch = new_scratch;
        self.active_scratch_id = new_scratch_id;
        self.untracked_flushed_scratch_bytes = new_flushed;
        self.tracked_flushed_scratch_bytes = 0;
        self.allocs_since_check = 0;
        self.chunk_base_buf = new_base;
        self.chunk_buf_count = new_count;
        self.has_live_containers = self.arena.has_live_containers;
        true
    }
}
