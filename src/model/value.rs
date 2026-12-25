//! Compact 16-byte `Copy + 'static` [`ValueHandle`] and COW [`ValueArena`] for `JqVm`.

use alloc::vec::Vec;
use core::fmt;
use core::mem::{align_of, size_of};

/// Discriminant tag stored in byte 0 of every 16-byte [`ValueHandle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ValueTag {
    /// Explicit JSON/SQL `null`.
    Null = 0,
    /// Boolean scalar.
    Bool = 1,
    /// Inline signed 64-bit integer.
    Int = 2,
    /// Inline IEEE-754 64-bit float.
    Float = 3,
    /// Inline UTF-8 string of length `0..=14` bytes.
    StrInline = 4,
    /// Inline byte string of length `0..=14` bytes.
    BytesInline = 5,
    /// Out-of-line UTF-8 string span `(buf_id, offset, len)` in a `BufferTable`.
    StrSpan = 6,
    /// Out-of-line binary span `(buf_id, offset, len)` in a `BufferTable`.
    BytesSpan = 7,
    /// Cold [`ValueArena`] handle referencing an array container (`slot`).
    ArenaArr = 8,
    /// Cold [`ValueArena`] handle referencing an object container (`slot`).
    ArenaObj = 9,
    /// Absent / missing field sentinel (distinct from `Null` in `Sq` dialect).
    Absent = 10,
}

#[inline(always)]
const fn put_u32(raw: &mut [u8; 16], off: usize, v: u32) {
    let b = v.to_le_bytes();
    (raw[off], raw[off + 1], raw[off + 2], raw[off + 3]) = (b[0], b[1], b[2], b[3]);
}
#[inline(always)]
const fn get_u32(raw: &[u8; 16], off: usize) -> u32 {
    u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
}

/// Exact 16-byte `Copy + 'static` logical value handle used by `JqVm`.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(C, align(8))]
pub struct ValueHandle {
    raw: [u8; 16],
}

const _: () = {
    assert!(size_of::<ValueHandle>() == 16 && align_of::<ValueHandle>() == 8);
};

impl fmt::Debug for ValueHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ValueHandle({:?})", self.tag())
    }
}

impl Default for ValueHandle {
    #[inline]
    fn default() -> Self {
        Self::NULL
    }
}

macro_rules! handle_ctors {
    ($($(#[$doc:meta])* pub const fn $f:ident($($arg:ident: $t:ty),*) -> Self = $body:expr;)*) => {$(
        $(#[$doc])* #[inline(always)] #[must_use] pub const fn $f($($arg: $t),*) -> Self { $body }
    )*};
}

macro_rules! handle_getters {
    ($($(#[$doc:meta])* pub const fn $f:ident($s:ident) -> Option<$t:ty> = $pat:pat => $val:expr;)*) => {$(
        $(#[$doc])* #[inline(always)] #[must_use]
        pub const fn $f($s) -> Option<$t> { if matches!($s.tag(), $pat) { Some($val) } else { None } }
    )*};
}

impl ValueHandle {
    /// Constant `null` handle.
    pub const NULL: Self = Self { raw: [0; 16] };
    /// Constant `absent` handle.
    pub const ABSENT: Self = Self::from_words(ValueTag::Absent, 0, 0, 0);
    const MAX_INLINE_LEN: usize = 14;

    /// Returns the discriminant [`ValueTag`] of this handle.
    #[inline(always)]
    #[must_use]
    pub const fn tag(self) -> ValueTag {
        match self.raw[0] {
            1 => ValueTag::Bool,
            2 => ValueTag::Int,
            3 => ValueTag::Float,
            4 => ValueTag::StrInline,
            5 => ValueTag::BytesInline,
            6 => ValueTag::StrSpan,
            7 => ValueTag::BytesSpan,
            8 => ValueTag::ArenaArr,
            9 => ValueTag::ArenaObj,
            10 => ValueTag::Absent,
            _ => ValueTag::Null,
        }
    }

    #[inline(always)]
    const fn from_words(tag: ValueTag, w0: u32, w1: u32, w2: u32) -> Self {
        let mut raw = [0u8; 16];
        raw[0] = tag as u8;
        put_u32(&mut raw, 4, w0);
        put_u32(&mut raw, 8, w1);
        put_u32(&mut raw, 12, w2);
        Self { raw }
    }

    #[inline(always)]
    const fn get_u64(self) -> u64 {
        (get_u32(&self.raw, 8) as u64) | ((get_u32(&self.raw, 12) as u64) << 32)
    }

    handle_ctors! {
        /// Creates a boolean handle.
        pub const fn from_bool(b: bool) -> Self = {
            let mut raw = [0u8; 16];
            (raw[0], raw[1]) = (ValueTag::Bool as u8, b as u8);
            Self { raw }
        };
        /// Creates a signed 64-bit integer handle.
        pub const fn from_i64(v: i64) -> Self = Self::from_words(ValueTag::Int, 0, v as u32, ((v as u64) >> 32) as u32);
        /// Creates an IEEE-754 64-bit float handle.
        pub const fn from_f64(v: f64) -> Self = {
            let b = v.to_bits();
            Self::from_words(ValueTag::Float, 0, b as u32, (b >> 32) as u32)
        };
        /// Creates an out-of-line UTF-8 string span referencing a `BufferTable`.
        pub const fn from_str_span(buf_id: u32, offset: u32, len: u32) -> Self = Self::from_words(ValueTag::StrSpan, buf_id, offset, len);
        /// Creates an out-of-line binary span referencing a `BufferTable`.
        pub const fn from_bytes_span(buf_id: u32, offset: u32, len: u32) -> Self = Self::from_words(ValueTag::BytesSpan, buf_id, offset, len);
        /// Creates a cold-arena handle for an array container slot.
        pub const fn from_arena_array(slot: u32) -> Self = Self::from_words(ValueTag::ArenaArr, slot, 0, 0);
        /// Creates a cold-arena handle for an object container slot.
        pub const fn from_arena_object(slot: u32) -> Self = Self::from_words(ValueTag::ArenaObj, slot, 0, 0);
    }

    #[inline]
    fn try_inline(tag: ValueTag, bytes: &[u8]) -> Option<Self> {
        if bytes.len() > Self::MAX_INLINE_LEN {
            return None;
        }
        let mut raw = [0u8; 16];
        (raw[0], raw[1]) = (tag as u8, bytes.len() as u8);
        raw[2..2 + bytes.len()].copy_from_slice(bytes);
        Some(Self { raw })
    }

    /// Packs a UTF-8 string of `<= 14` bytes inline, or returns `None` if longer.
    #[inline]
    #[must_use]
    pub fn try_str_inline(bytes: &[u8]) -> Option<Self> {
        Self::try_inline(ValueTag::StrInline, bytes)
    }

    /// Packs raw bytes of `<= 14` bytes inline, or returns `None` if longer.
    #[inline]
    #[must_use]
    pub fn try_bytes_inline(bytes: &[u8]) -> Option<Self> {
        Self::try_inline(ValueTag::BytesInline, bytes)
    }

    handle_getters! {
        /// Extracts a boolean value if tagged [`ValueTag::Bool`].
        pub const fn as_bool(self) -> Option<bool> = ValueTag::Bool => self.raw[1] != 0;
        /// Extracts an `i64` if tagged [`ValueTag::Int`].
        pub const fn as_i64(self) -> Option<i64> = ValueTag::Int => self.get_u64() as i64;
        /// Extracts an `f64` if tagged [`ValueTag::Float`].
        pub const fn as_f64(self) -> Option<f64> = ValueTag::Float => f64::from_bits(self.get_u64());
        /// Extracts `(buf_id, offset, len)` for [`ValueTag::StrSpan`] or [`ValueTag::BytesSpan`].
        pub const fn as_span(self) -> Option<(u32, u32, u32)> = ValueTag::StrSpan | ValueTag::BytesSpan => (get_u32(&self.raw, 4), get_u32(&self.raw, 8), get_u32(&self.raw, 12));
        /// Extracts the [`ValueArena`] slot index for any `Arena*` handle.
        pub const fn arena_slot(self) -> Option<u32> = ValueTag::ArenaArr | ValueTag::ArenaObj => get_u32(&self.raw, 4);
    }

    /// Returns inline bytes if tagged [`ValueTag::StrInline`] or [`ValueTag::BytesInline`].
    #[inline]
    #[must_use]
    pub fn inline_bytes(&self) -> Option<&[u8]> {
        matches!(self.tag(), ValueTag::StrInline | ValueTag::BytesInline)
            .then(|| &self.raw[2..2 + (self.raw[1] as usize).min(Self::MAX_INLINE_LEN)])
    }
}

/// Bitflag marking an arena slot as DAG-shared (must clone on mutation).
pub const ARENA_FLAG_SHARED: u8 = 1 << 0;
/// Bitflag marking an arena slot as allocated before the current chunk boundary.
pub const ARENA_FLAG_OLD: u8 = 1 << 1;
#[cfg_attr(not(feature = "engine-vec"), allow(dead_code))]
const ARENA_FLAG_DIRTY: u8 = 1 << 2;

/// Payload stored inside one slot of a [`ValueArena`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArenaSlotKind {
    /// Ordered array of [`ValueHandle`] elements.
    Array(Vec<ValueHandle>),
    /// Ordered `(key, value)` object entries.
    Object(Vec<(ValueHandle, ValueHandle)>),
}

/// One arena slot pairing COW/generation flags with its [`ArenaSlotKind`] payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArenaSlot {
    /// Bitwise combination of `ARENA_FLAG_*`.
    pub flags: u8,
    /// Stored slot payload.
    pub kind: ArenaSlotKind,
}

/// Cold container arena backing [`ValueHandle`]s with `SHARED` copy-on-write semantics and
/// linear `O(writes + allocs)` `dirty_old_slots` tracking.
#[derive(Debug, Clone, Default)]
pub struct ValueArena {
    slots: Vec<ArenaSlot>,
    #[cfg_attr(not(feature = "engine-vec"), allow(dead_code))]
    alloc_watermark: usize,
    #[cfg_attr(not(feature = "engine-vec"), allow(dead_code))]
    dirty_old_slots: Vec<u32>,
    /// `true` once any container slot has been allocated.
    pub has_live_containers: bool,
    /// Count of COW container clones triggered by mutating `ARENA_FLAG_SHARED` slots.
    pub cow_clones: u64,
}

impl ValueArena {
    /// Creates an empty [`ValueArena`].
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            alloc_watermark: 0,
            dirty_old_slots: Vec::new(),
            has_live_containers: false,
            cow_clones: 0,
        }
    }

    #[inline]
    fn push_slot(&mut self, kind: ArenaSlotKind) -> u32 {
        self.has_live_containers = true;
        let id = self.slots.len() as u32;
        self.slots.push(ArenaSlot { flags: 0, kind });
        id
    }

    /// Allocates an array slot and returns its [`ValueHandle`].
    #[inline]
    pub fn alloc_array(&mut self, elems: Vec<ValueHandle>) -> ValueHandle {
        ValueHandle::from_arena_array(self.push_slot(ArenaSlotKind::Array(elems)))
    }

    /// Allocates an object slot and returns its [`ValueHandle`].
    #[inline]
    pub fn alloc_object(&mut self, entries: Vec<(ValueHandle, ValueHandle)>) -> ValueHandle {
        ValueHandle::from_arena_object(self.push_slot(ArenaSlotKind::Object(entries)))
    }

    /// Marks the slot referenced by `handle` (if any) as [`ARENA_FLAG_SHARED`].
    #[inline]
    pub fn mark_shared(&mut self, handle: ValueHandle) {
        if let Some(id) = handle.arena_slot()
            && let Some(s) = self.slots.get_mut(id as usize)
        {
            s.flags |= ARENA_FLAG_SHARED;
        }
    }

    /// Returns an immutable reference to `slot`.
    #[inline]
    #[must_use]
    pub fn slot(&self, slot: u32) -> Option<&ArenaSlot> {
        self.slots.get(slot as usize)
    }

    #[cfg_attr(not(feature = "engine-vec"), allow(dead_code))]
    pub(crate) fn slot_mut(&mut self, slot: u32) -> Option<&mut ArenaSlot> {
        self.slots.get_mut(slot as usize)
    }

    /// Returns the total number of allocated slots.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Returns `true` if no slots are allocated.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    #[cfg_attr(not(feature = "engine-vec"), allow(dead_code))]
    pub(crate) const fn alloc_watermark(&self) -> usize {
        self.alloc_watermark
    }

    #[cfg_attr(not(feature = "engine-vec"), allow(dead_code))]
    pub(crate) fn take_dirty_old_slots(&mut self) -> Vec<u32> {
        let dirty = core::mem::take(&mut self.dirty_old_slots);
        dirty.iter().for_each(|&id| {
            if let Some(s) = self.slots.get_mut(id as usize) {
                s.flags &= !ARENA_FLAG_DIRTY;
            }
        });
        dirty
    }

    #[cfg_attr(not(feature = "engine-vec"), allow(dead_code))]
    pub(crate) fn seal_chunk(&mut self) {
        let _ = self.take_dirty_old_slots();
        self.slots[self.alloc_watermark..]
            .iter_mut()
            .for_each(|s| s.flags = (s.flags | ARENA_FLAG_OLD) & !ARENA_FLAG_DIRTY);
        self.alloc_watermark = self.slots.len();
    }

    #[cfg_attr(not(feature = "engine-vec"), allow(dead_code))]
    pub(crate) fn prepare_object_write(&mut self, slot: u32) -> u32 {
        let Some(flags) = self.slots.get(slot as usize).map(|s| s.flags) else {
            return slot;
        };
        if (flags & ARENA_FLAG_SHARED) != 0 {
            self.cow_clones += 1;
            let cloned = match &self.slots[slot as usize].kind {
                ArenaSlotKind::Object(es) => es.clone(),
                _ => Vec::new(),
            };
            cloned.iter().for_each(|&(_, v)| self.mark_shared(v));
            return self.push_slot(ArenaSlotKind::Object(cloned));
        }
        if (flags & ARENA_FLAG_OLD) != 0 && (flags & ARENA_FLAG_DIRTY) == 0 {
            self.slots[slot as usize].flags |= ARENA_FLAG_DIRTY;
            self.dirty_old_slots.push(slot);
        }
        slot
    }

    #[cfg_attr(not(feature = "engine-vec"), allow(dead_code))]
    pub(crate) fn replace_compacted(&mut self, new_slots: Vec<ArenaSlot>) {
        (self.has_live_containers, self.slots, self.alloc_watermark) =
            (!new_slots.is_empty(), new_slots, 0);
        self.dirty_old_slots.clear();
    }

    #[cfg_attr(not(feature = "engine-vec"), allow(dead_code))]
    pub(crate) fn estimated_bytes(&self) -> usize {
        self.slots
            .iter()
            .map(|s| match &s.kind {
                ArenaSlotKind::Array(v) => v.len() * 16,
                ArenaSlotKind::Object(v) => v.len() * 32,
            })
            .fold(
                self.slots.len() * size_of::<ArenaSlot>(),
                usize::saturating_add,
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_handle_and_arena_cow_dirty_reset() {
        assert_eq!(ValueHandle::from_i64(-42).as_i64(), Some(-42));
        assert_eq!(ValueHandle::from_f64(3.5).as_f64(), Some(3.5));
        assert_eq!(
            ValueHandle::try_str_inline(b"0123456789abcd")
                .and_then(|h| h.inline_bytes().map(<[u8]>::to_vec)),
            Some(b"0123456789abcd".to_vec())
        );
        assert!(ValueHandle::try_str_inline(b"0123456789abcde").is_none());
        let mut a = ValueArena::new();
        let obj = a.alloc_object(alloc::vec![(
            ValueHandle::try_str_inline(b"k").unwrap(),
            ValueHandle::from_i64(1)
        )]);
        let s = obj.arena_slot().unwrap();
        for _ in 0..2 {
            a.seal_chunk();
            assert_eq!(a.prepare_object_write(s), s);
            assert_eq!(a.take_dirty_old_slots(), alloc::vec![s]);
        }
        a.mark_shared(obj);
        assert_ne!(a.prepare_object_write(s), s);
        assert_eq!(a.cow_clones, 1);
    }
}
