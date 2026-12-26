//! Relocatable 16-byte Arrow `Utf8View` / `BinaryView`-compatible string view (zero `unsafe`).

use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;
use core::mem::{align_of, offset_of, size_of};

use super::{BufferBacking, BufferBackingList};

/// Maximum byte length of a single backing buffer chunk (`1 GiB`, `< i32::MAX`).
pub(crate) const MAX_BUFFER_CHUNK_BYTES: usize = 1 << 30;

/// Maximum byte length stored inline inside a [`StringView`] without referencing a backing buffer.
pub(crate) const INLINE_LIMIT: usize = 12;

/// Compact inline `u32` buffer-index remapping table (`[u32; 4]` inline, `Vec<u32>` overflow).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BufIdxRemap {
    inline: [u32; 4],
    len: usize,
    overflow: Vec<u32>,
}

impl BufIdxRemap {
    /// Creates an empty remap table.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inline: [0; 4],
            len: 0,
            overflow: Vec::new(),
        }
    }

    /// Appends the mapped destination buffer index for the next source buffer index.
    #[inline]
    pub fn push(&mut self, dst_idx: u32) {
        if self.len < 4 {
            self.inline[self.len] = dst_idx;
        } else {
            self.overflow.push(dst_idx);
        }
        self.len += 1;
    }

    /// Returns the number of entries in this remap table.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no entries have been added.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Looks up the remapped destination buffer index for `src_idx`.
    #[inline(always)]
    #[must_use]
    pub fn get(&self, src_idx: u32) -> u32 {
        let i = src_idx as usize;
        if i < 4 {
            self.inline[i]
        } else {
            self.overflow[i - 4]
        }
    }

    /// Rewrites `sv`'s buffer index; inline `<= 12 B` views pass through unchanged.
    #[inline(always)]
    #[must_use]
    pub fn remap_view(&self, sv: StringView) -> StringView {
        match (sv.buf_idx(), sv.offset()) {
            (Some(b), Some(off)) => sv.with_loc(self.get(b), off),
            _ => sv,
        }
    }
}

/// 16-byte Arrow `Utf8View`-compatible string/binary view.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(C, align(8))]
pub struct StringView {
    len: u32,
    tail: [u8; 12],
}

const _: () = {
    assert!(size_of::<StringView>() == 16);
    assert!(align_of::<StringView>() == 8);
    assert!(offset_of!(StringView, len) == 0);
    assert!(offset_of!(StringView, tail) == 4);
};

#[inline(always)]
const fn tail_u32(tail: &[u8; 12], off: usize) -> u32 {
    u32::from_le_bytes([tail[off], tail[off + 1], tail[off + 2], tail[off + 3]])
}

impl StringView {
    /// Empty string view (`len == 0`).
    pub const EMPTY: Self = Self {
        len: 0,
        tail: [0; 12],
    };

    /// Constructs an inline [`StringView`] from `bytes` (`bytes.len() <= 12`).
    #[inline]
    #[must_use]
    pub fn new_inline(bytes: &[u8]) -> Self {
        Self::try_new_inline(bytes).expect("inline StringView exceeds 12 bytes")
    }

    /// Attempts to construct an inline [`StringView`], returning `None` if `bytes.len() > 12`.
    #[inline]
    #[must_use]
    pub fn try_new_inline(bytes: &[u8]) -> Option<Self> {
        let len = bytes.len();
        if len > INLINE_LIMIT {
            return None;
        }
        let mut tail = [0u8; 12];
        if len >= 8 {
            tail[..8].copy_from_slice(&bytes[..8]);
            let hi4 = u32::from_le_bytes([
                bytes[len - 4],
                bytes[len - 3],
                bytes[len - 2],
                bytes[len - 1],
            ]);
            let shifted = (u64::from(hi4) >> ((12 - len) * 8)) as u32;
            tail[8..12].copy_from_slice(&shifted.to_le_bytes());
        } else if len >= 4 {
            let lo = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let hi = u32::from_le_bytes([
                bytes[len - 4],
                bytes[len - 3],
                bytes[len - 2],
                bytes[len - 1],
            ]);
            let word = u64::from(lo) | (u64::from(hi) << ((len - 4) * 8));
            tail[..8].copy_from_slice(&word.to_le_bytes());
        } else if len > 0 {
            tail[0] = bytes[0];
            tail[len >> 1] = bytes[len >> 1];
            tail[len - 1] = bytes[len - 1];
        }
        Some(Self {
            len: len as u32,
            tail,
        })
    }

    /// Constructs an out-of-line [`StringView`] referencing `buffers[buf_idx][offset..offset + len]`.
    #[inline]
    #[must_use]
    pub fn new_outline(bytes: &[u8], buf_idx: u32, offset: u32) -> Self {
        Self::try_new_outline(bytes, buf_idx, offset).expect("invalid out-of-line StringView")
    }

    /// Attempts to construct an out-of-line [`StringView`], enforcing Arrow's `i32::MAX` bounds.
    #[inline]
    #[must_use]
    pub fn try_new_outline(bytes: &[u8], buf_idx: u32, offset: u32) -> Option<Self> {
        if bytes.len() <= INLINE_LIMIT
            || bytes.len() > i32::MAX as usize
            || buf_idx > i32::MAX as u32
            || offset > i32::MAX as u32
        {
            return None;
        }
        let mut tail = [0u8; 12];
        tail[0..4].copy_from_slice(&bytes[0..4]);
        tail[4..8].copy_from_slice(&buf_idx.to_le_bytes());
        tail[8..12].copy_from_slice(&offset.to_le_bytes());
        Some(Self {
            len: bytes.len() as u32,
            tail,
        })
    }

    /// Constructs either an inline (`len <= 12`) or out-of-line (`len > 12`) [`StringView`].
    #[inline]
    #[must_use]
    pub fn try_from_slice(bytes: &[u8], buf_idx: u32, offset: u32) -> Option<Self> {
        if bytes.len() <= INLINE_LIMIT {
            Self::try_new_inline(bytes)
        } else {
            Self::try_new_outline(bytes, buf_idx, offset)
        }
    }

    /// Returns the byte length of the represented string/binary value.
    #[inline]
    #[must_use]
    pub const fn len(self) -> usize {
        self.len as usize
    }

    /// Returns `true` if `self.len() == 0`.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    /// Returns `true` if the payload is stored inline (`len <= 12`).
    #[inline]
    #[must_use]
    pub const fn is_inline(self) -> bool {
        (self.len as usize) <= INLINE_LIMIT
    }

    /// Returns the first 4 bytes (zero-padded for values shorter than 4 bytes).
    #[inline]
    #[must_use]
    pub const fn prefix(self) -> [u8; 4] {
        [self.tail[0], self.tail[1], self.tail[2], self.tail[3]]
    }

    /// Returns `len` (low 32 bits) packed with the 4-byte prefix (high 32 bits).
    #[inline]
    #[must_use]
    pub const fn head_u64(self) -> u64 {
        (self.len as u64) | ((tail_u32(&self.tail, 0) as u64) << 32)
    }

    /// Returns the raw 16-byte view as two little-endian `u64` words `(head_u64, tail_u64)`.
    #[inline]
    #[must_use]
    pub const fn words_u64(self) -> (u64, u64) {
        let hi = (tail_u32(&self.tail, 4) as u64) | ((tail_u32(&self.tail, 8) as u64) << 32);
        (self.head_u64(), hi)
    }

    /// Reconstructs a validated [`StringView`] from two little-endian `u64` words.
    #[inline]
    #[must_use]
    pub const fn from_words_u64(lo: u64, hi: u64) -> Option<Self> {
        let len = lo as u32;
        if len > i32::MAX as u32 {
            return None;
        }
        let (p, h) = (((lo >> 32) as u32).to_le_bytes(), hi.to_le_bytes());
        let mut tail = [
            p[0], p[1], p[2], p[3], h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7],
        ];
        if (len as usize) <= INLINE_LIMIT {
            let mut i = len as usize;
            while i < INLINE_LIMIT {
                tail[i] = 0;
                i += 1;
            }
        } else if tail_u32(&tail, 4) > i32::MAX as u32 || tail_u32(&tail, 8) > i32::MAX as u32 {
            return None;
        }
        Some(Self { len, tail })
    }

    /// Returns the backing buffer index for out-of-line views, or `None` for inline views.
    #[inline]
    #[must_use]
    pub const fn buf_idx(self) -> Option<u32> {
        if self.is_inline() {
            None
        } else {
            Some(tail_u32(&self.tail, 4))
        }
    }

    /// Returns the byte offset into the backing buffer for out-of-line views, or `None` if inline.
    #[inline]
    #[must_use]
    pub const fn offset(self) -> Option<u32> {
        if self.is_inline() {
            None
        } else {
            Some(tail_u32(&self.tail, 8))
        }
    }

    /// Returns a copy with `buf_idx` and `offset` updated if out-of-line (no-op if inline).
    #[inline]
    #[must_use]
    pub fn with_loc(mut self, buf_idx: u32, offset: u32) -> Self {
        if !self.is_inline() {
            assert!(buf_idx <= i32::MAX as u32, "buf_idx exceeds i32::MAX");
            assert!(offset <= i32::MAX as u32, "offset exceeds i32::MAX");
            self.tail[4..8].copy_from_slice(&buf_idx.to_le_bytes());
            self.tail[8..12].copy_from_slice(&offset.to_le_bytes());
        }
        self
    }

    /// Returns a copy with `buf_idx` shifted by `delta` if out-of-line (no-op if inline or `delta == 0`).
    #[inline(always)]
    #[must_use]
    pub(crate) fn shift_buf_idx(self, delta: u32) -> Self {
        if delta == 0 || self.is_inline() {
            self
        } else {
            self.with_loc(
                self.buf_idx().unwrap_or(0) + delta,
                self.offset().unwrap_or(0),
            )
        }
    }

    /// Appends `src_bufs` into `dst_bufs` and returns the base buffer-index offset for remapping views.
    #[inline]
    pub(crate) fn merge_buffer_lists<'src>(
        dst_bufs: &mut BufferBackingList<'src>,
        src_bufs: &BufferBackingList<'src>,
    ) -> u32 {
        let base = dst_bufs.len() as u32;
        for buf in src_bufs.as_slice() {
            let _ = dst_bufs.push(buf.clone());
        }
        base
    }

    /// Appends `src_views` (backed by `src_bufs`) onto `dst_views` / `dst_bufs`, shifting out-of-line
    /// buffer indices.
    #[inline]
    pub(crate) fn append_shifted_views<'src>(
        dst_views: &mut Vec<Self>,
        dst_bufs: &mut BufferBackingList<'src>,
        src_views: &[Self],
        src_bufs: &BufferBackingList<'src>,
    ) {
        let base = Self::merge_buffer_lists(dst_bufs, src_bufs);
        if base == 0 {
            dst_views.extend_from_slice(src_views);
        } else {
            dst_views.reserve(src_views.len());
            for &sv in src_views {
                dst_views.push(sv.shift_buf_idx(base));
            }
        }
    }

    /// Returns the raw 12-byte tail array.
    #[inline]
    #[must_use]
    pub const fn raw_tail(self) -> [u8; 12] {
        self.tail
    }

    /// Returns the payload slice directly when stored inline (`len <= 12`).
    #[inline]
    #[must_use]
    pub fn inline_bytes(&self) -> Option<&[u8]> {
        self.is_inline().then(|| &self.tail[..self.len as usize])
    }

    /// Resolves this view to a byte slice using `buffers` for out-of-line payloads.
    #[inline]
    #[must_use]
    pub fn as_bytes<'a>(&'a self, buffers: &'a [BufferBacking<'_>]) -> &'a [u8] {
        if let Some(inline) = self.inline_bytes() {
            return inline;
        }
        let (buf_idx, offset) = (
            tail_u32(&self.tail, 4) as usize,
            tail_u32(&self.tail, 8) as usize,
        );
        &buffers[buf_idx].as_slice()[offset..offset + self.len as usize]
    }

    /// Compares two views for byte equality with a 64-bit `head_u64` fast-reject.
    #[inline]
    #[must_use]
    pub fn eq_with_buffers(
        &self,
        other: &Self,
        lhs_bufs: &[BufferBacking<'_>],
        rhs_bufs: &[BufferBacking<'_>],
    ) -> bool {
        self.head_u64() == other.head_u64()
            && if self.is_inline() {
                self.tail == other.tail
            } else {
                self.as_bytes(lhs_bufs)[4..] == other.as_bytes(rhs_bufs)[4..]
            }
    }

    /// Compares this view against a raw byte slice for equality.
    #[inline]
    #[must_use]
    pub fn eq_bytes(&self, rhs: &[u8], buffers: &[BufferBacking<'_>]) -> bool {
        if self.len as usize != rhs.len() {
            return false;
        }
        if let Some(inline) = self.inline_bytes() {
            return inline == rhs;
        }
        self.tail[0..4] == rhs[0..4] && self.as_bytes(buffers)[4..] == rhs[4..]
    }

    /// Lexicographically compares two views, short-circuiting on their 4-byte prefixes.
    #[must_use]
    pub fn cmp_with_buffers(
        &self,
        other: &Self,
        lhs_bufs: &[BufferBacking<'_>],
        rhs_bufs: &[BufferBacking<'_>],
    ) -> Ordering {
        u32::from_be_bytes(self.prefix())
            .cmp(&u32::from_be_bytes(other.prefix()))
            .then_with(|| {
                if self.len <= 4 && other.len <= 4 {
                    self.len.cmp(&other.len)
                } else {
                    self.as_bytes(lhs_bufs).cmp(other.as_bytes(rhs_bufs))
                }
            })
    }
}

impl Default for StringView {
    #[inline]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl fmt::Debug for StringView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("StringView");
        s.field("len", &self.len);
        if let Some(inline) = self.inline_bytes() {
            s.field("inline", &inline).finish()
        } else {
            s.field("prefix", &self.prefix())
                .field("buf_idx", &self.buf_idx())
                .field("offset", &self.offset())
                .finish()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_all_lengths_0_to_12() {
        let sample = b"0123456789ab";
        for n in 0..=INLINE_LIMIT {
            let s = &sample[..n];
            let v = StringView::new_inline(s);
            assert!(v.is_inline());
            assert_eq!(v.len(), n);
            assert_eq!(v.is_empty(), n == 0);
            assert_eq!(v.buf_idx(), None);
            assert_eq!(v.offset(), None);
            assert_eq!(v.inline_bytes(), Some(s));
            assert_eq!(v.as_bytes(&[]), s);
            assert!(v.eq_bytes(s, &[]));
        }
        assert!(StringView::try_new_inline(b"0123456789abc").is_none());
    }

    #[test]
    fn outline_13_to_100_bytes_and_head_u64() {
        let backing: alloc::vec::Vec<u8> = (0u8..200).map(|i| b'a' + (i % 26)).collect();
        let bufs = [BufferBacking::Borrowed(&backing)];
        for n in 13..=100 {
            let off = 10usize;
            let slice = &backing[off..off + n];
            let v = StringView::new_outline(slice, 0, off as u32);
            assert!(!v.is_inline());
            assert_eq!(v.inline_bytes(), None);
            assert_eq!(v.len(), n);
            assert_eq!(v.buf_idx(), Some(0));
            assert_eq!(v.offset(), Some(off as u32));
            assert_eq!(v.as_bytes(&bufs), slice);
            assert!(v.eq_bytes(slice, &bufs));
            assert_eq!(v.head_u64() as u32, n as u32);
            assert_eq!(((v.head_u64() >> 32) as u32).to_le_bytes(), slice[0..4]);
        }
        // Reject Arrow i32::MAX overflows.
        assert!(StringView::try_new_outline(b"0123456789abc", i32::MAX as u32 + 1, 0).is_none());
        assert!(StringView::try_new_outline(b"0123456789abc", 0, i32::MAX as u32 + 1).is_none());
    }

    #[test]
    fn eq_and_cmp_including_embedded_nuls() {
        let big_a = b"alpha_0123456789_a";
        let big_b = b"alpha_0123456789_b";
        let big_c = b"alpha_0123456789_a";
        let bufs_l = [BufferBacking::Borrowed(big_a)];
        let bufs_r = [
            BufferBacking::Borrowed(big_b),
            BufferBacking::Borrowed(big_c),
        ];
        let va = StringView::new_outline(big_a, 0, 0);
        let vb = StringView::new_outline(big_b, 0, 0);
        let vc = StringView::new_outline(big_c, 1, 0);

        assert!(!va.eq_with_buffers(&vb, &bufs_l, &bufs_r));
        assert!(va.eq_with_buffers(&vc, &bufs_l, &bufs_r));
        assert_eq!(va.cmp_with_buffers(&vb, &bufs_l, &bufs_r), Ordering::Less);
        assert_eq!(
            vb.cmp_with_buffers(&va, &bufs_r, &bufs_l),
            Ordering::Greater
        );
        assert_eq!(va.cmp_with_buffers(&vc, &bufs_l, &bufs_r), Ordering::Equal);

        // Edge cases with NUL bytes and short lengths <= 4.
        let samples: &[&[u8]] = &[
            b"",
            b"\0",
            b"\0\0",
            b"\0a",
            b"a",
            b"a\0",
            b"a\0\0",
            b"a\x01",
            b"ab",
            b"abcd",
            b"abcd\0",
            b"abcde",
            b"abcdefghijkl",
            b"abcdefghijklm",
        ];
        let mut backing = alloc::vec::Vec::new();
        let mut views = alloc::vec::Vec::new();
        for &s in samples {
            let off = backing.len() as u32;
            backing.extend_from_slice(s);
            views.push(StringView::try_from_slice(s, 0, off).unwrap());
        }
        let bufs = [BufferBacking::Borrowed(&backing)];
        for (i, &sa) in samples.iter().enumerate() {
            for (j, &sb) in samples.iter().enumerate() {
                assert_eq!(
                    views[i].cmp_with_buffers(&views[j], &bufs, &bufs),
                    sa.cmp(sb),
                    "cmp mismatch for {sa:?} vs {sb:?}"
                );
                assert_eq!(
                    views[i].eq_with_buffers(&views[j], &bufs, &bufs),
                    sa == sb,
                    "eq mismatch for {sa:?} vs {sb:?}"
                );
            }
        }
    }
}
