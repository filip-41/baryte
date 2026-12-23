//! Relocatable 16-byte Arrow `Utf8View` / `BinaryView`-compatible string view.
//!
//! Uses a plain `u32` + `[u8; 12]` representation with zero `unsafe` code so it is sound under
//! Miri (Stacked Borrows, Tree Borrows, and Strict Provenance) while matching Arrow's exact
//! 16-byte little-endian binary layout.

use core::cmp::Ordering;
use core::fmt;
use core::mem::{align_of, offset_of, size_of};

use super::BufferBacking;

/// Maximum byte length stored inline inside a [`StringView`] without referencing a backing buffer.
pub const INLINE_LIMIT: usize = 12;

/// 16-byte Arrow `Utf8View`-compatible string/binary view.
///
/// Binary layout (little-endian):
/// - `len <= 12`: `len: u32`, followed by `len` inline bytes in `tail[..len]` and zero padding in
///   `tail[len..12]`.
/// - `len > 12`: `len: u32`, `tail[0..4]` = 4-byte prefix, `tail[4..8]` = `buf_idx: u32` (LE),
///   `tail[8..12]` = `offset: u32` (LE).
///
/// Arrow compatibility enforces `len <= i32::MAX`, `buf_idx <= i32::MAX`, and `offset <= i32::MAX`.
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

impl StringView {
    /// Empty string view (`len == 0`).
    pub const EMPTY: Self = Self {
        len: 0,
        tail: [0; 12],
    };

    /// Constructs an inline [`StringView`] from `bytes` (`bytes.len() <= 12`).
    ///
    /// # Panics
    /// Panics if `bytes.len() > INLINE_LIMIT`.
    #[inline]
    #[must_use]
    pub fn new_inline(bytes: &[u8]) -> Self {
        Self::try_new_inline(bytes).expect("inline StringView exceeds 12 bytes")
    }

    /// Attempts to construct an inline [`StringView`], returning `None` if `bytes.len() > 12`.
    #[inline]
    #[must_use]
    pub fn try_new_inline(bytes: &[u8]) -> Option<Self> {
        if bytes.len() > INLINE_LIMIT {
            return None;
        }
        let mut tail = [0u8; 12];
        tail[..bytes.len()].copy_from_slice(bytes);
        Some(Self {
            len: bytes.len() as u32,
            tail,
        })
    }

    /// Constructs an out-of-line [`StringView`] referencing `buffers[buf_idx][offset..offset + len]`.
    ///
    /// # Panics
    /// Panics if `bytes.len() <= INLINE_LIMIT`, `bytes.len() > i32::MAX as usize`,
    /// `buf_idx > i32::MAX as u32`, or `offset > i32::MAX as u32`.
    #[inline]
    #[must_use]
    pub fn new_outline(bytes: &[u8], buf_idx: u32, offset: u32) -> Self {
        Self::try_new_outline(bytes, buf_idx, offset).expect("invalid out-of-line StringView")
    }

    /// Attempts to construct an out-of-line [`StringView`], enforcing Arrow's `i32::MAX` bounds on
    /// length, buffer index, and byte offset.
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

    /// Returns `len` (low 32 bits) packed with the 4-byte prefix (high 32 bits) for single-word
    /// equality fast-rejects.
    #[inline]
    #[must_use]
    pub const fn head_u64(self) -> u64 {
        let p = u32::from_le_bytes([self.tail[0], self.tail[1], self.tail[2], self.tail[3]]);
        (self.len as u64) | ((p as u64) << 32)
    }

    /// Returns the raw 16-byte view as two little-endian `u64` words `(head_u64, tail_u64)`.
    ///
    /// For inline views (`len <= 12`), unused trailing bytes are zero-padded so `(lo, hi)` uniquely
    /// and canonically identifies the byte payload.
    #[inline]
    #[must_use]
    pub const fn words_u64(self) -> (u64, u64) {
        let lo = self.head_u64();
        let hi = u64::from_le_bytes([
            self.tail[4],
            self.tail[5],
            self.tail[6],
            self.tail[7],
            self.tail[8],
            self.tail[9],
            self.tail[10],
            self.tail[11],
        ]);
        (lo, hi)
    }

    /// Returns the backing buffer index for out-of-line views, or `None` for inline views.
    #[inline]
    #[must_use]
    pub const fn buf_idx(self) -> Option<u32> {
        if self.is_inline() {
            None
        } else {
            Some(u32::from_le_bytes([
                self.tail[4],
                self.tail[5],
                self.tail[6],
                self.tail[7],
            ]))
        }
    }

    /// Returns the byte offset into the backing buffer for out-of-line views, or `None` if inline.
    #[inline]
    #[must_use]
    pub const fn offset(self) -> Option<u32> {
        if self.is_inline() {
            None
        } else {
            Some(u32::from_le_bytes([
                self.tail[8],
                self.tail[9],
                self.tail[10],
                self.tail[11],
            ]))
        }
    }

    /// Returns a copy with `buf_idx` and `offset` updated if this view is out-of-line (no-op if
    /// inline).
    ///
    /// # Panics
    /// Panics if out-of-line and `buf_idx > i32::MAX as u32` or `offset > i32::MAX as u32`.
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

    /// Returns the raw 12-byte tail array (inline bytes + zero pad, or prefix + `buf_idx` + `offset`).
    #[inline]
    #[must_use]
    pub const fn raw_tail(self) -> [u8; 12] {
        self.tail
    }

    /// Returns the payload slice directly when stored inline (`len <= 12`), or `None` if
    /// out-of-line.
    #[inline]
    #[must_use]
    pub fn inline_bytes(&self) -> Option<&[u8]> {
        if self.is_inline() {
            Some(&self.tail[..self.len as usize])
        } else {
            None
        }
    }

    /// Resolves this view to a byte slice using `buffers` for out-of-line payloads.
    #[inline]
    #[must_use]
    pub fn as_bytes<'a>(&'a self, buffers: &'a [BufferBacking<'_>]) -> &'a [u8] {
        if let Some(inline) = self.inline_bytes() {
            return inline;
        }
        let buf_idx =
            u32::from_le_bytes([self.tail[4], self.tail[5], self.tail[6], self.tail[7]]) as usize;
        let offset =
            u32::from_le_bytes([self.tail[8], self.tail[9], self.tail[10], self.tail[11]]) as usize;
        let len = self.len as usize;
        &buffers[buf_idx].as_slice()[offset..offset + len]
    }

    /// Compares two views for byte equality, rejecting mismatches in a single 64-bit `head_u64`
    /// comparison before consulting backing buffers.
    #[inline]
    #[must_use]
    pub fn eq_with_buffers(
        &self,
        other: &Self,
        lhs_bufs: &[BufferBacking<'_>],
        rhs_bufs: &[BufferBacking<'_>],
    ) -> bool {
        if self.head_u64() != other.head_u64() {
            return false;
        }
        if self.is_inline() {
            return self.tail == other.tail;
        }
        self.as_bytes(lhs_bufs)[4..] == other.as_bytes(rhs_bufs)[4..]
    }

    /// Compares this view against a raw byte slice for equality without touching `buffers` when
    /// length or 4-byte prefix differs.
    #[inline]
    #[must_use]
    pub fn eq_bytes(&self, rhs: &[u8], buffers: &[BufferBacking<'_>]) -> bool {
        if self.len as usize != rhs.len() {
            return false;
        }
        if let Some(inline) = self.inline_bytes() {
            return inline == rhs;
        }
        if self.tail[0..4] != rhs[0..4] {
            return false;
        }
        self.as_bytes(buffers)[4..] == rhs[4..]
    }

    /// Lexicographically compares two views, short-circuiting on their 4-byte prefixes whenever
    /// possible.
    #[must_use]
    pub fn cmp_with_buffers(
        &self,
        other: &Self,
        lhs_bufs: &[BufferBacking<'_>],
        rhs_bufs: &[BufferBacking<'_>],
    ) -> Ordering {
        // Zero-padded 4-byte prefix order matches full lexicographical order whenever prefixes
        // differ: a shorter string's 0 pad only differs from a positive byte in the longer string.
        let p_lhs = u32::from_be_bytes(self.prefix());
        let p_rhs = u32::from_be_bytes(other.prefix());
        match p_lhs.cmp(&p_rhs) {
            Ordering::Equal => {
                if self.len <= 4 && other.len <= 4 {
                    self.len.cmp(&other.len)
                } else {
                    self.as_bytes(lhs_bufs).cmp(other.as_bytes(rhs_bufs))
                }
            }
            ord => ord,
        }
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
        if let Some(inline) = self.inline_bytes() {
            f.debug_struct("StringView")
                .field("len", &self.len)
                .field("inline", &inline)
                .finish()
        } else {
            f.debug_struct("StringView")
                .field("len", &self.len)
                .field("prefix", &self.prefix())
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
