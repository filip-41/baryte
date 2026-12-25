//! Two-bit planar row-state lattice (`Absent`, `Null`, `Error`, `Valid`) with inline Arrow
//! validity bitmap (`plane1`) and cold boxed `(plane0, errors)` sidecar.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::size_of;

use super::ValidityBitmap;

/// Four-state per-row value lattice encoded across two bitplanes `(b1, b0)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum State4 {
    /// Field or key was not present (`b1 = 0, b0 = 0`).
    Absent = 0b00,
    /// Explicit `null` value (`b1 = 0, b0 = 1`).
    Null = 0b01,
    /// Per-row evaluation error recorded in [`ErrorVector`] (`b1 = 1, b0 = 0`).
    Error = 0b10,
    /// Valid typed payload (`b1 = 1, b0 = 1`).
    Valid = 0b11,
}

impl State4 {
    /// Decodes a [`State4`] from plane bits `(b1, b0)`.
    #[inline(always)]
    #[must_use]
    pub const fn from_bits(b1: bool, b0: bool) -> Self {
        match (b1, b0) {
            (false, false) => Self::Absent,
            (false, true) => Self::Null,
            (true, false) => Self::Error,
            (true, true) => Self::Valid,
        }
    }

    /// Encodes this [`State4`] as plane bits `(b1, b0)`.
    #[inline(always)]
    #[must_use]
    pub const fn bits(self) -> (bool, bool) {
        let v = self as u8;
        ((v & 2) != 0, (v & 1) != 0)
    }
}

/// Compact per-row evaluation error discriminant stored in [`ErrorVector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[repr(u8)]
pub enum EvalErrorCode {
    /// Division or modulo by zero.
    DivisionByZero = 1,
    /// Incompatible operand types in a strict expression.
    TypeMismatch = 2,
    /// Strict operator received an [`State4::Absent`] value.
    AbsentInStrictOp = 3,
    /// Signed integer or decimal arithmetic overflow.
    Overflow = 4,
    /// Invalid type cast or parse error.
    InvalidCast = 5,
}

/// Sparse sidecar storing per-row error codes sorted by `row` index.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ErrorVector {
    entries: Vec<(u32, EvalErrorCode)>,
}

impl ErrorVector {
    pub(crate) fn set(&mut self, row: u32, code: EvalErrorCode) {
        match self.entries.binary_search_by_key(&row, |&(r, _)| r) {
            Ok(pos) => self.entries[pos].1 = code,
            Err(pos) => self.entries.insert(pos, (row, code)),
        }
    }

    pub(crate) fn remove(&mut self, row: u32) {
        if let Ok(pos) = self.entries.binary_search_by_key(&row, |&(r, _)| r) {
            self.entries.remove(pos);
        }
    }

    /// Returns the error recorded for `row`, if any.
    #[inline]
    #[must_use]
    pub fn get(&self, row: u32) -> Option<EvalErrorCode> {
        self.entries
            .binary_search_by_key(&row, |&(r, _)| r)
            .ok()
            .map(|p| self.entries[p].1)
    }

    /// Returns the sorted `(row, code)` entries.
    #[inline]
    #[must_use]
    pub fn entries(&self) -> &[(u32, EvalErrorCode)] {
        &self.entries
    }

    pub(crate) fn compact_by_sel(&self, sel: &[u32]) -> Self {
        if self.entries.is_empty() {
            return Self::default();
        }
        Self {
            entries: sel
                .iter()
                .enumerate()
                .filter_map(|(dst, &src)| self.get(src).map(|c| (dst as u32, c)))
                .collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PlanarExtra {
    plane0: ValidityBitmap,
    errors: ErrorVector,
}

/// Single-branch Arrow validity classification returned with zero popcount overhead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArrowValidity<'a> {
    /// Every row is [`State4::Valid`] (`plane1` and `extra` are both `None`).
    AllValid,
    /// Pure Arrow mode (`Valid`/`Null` only) backed by an inline validity bitmap.
    Bitmap(&'a ValidityBitmap),
    /// Planar mode: at least one row may be [`State4::Absent`] or [`State4::Error`].
    HasPlanar,
}

/// Two-bit planar row-state container pairing an inline Arrow validity bitmap (`plane1`) with a
/// cold boxed `(plane0, errors)` sidecar (`extra`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanarState {
    pub(crate) plane1: Option<ValidityBitmap>,
    extra: Option<Box<PlanarExtra>>,
    /// Logical row count covered by this state.
    pub len: usize,
}

const _: () = {
    assert!(size_of::<PlanarState>() <= 48);
};

#[inline(always)]
const fn tail_mask(len: usize, wi: usize, n_words: usize) -> u64 {
    let rem = len & 63;
    if wi + 1 == n_words && rem != 0 {
        (1u64 << rem) - 1
    } else {
        u64::MAX
    }
}

fn bitmap_from_words(words: Vec<u64>, len: usize) -> Option<ValidityBitmap> {
    let n_words = len.div_ceil(64);
    words
        .iter()
        .enumerate()
        .any(|(i, &w)| w != tail_mask(len, i, n_words))
        .then(|| ValidityBitmap::from_words(words, len))
}

#[inline(always)]
fn word_or_ones(bm: Option<&ValidityBitmap>, wi: usize, m: u64) -> u64 {
    bm.map_or(m, |b| b.words()[wi])
}

fn pack_extra(
    plane0: Option<ValidityBitmap>,
    errors: ErrorVector,
    len: usize,
) -> Option<Box<PlanarExtra>> {
    (!(plane0.is_none() && errors.entries.is_empty())).then(|| {
        Box::new(PlanarExtra {
            plane0: plane0.unwrap_or_else(|| ValidityBitmap::all_valid(len)),
            errors,
        })
    })
}

impl PlanarState {
    /// Creates an all-valid state covering `len` rows with zero heap allocation.
    #[inline]
    #[must_use]
    pub const fn all_valid(len: usize) -> Self {
        Self::from_arrow_validity(None, len)
    }

    /// Creates an all-absent `(0, 0)` state covering `len` rows.
    #[inline]
    #[must_use]
    pub fn all_absent(len: usize) -> Self {
        let z = (len > 0).then(|| ValidityBitmap::all_null(len));
        Self {
            plane1: z.clone(),
            extra: pack_extra(z, ErrorVector::default(), len),
            len,
        }
    }

    /// Creates an all-null `(0, 1)` Arrow-compatible state covering `len` rows.
    #[inline]
    #[must_use]
    pub fn all_null(len: usize) -> Self {
        Self::from_arrow_validity((len > 0).then(|| ValidityBitmap::all_null(len)), len)
    }

    /// Wraps an inline Arrow validity bitmap (`extra = None`).
    #[inline]
    #[must_use]
    pub const fn from_arrow_validity(plane1: Option<ValidityBitmap>, len: usize) -> Self {
        Self {
            plane1,
            extra: None,
            len,
        }
    }

    /// Constructs a [`PlanarState`] from explicit per-row [`State4`] values.
    #[must_use]
    pub fn from_states(states: &[State4]) -> Self {
        let (len, n_words) = (states.len(), states.len().div_ceil(64));
        let (mut w1, mut w0) = (vec![0u64; n_words], vec![0u64; n_words]);
        for (i, &st) in states.iter().enumerate() {
            let ((b1, b0), bit) = (st.bits(), 1u64 << (i & 63));
            w1[i >> 6] |= bit & 0u64.wrapping_sub(u64::from(b1));
            w0[i >> 6] |= bit & 0u64.wrapping_sub(u64::from(b0));
        }
        Self {
            plane1: bitmap_from_words(w1, len),
            extra: pack_extra(bitmap_from_words(w0, len), ErrorVector::default(), len),
            len,
        }
    }

    /// Single-branch O(1) Arrow validity classification with zero popcount overhead.
    #[inline(always)]
    #[must_use]
    pub fn arrow_validity(&self) -> ArrowValidity<'_> {
        if self.extra.is_some() {
            ArrowValidity::HasPlanar
        } else if let Some(bm) = &self.plane1 {
            ArrowValidity::Bitmap(bm)
        } else {
            ArrowValidity::AllValid
        }
    }

    /// Fast O(1) check returning `true` when neither `plane1` nor `extra` is allocated.
    #[inline(always)]
    #[must_use]
    pub const fn is_fast_all_valid(&self) -> bool {
        self.plane1.is_none() && self.extra.is_none()
    }

    /// Returns `true` when no cold planar sidecar is allocated (pure Arrow mode).
    #[inline(always)]
    #[must_use]
    pub const fn is_arrow_compatible(&self) -> bool {
        self.extra.is_none()
    }

    /// Returns the non-empty [`ErrorVector`] if any error codes are recorded.
    #[inline]
    #[must_use]
    pub fn errors(&self) -> Option<&ErrorVector> {
        self.extra
            .as_deref()
            .map(|e| &e.errors)
            .filter(|ev| !ev.entries.is_empty())
    }

    /// Returns the error code recorded for `row`, if any.
    #[inline]
    #[must_use]
    pub fn error_at(&self, row: usize) -> Option<EvalErrorCode> {
        self.extra.as_deref().and_then(|e| e.errors.get(row as u32))
    }

    #[inline(always)]
    fn plane0_ref(&self) -> Option<&ValidityBitmap> {
        self.extra.as_deref().map(|e| &e.plane0)
    }

    /// Returns the [`State4`] of `row`.
    #[inline(always)]
    #[must_use]
    pub fn get(&self, row: usize) -> State4 {
        State4::from_bits(
            self.plane1.as_ref().is_none_or(|bm| bm.is_valid(row)),
            self.plane0_ref().is_none_or(|bm| bm.is_valid(row)),
        )
    }

    /// Returns `true` if `row` has state [`State4::Valid`].
    #[inline(always)]
    #[must_use]
    pub fn is_valid(&self, row: usize) -> bool {
        self.get(row) == State4::Valid
    }

    /// Sets the [`State4`] of `row`, lazily allocating bitplanes and removing stale error codes.
    pub fn set(&mut self, row: usize, st: State4) {
        let ((b1, b0), n) = (st.bits(), self.len.max(row + 1));
        self.len = n;
        let put = |bm: &mut ValidityBitmap, v| {
            while bm.len() < n {
                bm.push(true);
            }
            bm.set(row, v);
        };
        if !b1 {
            self.plane1
                .get_or_insert_with(|| ValidityBitmap::all_valid(n));
        }
        if !b0 && self.extra.is_none() {
            self.extra = pack_extra(
                Some(ValidityBitmap::all_valid(n)),
                ErrorVector::default(),
                n,
            );
        }
        if let Some(bm1) = &mut self.plane1 {
            put(bm1, b1);
        }
        if let Some(ex) = &mut self.extra {
            put(&mut ex.plane0, b0);
            if st != State4::Error {
                ex.errors.remove(row as u32);
            }
        }
    }

    /// Marks `row` as [`State4::Error`] and records `code`.
    pub fn set_error(&mut self, row: usize, code: EvalErrorCode) {
        self.set(row, State4::Error);
        if let Some(ex) = &mut self.extra {
            ex.errors.set(row as u32, code);
        }
    }

    /// Appends one row with state `st`.
    #[inline]
    pub fn push_state(&mut self, st: State4) {
        let idx = self.len;
        if st == State4::Valid && self.is_fast_all_valid() {
            self.len = idx + 1;
        } else {
            self.set(idx, st);
        }
    }

    /// Appends one row with state [`State4::Error`] and `code`.
    #[inline]
    pub fn push_error(&mut self, code: EvalErrorCode) {
        self.set_error(self.len, code);
    }

    /// Resets this state to empty (`len = 0`) and drops allocated bitplanes and errors.
    #[inline]
    pub fn clear(&mut self) {
        (self.plane1, self.extra, self.len) = (None, None, 0);
    }

    /// Compacts this state to keep only rows listed in `sel`.
    #[must_use]
    pub fn compact_by_sel(&self, sel: &[u32]) -> Self {
        let len = sel.len();
        let plane1 = self.plane1.as_ref().and_then(|bm| {
            let c = bm.compact_by_sel(sel);
            (!c.all_are_valid()).then_some(c)
        });
        let extra = self.extra.as_deref().and_then(|ex| {
            let bm0 = ex.plane0.compact_by_sel(sel);
            pack_extra(
                (!bm0.all_are_valid()).then_some(bm0),
                ex.errors.compact_by_sel(sel),
                len,
            )
        });
        Self { plane1, extra, len }
    }

    /// Branchless 64-row strict binary state propagation (`ERROR > ABSENT > NULL > VALID`).
    ///
    /// # Panics
    /// Panics if `a.len != b.len`.
    #[must_use]
    pub fn strict_binary(a: &Self, b: &Self) -> Self {
        assert_eq!(a.len, b.len);
        let len = a.len;
        if a.is_fast_all_valid() && b.is_fast_all_valid() {
            return Self::all_valid(len);
        }
        let nw = len.div_ceil(64);
        let (mut o1, mut o0) = (Vec::with_capacity(nw), Vec::with_capacity(nw));
        for wi in 0..nw {
            let m = tail_mask(len, wi, nw);
            let (a1, a0) = (
                word_or_ones(a.plane1.as_ref(), wi, m),
                word_or_ones(a.plane0_ref(), wi, m),
            );
            let (b1, b0) = (
                word_or_ones(b.plane1.as_ref(), wi, m),
                word_or_ones(b.plane0_ref(), wi, m),
            );
            let err = ((a1 & !a0) | (b1 & !b0)) & m;
            o1.push(((a1 & b1) | err) & m);
            o0.push((a0 & b0 & !err) & m);
        }
        let mut errs = a.errors().cloned().unwrap_or_default();
        if let Some(eb) = b.errors() {
            for &(r, c) in eb.entries() {
                if errs.get(r).is_none() {
                    errs.set(r, c);
                }
            }
        }
        Self {
            plane1: bitmap_from_words(o1, len),
            extra: pack_extra(bitmap_from_words(o0, len), errs, len),
            len,
        }
    }

    /// Maps `ABSENT -> NULL` while preserving `Error`, `Null`, and `Valid`.
    #[must_use]
    pub fn absent_to_null(&self) -> Self {
        let Some(ex) = &self.extra else {
            return self.clone();
        };
        let (len, nw) = (self.len, self.len.div_ceil(64));
        let o0: Vec<u64> = (0..nw)
            .map(|wi| {
                let m = tail_mask(len, wi, nw);
                (ex.plane0.words()[wi] | !word_or_ones(self.plane1.as_ref(), wi, m)) & m
            })
            .collect();
        Self {
            plane1: self.plane1.clone(),
            extra: pack_extra(bitmap_from_words(o0, len), ex.errors.clone(), len),
            len,
        }
    }

    /// Estimates heap bytes allocated by this state's bitplanes and error sidecar.
    #[inline]
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        let p1 = self.plane1.as_ref().map_or(0, |bm| bm.words().len() * 8);
        let ex = self.extra.as_deref().map_or(0, |e| {
            (e.plane0.words().len() + e.errors.entries().len()) * 8
        });
        p1.saturating_add(ex)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planar_state_lattice_and_stale_error_clear() {
        let mut s =
            PlanarState::from_states(&[State4::Absent, State4::Null, State4::Error, State4::Valid]);
        s.set_error(2, EvalErrorCode::DivisionByZero);
        assert!(s.errors().is_some() && s.error_at(2) == Some(EvalErrorCode::DivisionByZero));
        s.set(2, State4::Valid);
        assert!(s.errors().is_none() && s.error_at(2).is_none());
        let arrow = s.absent_to_null();
        assert!(
            arrow.is_arrow_compatible()
                && matches!(arrow.arrow_validity(), ArrowValidity::Bitmap(_))
        );
    }
}
