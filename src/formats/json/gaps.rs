//! Learned member-gap table for repeating JSON object schemas (and NDJSON chunks).

use core::mem::MaybeUninit;

use crate::formats::json::tier::ParserTier;
use crate::kern::json::JsonKernel;

const GAP_ROWS: usize = 63;
const GAP_SLOTS: usize = 32;
pub(super) const GAP_TOTAL: usize = 64 * GAP_SLOTS; // 0..2048 live (rows 0..63), 2048..4096 dormant
const GAP_MAX: usize = 64;
/// Sentinel outside live/dormant ranges with `(GAP_OFF + 1) & (GAP_SLOTS - 1) == 0`,
/// so `gap_next(GAP_OFF) == GAP_OFF` branchlessly.
pub(super) const GAP_OFF: usize = (2 * GAP_TOTAL) | (GAP_SLOTS - 1);

const GAP_DEAD: u8 = 0xFF;
const GAP_MAX_RELEARNS: u8 = 8;
const KEY_OFF_NEWLINE: u8 = 0x80;
const KEY_OFF_MASK: u8 = 0x7F;

// `MemberGaps::child[cidx]` 5-state FSM per tree position:
//   CHILD_UNSEEN (0)               -> 1st object allocates row -> CHILD_DORMANT_FIRST | row
//   CHILD_DORMANT_FIRST | row      -> 2nd object advances      -> CHILD_DORMANT_SECOND | row
//   CHILD_DORMANT_SECOND | row     -> 3rd object zeroes slots  -> live (row + 1) in 1..=GAP_ROWS
//   1..=GAP_ROWS                   -> live row `(c - 1) * GAP_SLOTS`; chaotic miss rate -> CHILD_RETIRED
//   CHILD_RETIRED (0xFF)           -> permanently disabled position (returns GAP_OFF)
const CHILD_UNSEEN: u8 = 0;
const CHILD_RETIRED: u8 = 0xFF;
const CHILD_DORMANT_FIRST: u8 = 0x80;
const CHILD_DORMANT_SECOND: u8 = 0xC0;
const CHILD_SECOND_BIT: u8 = 0x40;
const CHILD_ROW_MASK: u8 = 0x3F;

const SLOT_MISS_BIT: u64 = 1u64 << 56;

/// Bit-packed 8-byte slot (`lo:32 | len:8 | key_off_nl:8 | key_len:8 | state:8`) for a single 64-bit load.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct GapSlot(u64);

impl GapSlot {
    const ZERO: Self = Self(0);

    #[inline(always)]
    const fn pack(lo: u32, len: u8, key_off_nl: u8, key_len: u8, state: u8) -> Self {
        Self(
            (lo as u64)
                | ((len as u64) << 32)
                | ((key_off_nl as u64) << 40)
                | ((key_len as u64) << 48)
                | ((state as u64) << 56),
        )
    }

    #[inline(always)]
    const fn lo(self) -> usize {
        (self.0 as u32) as usize
    }

    #[inline(always)]
    const fn len(self) -> u8 {
        (self.0 >> 32) as u8
    }

    #[inline(always)]
    const fn key_off(self) -> u64 {
        (((self.0 >> 40) as u8) & KEY_OFF_MASK) as u64
    }

    #[inline(always)]
    const fn has_newline(self) -> bool {
        (((self.0 >> 40) as u8) & KEY_OFF_NEWLINE) != 0
    }

    #[inline(always)]
    const fn key_len(self) -> u32 {
        ((self.0 >> 48) & 0xFF) as u32
    }

    #[inline(always)]
    const fn state(self) -> u8 {
        (self.0 >> 56) as u8
    }

    #[inline(always)]
    const fn had_miss(self) -> bool {
        (self.0 & SLOT_MISS_BIT) != 0
    }

    #[inline(always)]
    const fn clear_miss(self) -> Self {
        Self(self.0 & !SLOT_MISS_BIT)
    }

    #[inline(always)]
    const fn with_byte(self, shift: u32, v: u8) -> Self {
        Self((self.0 & !(0xFFu64 << shift)) | ((v as u64) << shift))
    }
}

/// Lazily initialized per-parse (or per-worker NDJSON chunk) table learning repeating `, "key": `
/// and `{\n  "key": ` literal gaps. Activates on the 3rd object at a tree position, retires
/// individual noisy slots (`GAP_DEAD`) after 8 relearns, and auto-retires chaotic rows.
///
/// # Buffer Reuse Invariant
///
/// Callers invoking `parse_with_gaps` (which calls [`Self::ensure_slice`]) across multiple chunks
/// that reuse the same backing buffer in-place at an identical `(ptr, len)` **must** call
/// [`Self::reset`] after overwriting the buffer so stale gap offsets are never reused on new bytes.
pub(crate) struct MemberGaps {
    rows: usize,
    misses: u32,
    last_ptr: usize,
    last_len: usize,
    child: [MaybeUninit<u8>; GAP_TOTAL],
    slots: [MaybeUninit<GapSlot>; GAP_TOTAL],
}

const _: () = {
    assert!(core::mem::size_of::<GapSlot>() == 8);
    assert!(core::mem::size_of::<MemberGaps>() <= 20 * 1024);
};

#[inline(always)]
pub(super) const fn gap_next(m: usize) -> usize {
    m + (((m + 1) & (GAP_SLOTS - 1)) != 0) as usize
}

impl MemberGaps {
    #[inline(always)]
    pub(crate) fn new() -> Self {
        Self {
            rows: 0,
            misses: 0,
            last_ptr: 0,
            last_len: 0,
            child: [const { MaybeUninit::uninit() }; GAP_TOTAL],
            slots: [const { MaybeUninit::uninit() }; GAP_TOTAL],
        }
    }

    /// Resets the table in O(1) when starting a fresh chunk with a new base.
    #[inline(always)]
    pub(crate) fn reset(&mut self) {
        self.rows = 0;
        self.misses = 0;
        self.last_ptr = 0;
        self.last_len = 0;
    }

    /// Ensures learned slot offsets belong to `slice`, auto-resetting whenever its backing
    /// pointer or length changes so stale offsets can never over-read a different buffer.
    ///
    /// # Caller Invariant
    ///
    /// `ensure_slice` keys only on `(slice.as_ptr(), slice.len())`. Any caller of
    /// `parse_with_gaps` / `ensure_slice` that overwrites a reused buffer in-place (keeping the
    /// same pointer and length with different payload bytes) **must** call [`Self::reset`] before
    /// parsing the new contents; otherwise learned gap slots from the previous payload would be
    /// treated as valid for the new bytes.
    #[inline(always)]
    pub(crate) fn ensure_slice(&mut self, slice: &[u8]) {
        let ptr = slice.as_ptr() as usize;
        let len = slice.len();
        if self.last_ptr != ptr || self.last_len != len {
            if self.rows != 0 {
                self.rows = 0;
                self.misses = 0;
            }
            self.last_ptr = ptr;
            self.last_len = len;
        }
    }

    /// Prepares a worker-local `MemberGaps` table for a non-contiguous chunk starting at
    /// `chunk_start` within the same backing `src` slice (`gap_base == src.as_ptr()`). Keeps
    /// learned slots warm across chunks while advancing `misses` across skipped bytes so the
    /// chaotic-row retirement budget stays proportional to bytes actually scanned.
    #[inline(always)]
    pub(crate) fn prepare_chunk(&mut self, prev_end: usize, chunk_start: usize) {
        let next_base = (chunk_start >> 6) as u32;
        if self.rows == 0 {
            self.misses = next_base;
        } else {
            let prev_base = (prev_end >> 6) as u32;
            if next_base > prev_base {
                self.misses = self.misses.saturating_add(next_base - prev_base);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn init_root(&mut self) {
        for c in &mut self.child[..GAP_SLOTS] {
            c.write(CHILD_UNSEEN);
        }
        self.rows = 1;
    }

    #[cold]
    #[inline(never)]
    fn open_new_row(&mut self, cidx: usize) -> usize {
        let row = self.rows;
        if row >= GAP_ROWS {
            // SAFETY: `cidx < GAP_TOTAL`.
            unsafe { self.child.get_unchecked_mut(cidx).write(CHILD_RETIRED) };
            return GAP_OFF;
        }
        self.rows = row + 1;
        let lo = row * GAP_SLOTS;
        for c in &mut self.child[lo..lo + GAP_SLOTS] {
            c.write(CHILD_UNSEEN);
        }
        // SAFETY: `cidx < GAP_TOTAL` and `row < 63`.
        unsafe {
            self.child
                .get_unchecked_mut(cidx)
                .write(CHILD_DORMANT_FIRST | (row as u8));
        }
        GAP_TOTAL + lo
    }

    #[cold]
    #[inline(never)]
    fn activate_row(&mut self, cidx: usize, row: usize) -> usize {
        let lo = row * GAP_SLOTS;
        for s in &mut self.slots[lo..lo + GAP_SLOTS] {
            s.write(GapSlot::ZERO);
        }
        // SAFETY: `cidx < GAP_TOTAL` and `row < 63`.
        unsafe { self.child.get_unchecked_mut(cidx).write((row + 1) as u8) };
        lo
    }

    #[inline(always)]
    pub(super) fn enter_object(&mut self, parent_m: usize) -> usize {
        if parent_m >= 2 * GAP_TOTAL {
            return GAP_OFF;
        }
        if self.rows == 0 {
            self.init_root();
        }
        let cidx = parent_m & (GAP_TOTAL - 1);
        // SAFETY: `cidx` belongs to an allocated row whose `child` slice was zeroed.
        let c = unsafe { self.child.get_unchecked(cidx).assume_init() };
        if c.wrapping_sub(1) < GAP_ROWS as u8 {
            return ((c - 1) as usize) * GAP_SLOTS;
        }
        if c == CHILD_RETIRED {
            return GAP_OFF;
        }
        if c == CHILD_UNSEEN {
            return self.open_new_row(cidx);
        }
        let row = (c & CHILD_ROW_MASK) as usize;
        if (c & CHILD_SECOND_BIT) == 0 {
            // SAFETY: `cidx < GAP_TOTAL`.
            unsafe {
                self.child
                    .get_unchecked_mut(cidx)
                    .write(CHILD_DORMANT_SECOND | (row as u8));
            }
            return GAP_TOTAL + row * GAP_SLOTS;
        }
        self.activate_row(cidx, row)
    }

    /// Returns the live slot base for root objects (`parent_m == GAP_TOTAL`, `cidx == 0`) once
    /// warmed up, avoiding `enter_object` branching on steady-state NDJSON lines.
    #[inline(always)]
    pub(super) fn root_live_slot(&self) -> Option<usize> {
        if self.rows == 0 {
            return None;
        }
        // SAFETY: `self.rows > 0` guarantees `self.child[0]` was initialized by `init_root`.
        let c = unsafe { self.child.get_unchecked(0).assume_init() };
        if c.wrapping_sub(1) < GAP_ROWS as u8 {
            Some(((c - 1) as usize) * GAP_SLOTS)
        } else {
            None
        }
    }

    /// Matches slot `m` at `p`, returning `(val_ptr, first_val_byte, key_lo, key_len, has_newline)` on hit.
    #[inline(always)]
    pub(super) unsafe fn match_slot<T: ParserTier>(
        &mut self,
        m: usize,
        p: *const u8,
        rec_base: *const u8,
        rec_end: *const u8,
        gap_base: *const u8,
        gap_end: *const u8,
    ) -> Option<(*const u8, u8, u64, u32, bool)> {
        // SAFETY: Caller guarantees `rec_base <= p <= rec_end <= gap_end` with `gap_base` provenance,
        // `m < GAP_TOTAL` belongs to a live row, and `learn_or_retire` guarantees `gap_base + slot.lo`
        // has `>= GAP_MAX` readable bytes. Checking `gap_end - p > GAP_MAX` guards the 64 B SIMD
        // load, while `rec_end - p > n` keeps the matched gap and value-start byte inside `src`.
        unsafe {
            if gap_end.offset_from(p) <= GAP_MAX as isize {
                return None;
            }
            let slot = self.slots.get_unchecked(m).assume_init();
            let n = slot.len() as usize;
            if n.wrapping_sub(1) >= GAP_MAX || rec_end.offset_from(p) <= n as isize {
                return None;
            }
            let e = gap_base.add(slot.lo());
            if T::Kernel::eq_bytes_up_to_64(p, e, n) {
                let vp = p.add(n);
                let vb = *vp;
                if vb > b' ' {
                    if slot.had_miss() {
                        self.slots.get_unchecked_mut(m).write(slot.clear_miss());
                    }
                    let key_lo = p.offset_from(rec_base) as u64 + slot.key_off();
                    return Some((vp, vb, key_lo, slot.key_len(), slot.has_newline()));
                }
            }
        }
        None
    }

    /// Specialized gap matcher for `ValidateSink` (`S::IS_NOOP`): skips `rec_base`, `key_lo`,
    /// and `key_len`, returning `(val_ptr, first_val_byte, has_newline)` on hit.
    #[inline(always)]
    pub(super) unsafe fn match_slot_validate<T: ParserTier>(
        &mut self,
        m: usize,
        p: *const u8,
        rec_end: *const u8,
        gap_base: *const u8,
    ) -> Option<(*const u8, u8, bool)> {
        // SAFETY: Caller guarantees `gap_base <= p <= rec_end <= gap_end`, `m < GAP_TOTAL`
        // belongs to a live row, and `learn_or_retire` guarantees `gap_base + slot.lo` has
        // `>= GAP_MAX` readable bytes. Because `rec_end <= gap_end`, checking
        // `rec_end - p > GAP_MAX` simultaneously guards the 64 B SIMD load (`gap_end - p > 64`)
        // and guarantees `p.add(n) < rec_end` for every `n in 1..=GAP_MAX`.
        unsafe {
            if rec_end.offset_from(p) <= GAP_MAX as isize {
                return None;
            }
            let slot = self.slots.get_unchecked(m).assume_init();
            let n = slot.len() as usize;
            if n.wrapping_sub(1) >= GAP_MAX {
                return None;
            }
            let e = gap_base.add(slot.lo());
            if T::Kernel::eq_bytes_up_to_64(p, e, n) {
                let vp = p.add(n);
                let vb = *vp;
                if vb > b' ' {
                    if slot.had_miss() {
                        self.slots.get_unchecked_mut(m).write(slot.clear_miss());
                    }
                    return Some((vp, vb, slot.has_newline()));
                }
            }
        }
        None
    }

    #[inline(always)]
    pub(super) unsafe fn is_slot_dead(&self, m: usize) -> bool {
        // SAFETY: Caller guarantees `m < GAP_TOTAL` belongs to a live row.
        unsafe { self.slots.get_unchecked(m).assume_init().len() == GAP_DEAD }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn learn_or_retire(
        &mut self,
        m: usize,
        parent_m: usize,
        gap_start: *const u8,
        key_start: *const u8,
        key_len: usize,
        val_start: *const u8,
        gap_base: *const u8,
        gap_end: *const u8,
        pure_ascii_key: bool,
    ) -> usize {
        // SAFETY: `m < GAP_TOTAL` is a live slot; pointers lie in `gap_base..=gap_end`.
        unsafe {
            if gap_end.offset_from(gap_start) <= GAP_MAX as isize {
                return gap_next(m);
            }
            let slot = self.slots.get_unchecked(m).assume_init();
            let slen = slot.len();
            if slen == GAP_DEAD {
                return gap_next(m);
            }
            let sstate = slot.state();
            let mut relearns = sstate >> 1;
            if slen != 0 {
                self.misses = self.misses.wrapping_add(1);
                let off = gap_start.offset_from(gap_base) as usize;
                if (self.misses as usize) > (off >> 6) + 512 {
                    if parent_m < 2 * GAP_TOTAL {
                        self.child
                            .get_unchecked_mut(parent_m & (GAP_TOTAL - 1))
                            .write(CHILD_RETIRED);
                    }
                    self.misses = (off >> 6) as u32;
                    return GAP_OFF;
                }
                if (sstate & 1) == 0 {
                    self.slots
                        .get_unchecked_mut(m)
                        .write(slot.with_byte(56, sstate | 1));
                    return gap_next(m);
                }
                relearns = relearns.saturating_add(1);
                if relearns >= GAP_MAX_RELEARNS {
                    self.slots
                        .get_unchecked_mut(m)
                        .write(slot.with_byte(32, GAP_DEAD));
                    return gap_next(m);
                }
            } else if !pure_ascii_key {
                self.slots
                    .get_unchecked_mut(m)
                    .write(slot.with_byte(32, GAP_DEAD));
                return gap_next(m);
            }
            if pure_ascii_key && (m & (GAP_SLOTS - 1)) < (GAP_SLOTS - 1) {
                let gap_len = val_start.offset_from(gap_start) as usize;
                let gap_off = gap_start.offset_from(gap_base) as usize;
                let key_off = key_start.offset_from(gap_start) as usize;
                if (3..=GAP_MAX).contains(&gap_len)
                    && gap_off <= u32::MAX as usize
                    && key_off <= KEY_OFF_MASK as usize
                    && key_len <= u8::MAX as usize
                {
                    let has_nl = core::slice::from_raw_parts(gap_start, key_off).contains(&b'\n');
                    let key_off_nl = (key_off as u8) | if has_nl { KEY_OFF_NEWLINE } else { 0 };
                    self.slots.get_unchecked_mut(m).write(GapSlot::pack(
                        gap_off as u32,
                        gap_len as u8,
                        key_off_nl,
                        key_len as u8,
                        relearns << 1,
                    ));
                }
            }
            gap_next(m)
        }
    }
}
