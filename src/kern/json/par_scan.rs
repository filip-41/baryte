//! Phase 1A 64-byte structural classification data types and shared algebraic accumulator.
//!
//! Each ISA tier (`Arm64Neon`, `X86V2`, `X86V3`, `X86V4`, `Portable`) supplies only its
//! 64-byte byte classifier + Keiser-Lemire UTF-8 step + prefix-XOR; all escape-carry,
//! quote-parity, dual 1-slot `TreeTape` node counting, and chunk summary algebra live once here.

use core::mem::MaybeUninit;

use super::escaped_mask;

/// Compact per-64-byte-block bitmask cache written in Phase 1A and read in Phase 2A.
/// 32 bytes per 64 input bytes (32 KiB per 64 KiB chunk, fitting in L1D alongside input).
#[derive(Clone, Copy, Default)]
#[repr(C, align(32))]
pub(crate) struct BlockMasks {
    /// Unescaped `"` positions (assuming `esc_in = 0` at chunk start).
    pub q_unesc: u64,
    /// Non-string token start positions assuming `str_in = 0`.
    pub tok0: u64,
    /// Non-string token start positions assuming `str_in = 1`.
    pub tok1: u64,
    /// `\` | `< 0x20` | `>= 0x80` — enables zero-byte-load pure-ASCII string fast path in Phase 2A.
    pub special: u64,
}

/// 32-byte per-chunk Phase 1A summary consumed serially by Phase 1B.
#[derive(Clone, Copy, Default, Debug)]
#[repr(C, align(32))]
pub(crate) struct ChunkSummary {
    /// Exact 1-slot tape node count assuming `str_in = 0, esc_in = 0, prev_ends_scalar = 0`.
    pub nodes_if_str0: u32,
    /// Exact 1-slot tape node count assuming `str_in = 1, esc_in = 0`.
    pub nodes_if_str1: u32,
    /// Contiguous leading `\` count from chunk start (`0..=len`).
    pub r_prefix: u32,
    /// Contiguous trailing `\` count at chunk end (`0..=len`).
    pub r_suffix: u32,
    /// Relative byte offset of first unescaped `"` (assuming `esc_in = 0`), or `u32::MAX`.
    pub first_quote_0: u32,
    /// Relative byte offset of last unescaped `"` (assuming `esc_in = 0`), or `u32::MAX`.
    pub last_quote_0: u32,
    /// Number of 64-byte blocks in this chunk.
    pub num_blocks: u32,
    /// First non-backslash byte `src[s_c + r_prefix]` (`0` if `r_prefix == len`).
    pub b_star: u8,
    /// Summary bitflags (`SUM_*`).
    pub flags: u8,
}

pub(crate) const SUM_QUOTE_PARITY_0: u8 = 1 << 0;
pub(crate) const SUM_ENDS_SCALAR_0: u8 = 1 << 1;
pub(crate) const SUM_ENDS_SCALAR_1: u8 = 1 << 2;
pub(crate) const SUM_STARTS_SCALAR_0: u8 = 1 << 3;
pub(crate) const SUM_KL_UTF8_ERR: u8 = 1 << 4;
pub(crate) const SUM_ALL_SCALAR: u8 = 1 << 5;
pub(crate) const SUM_ALL_DIGITS: u8 = 1 << 6;
pub(crate) const SUM_HAS_BS_OR_CTRL: u8 = 1 << 7;

// Collision-free 8-bit nibble-intersection LUTs for JSON structural + ws + quote + backslash:
// - bit 0 (0x01): \t (0x09), \n (0x0A), \r (0x0D)
// - bit 1 (0x02): ' ' (0x20)
// - bit 2 (0x04): '[' (0x5B), '{' (0x7B)
// - bit 3 (0x08): ']' (0x5D), '}' (0x7D)
// - bit 4 (0x10): ',' (0x2C)
// - bit 5 (0x20): ':' (0x3A)
// - bit 6 (0x40): '"' (0x22)
// - bit 7 (0x80): '\' (0x5C)
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(super) static PAR_CLS_LO_LUT: [u8; 16] = [
    0x02, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x21, 0x04, 0x90, 0x09, 0x00, 0x00,
];
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(super) static PAR_CLS_HI_LUT: [u8; 16] = [
    0x01, 0x00, 0x52, 0x20, 0x00, 0x8C, 0x00, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

pub(super) use crate::kern::prefix_xor_u64 as prefix_xor_portable;

/// Copies up to 4 bytes preceding `chunk_start` (floored at `doc_start`) into the tail of an
/// `N`-byte zeroed buffer when any of the last 3 bytes is non-ASCII (`>= 0x80`), seeding
/// cross-chunk Keiser-Lemire UTF-8 verification.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline(always)]
pub(super) fn fill_prechunk_utf8_tail<const N: usize>(
    src: &[u8],
    chunk_start: usize,
    doc_start: usize,
) -> Option<[u8; N]> {
    if chunk_start <= doc_start {
        return None;
    }
    let mut pre = [0u8; N];
    let back = (chunk_start - doc_start).min(4);
    for i in 0..back {
        pre[N - back + i] = src[chunk_start - back + i];
    }
    if (pre[N - 3] | pre[N - 2] | pre[N - 1]) >= 0x80 {
        Some(pre)
    } else {
        None
    }
}

/// Loads a pointer to 64 readable bytes for block `b_idx`, copying partial tail bytes into
/// `pad_buf` (space-padded so padding bytes classify strictly as whitespace).
///
/// # Safety
/// Caller guarantees `base_ptr` points to `chunk_len` readable bytes and `b_idx < chunk_len.div_ceil(64)`.
#[inline(always)]
pub(super) unsafe fn load_par_block_ptr(
    base_ptr: *const u8,
    chunk_len: usize,
    full_blocks: usize,
    b_idx: usize,
    pad_buf: &mut [u8; 64],
) -> (*const u8, usize, bool) {
    // SAFETY: Caller guarantees `base_ptr` has `chunk_len` readable bytes.
    unsafe {
        if b_idx < full_blocks {
            (base_ptr.add(b_idx * 64), 64, false)
        } else {
            let valid_len = chunk_len - full_blocks * 64;
            *pad_buf = [b' '; 64];
            core::ptr::copy_nonoverlapping(
                base_ptr.add(b_idx * 64),
                pad_buf.as_mut_ptr(),
                valid_len,
            );
            (pad_buf.as_ptr(), valid_len, true)
        }
    }
}

/// Shared per-chunk algebraic accumulator fed one 64-byte block at a time by every ISA tier.
/// Register-buffers `bs_ctrl` words (flushing once per 64 blocks) and defers `r_prefix`/`r_suffix`
/// and quote `tz`/`lz` to `finish()`.
pub(super) struct ParChunkAcc<const BUILD: bool> {
    prev_odd_end: u64,
    prev_in_str0: u64,
    prev_in_scalar0: u64,
    prev_in_scalar1: u64,
    nodes_if_str0: u32,
    nodes_if_str1: u32,
    first_q_blk: u32,
    first_q_mask: u64,
    last_q_blk: u32,
    last_q_mask: u64,
    starts_scalar_0: bool,
    all_scalar: bool,
    any_bs_or_ctrl: bool,
    cur_bs_word: u64,
}

impl<const BUILD: bool> ParChunkAcc<BUILD> {
    #[inline(always)]
    pub(super) fn new(chunk_len: usize, init_esc_in: u64) -> Self {
        Self {
            prev_odd_end: init_esc_in,
            prev_in_str0: 0,
            prev_in_scalar0: 0,
            prev_in_scalar1: 0,
            nodes_if_str0: 0,
            nodes_if_str1: 0,
            first_q_blk: u32::MAX,
            first_q_mask: 0,
            last_q_blk: u32::MAX,
            last_q_mask: 0,
            starts_scalar_0: false,
            all_scalar: chunk_len > 0,
            any_bs_or_ctrl: false,
            cur_bs_word: 0,
        }
    }

    /// Consumes one 64-byte block's classified masks, updates all algebraic carries, and writes
    /// `BlockMasks` at `out_masks[b_idx]`.
    /// When `BUILD == false`, `op` may carry merged `op | st_other` with `st_other == 0`.
    ///
    /// # Safety
    /// Caller guarantees `b_idx < out_masks.len()` and `(b_idx >> 6) < out_bs_ctrl_bits.len()`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn push_block(
        &mut self,
        b_idx: usize,
        valid_len: usize,
        is_partial: bool,
        bs: u64,
        qt: u64,
        op: u64,
        st_other: u64,
        ws: u64,
        special: u64,
        has_bs_ctrl: bool,
        prefix_xor: impl FnOnce(u64) -> u64,
        out_masks: &mut [MaybeUninit<BlockMasks>],
        out_bs_ctrl_bits: &mut [u64],
    ) {
        let bit_in_word = b_idx & 63;
        if has_bs_ctrl {
            self.any_bs_or_ctrl = true;
            self.cur_bs_word |= 1u64 << bit_in_word;
        }
        if bit_in_word == 63 {
            // SAFETY: Caller guarantees `(b_idx >> 6) < out_bs_ctrl_bits.len()`.
            unsafe {
                *out_bs_ctrl_bits.get_unchecked_mut(b_idx >> 6) = self.cur_bs_word;
            }
            self.cur_bs_word = 0;
        }

        let escaped = if (bs | self.prev_odd_end) != 0 {
            escaped_mask(bs, &mut self.prev_odd_end)
        } else {
            0
        };
        let q_unesc = qt & !escaped;
        let m_str0 = if q_unesc != 0 {
            let blk_idx = b_idx as u32;
            if self.first_q_blk == u32::MAX {
                self.first_q_blk = blk_idx;
                self.first_q_mask = q_unesc;
            }
            self.last_q_blk = blk_idx;
            self.last_q_mask = q_unesc;
            let m = prefix_xor(q_unesc) ^ self.prev_in_str0;
            self.prev_in_str0 = ((m as i64) >> 63) as u64;
            m
        } else {
            self.prev_in_str0
        };

        let struct_all = op | st_other;
        let struct_or_ws = struct_all | ws;

        // Candidate 0 (`str_in = 0`):
        let open_quotes0 = q_unesc & m_str0;
        let outside0 = !(m_str0 | q_unesc);
        let scalar_bytes0 = outside0 & !struct_or_ws;
        let scalar_starts0 = scalar_bytes0 & !((scalar_bytes0 << 1) | self.prev_in_scalar0);
        self.prev_in_scalar0 = scalar_bytes0 >> 63;
        let tok0 = open_quotes0 | (struct_all & outside0) | scalar_starts0;

        if b_idx == 0 {
            self.starts_scalar_0 = (scalar_bytes0 & 1) != 0;
        }
        if is_partial {
            let valid_mask = if valid_len == 64 {
                !0u64
            } else {
                (1u64 << valid_len) - 1
            };
            self.all_scalar &= (scalar_bytes0 & valid_mask) == valid_mask;
        } else {
            self.all_scalar &= scalar_bytes0 == !0u64;
        }

        // Candidate 1 (`str_in = 1`, `m_str1 = !m_str0`):
        let m_str1 = !m_str0;
        let open_quotes1 = q_unesc & m_str1;
        let outside1 = !(m_str1 | q_unesc);
        let scalar_bytes1 = outside1 & !struct_or_ws;
        let scalar_starts1 = scalar_bytes1 & !((scalar_bytes1 << 1) | self.prev_in_scalar1);
        self.prev_in_scalar1 = scalar_bytes1 >> 63;
        let tok1 = open_quotes1 | (struct_all & outside1) | scalar_starts1;

        if BUILD {
            let nodes0 = open_quotes0 | (op & outside0) | scalar_starts0;
            let nodes1 = open_quotes1 | (op & outside1) | scalar_starts1;
            self.nodes_if_str0 += nodes0.count_ones();
            self.nodes_if_str1 += nodes1.count_ones();
        }

        // SAFETY: Caller guarantees `b_idx < out_masks.len()`.
        unsafe {
            out_masks.get_unchecked_mut(b_idx).write(BlockMasks {
                q_unesc,
                tok0,
                tok1,
                special,
            });
        }
    }

    /// Flushes the final register-buffered `bs_ctrl` word and finalizes `ChunkSummary`.
    #[inline]
    pub(super) fn finish(
        self,
        src: &[u8],
        chunk_start: usize,
        chunk_end: usize,
        num_blocks: usize,
        kl_utf8_err: bool,
        out_bs_ctrl_bits: &mut [u64],
    ) -> ChunkSummary {
        Self::finish_raw(
            src,
            chunk_start,
            chunk_end,
            num_blocks,
            kl_utf8_err,
            out_bs_ctrl_bits,
            self.cur_bs_word,
            self.prev_in_str0,
            self.prev_in_scalar0,
            self.prev_in_scalar1,
            self.nodes_if_str0,
            self.nodes_if_str1,
            self.first_q_blk,
            self.first_q_mask,
            self.last_q_blk,
            self.last_q_mask,
            self.starts_scalar_0,
            self.all_scalar,
            self.any_bs_or_ctrl,
        )
    }

    /// Shared finalizer for Phase 1A chunk summaries (used by both [`ParChunkAcc::finish`] and
    /// the in-NEON ARM64 chunk scanner).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_raw(
        src: &[u8],
        chunk_start: usize,
        chunk_end: usize,
        num_blocks: usize,
        kl_utf8_err: bool,
        out_bs_ctrl_bits: &mut [u64],
        cur_bs_word: u64,
        prev_in_str0: u64,
        prev_in_scalar0: u64,
        prev_in_scalar1: u64,
        nodes_if_str0: u32,
        nodes_if_str1: u32,
        first_q_blk: u32,
        first_q_mask: u64,
        last_q_blk: u32,
        last_q_mask: u64,
        starts_scalar_0: bool,
        all_scalar: bool,
        any_bs_or_ctrl: bool,
    ) -> ChunkSummary {
        if (num_blocks & 63) != 0 {
            out_bs_ctrl_bits[num_blocks >> 6] = cur_bs_word;
        }

        // Compute leading and trailing `\` runs once per chunk (O(1) on normal JSON).
        let slice = &src[chunk_start..chunk_end];
        let mut r_prefix = 0usize;
        while r_prefix < slice.len() && slice[r_prefix] == b'\\' {
            r_prefix += 1;
        }
        let b_star = if r_prefix < slice.len() {
            slice[r_prefix]
        } else {
            0
        };
        let mut r_suffix = 0usize;
        while r_suffix < slice.len() && slice[slice.len() - 1 - r_suffix] == b'\\' {
            r_suffix += 1;
        }

        let first_quote_0 = if first_q_blk != u32::MAX {
            (first_q_blk << 6) + first_q_mask.trailing_zeros()
        } else {
            u32::MAX
        };
        let last_quote_0 = if last_q_blk != u32::MAX {
            (last_q_blk << 6) + (63 - last_q_mask.leading_zeros())
        } else {
            u32::MAX
        };

        let all_digits = if all_scalar {
            slice.iter().all(|&b| b.wrapping_sub(b'0') < 10)
        } else {
            false
        };

        let mut flags = 0u8;
        if (prev_in_str0 & 1) != 0 {
            flags |= SUM_QUOTE_PARITY_0;
        }
        if prev_in_scalar0 != 0 {
            flags |= SUM_ENDS_SCALAR_0;
        }
        if prev_in_scalar1 != 0 {
            flags |= SUM_ENDS_SCALAR_1;
        }
        if starts_scalar_0 {
            flags |= SUM_STARTS_SCALAR_0;
        }
        if kl_utf8_err {
            flags |= SUM_KL_UTF8_ERR;
        }
        if all_scalar {
            flags |= SUM_ALL_SCALAR;
        }
        if all_digits {
            flags |= SUM_ALL_DIGITS;
        }
        if any_bs_or_ctrl {
            flags |= SUM_HAS_BS_OR_CTRL;
        }

        ChunkSummary {
            nodes_if_str0,
            nodes_if_str1,
            r_prefix: r_prefix as u32,
            r_suffix: r_suffix as u32,
            first_quote_0,
            last_quote_0,
            num_blocks: num_blocks as u32,
            b_star,
            flags,
        }
    }
}

/// Portable scalar Phase 1A chunk scanner (used on `Portable`, `WasmSimd128`, and Miri).
/// Sets `SUM_KL_UTF8_ERR` conservatively whenever any non-ASCII byte appears so Phase 2A runs
/// exact scalar UTF-8 validation.
#[allow(clippy::too_many_arguments)]
pub(super) fn scan_parallel_chunk_portable<const BUILD: bool>(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    _doc_start: usize,
    _is_last_chunk: bool,
    init_esc_in: u64,
    out_masks: &mut [MaybeUninit<BlockMasks>],
    out_bs_ctrl_bits: &mut [u64],
) -> ChunkSummary {
    let chunk_len = chunk_end - chunk_start;
    let num_blocks = chunk_len.div_ceil(64);
    debug_assert_eq!(out_masks.len(), num_blocks);

    let mut acc = ParChunkAcc::<BUILD>::new(chunk_len, init_esc_in);
    let mut saw_non_ascii = false;
    let full_blocks = chunk_len / 64;
    // SAFETY: `chunk_start <= src.len()`.
    let base_ptr = unsafe { src.as_ptr().add(chunk_start) };
    let mut pad_buf = [b' '; 64];

    for b_idx in 0..num_blocks {
        // SAFETY: `base_ptr` has `chunk_len` readable bytes; `b_idx < num_blocks`.
        let (blk_ptr, valid_len, is_partial) =
            unsafe { load_par_block_ptr(base_ptr, chunk_len, full_blocks, b_idx, &mut pad_buf) };

        let mut bs = 0u64;
        let mut qt = 0u64;
        let mut op = 0u64;
        let mut st_other = 0u64;
        let mut ws = 0u64;
        let mut special = 0u64;
        let mut has_bs_ctrl = false;
        for i in 0..64usize {
            // SAFETY: `blk_ptr` points to 64 readable bytes.
            let b = unsafe { *blk_ptr.add(i) };
            let bit = 1u64 << i;
            match b {
                b'\\' => {
                    bs |= bit;
                    special |= bit;
                    has_bs_ctrl = true;
                }
                b'"' => qt |= bit,
                b'{' | b'[' => op |= bit,
                b'}' | b']' | b',' | b':' => st_other |= bit,
                b' ' => ws |= bit,
                b'\t' | b'\n' | b'\r' => {
                    ws |= bit;
                    special |= bit;
                    has_bs_ctrl = true;
                }
                _ if b < 0x20 => {
                    special |= bit;
                    has_bs_ctrl = true;
                }
                _ if b >= 0x80 => {
                    special |= bit;
                    saw_non_ascii = true;
                }
                _ => {}
            }
        }
        // SAFETY: `b_idx < num_blocks == out_masks.len()`, `out_bs_ctrl_bits` has `num_blocks.div_ceil(64)` words.
        unsafe {
            acc.push_block(
                b_idx,
                valid_len,
                is_partial,
                bs,
                qt,
                op,
                st_other,
                ws,
                special,
                has_bs_ctrl,
                prefix_xor_portable,
                out_masks,
                out_bs_ctrl_bits,
            );
        }
    }

    acc.finish(
        src,
        chunk_start,
        chunk_end,
        num_blocks,
        saw_non_ascii,
        out_bs_ctrl_bits,
    )
}
