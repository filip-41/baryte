//! SIMD 64-byte CSV field-span scanning, quote-parity boundary snapping, and `ReadAt` tail
//! lookahead extension.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::host::parallel::{DisjointBuf, parallel_chunks};
use crate::host::{CancelToken, Executor, ReadAt};
use crate::kern::csv::{
    scan_csv_block_clamped, scan_csv_block_quote_free_clamped, scan_csv_quote_parity_clamped,
};
use crate::kern::{ClampedTier, prefix_xor_u64};
use crate::model::columnar::{BATCH_SIZE, BudgetAccount};

use super::decode::CsvScanPlan;
use super::{CsvError, CsvOptions, DEFAULT_CHUNK_SIZE};

pub(super) const PAR_CSV_MIN_BYTES: usize = 256 * 1024;
pub(super) const LOOKAHEAD_STRIP_BYTES: usize = 4096;
/// Safety ceiling on streaming single-record window extension (64 MiB) so an unclosed quote never
/// buffers gigabytes into RAM.
pub(super) const MAX_STREAM_RECORD_BYTES: usize = 64 * 1024 * 1024;

pub(super) const SPAN_MISSING: u8 = 1 << 0;
pub(super) const SPAN_QUOTED: u8 = 1 << 1;
pub(super) const SPAN_HAS_DOUBLED_QUOTE: u8 = 1 << 2;

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct FieldSpan {
    pub(super) start: usize,
    pub(super) len: u32,
    pub(super) flags: u8,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ChunkRange {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) has_quotes: bool,
}

#[inline]
fn range_has_quotes(
    start: usize,
    end: usize,
    data_start: usize,
    eff_chunk: usize,
    q_counts: &[u64],
) -> bool {
    if start >= end || q_counts.is_empty() {
        return false;
    }
    let r_lo = (start - data_start) / eff_chunk;
    let r_hi = ((end - 1 - data_start) / eff_chunk).min(q_counts.len() - 1);
    q_counts[r_lo..=r_hi].iter().any(|&c| c > 0)
}

#[cfg(target_arch = "x86_64")]
macro_rules! csv_x86_dispatch {
    ($tier:expr, $avx2:ident, $sse:ident, $($arg:expr),* $(,)?) => {
        match $tier.get() {
            crate::kern::IsaTier::X86V3 | crate::kern::IsaTier::X86V4 => {
                // SAFETY: `ClampedTier` verifies AVX2+ support on this CPU.
                return unsafe { $avx2($($arg),*) };
            }
            crate::kern::IsaTier::X86V2 => {
                // SAFETY: `ClampedTier` verifies SSE4.2 support on this CPU.
                return unsafe { $sse($($arg),*) };
            }
            _ => {}
        }
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! def_csv_x86_wrappers {
    ($avx2:ident, $sse:ident, ($($p:ident : $t:ty),* $(,)?) -> $ret:ty => $body:expr) => {
        #[inline(never)]
        #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
        unsafe fn $avx2($($p: $t),*) -> $ret { $body }
        #[inline(never)]
        #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
        unsafe fn $sse($($p: $t),*) -> $ret { $body }
    };
}

#[inline(always)]
fn find_unquoted_nl_in_slice_core(
    buf: &[u8],
    delim: u8,
    quote: u8,
    tier: ClampedTier,
    prev_in_quote: &mut u64,
    saw_quote: &mut bool,
) -> Option<usize> {
    let mut blk = 0usize;
    while blk < buf.len() {
        let mut m = scan_csv_block_clamped(buf, blk, delim, quote, tier);
        let rem = buf.len() - blk;
        if rem < 64 {
            let valid = (1u64 << rem) - 1;
            m.quote &= valid;
            m.nl &= valid;
        }
        let in_q = if m.quote != 0 {
            *saw_quote = true;
            let iq = prefix_xor_u64(m.quote) ^ *prev_in_quote;
            *prev_in_quote = ((iq as i64) >> 63) as u64;
            iq
        } else {
            *prev_in_quote
        };
        let unquoted_nl = m.nl & !in_q;
        if unquoted_nl != 0 {
            return Some(blk + unquoted_nl.trailing_zeros() as usize + 1);
        }
        blk += 64;
    }
    None
}

#[cfg(target_arch = "x86_64")]
def_csv_x86_wrappers!(
    find_unquoted_nl_in_slice_avx2,
    find_unquoted_nl_in_slice_sse,
    (buf: &[u8], delim: u8, quote: u8, tier: ClampedTier, prev: &mut u64, saw: &mut bool) -> Option<usize>
    => find_unquoted_nl_in_slice_core(buf, delim, quote, tier, prev, saw)
);

#[inline]
pub(super) fn find_unquoted_nl_in_slice(
    buf: &[u8],
    delim: u8,
    quote: u8,
    tier: ClampedTier,
    prev_in_quote: &mut u64,
    saw_quote: &mut bool,
) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    csv_x86_dispatch!(
        tier,
        find_unquoted_nl_in_slice_avx2,
        find_unquoted_nl_in_slice_sse,
        buf,
        delim,
        quote,
        tier,
        prev_in_quote,
        saw_quote
    );
    find_unquoted_nl_in_slice_core(buf, delim, quote, tier, prev_in_quote, saw_quote)
}

pub(super) fn find_next_unquoted_nl_end(
    src: &[u8],
    start: usize,
    delim: u8,
    quote: u8,
    init_in_quote: bool,
    tier: ClampedTier,
) -> usize {
    let mut prev_in_quote = if init_in_quote { !0u64 } else { 0u64 };
    let mut saw_quote = false;
    find_unquoted_nl_in_slice(
        &src[start..],
        delim,
        quote,
        tier,
        &mut prev_in_quote,
        &mut saw_quote,
    )
    .map_or(src.len(), |rel| start + rel)
}

pub(super) struct StreamBudgetGuard {
    budget: Option<Arc<dyn BudgetAccount>>,
    reserved: usize,
}

impl core::fmt::Debug for StreamBudgetGuard {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StreamBudgetGuard")
            .field("has_budget", &self.budget.is_some())
            .field("reserved", &self.reserved)
            .finish()
    }
}

impl StreamBudgetGuard {
    #[inline]
    pub(super) const fn new(budget: Option<Arc<dyn BudgetAccount>>) -> Self {
        Self {
            budget,
            reserved: 0,
        }
    }

    #[inline]
    pub(super) fn reserve(&mut self, bytes: usize) -> Result<(), CsvError> {
        if bytes > 0
            && let Some(acct) = &self.budget
        {
            if !acct.try_reserve(bytes) {
                return Err(CsvError::OutOfMemory);
            }
            self.reserved = self.reserved.saturating_add(bytes);
        }
        Ok(())
    }

    #[inline]
    pub(super) fn release_bytes(&mut self, bytes: usize) {
        let amt = bytes.min(self.reserved);
        if amt > 0 {
            self.reserved -= amt;
            if let Some(acct) = &self.budget {
                acct.release(amt);
            }
        }
    }

    #[inline]
    pub(super) fn release_all(&mut self) {
        self.release_bytes(self.reserved);
    }

    /// Transfers ownership of the currently reserved byte count out of this guard without
    /// releasing it (caller takes responsibility for releasing it, e.g. via [`TrackedBuf`]).
    #[inline]
    pub(super) fn take_reserved(&mut self) -> usize {
        core::mem::take(&mut self.reserved)
    }

    /// Restores a previously taken reservation back into this guard (e.g. on promotion OOM).
    #[inline]
    pub(super) fn restore_reserved(&mut self, bytes: usize) {
        self.reserved = self.reserved.saturating_add(bytes);
    }
}

impl Drop for StreamBudgetGuard {
    fn drop(&mut self) {
        self.release_all();
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn extend_window_to_unquoted_nl_read_at(
    reader: &dyn ReadAt,
    file_end: usize,
    start_pos: usize,
    delim: u8,
    quote: u8,
    init_in_quote: bool,
    tier: ClampedTier,
    strip_cap: usize,
    free_tail_bytes: usize,
    tail_budget: &mut StreamBudgetGuard,
    dst: &mut Vec<u8>,
    cancel: &dyn CancelToken,
) -> Result<bool, CsvError> {
    let mut scratch = [0u8; LOOKAHEAD_STRIP_BYTES];
    let max_strip = strip_cap.clamp(64, LOOKAHEAD_STRIP_BYTES);
    let mut prev_in_quote = if init_in_quote { !0u64 } else { 0u64 };
    let mut saw_quote = false;
    let mut pos = start_pos;
    let mut extended = 0usize;
    let mut newly_reserved = 0usize;
    let orig_len = dst.len();
    let res: Result<bool, CsvError> = (|| {
        while pos < file_end {
            if cancel.is_cancelled() {
                return Err(CsvError::Cancelled);
            }
            let to_read = (file_end - pos).min(max_strip);
            let buf = &mut scratch[..to_read];
            reader.read_exact_at(pos as u64, buf)?;
            let (chunk, done) = match find_unquoted_nl_in_slice(
                buf,
                delim,
                quote,
                tier,
                &mut prev_in_quote,
                &mut saw_quote,
            ) {
                Some(rel_end) => (&buf[..rel_end], true),
                None => (&buf[..], false),
            };
            let next_len = dst.len().saturating_add(chunk.len());
            if next_len > MAX_STREAM_RECORD_BYTES {
                return Err(CsvError::OutOfMemory);
            }
            let prev_ext = extended;
            extended = extended.saturating_add(chunk.len());
            let billable =
                extended.saturating_sub(free_tail_bytes) - prev_ext.saturating_sub(free_tail_bytes);
            if billable > 0 {
                tail_budget.reserve(billable)?;
                newly_reserved = newly_reserved.saturating_add(billable);
            }
            dst.try_reserve(chunk.len())
                .map_err(|_| CsvError::OutOfMemory)?;
            dst.extend_from_slice(chunk);
            if done {
                return Ok(saw_quote);
            }
            pos += to_read;
        }
        Ok(saw_quote)
    })();
    if res.is_err() {
        dst.truncate(orig_len);
        dst.shrink_to(orig_len);
        tail_budget.release_bytes(newly_reserved);
    }
    res
}

/// Branchless pure-GPR 2-bit saturating popcount (`0, 1, 2, >=3`), avoiding both branch
/// mispredictions and GPR->NEON->GPR `count_ones` stalls on Apple Silicon.
#[inline(always)]
const fn count_bits_sat3(bits: u64) -> u32 {
    let b1 = bits & bits.wrapping_sub(1);
    let b2 = b1 & b1.wrapping_sub(1);
    (bits != 0) as u32 + (b1 != 0) as u32 + (b2 != 0) as u32
}

const SPEC_PROBE_MAX_BYTES: usize = 8 * 1024;
const SPEC_VALIDATE_ROWS: usize = 8;

/// Parses one strict RFC 4180 row starting at `pos` within `src[..limit]`, returning
/// `Some((field_count, next_pos))` if the row terminates cleanly with `\n` (or EOF when
/// `allow_eof` is true) and has valid quote framing; returns `None` on any quote error or truncation.
#[inline]
fn parse_strict_probe_row(
    src: &[u8],
    mut pos: usize,
    limit: usize,
    delim: u8,
    quote: u8,
    allow_eof: bool,
) -> Option<(usize, usize)> {
    if pos >= limit {
        return None;
    }
    let mut fields = 0usize;
    loop {
        fields += 1;
        if pos < limit && src[pos] == quote {
            pos += 1;
            let mut closed = false;
            while pos < limit {
                if src[pos] == quote {
                    if pos + 1 < limit && src[pos + 1] == quote {
                        pos += 2;
                        continue;
                    }
                    pos += 1;
                    closed = true;
                    break;
                }
                pos += 1;
            }
            if !closed {
                return None;
            }
            if pos < limit && src[pos] == b'\r' && pos + 1 < limit && src[pos + 1] == b'\n' {
                pos += 1;
            }
            if pos < limit {
                if src[pos] == delim {
                    pos += 1;
                    continue;
                }
                if src[pos] == b'\n' {
                    return Some((fields, pos + 1));
                }
                // Trailing bytes after closing quote before delim/newline.
                return None;
            }
            return allow_eof.then_some((fields, pos));
        }
        while pos < limit && src[pos] != delim && src[pos] != b'\n' {
            if src[pos] == quote {
                // Unescaped quote inside unquoted field.
                return None;
            }
            pos += 1;
        }
        if pos < limit {
            if src[pos] == delim {
                pos += 1;
                continue;
            }
            return Some((fields, pos + 1));
        }
        return allow_eof.then_some((fields, pos));
    }
}

/// Speculatively snaps chunk boundary `raw_start` assuming `in_quote = false`, validating the
/// next `K = 8` rows for strict RFC 4180 framing and exact column arity `expected_cols`.
/// Returns `Some((next_bound, saw_quote))` if validated, or `None` to refute and fall back.
fn speculate_chunk_boundary(
    src: &[u8],
    raw_start: usize,
    expected_cols: usize,
    delim: u8,
    quote: u8,
) -> Option<(usize, bool)> {
    let probe_end = raw_start
        .saturating_add(SPEC_PROBE_MAX_BYTES)
        .min(src.len());
    let rel_nl = memchr::memchr(b'\n', &src[raw_start..probe_end])?;
    // If any quote precedes the first newline, `raw_start` may have landed inside a quoted field
    // that closed before `\n` (or opened one crossing `\n`): refute immediately.
    if memchr::memchr(quote, &src[raw_start..raw_start + rel_nl]).is_some() {
        return None;
    }
    let cand = raw_start + rel_nl + 1;
    if cand >= src.len() {
        return Some((src.len(), false));
    }
    let val_limit = cand.saturating_add(SPEC_PROBE_MAX_BYTES * 2).min(src.len());
    let at_eof = val_limit == src.len();
    let mut pos = cand;
    let mut rows_ok = 0usize;
    while rows_ok < SPEC_VALIDATE_ROWS && pos < val_limit {
        let (cols, next_pos) = parse_strict_probe_row(src, pos, val_limit, delim, quote, at_eof)?;
        if cols != expected_cols {
            return None;
        }
        rows_ok += 1;
        pos = next_pos;
    }
    // Require full K=8 validated rows (or clean EOF with >= 2 rows) before accepting speculation.
    if rows_ok == SPEC_VALIDATE_ROWS || (at_eof && pos == src.len() && rows_ok >= 2) {
        let saw_q = memchr::memchr(quote, &src[cand..pos]).is_some();
        Some((cand, saw_q))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_slice_chunks(
    src: &[u8],
    data_start: usize,
    opts: &CsvOptions,
    delim: u8,
    quote: u8,
    tier: ClampedTier,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<ChunkRange>, CsvError> {
    let data_len = src.len() - data_start;
    if data_len == 0 {
        return Ok(Vec::new());
    }
    let req_chunk = opts.chunk_size.max(64);
    let use_single_morsel = if req_chunk >= PAR_CSV_MIN_BYTES {
        data_len < PAR_CSV_MIN_BYTES || exec.parallelism() <= 1
    } else {
        data_len <= req_chunk
    };

    if use_single_morsel {
        // Single-pass 1T: skip Pass-1 full-file quote-parity DRAM scan. Probe the first 4 KiB
        // to pick the initial fast path; `scan_batch_quote_free_core` monitors `m.quote` per
        // 64B block and seamlessly rewinds into `scan_batch_quoted_core` if any late quote appears.
        let head_probe = &src[data_start..src.len().min(data_start + 4096)];
        let has_quotes = memchr::memchr(quote, head_probe).is_some();
        return Ok(vec![ChunkRange {
            start: data_start,
            end: src.len(),
            has_quotes,
        }]);
    }

    let eff_chunk = if req_chunk == DEFAULT_CHUNK_SIZE && data_len <= req_chunk {
        data_len
            .div_ceil(exec.parallelism().max(1))
            .max(64 * 1024)
            .next_multiple_of(64)
    } else {
        req_chunk
    };
    let num_raw = data_len.div_ceil(eff_chunk);

    // Single-pass speculative chunking (`csveee`): probe `K = 8` rows at each chunk boundary
    // assuming `in_quote = false`, avoiding the full-file Pass-1 DRAM scan when all boundaries
    // validate cleanly. Any boundary refutation (inside quote, quote before newline, wrong arity,
    // malformed framing, or single-column input) falls back cleanly to exact parity scanning.
    if eff_chunk >= 64 * 1024
        && let Some((expected_cols, row0_end)) = parse_strict_probe_row(
            src,
            data_start,
            data_start.saturating_add(64 * 1024).min(src.len()),
            delim,
            quote,
            src.len() - data_start <= 64 * 1024,
        )
        && expected_cols >= 2
    {
        let mut any_quote = memchr::memchr(quote, &src[data_start..row0_end]).is_some();
        let mut snapped = Vec::with_capacity(num_raw);
        let mut prev_start = data_start;
        let mut all_valid = true;
        for c in 1..num_raw {
            if cancel.is_cancelled() {
                return Err(CsvError::Cancelled);
            }
            let raw_start = data_start.saturating_add(c.saturating_mul(eff_chunk));
            if raw_start < prev_start {
                continue;
            }
            let Some((next_bound, saw_q)) =
                speculate_chunk_boundary(src, raw_start, expected_cols, delim, quote)
            else {
                all_valid = false;
                break;
            };
            any_quote |= saw_q;
            if next_bound > prev_start {
                snapped.push(ChunkRange {
                    start: prev_start,
                    end: next_bound,
                    has_quotes: false,
                });
                prev_start = next_bound;
            }
        }
        if all_valid {
            if prev_start < src.len() {
                snapped.push(ChunkRange {
                    start: prev_start,
                    end: src.len(),
                    has_quotes: false,
                });
            }
            if any_quote {
                for ch in &mut snapped {
                    ch.has_quotes = true;
                }
            }
            return Ok(snapped);
        }
    }

    exact_plan_slice_chunks(
        src, data_start, eff_chunk, num_raw, delim, quote, tier, exec, cancel,
    )
}

#[allow(clippy::too_many_arguments)]
fn exact_plan_slice_chunks(
    src: &[u8],
    data_start: usize,
    eff_chunk: usize,
    num_raw: usize,
    delim: u8,
    quote: u8,
    tier: ClampedTier,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<ChunkRange>, CsvError> {
    let mut q_counts = vec![0u64; num_raw];
    let disj = DisjointBuf::from_slice(&mut q_counts);
    if parallel_chunks(exec, cancel, num_raw, 1, |c| {
        let cs = data_start.saturating_add(c.saturating_mul(eff_chunk));
        let ce = cs.saturating_add(eff_chunk).min(src.len());
        // SAFETY: Every chunk index `c` in `0..num_raw` is exclusively owned by one call.
        unsafe {
            *disj.get_mut(c) = scan_csv_quote_parity_clamped(&src[cs..ce], quote, tier);
        }
    }) {
        return Err(CsvError::Cancelled);
    }

    let mut snapped = Vec::with_capacity(num_raw);
    let (mut prev_start, mut parity) = (data_start, false);
    for (c, &cnt) in q_counts.iter().enumerate() {
        if c > 0 {
            let raw_start = data_start.saturating_add(c.saturating_mul(eff_chunk));
            if raw_start >= prev_start {
                let next_bound =
                    find_next_unquoted_nl_end(src, raw_start, delim, quote, parity, tier);
                if next_bound > prev_start {
                    snapped.push(ChunkRange {
                        start: prev_start,
                        end: next_bound,
                        has_quotes: range_has_quotes(
                            prev_start, next_bound, data_start, eff_chunk, &q_counts,
                        ),
                    });
                    prev_start = next_bound;
                }
            }
        }
        parity ^= (cnt & 1) != 0;
    }
    if prev_start < src.len() {
        snapped.push(ChunkRange {
            start: prev_start,
            end: src.len(),
            has_quotes: range_has_quotes(prev_start, src.len(), data_start, eff_chunk, &q_counts),
        });
    }
    Ok(snapped)
}

#[inline(always)]
fn make_quoted_span(
    src: &[u8],
    field_start: usize,
    field_end: usize,
    q_in_field: u32,
    quote: u8,
    reject_errors: bool,
) -> Result<FieldSpan, CsvError> {
    let raw_len = field_end - field_start;
    if q_in_field > 0 && raw_len >= 2 && src[field_start] == quote && src[field_end - 1] == quote {
        let (inner_start, inner_len) = (field_start + 1, raw_len - 2);
        if inner_len > i32::MAX as usize {
            return Err(CsvError::ScalarTooLarge {
                offset: inner_start,
            });
        }
        if q_in_field == 2 {
            return Ok(FieldSpan {
                start: inner_start,
                len: inner_len as u32,
                flags: SPAN_QUOTED,
            });
        }
        let inner = &src[inner_start..field_end - 1];
        let mut k = 0usize;
        while k < inner.len() {
            if inner[k] == quote {
                if k + 1 < inner.len() && inner[k + 1] == quote {
                    k += 2;
                    continue;
                }
                if reject_errors {
                    return Err(CsvError::MalformedQuote {
                        offset: inner_start + k,
                    });
                }
                break;
            }
            k += 1;
        }
        return Ok(FieldSpan {
            start: inner_start,
            len: inner_len as u32,
            flags: SPAN_QUOTED | SPAN_HAS_DOUBLED_QUOTE,
        });
    }
    if q_in_field > 0 && reject_errors {
        return Err(CsvError::MalformedQuote {
            offset: field_start,
        });
    }
    if raw_len > i32::MAX as usize {
        return Err(CsvError::ScalarTooLarge {
            offset: field_start,
        });
    }
    Ok(FieldSpan {
        start: field_start,
        len: raw_len as u32,
        flags: 0,
    })
}

impl CsvScanPlan {
    #[inline(always)]
    fn store_unquoted_span(
        &self,
        row: usize,
        col: usize,
        field_start: usize,
        field_end: usize,
        spans: &mut [FieldSpan],
    ) -> Result<(), CsvError> {
        if col < self.schema.columns.len() {
            let slot = self.schema_to_slot[col];
            if slot != u32::MAX {
                let len = field_end - field_start;
                if len > i32::MAX as usize {
                    return Err(CsvError::ScalarTooLarge {
                        offset: field_start,
                    });
                }
                spans[row * self.num_needed + slot as usize] = FieldSpan {
                    start: field_start,
                    len: len as u32,
                    flags: 0,
                };
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn finish_row_spans(
        &self,
        row: usize,
        col: usize,
        row_start: usize,
        row_end: usize,
        spans: &mut [FieldSpan],
        reject_errors: bool,
    ) -> Result<(), CsvError> {
        let expected = self.schema.columns.len();
        if col == expected {
            return Ok(());
        }
        if reject_errors {
            return Err(CsvError::ColumnCountMismatch {
                offset: row_start,
                expected,
                found: col,
            });
        }
        if col < expected && self.num_needed > 0 {
            let base = row * self.num_needed;
            for &slot in &self.schema_to_slot[col..expected] {
                if slot != u32::MAX {
                    spans[base + slot as usize] = FieldSpan {
                        start: row_end,
                        len: 0,
                        flags: SPAN_MISSING,
                    };
                }
            }
        }
        Ok(())
    }

    /// Proven quote-free SIMD fast path: 2 SIMD compares (`delim`, `\n`), zero quote checks.
    pub(super) fn scan_batch_quote_free(
        &self,
        src: &[u8],
        cursor: &mut usize,
        end: usize,
        spans: &mut [FieldSpan],
    ) -> Result<(usize, usize, usize), CsvError> {
        #[cfg(target_arch = "x86_64")]
        csv_x86_dispatch!(
            self.tier,
            scan_batch_quote_free_avx2,
            scan_batch_quote_free_sse,
            self,
            src,
            cursor,
            end,
            spans
        );
        self.scan_batch_quote_free_core(src, cursor, end, spans)
    }

    #[inline(always)]
    fn scan_batch_quote_free_core(
        &self,
        src: &[u8],
        cursor: &mut usize,
        end: usize,
        spans: &mut [FieldSpan],
    ) -> Result<(usize, usize, usize), CsvError> {
        let (delim, tier) = (self.schema.delimiter, self.tier);
        let reject_errors = self.opts.reject_errors;
        let batch_start = *cursor;
        let (mut blk_base, mut field_start, mut row_start) =
            (batch_start, batch_start, batch_start);
        let (mut row, mut col) = (0usize, 0usize);

        while blk_base < end {
            let mut m = scan_csv_block_quote_free_clamped(src, blk_base, delim, tier);
            let rem = end - blk_base;
            if rem < 64 {
                let valid = (1u64 << rem) - 1;
                m.delim &= valid;
                m.nl &= valid;
            }
            let mut sep = m.delim | m.nl;
            while sep != 0 {
                let bit = sep.trailing_zeros() as usize;
                sep &= sep - 1;
                let abs = blk_base + bit;
                let is_nl = ((m.nl >> bit) & 1) != 0;
                let field_end = if is_nl && abs > field_start && src[abs - 1] == b'\r' {
                    abs - 1
                } else {
                    abs
                };
                self.store_unquoted_span(row, col, field_start, field_end, spans)?;
                col += 1;
                field_start = abs + 1;
                if is_nl {
                    self.finish_row_spans(row, col, row_start, abs, spans, reject_errors)?;
                    row += 1;
                    col = 0;
                    row_start = abs + 1;
                    if row == BATCH_SIZE {
                        *cursor = abs + 1;
                        return Ok((row, batch_start, abs + 1));
                    }
                }
            }
            blk_base += 64;
        }

        if field_start < end || col > 0 {
            let field_end = if end > field_start && src[end - 1] == b'\r' {
                end - 1
            } else {
                end
            };
            self.store_unquoted_span(row, col, field_start, field_end, spans)?;
            self.finish_row_spans(row, col + 1, row_start, end, spans, reject_errors)?;
            row += 1;
        }
        *cursor = end;
        Ok((row, batch_start, end))
    }

    /// Speculatively quote-free SIMD fast path for single-pass slice chunks: monitors `m.quote`
    /// per 64-byte block and seamlessly rewinds into [`Self::scan_batch_quoted_core`] if a late
    /// quote appears mid-chunk.
    pub(super) fn scan_batch_spec_quote_free(
        &self,
        src: &[u8],
        cursor: &mut usize,
        end: usize,
        spans: &mut [FieldSpan],
    ) -> Result<(usize, usize, usize), CsvError> {
        #[cfg(target_arch = "x86_64")]
        csv_x86_dispatch!(
            self.tier,
            scan_batch_spec_quote_free_avx2,
            scan_batch_spec_quote_free_sse,
            self,
            src,
            cursor,
            end,
            spans
        );
        self.scan_batch_spec_quote_free_core(src, cursor, end, spans)
    }

    #[inline(always)]
    fn scan_batch_spec_quote_free_core(
        &self,
        src: &[u8],
        cursor: &mut usize,
        end: usize,
        spans: &mut [FieldSpan],
    ) -> Result<(usize, usize, usize), CsvError> {
        // L2-resident windowed `memchr(quote)` check (~100 GB/s on NEON/AVX2) lets single-pass
        // speculative slice chunks run the 2-mask `scan_csv_block_quote_free_clamped` kernel
        // directly from L2 cache instead of paying 3-mask `scan_csv_block_clamped` per 64 bytes.
        const QUOTE_CHECK_WIN: usize = 128 * 1024;
        let (delim, quote, tier) = (self.schema.delimiter, self.schema.quote, self.tier);
        let reject_errors = self.opts.reject_errors;
        let batch_start = *cursor;
        let mut safe_end = batch_start.saturating_add(QUOTE_CHECK_WIN).min(end);
        if memchr::memchr(quote, &src[batch_start..safe_end]).is_some() {
            return self.scan_batch_quoted_core(src, cursor, end, spans);
        }
        let (mut blk_base, mut field_start, mut row_start) =
            (batch_start, batch_start, batch_start);
        let (mut row, mut col) = (0usize, 0usize);

        while blk_base < end {
            if blk_base + 64 > safe_end && safe_end < end {
                let next_safe = safe_end.saturating_add(QUOTE_CHECK_WIN).min(end);
                if memchr::memchr(quote, &src[safe_end..next_safe]).is_some() {
                    *cursor = batch_start;
                    return self.scan_batch_quoted_core(src, cursor, end, spans);
                }
                safe_end = next_safe;
            }
            let mut m = scan_csv_block_quote_free_clamped(src, blk_base, delim, tier);
            let rem = end - blk_base;
            if rem < 64 {
                let valid = (1u64 << rem) - 1;
                m.delim &= valid;
                m.nl &= valid;
            }
            let mut sep = m.delim | m.nl;
            while sep != 0 {
                let bit = sep.trailing_zeros() as usize;
                sep &= sep - 1;
                let abs = blk_base + bit;
                let is_nl = ((m.nl >> bit) & 1) != 0;
                let field_end = if is_nl && abs > field_start && src[abs - 1] == b'\r' {
                    abs - 1
                } else {
                    abs
                };
                self.store_unquoted_span(row, col, field_start, field_end, spans)?;
                col += 1;
                field_start = abs + 1;
                if is_nl {
                    self.finish_row_spans(row, col, row_start, abs, spans, reject_errors)?;
                    row += 1;
                    col = 0;
                    row_start = abs + 1;
                    if row == BATCH_SIZE {
                        *cursor = abs + 1;
                        return Ok((row, batch_start, abs + 1));
                    }
                }
            }
            blk_base += 64;
        }

        if field_start < end || col > 0 {
            let field_end = if end > field_start && src[end - 1] == b'\r' {
                end - 1
            } else {
                end
            };
            self.store_unquoted_span(row, col, field_start, field_end, spans)?;
            self.finish_row_spans(row, col + 1, row_start, end, spans, reject_errors)?;
            row += 1;
        }
        *cursor = end;
        Ok((row, batch_start, end))
    }

    /// Quote-aware SIMD path using 64-byte `prefix_xor_u64` for RFC 4180 quoted fields, embedded
    /// newlines, and doubled quotes (`""`).
    pub(super) fn scan_batch_quoted(
        &self,
        src: &[u8],
        cursor: &mut usize,
        end: usize,
        spans: &mut [FieldSpan],
    ) -> Result<(usize, usize, usize), CsvError> {
        #[cfg(target_arch = "x86_64")]
        csv_x86_dispatch!(
            self.tier,
            scan_batch_quoted_avx2,
            scan_batch_quoted_sse,
            self,
            src,
            cursor,
            end,
            spans
        );
        self.scan_batch_quoted_core(src, cursor, end, spans)
    }

    #[inline(always)]
    fn scan_batch_quoted_core(
        &self,
        src: &[u8],
        cursor: &mut usize,
        end: usize,
        spans: &mut [FieldSpan],
    ) -> Result<(usize, usize, usize), CsvError> {
        let (delim, quote, tier) = (self.schema.delimiter, self.schema.quote, self.tier);
        let (schema_ncols, num_needed, reject_errors) = (
            self.schema.columns.len(),
            self.num_needed,
            self.opts.reject_errors,
        );
        let batch_start = *cursor;
        let (mut blk_base, mut field_start, mut row_start) =
            (batch_start, batch_start, batch_start);
        let (mut prev_in_quote, mut field_q_count) = (0u64, 0u32);
        let (mut row, mut col) = (0usize, 0usize);

        while blk_base < end {
            let mut m = scan_csv_block_clamped(src, blk_base, delim, quote, tier);
            let rem = end - blk_base;
            if rem < 64 {
                let valid = (1u64 << rem) - 1;
                m.quote &= valid;
                m.delim &= valid;
                m.nl &= valid;
            }
            if m.quote == 0 && prev_in_quote == 0 && field_q_count == 0 {
                // Fast unquoted block: zero prefix-xor, zero quote checks, zero make_quoted_span.
                let mut sep = m.delim | m.nl;
                while sep != 0 {
                    let bit = sep.trailing_zeros() as usize;
                    sep &= sep - 1;
                    let abs = blk_base + bit;
                    let is_nl = ((m.nl >> bit) & 1) != 0;
                    let field_end = if is_nl && abs > field_start && src[abs - 1] == b'\r' {
                        abs - 1
                    } else {
                        abs
                    };
                    self.store_unquoted_span(row, col, field_start, field_end, spans)?;
                    col += 1;
                    field_start = abs + 1;
                    if is_nl {
                        self.finish_row_spans(row, col, row_start, abs, spans, reject_errors)?;
                        row += 1;
                        col = 0;
                        row_start = abs + 1;
                        if row == BATCH_SIZE {
                            *cursor = abs + 1;
                            return Ok((row, batch_start, abs + 1));
                        }
                    }
                }
                blk_base += 64;
                continue;
            }
            let in_q = if m.quote != 0 {
                let iq = prefix_xor_u64(m.quote) ^ prev_in_quote;
                prev_in_quote = ((iq as i64) >> 63) as u64;
                iq
            } else {
                prev_in_quote
            };

            let mut sep = (m.delim | m.nl) & !in_q;
            let mut prev_bit = 0usize;
            while sep != 0 {
                let bit = sep.trailing_zeros() as usize;
                sep &= sep - 1;
                let abs = blk_base + bit;
                let is_nl = ((m.nl >> bit) & 1) != 0;

                // Pure-GPR 2-bit saturating quote counter (avoids GPR->NEON->GPR `count_ones` stall).
                let q_in_field = if m.quote != 0 {
                    let range_mask = ((1u64 << bit) - 1) & !((1u64 << prev_bit) - 1);
                    (field_q_count + count_bits_sat3(m.quote & range_mask)).min(3)
                } else {
                    field_q_count
                };
                field_q_count = 0;
                prev_bit = bit + 1;

                let field_end = if is_nl && abs > field_start && src[abs - 1] == b'\r' {
                    abs - 1
                } else {
                    abs
                };
                let span = make_quoted_span(
                    src,
                    field_start,
                    field_end,
                    q_in_field,
                    quote,
                    reject_errors,
                )?;
                if col < schema_ncols {
                    let slot = self.schema_to_slot[col];
                    if slot != u32::MAX {
                        spans[row * num_needed + slot as usize] = span;
                    }
                }
                col += 1;
                field_start = abs + 1;
                if is_nl {
                    self.finish_row_spans(row, col, row_start, abs, spans, reject_errors)?;
                    row += 1;
                    col = 0;
                    row_start = abs + 1;
                    if row == BATCH_SIZE {
                        // Safe invariant: `is_nl` was unquoted so quote parity at `abs + 1` is 0.
                        *cursor = abs + 1;
                        return Ok((row, batch_start, abs + 1));
                    }
                }
            }
            if m.quote != 0 && prev_bit < 64 {
                field_q_count =
                    (field_q_count + count_bits_sat3(m.quote & !((1u64 << prev_bit) - 1))).min(3);
            }
            blk_base += 64;
        }

        if prev_in_quote != 0 && reject_errors {
            return Err(CsvError::UnclosedQuote {
                offset: field_start,
            });
        }
        if field_start < end || col > 0 {
            let field_end = if end > field_start && src[end - 1] == b'\r' && prev_in_quote == 0 {
                end - 1
            } else {
                end
            };
            let span = make_quoted_span(
                src,
                field_start,
                field_end,
                field_q_count,
                quote,
                reject_errors,
            )?;
            if col < schema_ncols {
                let slot = self.schema_to_slot[col];
                if slot != u32::MAX {
                    spans[row * num_needed + slot as usize] = span;
                }
            }
            self.finish_row_spans(row, col + 1, row_start, end, spans, reject_errors)?;
            row += 1;
        }
        *cursor = end;
        Ok((row, batch_start, end))
    }
}

#[cfg(target_arch = "x86_64")]
def_csv_x86_wrappers!(
    scan_batch_quote_free_avx2,
    scan_batch_quote_free_sse,
    (plan: &CsvScanPlan, src: &[u8], cursor: &mut usize, end: usize, spans: &mut [FieldSpan]) -> Result<(usize, usize, usize), CsvError>
    => plan.scan_batch_quote_free_core(src, cursor, end, spans)
);

#[cfg(target_arch = "x86_64")]
def_csv_x86_wrappers!(
    scan_batch_spec_quote_free_avx2,
    scan_batch_spec_quote_free_sse,
    (plan: &CsvScanPlan, src: &[u8], cursor: &mut usize, end: usize, spans: &mut [FieldSpan]) -> Result<(usize, usize, usize), CsvError>
    => plan.scan_batch_spec_quote_free_core(src, cursor, end, spans)
);

#[cfg(target_arch = "x86_64")]
def_csv_x86_wrappers!(
    scan_batch_quoted_avx2,
    scan_batch_quoted_sse,
    (plan: &CsvScanPlan, src: &[u8], cursor: &mut usize, end: usize, spans: &mut [FieldSpan]) -> Result<(usize, usize, usize), CsvError>
    => plan.scan_batch_quoted_core(src, cursor, end, spans)
);
