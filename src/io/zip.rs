//! Streaming ZIP & ZIP64 archive reader and writer (`no_std + alloc`, `#![forbid(unsafe_code)]`).
//!
//! Supports `STORED (0)` and `DEFLATE (8)` (via `zlib-rs` on native targets and `miniz_oxide` on
//! WebAssembly / Miri), verifies CRC-32 via [`crate::io::checksum`], enforces cumulative
//! decompression-bomb budgets and zip-slip path validation, and supports verbatim raw-entry
//! passthrough for surgical archive writeback.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use alloc::collections::BTreeSet;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;
use core::fmt;
use core::ops::ControlFlow;

use crate::host::{ByteWrite, IoError};
use crate::io::checksum::Crc32;
pub use crate::io::checksum::crc32_ieee;

const SIG_LFH: u32 = 0x0403_4B50;
const SIG_DATA_DESC: u32 = 0x0807_4B50;
const SIG_CDFH: u32 = 0x0201_4B50;
const SIG_EOCD: u32 = 0x0605_4B50;
const SIG_EOCD64: u32 = 0x0606_4B50;
const SIG_LOC64: u32 = 0x0706_4B50;
const EXTRA_ZIP64: u16 = 0x0001;
const FLAG_ENCRYPTED: u16 = 1 << 0;
const FLAG_DATA_DESC: u16 = 1 << 3;
const FLAG_UTF8: u16 = 1 << 11;
const OLE2_MAGIC: [u8; 8] = [0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1];

/// Compression method `STORED` (uncompressed).
pub const METHOD_STORE: u16 = 0;
/// Compression method `DEFLATE` (RFC 1951 raw deflate).
pub const METHOD_DEFLATE: u16 = 8;

/// Error returned while reading or writing a ZIP / ZIP64 archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub(crate) enum ZipError {
    /// Malformed, truncated, checksum-failing, overlapping, or zip-slip archive.
    Invalid(&'static str),
    /// Entry count or cumulative decompression-bomb budget exceeded.
    LimitExceeded(&'static str),
    /// Valid ZIP feature outside the supported subset (e.g. encrypted or multi-disk archives).
    Unsupported(&'static str),
    /// Heap allocation failed.
    OutOfMemory,
    /// Underlying [`ByteWrite`] I/O failure during streaming archive writes.
    Io(IoError),
}

impl fmt::Display for ZipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(m) => write!(f, "invalid ZIP archive: {m}"),
            Self::LimitExceeded(m) => write!(f, "ZIP safety limit exceeded: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported ZIP feature: {m}"),
            Self::OutOfMemory => f.write_str("ZIP allocation failed"),
            Self::Io(e) => write!(f, "ZIP I/O error: {e}"),
        }
    }
}

impl From<IoError> for ZipError {
    #[inline]
    fn from(err: IoError) -> Self {
        match err {
            IoError::OutOfMemory => Self::OutOfMemory,
            other => Self::Io(other),
        }
    }
}

impl core::error::Error for ZipError {}

/// Safety limits enforced when opening and reading a [`ZipArchive`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ZipLimits {
    /// Cumulative maximum uncompressed bytes allowed across all read entries.
    pub max_uncompressed_bytes: usize,
    /// Maximum number of entries allowed in the archive.
    pub max_entries: usize,
}

impl Default for ZipLimits {
    fn default() -> Self {
        Self {
            max_uncompressed_bytes: 256 * 1024 * 1024,
            max_entries: 4096,
        }
    }
}

/// Metadata and raw compressed payload span of one validated ZIP archive member.
#[derive(Debug, Clone, Default)]
pub struct ZipEntry {
    /// Validated UTF-8 archive entry name (relative, forward-slash separated).
    pub name: String,
    /// Version made by (Central Directory).
    pub version_made_by: u16,
    /// Version needed to extract.
    pub version_needed: u16,
    /// General purpose bit flags.
    pub flags: u16,
    /// Compression method (`0` = STORED, `8` = DEFLATE).
    pub method: u16,
    /// MS-DOS modification time.
    pub mod_time: u16,
    /// MS-DOS modification date.
    pub mod_date: u16,
    /// IEEE 802.3 CRC-32 of uncompressed payload.
    pub crc32: u32,
    /// Internal file attributes.
    pub internal_attrs: u16,
    /// External file attributes.
    pub external_attrs: u32,
    /// Compressed byte size.
    pub comp_size: u64,
    /// Declared uncompressed byte size.
    pub uncomp_size: u64,
    /// Byte offset of the Local File Header in the source archive.
    pub local_offset: u64,
    /// Byte offset of compressed payload start in the source archive.
    pub data_offset: u64,
    /// Exclusive byte offset of compressed payload end in the source archive.
    pub data_end: u64,
    /// Preserved non-ZIP64 extra field bytes from Local File Header.
    pub lfh_extra: Vec<u8>,
    /// Preserved non-ZIP64 extra field bytes from Central Directory header.
    pub cd_extra: Vec<u8>,
}

/// Outcome of streaming a ZIP entry via [`ZipArchive::stream_entry_with_carry`].
#[cfg_attr(not(feature = "fmt-sheet"), allow(dead_code))]
pub(crate) enum StreamOutcome {
    /// Entry was fully streamed, size-checked, and CRC-32 verified.
    Completed,
    /// Callback requested early stop or carry buffer reached its cap; contains already inflated
    /// bytes when the backend decoded the full entry upfront.
    Aborted(Option<Vec<u8>>),
}

/// Validated zero-copy ZIP / ZIP64 archive reader with cumulative decompression-bomb accounting.
pub struct ZipArchive<'a> {
    src: &'a [u8],
    entries: Vec<ZipEntry>,
    max_uncompressed_bytes: usize,
    cumulative_inflated: Cell<usize>,
}

impl<'a> ZipArchive<'a> {
    /// Opens and validates a ZIP or ZIP64 archive in `src` under `limits`.
    pub(crate) fn open(src: &'a [u8], limits: ZipLimits) -> Result<Self, ZipError> {
        if src.starts_with(&OLE2_MAGIC) {
            return Err(ZipError::Unsupported(
                "encrypted OOXML or legacy binary OLE2 (.xls) file is not supported",
            ));
        }
        if src.len() < 22 {
            return Err(ZipError::Invalid("archive shorter than EOCD record"));
        }
        let (entries_total, cd_size, cd_offset) = locate_central_directory(src)?;
        if entries_total > limits.max_entries as u64 {
            return Err(ZipError::LimitExceeded(
                "ZIP entry count exceeds max_entries limit",
            ));
        }
        let cd_off = to_usize(cd_offset, "CD offset overflow")?;
        let cd_end = bound(
            cd_off,
            to_usize(cd_size, "CD size overflow")?,
            src.len(),
            "CD OOB",
        )?;
        let count = entries_total as usize;
        let (mut entries, mut seen_names, mut pos) =
            (Vec::with_capacity(count.min(256)), BTreeSet::new(), cd_off);
        for _ in 0..count {
            if cd_end - pos < 46 || rd_u32(src, pos) != SIG_CDFH {
                return Err(ZipError::Invalid("corrupt central directory header"));
            }
            let (mut comp_size, mut uncomp_size) = (
                u64::from(rd_u32(src, pos + 20)),
                u64::from(rd_u32(src, pos + 24)),
            );
            let (name_len, extra_len, comment_len) = (
                usize::from(rd_u16(src, pos + 28)),
                usize::from(rd_u16(src, pos + 30)),
                usize::from(rd_u16(src, pos + 32)),
            );
            let (mut disk_start, mut local_offset) = (
                u32::from(rd_u16(src, pos + 34)),
                u64::from(rd_u32(src, pos + 42)),
            );
            let name_start = pos + 46;
            if name_len + extra_len + comment_len > cd_end - name_start {
                return Err(ZipError::Invalid("CD entry out of bounds"));
            }
            let (extra_start, comment_start) =
                (name_start + name_len, name_start + name_len + extra_len);
            let name = core::str::from_utf8(&src[name_start..extra_start])
                .map_err(|_| ZipError::Invalid("ZIP entry name is not valid UTF-8"))?;
            validate_zip_entry_path(name)?;
            if !seen_names.insert(name.to_ascii_lowercase()) {
                return Err(ZipError::Invalid("duplicate or case-colliding ZIP entry"));
            }
            let flags = rd_u16(src, pos + 8);
            if (flags & FLAG_ENCRYPTED) != 0 {
                return Err(ZipError::Unsupported("encrypted ZIP entries unsupported"));
            }
            let cd_extra_raw = &src[extra_start..comment_start];
            if [uncomp_size, comp_size, local_offset].contains(&0xFFFF_FFFF) || disk_start == 0xFFFF
            {
                parse_cd_zip64_extra(
                    cd_extra_raw,
                    &mut uncomp_size,
                    &mut comp_size,
                    &mut local_offset,
                    &mut disk_start,
                )?;
            }
            if disk_start != 0 {
                return Err(ZipError::Unsupported("multi-disk ZIP archives unsupported"));
            }
            let lfh_off = to_usize(local_offset, "LFH offset overflow")?;
            let lfh_hdr_end = bound(lfh_off, 30, cd_off, "invalid LFH")?;
            if rd_u32(src, lfh_off) != SIG_LFH {
                return Err(ZipError::Invalid("invalid local file header signature"));
            }
            let lfh_extra_start = bound(
                lfh_hdr_end,
                usize::from(rd_u16(src, lfh_off + 26)),
                cd_off,
                "LFH OOB",
            )?;
            let data_off = bound(
                lfh_extra_start,
                usize::from(rd_u16(src, lfh_off + 28)),
                cd_off,
                "LFH OOB",
            )?;
            let data_end = bound(
                data_off,
                to_usize(comp_size, "comp_size overflow")?,
                cd_off,
                "entry OOB",
            )?;
            entries.push(ZipEntry {
                name: name.to_string(),
                version_made_by: rd_u16(src, pos + 4),
                version_needed: rd_u16(src, pos + 6),
                flags,
                method: rd_u16(src, pos + 10),
                mod_time: rd_u16(src, pos + 12),
                mod_date: rd_u16(src, pos + 14),
                crc32: rd_u32(src, pos + 16),
                internal_attrs: rd_u16(src, pos + 36),
                external_attrs: rd_u32(src, pos + 38),
                comp_size,
                uncomp_size,
                local_offset,
                data_offset: data_off as u64,
                data_end: data_end as u64,
                lfh_extra: strip_zip64_extra(&src[lfh_extra_start..data_off]),
                cd_extra: strip_zip64_extra(cd_extra_raw),
            });
            pos = comment_start + comment_len;
        }

        let mut spans: Vec<_> = entries
            .iter()
            .map(|e| (e.local_offset, e.data_end))
            .collect();
        spans.sort_unstable();
        if spans.windows(2).any(|w| w[0].1 > w[1].0) {
            return Err(ZipError::Invalid("overlapping ZIP entries detected"));
        }
        Ok(Self {
            src,
            entries,
            max_uncompressed_bytes: limits.max_uncompressed_bytes,
            cumulative_inflated: Cell::new(0),
        })
    }

    /// Returns all entries in Central Directory order.
    #[inline]
    #[must_use]
    pub fn entries(&self) -> &[ZipEntry] {
        &self.entries
    }

    /// Finds an entry by exact path (or ASCII case-insensitive fallback).
    #[must_use]
    pub fn find_entry(&self, name: &str) -> Option<&ZipEntry> {
        let trimmed = name.trim_start_matches('/');
        self.entries.iter().find(|e| e.name == trimmed).or_else(|| {
            self.entries
                .iter()
                .find(|e| e.name.eq_ignore_ascii_case(trimmed))
        })
    }

    /// Returns the raw (possibly compressed) bytes of `entry` straight from the archive.
    #[inline]
    #[must_use]
    pub fn raw_entry_bytes(&self, entry: &ZipEntry) -> &'a [u8] {
        &self.src[entry.data_offset as usize..entry.data_end as usize]
    }

    /// Reads, decompresses (if deflated), verifies CRC-32, and enforces the cumulative budget.
    pub(crate) fn read_entry(&self, entry: &ZipEntry) -> Result<Vec<u8>, ZipError> {
        self.read_entry_bounded(entry, self.max_uncompressed_bytes)
    }

    fn remaining_budget(&self, entry: &ZipEntry, budget_cap: usize) -> Result<usize, ZipError> {
        let remaining = self
            .max_uncompressed_bytes
            .min(budget_cap)
            .saturating_sub(self.cumulative_inflated.get());
        if entry.uncomp_size > remaining as u64 {
            return Err(ZipError::LimitExceeded("ZIP exceeds decompression budget"));
        }
        Ok(remaining)
    }

    #[cfg(any(target_family = "wasm", miri))]
    fn inflate_entry_miniz(
        &self,
        entry: &ZipEntry,
        budget_cap: usize,
    ) -> Result<Vec<u8>, ZipError> {
        let remaining = self.remaining_budget(entry, budget_cap)?;
        #[cfg(any(target_family = "wasm", miri))]
        let _ = remaining;
        let already = self.cumulative_inflated.get();
        let cap = usize::try_from(entry.uncomp_size)
            .map_err(|_| ZipError::LimitExceeded("ZIP entry size overflow"))?
            .min(remaining);
        let raw = self.raw_entry_bytes(entry);
        let out = miniz_oxide::inflate::decompress_to_vec_with_limit(raw, cap).map_err(|_| {
            self.cumulative_inflated
                .set(already.saturating_add(raw.len()));
            ZipError::Invalid("raw DEFLATE failed")
        })?;
        self.cumulative_inflated
            .set(already.saturating_add(out.len()));
        if out.len() as u64 != entry.uncomp_size {
            return Err(ZipError::Invalid("ZIP entry size mismatches header"));
        }
        if crc32_ieee(&out) != entry.crc32 {
            return Err(ZipError::Invalid("ZIP entry CRC-32 mismatch"));
        }
        Ok(out)
    }

    /// Streams an entry's uncompressed bytes into `on_buf(buf, is_eof)`, carrying unconsumed
    /// trailing bytes up to `max_carry` across 64 KiB inflate chunks while verifying budget and
    /// CRC-32. Returning `ControlFlow::Break(())` aborts streaming immediately.
    pub(crate) fn stream_entry_with_carry<E, F>(
        &self,
        entry: &ZipEntry,
        budget_cap: usize,
        max_carry: usize,
        mut on_buf: F,
    ) -> Result<StreamOutcome, E>
    where
        E: From<ZipError>,
        F: FnMut(&[u8], bool) -> Result<ControlFlow<(), usize>, E>,
    {
        #[cfg(any(target_family = "wasm", miri))]
        let _ = max_carry;
        #[cfg(any(target_family = "wasm", miri))]
        if entry.method == METHOD_DEFLATE {
            let out = self.inflate_entry_miniz(entry, budget_cap)?;
            return Ok(match on_buf(&out, true)? {
                ControlFlow::Continue(_) => StreamOutcome::Completed,
                ControlFlow::Break(()) => StreamOutcome::Aborted(Some(out)),
            });
        }
        let remaining = self.remaining_budget(entry, budget_cap)?;
        #[cfg(any(target_family = "wasm", miri))]
        let _ = remaining;
        let raw = self.raw_entry_bytes(entry);
        let (total, crc, tail) = match entry.method {
            METHOD_STORE => {
                if raw.len() as u64 != entry.uncomp_size {
                    return Err(ZipError::Invalid("STORED entry size mismatches header").into());
                }
                self.cumulative_inflated
                    .set(self.cumulative_inflated.get().saturating_add(raw.len()));
                (raw.len(), crc32_ieee(raw), Vec::new())
            }
            #[cfg(all(not(target_family = "wasm"), not(miri)))]
            METHOD_DEFLATE => {
                let cap = usize::try_from(entry.uncomp_size)
                    .map_err(|_| ZipError::LimitExceeded("ZIP entry size overflow"))?
                    .min(remaining);
                let mut inf = zlib_rs::Inflate::new(false, 15);
                let mut buf = vec![0u8; 65_536.min(cap.max(1)).min(max_carry.max(1))];
                let (mut in_pos, mut total, mut carry, mut crc) = (0, 0, 0, Crc32::new());
                loop {
                    if carry == buf.len() && total < cap {
                        if carry >= max_carry {
                            return Ok(StreamOutcome::Aborted(None));
                        }
                        let nl = buf.len().saturating_mul(2).min(cap).min(max_carry);
                        buf.try_reserve(nl - buf.len())
                            .map_err(|_| ZipError::OutOfMemory)?;
                        buf.resize(nl, 0);
                    }
                    let (bi, bo) = (inf.total_in() as usize, inf.total_out() as usize);
                    let avail = (cap - total).min(buf.len() - carry);
                    let mut probe = [0u8; 1];
                    let (dst, probing) = if avail == 0 {
                        (&mut probe[..], true)
                    } else {
                        (&mut buf[carry..carry + avail], false)
                    };
                    let status = inf
                        .decompress(&raw[in_pos..], dst, zlib_rs::InflateFlush::NoFlush)
                        .map_err(|_| ZipError::Invalid("raw DEFLATE failed"))?;
                    let (prod, cons) =
                        (inf.total_out() as usize - bo, inf.total_in() as usize - bi);
                    in_pos += cons;
                    if prod > 0 {
                        self.cumulative_inflated
                            .set(self.cumulative_inflated.get().saturating_add(prod));
                        if probing {
                            return Err(ZipError::Invalid("DEFLATE exceeded declared size").into());
                        }
                        crc.update(&buf[carry..carry + prod]);
                        total += prod;
                        let filled = carry + prod;
                        match on_buf(&buf[..filled], false)? {
                            ControlFlow::Continue(u) => {
                                let used = u.min(filled);
                                carry = filled - used;
                                if carry > 0 && used > 0 {
                                    buf.copy_within(used..filled, 0);
                                }
                            }
                            ControlFlow::Break(()) => return Ok(StreamOutcome::Aborted(None)),
                        }
                    }
                    if status == zlib_rs::Status::StreamEnd {
                        break;
                    }
                    if (prod == 0 && cons == 0)
                        || (status == zlib_rs::Status::BufError && in_pos >= raw.len())
                    {
                        return Err(ZipError::Invalid("truncated DEFLATE").into());
                    }
                }
                buf.truncate(carry);
                (total, crc.finalize(), buf)
            }
            _ => return Err(ZipError::Unsupported("unsupported ZIP compression method").into()),
        };
        if total as u64 != entry.uncomp_size {
            return Err(ZipError::Invalid("ZIP entry size mismatches header").into());
        }
        if crc != entry.crc32 {
            return Err(ZipError::Invalid("ZIP entry CRC-32 mismatch").into());
        }
        let final_buf = if entry.method == METHOD_STORE {
            raw
        } else {
            &tail
        };
        Ok(match on_buf(final_buf, true)? {
            ControlFlow::Continue(_) => StreamOutcome::Completed,
            ControlFlow::Break(()) => StreamOutcome::Aborted(None),
        })
    }

    /// Reads `entry` under an explicit cumulative budget cap (clamped to `self`'s open limit).
    pub(crate) fn read_entry_bounded(
        &self,
        entry: &ZipEntry,
        budget_cap: usize,
    ) -> Result<Vec<u8>, ZipError> {
        #[cfg(any(target_family = "wasm", miri))]
        if entry.method == METHOD_DEFLATE {
            return self.inflate_entry_miniz(entry, budget_cap);
        }
        let mut out = Vec::new();
        let _ =
            self.stream_entry_with_carry::<ZipError, _>(entry, budget_cap, 65_536, |ch, _| {
                out.try_reserve(ch.len())
                    .map_err(|_| ZipError::OutOfMemory)?;
                out.extend_from_slice(ch);
                Ok(ControlFlow::Continue(ch.len()))
            })?;
        Ok(out)
    }

    /// Reads an entry by path name, returning `Ok(None)` if absent.
    pub(crate) fn read_entry_by_name(&self, name: &str) -> Result<Option<Vec<u8>>, ZipError> {
        self.read_entry_by_name_bounded(name, self.max_uncompressed_bytes)
    }

    /// Reads an entry by path name under an explicit cumulative budget cap.
    pub(crate) fn read_entry_by_name_bounded(
        &self,
        name: &str,
        budget_cap: usize,
    ) -> Result<Option<Vec<u8>>, ZipError> {
        self.find_entry(name)
            .map(|e| self.read_entry_bounded(e, budget_cap))
            .transpose()
    }
}

fn validate_zip_entry_path(name: &str) -> Result<(), ZipError> {
    let b = name.as_bytes();
    if b.is_empty() || b.contains(&0) || b.contains(&b'\\') || b[0] == b'/' {
        return Err(ZipError::Invalid("invalid or unsafe ZIP entry path"));
    }
    if (b.len() >= 2 && b[1] == b':' && b[0].is_ascii_alphabetic())
        || name.split('/').any(|c| c == "..")
    {
        return Err(ZipError::Invalid("unsafe drive or traversal ZIP path"));
    }
    Ok(())
}

fn locate_central_directory(src: &[u8]) -> Result<(u64, u64, u64), ZipError> {
    let min_pos = src.len().saturating_sub(22 + 65_535);
    for p in (min_pos..=src.len() - 22).rev() {
        if rd_u32(src, p) != SIG_EOCD || usize::from(rd_u16(src, p + 20)) != src.len() - p - 22 {
            continue;
        }
        let [disk, cd_disk, ent_d, ent_t] = [4, 6, 8, 10].map(|o| rd_u16(src, p + o));
        let (cd_size, cd_off) = (rd_u32(src, p + 12), rd_u32(src, p + 16));
        if [disk, cd_disk, ent_d, ent_t].contains(&0xFFFF)
            || cd_size == 0xFFFF_FFFF
            || cd_off == 0xFFFF_FFFF
        {
            if p < 20 || rd_u32(src, p - 20) != SIG_LOC64 {
                continue;
            }
            let (loc_disk, eocd64_off, total_disks) =
                (rd_u32(src, p - 16), rd_u64(src, p - 12), rd_u32(src, p - 4));
            let loc_pos = (p - 20) as u64;
            if loc_disk != 0 || total_disks > 1 || eocd64_off > loc_pos || loc_pos - eocd64_off < 56
            {
                continue;
            }
            let e64 = eocd64_off as usize;
            let rec_size = rd_u64(src, e64 + 4);
            let [e_ent, e_sz, e_off] = [32, 40, 48].map(|o| rd_u64(src, e64 + o));
            if rd_u32(src, e64) == SIG_EOCD64
                && rec_size >= 44
                && rec_size <= loc_pos - eocd64_off - 12
                && rd_u32(src, e64 + 16) == 0
                && rd_u32(src, e64 + 20) == 0
                && rd_u64(src, e64 + 24) == e_ent
                && e_off.checked_add(e_sz).is_some_and(|e| e <= eocd64_off)
            {
                return Ok((e_ent, e_sz, e_off));
            }
            continue;
        }
        if disk == 0
            && cd_disk == 0
            && ent_d == ent_t
            && u64::from(cd_off)
                .checked_add(u64::from(cd_size))
                .is_some_and(|e| e <= p as u64)
        {
            return Ok((u64::from(ent_t), u64::from(cd_size), u64::from(cd_off)));
        }
    }
    Err(ZipError::Invalid("missing valid ZIP EOCD record"))
}

fn next_extra_field(extra: &[u8], pos: &mut usize) -> Option<(u16, usize, usize)> {
    if *pos + 4 > extra.len() {
        return None;
    }
    let (id, sz, data_off) = (
        rd_u16(extra, *pos),
        usize::from(rd_u16(extra, *pos + 2)),
        *pos + 4,
    );
    if sz > extra.len() - data_off {
        return None;
    }
    *pos = data_off + sz;
    Some((id, data_off, sz))
}

fn parse_cd_zip64_extra(
    extra: &[u8],
    uncomp: &mut u64,
    comp: &mut u64,
    local_off: &mut u64,
    disk_start: &mut u32,
) -> Result<(), ZipError> {
    let (nu, nc, no, nd) = (
        *uncomp == 0xFFFF_FFFF,
        *comp == 0xFFFF_FFFF,
        *local_off == 0xFFFF_FFFF,
        *disk_start == 0xFFFF,
    );
    let need = (usize::from(nu) + usize::from(nc) + usize::from(no)) * 8 + usize::from(nd) * 4;
    let mut pos = 0usize;
    while let Some((id, mut c, sz)) = next_extra_field(extra, &mut pos) {
        if id == EXTRA_ZIP64 {
            if sz < need {
                return Err(ZipError::Invalid("truncated ZIP64 extra field"));
            }
            for (flag, dst) in [(nu, uncomp), (nc, comp), (no, local_off)] {
                if flag {
                    *dst = rd_u64(extra, c);
                    c += 8;
                }
            }
            if nd {
                *disk_start = rd_u32(extra, c);
            }
            return Ok(());
        }
    }
    Err(ZipError::Invalid("missing ZIP64 extra field"))
}

fn strip_zip64_extra(extra: &[u8]) -> Vec<u8> {
    let (mut out, mut pos) = (Vec::new(), 0usize);
    while let Some((id, data_off, sz)) = next_extra_field(extra, &mut pos) {
        if id != EXTRA_ZIP64 {
            out.extend_from_slice(&extra[data_off - 4..data_off + sz]);
        }
    }
    out
}

fn deflate_raw(src: &[u8]) -> Result<Vec<u8>, ZipError> {
    #[cfg(all(not(target_family = "wasm"), not(miri)))]
    {
        let mut out = vec![0u8; zlib_rs::compress_bound(src.len()).saturating_add(64)];
        let cfg = zlib_rs::DeflateConfig {
            level: 6,
            window_bits: -15,
            ..zlib_rs::DeflateConfig::default()
        };
        let (written, rc) = zlib_rs::compress_slice(&mut out, src, cfg);
        if rc != zlib_rs::ReturnCode::Ok {
            return Err(ZipError::Invalid("raw DEFLATE compression failed"));
        }
        let len = written.len();
        out.truncate(len);
        Ok(out)
    }
    #[cfg(any(target_family = "wasm", miri))]
    {
        Ok(miniz_oxide::deflate::compress_to_vec(src, 6))
    }
}

struct StreamDeflater {
    #[cfg(all(not(target_family = "wasm"), not(miri)))]
    inner: zlib_rs::Deflate,
    #[cfg(any(target_family = "wasm", miri))]
    inner: alloc::boxed::Box<miniz_oxide::deflate::core::CompressorOxide>,
    out_buf: Vec<u8>,
}

impl StreamDeflater {
    fn new() -> Self {
        Self {
            #[cfg(all(not(target_family = "wasm"), not(miri)))]
            inner: zlib_rs::Deflate::new(6, false, 15),
            #[cfg(any(target_family = "wasm", miri))]
            inner: {
                let flags = miniz_oxide::deflate::core::create_comp_flags_from_zip_params(6, 0, 0);
                alloc::boxed::Box::new(miniz_oxide::deflate::core::CompressorOxide::new(flags))
            },
            out_buf: vec![0u8; 32 * 1024],
        }
    }

    fn pump(
        &mut self,
        mut input: &[u8],
        finish: bool,
        mut on_out: impl FnMut(&[u8]) -> Result<(), ZipError>,
    ) -> Result<u64, ZipError> {
        let mut produced = 0u64;
        #[cfg(all(not(target_family = "wasm"), not(miri)))]
        {
            let flush = if finish {
                zlib_rs::DeflateFlush::Finish
            } else {
                zlib_rs::DeflateFlush::NoFlush
            };
            loop {
                let (bi, bo) = (self.inner.total_in(), self.inner.total_out());
                let status = self
                    .inner
                    .compress(input, &mut self.out_buf, flush)
                    .map_err(|_| ZipError::Invalid("streaming DEFLATE failed"))?;
                let cons = (self.inner.total_in() - bi) as usize;
                let prod = (self.inner.total_out() - bo) as usize;
                input = &input[cons..];
                if prod > 0 {
                    on_out(&self.out_buf[..prod])?;
                    produced += prod as u64;
                }
                if finish {
                    if status == zlib_rs::Status::StreamEnd {
                        break;
                    }
                    if prod == 0 && cons == 0 {
                        return Err(ZipError::Invalid("streaming DEFLATE stalled"));
                    }
                } else if input.is_empty() && prod < self.out_buf.len() {
                    break;
                }
            }
        }
        #[cfg(any(target_family = "wasm", miri))]
        {
            let flush = if finish {
                miniz_oxide::MZFlush::Finish
            } else {
                miniz_oxide::MZFlush::None
            };
            loop {
                let res = miniz_oxide::deflate::stream::deflate(
                    &mut self.inner,
                    input,
                    &mut self.out_buf,
                    flush,
                );
                input = &input[res.bytes_consumed..];
                if res.bytes_written > 0 {
                    on_out(&self.out_buf[..res.bytes_written])?;
                    produced += res.bytes_written as u64;
                }
                match res.status {
                    Ok(miniz_oxide::MZStatus::StreamEnd) => break,
                    Ok(_)
                        if !finish
                            && input.is_empty()
                            && res.bytes_written < self.out_buf.len() =>
                    {
                        break;
                    }
                    Ok(_) => {}
                    Err(miniz_oxide::MZError::Buf) if !finish && input.is_empty() => break,
                    Err(_) => return Err(ZipError::Invalid("streaming DEFLATE failed")),
                }
            }
        }
        Ok(produced)
    }
}

struct ActiveStreamEntry {
    meta: ZipEntry,
    crc: Crc32,
    deflater: StreamDeflater,
}

macro_rules! push_le {
    ($dst:expr, $($v:expr),+ $(,)?) => {{
        $( $dst.extend_from_slice(&($v).to_le_bytes()); )+
    }};
}

fn encode_central_dir(
    entries: &[ZipEntry],
    cd_offset: u64,
    out: &mut Vec<u8>,
) -> Result<(), ZipError> {
    let start = out.len();
    for e in entries {
        let z64 = [e.uncomp_size, e.comp_size, e.local_offset];
        let zcnt = z64.iter().filter(|&&v| v >= 0xFFFF_FFFF).count() as u16;
        let mut cd_extra = e.cd_extra.clone();
        if zcnt > 0 {
            push_le!(&mut cd_extra, EXTRA_ZIP64, zcnt * 8);
            for v in z64.into_iter().filter(|&v| v >= 0xFFFF_FFFF) {
                push_le!(&mut cd_extra, v);
            }
        }
        let ver = if zcnt > 0 {
            e.version_needed.max(45)
        } else {
            e.version_needed
        };
        let name_len = to_u16(e.name.len(), "name > 65535")?;
        let extra_len = to_u16(cd_extra.len(), "extra > 65535")?;
        push_le!(out, SIG_CDFH, e.version_made_by);
        push_common_hdr(
            out,
            e,
            ver,
            e.comp_size.min(0xFFFF_FFFF) as u32,
            e.uncomp_size.min(0xFFFF_FFFF) as u32,
            name_len,
            extra_len,
        );
        push_le!(
            out,
            0u32,
            e.internal_attrs,
            e.external_attrs,
            e.local_offset.min(0xFFFF_FFFF) as u32
        );
        out.extend_from_slice(e.name.as_bytes());
        out.extend_from_slice(&cd_extra);
    }
    let (cd_size, count) = ((out.len() - start) as u64, entries.len() as u64);
    if count >= 0xFFFF || cd_size >= 0xFFFF_FFFF || cd_offset >= 0xFFFF_FFFF {
        let e64 = cd_offset.saturating_add(cd_size);
        push_le!(
            out,
            SIG_EOCD64,
            44u64,
            45u32 | (45 << 16),
            0u64,
            count,
            count,
            cd_size,
            cd_offset,
            SIG_LOC64,
            0u32,
            e64,
            1u32
        );
    }
    let c16 = count.min(0xFFFF) as u16;
    push_le!(
        out,
        SIG_EOCD,
        0u32,
        c16,
        c16,
        cd_size.min(0xFFFF_FFFF) as u32,
        cd_offset.min(0xFFFF_FFFF) as u32,
        0u16
    );
    Ok(())
}

fn encode_lfh(e: &mut ZipEntry, lfh_extra_base: &[u8], out: &mut Vec<u8>) -> Result<(), ZipError> {
    let name_len = to_u16(e.name.len(), "ZIP entry name > 65535")?;
    let need_z64 = (e.flags & FLAG_DATA_DESC) == 0
        && (e.comp_size >= 0xFFFF_FFFF || e.uncomp_size >= 0xFFFF_FFFF);
    let mut lfh_extra = Vec::with_capacity(lfh_extra_base.len() + 20);
    lfh_extra.extend_from_slice(lfh_extra_base);
    if need_z64 {
        push_le!(
            &mut lfh_extra,
            EXTRA_ZIP64,
            16u16,
            e.uncomp_size,
            e.comp_size
        );
    }
    let lfh_extra_len = to_u16(lfh_extra.len(), "ZIP local extra > 65535")?;
    e.version_needed = e.version_needed.max(if need_z64 { 45 } else { 20 });

    push_le!(out, SIG_LFH);
    let lim = |v: u64| if need_z64 { 0xFFFF_FFFF } else { v as u32 };
    let (crc, comp32, uncomp32) = if (e.flags & FLAG_DATA_DESC) != 0 {
        (0u32, 0u32, 0u32)
    } else {
        (e.crc32, lim(e.comp_size), lim(e.uncomp_size))
    };
    push_le!(
        out,
        e.version_needed,
        e.flags,
        e.method,
        e.mod_time,
        e.mod_date,
        crc,
        comp32,
        uncomp32,
        name_len,
        lfh_extra_len
    );
    out.extend_from_slice(e.name.as_bytes());
    out.extend_from_slice(&lfh_extra);
    Ok(())
}

fn encode_data_descriptor(e: &ZipEntry, out: &mut Vec<u8>) {
    if e.comp_size >= 0xFFFF_FFFF || e.uncomp_size >= 0xFFFF_FFFF {
        push_le!(out, SIG_DATA_DESC, e.crc32, e.comp_size, e.uncomp_size);
    } else {
        push_le!(
            out,
            SIG_DATA_DESC,
            e.crc32,
            e.comp_size as u32,
            e.uncomp_size as u32
        );
    }
}

/// Streaming ZIP / ZIP64 archive writer emitting directly to [`ByteWrite`] in bounded RAM,
/// supporting streaming DEFLATE entries with ZIP data descriptors (`0x0008`) and incremental CRC-32.
#[derive(Default)]
pub(crate) struct ZipStreamWriter {
    pos: u64,
    entries: Vec<ZipEntry>,
    active: Option<ActiveStreamEntry>,
}

impl ZipStreamWriter {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn write_bytes(&mut self, bytes: &[u8], out: &mut dyn ByteWrite) -> Result<(), ZipError> {
        out.write_all(bytes)?;
        self.pos = self.pos.saturating_add(bytes.len() as u64);
        Ok(())
    }

    fn add_entry(
        &mut self,
        name: &str,
        data: &[u8],
        deflate: bool,
        out: &mut dyn ByteWrite,
    ) -> Result<(), ZipError> {
        if self.active.is_some() {
            return Err(ZipError::Invalid("finish active streaming ZIP entry first"));
        }
        validate_zip_entry_path(name)?;
        let crc = crc32_ieee(data);
        let compressed;
        let (method, payload) = if deflate && !data.is_empty() {
            compressed = deflate_raw(data)?;
            (METHOD_DEFLATE, compressed.as_slice())
        } else {
            (METHOD_STORE, data)
        };
        let mut meta = ZipEntry {
            name: name.to_string(),
            version_made_by: 20,
            version_needed: 20,
            flags: if name.is_ascii() { 0 } else { FLAG_UTF8 },
            method,
            crc32: crc,
            comp_size: payload.len() as u64,
            uncomp_size: data.len() as u64,
            local_offset: self.pos,
            ..ZipEntry::default()
        };
        let mut hdr = Vec::with_capacity(30 + name.len() + 20);
        encode_lfh(&mut meta, &[], &mut hdr)?;
        self.write_bytes(&hdr, out)?;
        self.write_bytes(payload, out)?;
        self.entries.push(meta);
        Ok(())
    }

    /// Writes an uncompressed (`STORED`) entry directly to `out`.
    pub(crate) fn add_stored(
        &mut self,
        name: &str,
        data: &[u8],
        out: &mut dyn ByteWrite,
    ) -> Result<(), ZipError> {
        self.add_entry(name, data, false, out)
    }

    /// Writes a raw-DEFLATE compressed entry directly to `out`.
    pub(crate) fn add_deflated(
        &mut self,
        name: &str,
        data: &[u8],
        out: &mut dyn ByteWrite,
    ) -> Result<(), ZipError> {
        self.add_entry(name, data, true, out)
    }

    /// Opens a streaming DEFLATE entry using ZIP data-descriptor bit `0x0008` and incremental CRC-32.
    pub(crate) fn begin_deflated(
        &mut self,
        name: &str,
        out: &mut dyn ByteWrite,
    ) -> Result<(), ZipError> {
        if self.active.is_some() {
            return Err(ZipError::Invalid("streaming ZIP entry already open"));
        }
        validate_zip_entry_path(name)?;
        let mut meta = ZipEntry {
            name: name.to_string(),
            version_made_by: 20,
            version_needed: 20,
            flags: FLAG_DATA_DESC | if name.is_ascii() { 0 } else { FLAG_UTF8 },
            method: METHOD_DEFLATE,
            local_offset: self.pos,
            ..ZipEntry::default()
        };
        let mut hdr = Vec::with_capacity(30 + name.len());
        encode_lfh(&mut meta, &[], &mut hdr)?;
        self.write_bytes(&hdr, out)?;
        self.active = Some(ActiveStreamEntry {
            meta,
            crc: Crc32::new(),
            deflater: StreamDeflater::new(),
        });
        Ok(())
    }

    /// Compresses `chunk` into the currently open streaming DEFLATE entry and writes directly to `out`.
    pub(crate) fn write_chunk(
        &mut self,
        chunk: &[u8],
        out: &mut dyn ByteWrite,
    ) -> Result<(), ZipError> {
        if chunk.is_empty() {
            return Ok(());
        }
        let Some(act) = self.active.as_mut() else {
            return Err(ZipError::Invalid("no active streaming ZIP entry"));
        };
        act.crc.update(chunk);
        act.meta.uncomp_size = act.meta.uncomp_size.saturating_add(chunk.len() as u64);
        let pos = &mut self.pos;
        let produced = act.deflater.pump(chunk, false, |bytes| {
            out.write_all(bytes)?;
            *pos = pos.saturating_add(bytes.len() as u64);
            Ok(())
        })?;
        act.meta.comp_size = act.meta.comp_size.saturating_add(produced);
        Ok(())
    }

    /// Finalizes the active streaming DEFLATE entry, emitting its ZIP data descriptor to `out`.
    pub(crate) fn finish_entry(&mut self, out: &mut dyn ByteWrite) -> Result<(), ZipError> {
        let Some(mut act) = self.active.take() else {
            return Err(ZipError::Invalid("no active streaming ZIP entry"));
        };
        let pos = &mut self.pos;
        let produced = act.deflater.pump(&[], true, |bytes| {
            out.write_all(bytes)?;
            *pos = pos.saturating_add(bytes.len() as u64);
            Ok(())
        })?;
        act.meta.comp_size = act.meta.comp_size.saturating_add(produced);
        act.meta.crc32 = act.crc.finalize();
        let mut dd = Vec::with_capacity(24);
        encode_data_descriptor(&act.meta, &mut dd);
        self.write_bytes(&dd, out)?;
        self.entries.push(act.meta);
        Ok(())
    }

    /// Copies an untouched entry from `archive` byte-for-byte without decompressing or recompressing.
    pub(crate) fn copy_raw_entry(
        &mut self,
        archive: &ZipArchive<'_>,
        e: &ZipEntry,
        out: &mut dyn ByteWrite,
    ) -> Result<(), ZipError> {
        if self.active.is_some() {
            return Err(ZipError::Invalid("finish active streaming ZIP entry first"));
        }
        let raw = archive.raw_entry_bytes(e);
        let mut meta = e.clone();
        meta.version_made_by = meta.version_made_by.max(20);
        meta.flags &= !FLAG_DATA_DESC;
        meta.comp_size = raw.len() as u64;
        meta.lfh_extra.clear();
        meta.local_offset = self.pos;
        let mut hdr = Vec::with_capacity(30 + meta.name.len() + e.lfh_extra.len() + 20);
        encode_lfh(&mut meta, &e.lfh_extra, &mut hdr)?;
        self.write_bytes(&hdr, out)?;
        self.write_bytes(raw, out)?;
        self.entries.push(meta);
        Ok(())
    }

    /// Emits the Central Directory + EOCD directly to `out`, returning total archive bytes written.
    pub(crate) fn finish(mut self, out: &mut dyn ByteWrite) -> Result<u64, ZipError> {
        if self.active.is_some() {
            self.finish_entry(out)?;
        }
        let mut cd = Vec::with_capacity(self.entries.len() * 64 + 64);
        encode_central_dir(&self.entries, self.pos, &mut cd)?;
        self.write_bytes(&cd, out)?;
        Ok(self.pos)
    }
}

/// In-memory ZIP / ZIP64 archive writer supporting fresh entries, streaming DEFLATE entries
/// (data-descriptor bit `0x0008` + incremental CRC-32), and verbatim raw passthrough copy.
#[derive(Default)]
pub(crate) struct ZipWriter {
    buf: Vec<u8>,
    inner: ZipStreamWriter,
}

impl ZipWriter {
    /// Creates a new empty [`ZipWriter`].
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Creates a new [`ZipWriter`] with pre-allocated output capacity.
    #[must_use]
    pub(crate) fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            inner: ZipStreamWriter::new(),
        }
    }

    /// Appends an uncompressed (`STORED`) entry.
    pub(crate) fn add_stored(&mut self, name: &str, data: &[u8]) -> Result<(), ZipError> {
        self.inner.add_stored(name, data, &mut self.buf)
    }

    /// Appends a raw-DEFLATE compressed entry (automatically falling back to STORED if empty).
    pub(crate) fn add_deflated(&mut self, name: &str, data: &[u8]) -> Result<(), ZipError> {
        self.inner.add_deflated(name, data, &mut self.buf)
    }

    /// Opens a streaming DEFLATE entry using ZIP data-descriptor bit `0x0008` and incremental CRC-32.
    pub(crate) fn begin_deflated(&mut self, name: &str) -> Result<(), ZipError> {
        self.inner.begin_deflated(name, &mut self.buf)
    }

    /// Compresses `chunk` into the currently open streaming DEFLATE entry.
    pub(crate) fn write_chunk(&mut self, chunk: &[u8]) -> Result<(), ZipError> {
        self.inner.write_chunk(chunk, &mut self.buf)
    }

    /// Finalizes the active streaming DEFLATE entry and emits its ZIP data descriptor.
    pub(crate) fn finish_entry(&mut self) -> Result<(), ZipError> {
        self.inner.finish_entry(&mut self.buf)
    }

    /// Copies an untouched entry from `archive` byte-for-byte without decompressing or recompressing.
    pub(crate) fn copy_raw_entry(
        &mut self,
        archive: &ZipArchive<'_>,
        e: &ZipEntry,
    ) -> Result<(), ZipError> {
        self.inner.copy_raw_entry(archive, e, &mut self.buf)
    }

    /// Finalizes the Central Directory (and ZIP64 EOCD if needed) and returns the finished ZIP bytes.
    pub(crate) fn finish(mut self) -> Result<Vec<u8>, ZipError> {
        self.inner.finish(&mut self.buf)?;
        Ok(self.buf)
    }
}

fn push_common_hdr(
    buf: &mut Vec<u8>,
    e: &ZipEntry,
    ver: u16,
    comp32: u32,
    uncomp32: u32,
    name_len: u16,
    extra_len: u16,
) {
    push_le!(
        buf, ver, e.flags, e.method, e.mod_time, e.mod_date, e.crc32, comp32, uncomp32, name_len,
        extra_len
    );
}

#[inline]
fn to_usize(v: u64, msg: &'static str) -> Result<usize, ZipError> {
    usize::try_from(v).map_err(|_| ZipError::Invalid(msg))
}
#[inline]
fn to_u16(v: usize, msg: &'static str) -> Result<u16, ZipError> {
    u16::try_from(v).map_err(|_| ZipError::Invalid(msg))
}
#[inline]
fn bound(base: usize, add: usize, lim: usize, msg: &'static str) -> Result<usize, ZipError> {
    base.checked_add(add)
        .filter(|&o| o <= lim)
        .ok_or(ZipError::Invalid(msg))
}
#[inline]
fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(b[off..off + 2].try_into().unwrap())
}
#[inline]
fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}
#[inline]
fn rd_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_deflate_data_descriptor_roundtrips_in_zip_writer_and_stream_writer() {
        let mut payload = Vec::new();
        for i in 0..400u32 {
            payload.extend_from_slice(
                alloc::format!("row-{i}: hello streaming zip world!\n").as_bytes(),
            );
        }

        // 1. ZipWriter streaming entry + normal entry
        let mut w = ZipWriter::new();
        w.add_stored("meta.txt", b"ok").unwrap();
        w.begin_deflated("stream.txt").unwrap();
        for ch in payload.chunks(317) {
            w.write_chunk(ch).unwrap();
        }
        w.finish_entry().unwrap();
        w.add_deflated("tail.txt", b"tail").unwrap();
        let bytes = w.finish().unwrap();

        let arc = ZipArchive::open(&bytes, ZipLimits::default()).unwrap();
        assert_eq!(arc.entries().len(), 3);
        assert_ne!(
            arc.find_entry("stream.txt").unwrap().flags & FLAG_DATA_DESC,
            0
        );
        assert_eq!(
            arc.read_entry_by_name("stream.txt").unwrap().unwrap(),
            payload
        );
        assert_eq!(
            arc.read_entry_by_name("tail.txt").unwrap().unwrap(),
            b"tail"
        );

        // 2. ZipStreamWriter directly to ByteWrite
        let mut out = Vec::new();
        let mut sw = ZipStreamWriter::new();
        sw.add_stored("mimetype", b"test/plain", &mut out).unwrap();
        sw.begin_deflated("big.xml", &mut out).unwrap();
        for ch in payload.chunks(509) {
            sw.write_chunk(ch, &mut out).unwrap();
        }
        sw.finish_entry(&mut out).unwrap();
        let total = sw.finish(&mut out).unwrap();
        assert_eq!(total, out.len() as u64);

        let arc2 = ZipArchive::open(&out, ZipLimits::default()).unwrap();
        assert_eq!(
            arc2.read_entry_by_name("big.xml").unwrap().unwrap(),
            payload
        );
        assert_eq!(
            arc2.read_entry_by_name("mimetype").unwrap().unwrap(),
            b"test/plain"
        );
    }
}
