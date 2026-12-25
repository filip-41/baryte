//! Zero-dependency streaming ZIP & ZIP64 archive reader and writer for `.xlsx`/`.xlsm`/`.ods`.
//!
//! Supports `STORED (0)` and `DEFLATE (8)` (via `zlib-rs` on native targets and `miniz_oxide` on
//! WebAssembly / Miri), verifies CRC-32, enforces cumulative decompression-bomb budgets and
//! zip-slip path validation, and supports verbatim compressed-entry passthrough for surgical
//! archive writeback.

#![forbid(unsafe_code)]

use alloc::collections::BTreeSet;
use alloc::string::{String, ToString};
#[cfg(all(not(target_family = "wasm"), not(miri)))]
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;
use core::ops::ControlFlow;

use super::{SheetError, SheetLimits};

const SIG_LFH: u32 = 0x0403_4B50;
const SIG_CDFH: u32 = 0x0201_4B50;
const SIG_EOCD: u32 = 0x0605_4B50;
const SIG_EOCD64: u32 = 0x0606_4B50;
const SIG_LOC64: u32 = 0x0706_4B50;

const EXTRA_ZIP64: u16 = 0x0001;

const FLAG_ENCRYPTED: u16 = 1 << 0;
const FLAG_DATA_DESC: u16 = 1 << 3;
const FLAG_UTF8: u16 = 1 << 11;

/// Compression method `STORED` (uncompressed).
pub const METHOD_STORE: u16 = 0;
/// Compression method `DEFLATE` (RFC 1951 raw deflate).
pub const METHOD_DEFLATE: u16 = 8;

/// OLE2 Compound File Binary magic (legacy `.xls` or encrypted OOXML package).
const OLE2_MAGIC: [u8; 8] = [0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1];

/// Metadata and raw compressed payload span of one validated ZIP archive member.
#[derive(Debug, Clone)]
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
    pub fn open(src: &'a [u8], limits: &SheetLimits) -> Result<Self, SheetError> {
        if src.len() >= OLE2_MAGIC.len() && src[..OLE2_MAGIC.len()] == OLE2_MAGIC {
            return Err(SheetError::Unsupported(
                "encrypted OOXML or legacy binary OLE2 (.xls) file is not supported",
            ));
        }
        if src.len() < 22 {
            return Err(SheetError::InvalidZip("archive shorter than EOCD record"));
        }

        let (entries_total, cd_size, cd_offset) = locate_central_directory(src)?;
        if entries_total > limits.max_entries as u64 {
            return Err(SheetError::LimitExceeded(
                "ZIP entry count exceeds max_entries limit",
            ));
        }
        let cd_off = usize::try_from(cd_offset)
            .map_err(|_| SheetError::InvalidZip("central directory offset overflow"))?;
        let cd_len = usize::try_from(cd_size)
            .map_err(|_| SheetError::InvalidZip("central directory size overflow"))?;
        let cd_end = cd_off
            .checked_add(cd_len)
            .filter(|&e| e <= src.len())
            .ok_or(SheetError::InvalidZip(
                "central directory extends past end of archive",
            ))?;

        let count = entries_total as usize;
        let (mut entries, mut seen_names, mut pos) =
            (Vec::with_capacity(count.min(256)), BTreeSet::new(), cd_off);
        for _ in 0..count {
            if cd_end - pos < 46 || rd_u32(src, pos) != SIG_CDFH {
                return Err(SheetError::InvalidZip("corrupt central directory header"));
            }
            let (version_made_by, version_needed, flags, method, mod_time, mod_date, crc32) = (
                rd_u16(src, pos + 4),
                rd_u16(src, pos + 6),
                rd_u16(src, pos + 8),
                rd_u16(src, pos + 10),
                rd_u16(src, pos + 12),
                rd_u16(src, pos + 14),
                rd_u32(src, pos + 16),
            );
            let (mut comp_size, mut uncomp_size) = (
                u64::from(rd_u32(src, pos + 20)),
                u64::from(rd_u32(src, pos + 24)),
            );
            let (name_len, extra_len, comment_len) = (
                usize::from(rd_u16(src, pos + 28)),
                usize::from(rd_u16(src, pos + 30)),
                usize::from(rd_u16(src, pos + 32)),
            );
            let (mut disk_start, internal_attrs, external_attrs, mut local_offset) = (
                u32::from(rd_u16(src, pos + 34)),
                rd_u16(src, pos + 36),
                rd_u32(src, pos + 38),
                u64::from(rd_u32(src, pos + 42)),
            );

            let name_start = pos + 46;
            if name_len + extra_len + comment_len > cd_end - name_start {
                return Err(SheetError::InvalidZip(
                    "central directory entry out of bounds",
                ));
            }
            let (extra_start, comment_start) =
                (name_start + name_len, name_start + name_len + extra_len);
            let next_pos = comment_start + comment_len;

            let name = core::str::from_utf8(&src[name_start..extra_start])
                .map_err(|_| SheetError::InvalidZip("ZIP entry name is not valid UTF-8"))?;
            validate_zip_entry_path(name)?;
            if !seen_names.insert(name.to_ascii_lowercase()) {
                return Err(SheetError::InvalidZip(
                    "duplicate or case-colliding ZIP entry name",
                ));
            }
            if (flags & FLAG_ENCRYPTED) != 0 {
                return Err(SheetError::Unsupported(
                    "encrypted ZIP entries are not supported",
                ));
            }

            let cd_extra_raw = &src[extra_start..comment_start];
            if uncomp_size == 0xFFFF_FFFF
                || comp_size == 0xFFFF_FFFF
                || local_offset == 0xFFFF_FFFF
                || disk_start == 0xFFFF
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
                return Err(SheetError::Unsupported(
                    "multi-disk ZIP archives are not supported",
                ));
            }

            let lfh_off = usize::try_from(local_offset)
                .map_err(|_| SheetError::InvalidZip("local header offset overflow"))?;
            let bound = |base: usize, add: usize, msg: &'static str| {
                base.checked_add(add)
                    .filter(|&o| o <= cd_off)
                    .ok_or(SheetError::InvalidZip(msg))
            };
            let lfh_hdr_end = bound(lfh_off, 30, "invalid or out-of-bounds local file header")?;
            if rd_u32(src, lfh_off) != SIG_LFH {
                return Err(SheetError::InvalidZip(
                    "invalid local file header signature",
                ));
            }
            let lfh_extra_start = bound(
                lfh_hdr_end,
                usize::from(rd_u16(src, lfh_off + 26)),
                "local file header extends past central directory",
            )?;
            let data_off = bound(
                lfh_extra_start,
                usize::from(rd_u16(src, lfh_off + 28)),
                "local file header extends past central directory",
            )?;
            let comp_usize = usize::try_from(comp_size)
                .map_err(|_| SheetError::InvalidZip("compressed entry size overflow"))?;
            let data_end = bound(
                data_off,
                comp_usize,
                "entry payload extends past central directory",
            )?;

            entries.push(ZipEntry {
                name: name.to_string(),
                version_made_by,
                version_needed,
                flags,
                method,
                mod_time,
                mod_date,
                crc32,
                internal_attrs,
                external_attrs,
                comp_size,
                uncomp_size,
                local_offset,
                data_offset: data_off as u64,
                data_end: data_end as u64,
                lfh_extra: strip_zip64_extra(&src[lfh_extra_start..data_off]),
                cd_extra: strip_zip64_extra(cd_extra_raw),
            });
            pos = next_pos;
        }

        // Reject overlapping local entry header+payload spans (zip-overlap polyglot defense).
        let mut spans: Vec<(u64, u64)> = entries
            .iter()
            .map(|e| (e.local_offset, e.data_end))
            .collect();
        spans.sort_unstable();
        if spans.windows(2).any(|w| w[0].1 > w[1].0) {
            return Err(SheetError::InvalidZip("overlapping ZIP entries detected"));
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

    /// Finds an entry by exact path (or case-insensitive fallback for OOXML).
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

    /// Reads, decompresses (if deflated), verifies CRC-32, and enforces the cumulative
    /// decompression-bomb budget for `entry`.
    pub fn read_entry(&self, entry: &ZipEntry) -> Result<Vec<u8>, SheetError> {
        self.read_entry_bounded(entry, self.max_uncompressed_bytes)
    }

    #[cfg(any(target_family = "wasm", miri))]
    fn inflate_entry_miniz(
        &self,
        entry: &ZipEntry,
        budget_cap: usize,
    ) -> Result<Vec<u8>, SheetError> {
        let limit = self.max_uncompressed_bytes.min(budget_cap);
        let already = self.cumulative_inflated.get();
        let remaining = limit.saturating_sub(already);
        if entry.uncomp_size > remaining as u64 {
            return Err(SheetError::LimitExceeded(
                "ZIP exceeds decompression budget",
            ));
        }
        let cap = usize::try_from(entry.uncomp_size)
            .map_err(|_| SheetError::LimitExceeded("ZIP entry size overflow"))?
            .min(remaining);
        let raw = self.raw_entry_bytes(entry);
        let out = miniz_oxide::inflate::decompress_to_vec_with_limit(raw, cap).map_err(|_| {
            self.cumulative_inflated
                .set(already.saturating_add(raw.len()));
            SheetError::InvalidZip("raw DEFLATE failed")
        })?;
        self.cumulative_inflated
            .set(already.saturating_add(out.len()));
        if out.len() as u64 != entry.uncomp_size {
            return Err(SheetError::InvalidZip("ZIP entry size mismatches header"));
        }
        if crc32_ieee(&out) != entry.crc32 {
            return Err(SheetError::InvalidZip("ZIP entry CRC-32 mismatch"));
        }
        Ok(out)
    }

    /// Streams an entry's uncompressed bytes into `on_buf(buf, is_eof)`, carrying any unconsumed
    /// trailing bytes up to `max_carry` across 64 KiB inflate chunks while verifying budget and
    /// CRC-32. Returning `ControlFlow::Break(())` aborts streaming immediately.
    pub(crate) fn stream_entry_with_carry<F>(
        &self,
        entry: &ZipEntry,
        budget_cap: usize,
        max_carry: usize,
        mut on_buf: F,
    ) -> Result<StreamOutcome, SheetError>
    where
        F: FnMut(&[u8], bool) -> Result<ControlFlow<(), usize>, SheetError>,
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
        let limit = self.max_uncompressed_bytes.min(budget_cap);
        let already = self.cumulative_inflated.get();
        let remaining = limit.saturating_sub(already);
        if entry.uncomp_size > remaining as u64 {
            return Err(SheetError::LimitExceeded(
                "ZIP exceeds decompression budget",
            ));
        }
        let raw = self.raw_entry_bytes(entry);
        let (total, crc, tail) = match entry.method {
            METHOD_STORE => {
                if raw.len() as u64 != entry.uncomp_size {
                    return Err(SheetError::InvalidZip(
                        "STORED entry size mismatches header",
                    ));
                }
                self.cumulative_inflated
                    .set(already.saturating_add(raw.len()));
                (raw.len(), crc32_ieee(raw), Vec::new())
            }
            #[cfg(all(not(target_family = "wasm"), not(miri)))]
            METHOD_DEFLATE => {
                let cap = usize::try_from(entry.uncomp_size)
                    .map_err(|_| SheetError::LimitExceeded("ZIP entry size overflow"))?
                    .min(remaining);
                let mut inf = zlib_rs::Inflate::new(false, 15);
                let mut buf = vec![0u8; 65_536.min(cap.max(1)).min(max_carry.max(1))];
                let (mut in_pos, mut total, mut carry, mut crc) = (0, 0, 0, 0u32);
                loop {
                    if carry == buf.len() && total < cap {
                        if carry >= max_carry {
                            return Ok(StreamOutcome::Aborted(None));
                        }
                        let nl = buf.len().saturating_mul(2).min(cap).min(max_carry);
                        buf.try_reserve(nl - buf.len())
                            .map_err(|_| SheetError::OutOfMemory)?;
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
                        .map_err(|_| SheetError::InvalidZip("raw DEFLATE failed"))?;
                    let (prod, cons) =
                        (inf.total_out() as usize - bo, inf.total_in() as usize - bi);
                    in_pos += cons;
                    if prod > 0 {
                        self.cumulative_inflated
                            .set(self.cumulative_inflated.get().saturating_add(prod));
                        if probing {
                            return Err(SheetError::InvalidZip("DEFLATE exceeded declared size"));
                        }
                        crc = zlib_rs::crc32::crc32(crc, &buf[carry..carry + prod]);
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
                        return Err(SheetError::InvalidZip("truncated DEFLATE"));
                    }
                }
                buf.truncate(carry);
                (total, crc, buf)
            }
            _ => {
                return Err(SheetError::Unsupported(
                    "unsupported ZIP compression method",
                ));
            }
        };
        if total as u64 != entry.uncomp_size {
            return Err(SheetError::InvalidZip("ZIP entry size mismatches header"));
        }
        if crc != entry.crc32 {
            return Err(SheetError::InvalidZip("ZIP entry CRC-32 mismatch"));
        }
        Ok(
            match on_buf(
                if entry.method == METHOD_STORE {
                    raw
                } else {
                    &tail
                },
                true,
            )? {
                ControlFlow::Continue(_) => StreamOutcome::Completed,
                ControlFlow::Break(()) => StreamOutcome::Aborted(None),
            },
        )
    }

    /// Reads `entry` under an explicit cumulative budget cap (clamped to `self`'s open limit).
    pub(crate) fn read_entry_bounded(
        &self,
        entry: &ZipEntry,
        budget_cap: usize,
    ) -> Result<Vec<u8>, SheetError> {
        #[cfg(any(target_family = "wasm", miri))]
        if entry.method == METHOD_DEFLATE {
            return self.inflate_entry_miniz(entry, budget_cap);
        }
        let mut out = Vec::new();
        let _ = self.stream_entry_with_carry(entry, budget_cap, 65_536, |chunk, _| {
            out.try_reserve(chunk.len())
                .map_err(|_| SheetError::OutOfMemory)?;
            out.extend_from_slice(chunk);
            Ok(ControlFlow::Continue(chunk.len()))
        })?;
        Ok(out)
    }

    /// Reads an entry by path name, returning `Ok(None)` if absent.
    pub fn read_entry_by_name(&self, name: &str) -> Result<Option<Vec<u8>>, SheetError> {
        self.read_entry_by_name_bounded(name, self.max_uncompressed_bytes)
    }

    /// Reads an entry by path name under an explicit cumulative budget cap.
    pub(crate) fn read_entry_by_name_bounded(
        &self,
        name: &str,
        budget_cap: usize,
    ) -> Result<Option<Vec<u8>>, SheetError> {
        self.find_entry(name)
            .map(|e| self.read_entry_bounded(e, budget_cap))
            .transpose()
    }
}

/// Validates a ZIP entry path against zip-slip traversal (`..`), absolute paths, drive letters,
/// NUL bytes, and backslashes.
pub(crate) fn validate_zip_entry_path(name: &str) -> Result<(), SheetError> {
    let b = name.as_bytes();
    if b.is_empty() || b.contains(&0) || b.contains(&b'\\') || b[0] == b'/' {
        return Err(SheetError::InvalidZip("invalid or unsafe ZIP entry path"));
    }
    if (b.len() >= 2 && b[1] == b':' && b[0].is_ascii_alphabetic())
        || name.split('/').any(|c| c == "..")
    {
        return Err(SheetError::InvalidZip(
            "unsafe drive or parent-traversal ZIP entry path (zip-slip)",
        ));
    }
    Ok(())
}

fn locate_central_directory(src: &[u8]) -> Result<(u64, u64, u64), SheetError> {
    let min_pos = src.len().saturating_sub(22 + 65_535);
    for p in (min_pos..=src.len() - 22).rev() {
        if rd_u32(src, p) != SIG_EOCD || usize::from(rd_u16(src, p + 20)) != src.len() - p - 22 {
            continue;
        }
        let (disk, cd_disk, ent_d, ent_t) = (
            rd_u16(src, p + 4),
            rd_u16(src, p + 6),
            rd_u16(src, p + 8),
            rd_u16(src, p + 10),
        );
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
            if rd_u32(src, e64) != SIG_EOCD64
                || rec_size < 44
                || rec_size > loc_pos - eocd64_off - 12
                || rd_u32(src, e64 + 16) != 0
                || rd_u32(src, e64 + 20) != 0
            {
                continue;
            }
            let (e_ent, e_sz, e_off) = (
                rd_u64(src, e64 + 32),
                rd_u64(src, e64 + 40),
                rd_u64(src, e64 + 48),
            );
            if rd_u64(src, e64 + 24) == e_ent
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
    Err(SheetError::InvalidZip(
        "could not locate valid ZIP End-of-Central-Directory record",
    ))
}

fn next_extra_field(extra: &[u8], pos: &mut usize) -> Option<(u16, usize, usize)> {
    if *pos + 4 > extra.len() {
        return None;
    }
    let id = rd_u16(extra, *pos);
    let sz = usize::from(rd_u16(extra, *pos + 2));
    let data_off = *pos + 4;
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
) -> Result<(), SheetError> {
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
                return Err(SheetError::InvalidZip("truncated ZIP64 extra field"));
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
    Err(SheetError::InvalidZip(
        "missing ZIP64 extra field for 64-bit sentinel",
    ))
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

/// Raw DEFLATE compression using `zlib-rs` on native targets and `miniz_oxide` on Wasm / Miri.
fn deflate_raw(src: &[u8]) -> Result<Vec<u8>, SheetError> {
    #[cfg(all(not(target_family = "wasm"), not(miri)))]
    {
        let bound = zlib_rs::compress_bound(src.len()).saturating_add(64);
        let mut out = vec![0u8; bound];
        let cfg = zlib_rs::DeflateConfig {
            level: 6,
            window_bits: -15,
            ..zlib_rs::DeflateConfig::default()
        };
        let (written, rc) = zlib_rs::compress_slice(&mut out, src, cfg);
        if rc != zlib_rs::ReturnCode::Ok {
            return Err(SheetError::InvalidZip("raw DEFLATE compression failed"));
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

/// Computes IEEE 802.3 CRC-32 checksum.
#[inline]
#[must_use]
pub fn crc32_ieee(data: &[u8]) -> u32 {
    #[cfg(all(not(target_family = "wasm"), not(miri)))]
    {
        zlib_rs::crc32::crc32(0, data)
    }
    #[cfg(any(target_family = "wasm", miri))]
    {
        const TABLE: [u32; 256] = {
            let mut tbl = [0u32; 256];
            let mut i = 0usize;
            while i < 256 {
                let mut c = i as u32;
                let mut j = 0;
                while j < 8 {
                    c = if (c & 1) != 0 {
                        0xEDB8_8320 ^ (c >> 1)
                    } else {
                        c >> 1
                    };
                    j += 1;
                }
                tbl[i] = c;
                i += 1;
            }
            tbl
        };
        let mut crc = !0u32;
        for &b in data {
            crc = TABLE[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
        }
        !crc
    }
}

/// Streaming ZIP / ZIP64 archive writer supporting fresh entries and verbatim raw passthrough copy.
#[derive(Default)]
pub struct ZipWriter {
    buf: Vec<u8>,
    entries: Vec<ZipEntry>,
}

impl ZipWriter {
    /// Creates a new empty [`ZipWriter`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a new [`ZipWriter`] with pre-allocated output capacity.
    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            entries: Vec::new(),
        }
    }

    fn add_fresh(
        &mut self,
        name: &str,
        payload: &[u8],
        uncomp: u64,
        method: u16,
        crc: u32,
    ) -> Result<(), SheetError> {
        let meta = ZipEntry {
            name: name.to_string(),
            version_made_by: 20,
            version_needed: 20,
            flags: if name.is_ascii() { 0 } else { FLAG_UTF8 },
            method,
            mod_time: 0,
            mod_date: 0,
            crc32: crc,
            internal_attrs: 0,
            external_attrs: 0,
            comp_size: payload.len() as u64,
            uncomp_size: uncomp,
            local_offset: 0,
            data_offset: 0,
            data_end: 0,
            lfh_extra: Vec::new(),
            cd_extra: Vec::new(),
        };
        self.write_entry_raw(meta, payload, &[])
    }

    /// Appends an uncompressed (`STORED`) entry (required for ODF `mimetype`).
    pub fn add_stored(&mut self, name: &str, data: &[u8]) -> Result<(), SheetError> {
        validate_zip_entry_path(name)?;
        self.add_fresh(
            name,
            data,
            data.len() as u64,
            METHOD_STORE,
            crc32_ieee(data),
        )
    }

    /// Appends a raw-DEFLATE compressed entry (automatically falling back to STORED if empty).
    pub fn add_deflated(&mut self, name: &str, data: &[u8]) -> Result<(), SheetError> {
        validate_zip_entry_path(name)?;
        let crc = crc32_ieee(data);
        if data.is_empty() {
            return self.add_fresh(name, &[], 0, METHOD_STORE, crc);
        }
        let compressed = deflate_raw(data)?;
        self.add_fresh(name, &compressed, data.len() as u64, METHOD_DEFLATE, crc)
    }

    /// Copies an untouched entry from `archive` byte-for-byte without decompressing or
    /// recompressing its payload.
    pub fn copy_raw_entry(
        &mut self,
        archive: &ZipArchive<'_>,
        e: &ZipEntry,
    ) -> Result<(), SheetError> {
        let raw = archive.raw_entry_bytes(e);
        let mut meta = e.clone();
        meta.version_made_by = meta.version_made_by.max(20);
        meta.flags &= !FLAG_DATA_DESC;
        meta.comp_size = raw.len() as u64;
        meta.lfh_extra.clear();
        self.write_entry_raw(meta, raw, &e.lfh_extra)
    }

    fn write_entry_raw(
        &mut self,
        mut e: ZipEntry,
        payload: &[u8],
        lfh_extra_base: &[u8],
    ) -> Result<(), SheetError> {
        e.local_offset = self.buf.len() as u64;
        let name_len = u16::try_from(e.name.len())
            .map_err(|_| SheetError::InvalidZip("ZIP entry name exceeds 65535 bytes"))?;
        let need_z64 = e.comp_size >= 0xFFFF_FFFF || e.uncomp_size >= 0xFFFF_FFFF;
        let mut lfh_extra = Vec::with_capacity(lfh_extra_base.len() + 20);
        lfh_extra.extend_from_slice(lfh_extra_base);
        if need_z64 {
            push_u16(&mut lfh_extra, EXTRA_ZIP64);
            push_u16(&mut lfh_extra, 16);
            push_u64(&mut lfh_extra, e.uncomp_size);
            push_u64(&mut lfh_extra, e.comp_size);
        }
        let lfh_extra_len = u16::try_from(lfh_extra.len())
            .map_err(|_| SheetError::InvalidZip("ZIP local extra field exceeds 65535 bytes"))?;
        e.version_needed = e.version_needed.max(if need_z64 { 45 } else { 20 });

        push_u32(&mut self.buf, SIG_LFH);
        let lim = |v: u64| if need_z64 { 0xFFFF_FFFF } else { v as u32 };
        push_common_hdr(
            &mut self.buf,
            &e,
            e.version_needed,
            lim(e.comp_size),
            lim(e.uncomp_size),
            name_len,
            lfh_extra_len,
        );
        self.buf.extend_from_slice(e.name.as_bytes());
        self.buf.extend_from_slice(&lfh_extra);
        self.buf.extend_from_slice(payload);
        self.entries.push(e);
        Ok(())
    }

    /// Finalizes the Central Directory (and ZIP64 EOCD if needed) and returns the finished ZIP bytes.
    pub fn finish(mut self) -> Result<Vec<u8>, SheetError> {
        let cd_offset = self.buf.len() as u64;
        for e in &self.entries {
            let z64 = [
                (e.uncomp_size >= 0xFFFF_FFFF, e.uncomp_size),
                (e.comp_size >= 0xFFFF_FFFF, e.comp_size),
                (e.local_offset >= 0xFFFF_FFFF, e.local_offset),
            ];
            let zcnt = z64.iter().filter(|x| x.0).count() as u16;
            let mut cd_extra = e.cd_extra.clone();
            if zcnt > 0 {
                push_u16(&mut cd_extra, EXTRA_ZIP64);
                push_u16(&mut cd_extra, zcnt * 8);
                for (need, val) in z64 {
                    if need {
                        push_u64(&mut cd_extra, val);
                    }
                }
            }
            let ver = if zcnt > 0 {
                e.version_needed.max(45)
            } else {
                e.version_needed
            };
            let name_len = u16::try_from(e.name.len())
                .map_err(|_| SheetError::InvalidZip("ZIP entry name exceeds 65535 bytes"))?;
            let extra_len = u16::try_from(cd_extra.len())
                .map_err(|_| SheetError::InvalidZip("ZIP extra field exceeds 65535 bytes"))?;
            push_u32(&mut self.buf, SIG_CDFH);
            push_u16(&mut self.buf, e.version_made_by);
            push_common_hdr(
                &mut self.buf,
                e,
                ver,
                e.comp_size.min(0xFFFF_FFFF) as u32,
                e.uncomp_size.min(0xFFFF_FFFF) as u32,
                name_len,
                extra_len,
            );
            push_u32(&mut self.buf, 0);
            push_u16(&mut self.buf, e.internal_attrs);
            for v in [e.external_attrs, e.local_offset.min(0xFFFF_FFFF) as u32] {
                push_u32(&mut self.buf, v);
            }
            self.buf.extend_from_slice(e.name.as_bytes());
            self.buf.extend_from_slice(&cd_extra);
        }

        let (cd_size, count) = (
            (self.buf.len() as u64) - cd_offset,
            self.entries.len() as u64,
        );
        if count >= 0xFFFF || cd_size >= 0xFFFF_FFFF || cd_offset >= 0xFFFF_FFFF {
            let eocd64_off = self.buf.len() as u64;
            push_u32(&mut self.buf, SIG_EOCD64);
            push_u64(&mut self.buf, 44);
            push_u32(&mut self.buf, 45 | (45 << 16));
            for v in [0, count, count, cd_size, cd_offset] {
                push_u64(&mut self.buf, v);
            }
            for v in [SIG_LOC64, 0] {
                push_u32(&mut self.buf, v);
            }
            push_u64(&mut self.buf, eocd64_off);
            push_u32(&mut self.buf, 1);
        }

        for v in [SIG_EOCD, 0] {
            push_u32(&mut self.buf, v);
        }
        let c16 = count.min(0xFFFF) as u16;
        for v in [c16, c16] {
            push_u16(&mut self.buf, v);
        }
        for v in [
            cd_size.min(0xFFFF_FFFF) as u32,
            cd_offset.min(0xFFFF_FFFF) as u32,
        ] {
            push_u32(&mut self.buf, v);
        }
        push_u16(&mut self.buf, 0);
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
    for v in [ver, e.flags, e.method, e.mod_time, e.mod_date] {
        push_u16(buf, v);
    }
    for v in [e.crc32, comp32, uncomp32] {
        push_u32(buf, v);
    }
    for v in [name_len, extra_len] {
        push_u16(buf, v);
    }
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

#[inline]
fn push_u16(dst: &mut Vec<u8>, v: u16) {
    dst.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn push_u32(dst: &mut Vec<u8>, v: u32) {
    dst.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn push_u64(dst: &mut Vec<u8>, v: u64) {
    dst.extend_from_slice(&v.to_le_bytes());
}
