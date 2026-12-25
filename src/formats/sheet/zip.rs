//! Zero-dependency streaming ZIP & ZIP64 archive reader and writer for `.xlsx`/`.xlsm`/`.ods`.
//!
//! Supports `STORED (0)` and `DEFLATE (8)` (via `zlib-rs` on native targets and `miniz_oxide` on
//! WebAssembly / Miri), verifies CRC-32, enforces cumulative decompression-bomb budgets and
//! zip-slip path validation, and supports verbatim compressed-entry passthrough for surgical
//! archive writeback.

#![forbid(unsafe_code)]

use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;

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
        let mut entries = Vec::with_capacity(count.min(256));
        let mut pos = cd_off;
        for _ in 0..count {
            if pos + 46 > cd_end || rd_u32(src, pos) != SIG_CDFH {
                return Err(SheetError::InvalidZip(
                    "corrupt or truncated central directory header",
                ));
            }
            let version_made_by = rd_u16(src, pos + 4);
            let version_needed = rd_u16(src, pos + 6);
            let flags = rd_u16(src, pos + 8);
            let method = rd_u16(src, pos + 10);
            let mod_time = rd_u16(src, pos + 12);
            let mod_date = rd_u16(src, pos + 14);
            let crc32 = rd_u32(src, pos + 16);
            let mut comp_size = u64::from(rd_u32(src, pos + 20));
            let mut uncomp_size = u64::from(rd_u32(src, pos + 24));
            let name_len = usize::from(rd_u16(src, pos + 28));
            let extra_len = usize::from(rd_u16(src, pos + 30));
            let comment_len = usize::from(rd_u16(src, pos + 32));
            let mut disk_start = u32::from(rd_u16(src, pos + 34));
            let internal_attrs = rd_u16(src, pos + 36);
            let external_attrs = rd_u32(src, pos + 38);
            let mut local_offset = u64::from(rd_u32(src, pos + 42));

            let name_start = pos + 46;
            let extra_start = name_start + name_len;
            let comment_start = extra_start + extra_len;
            let next_pos = comment_start + comment_len;
            if next_pos > cd_end {
                return Err(SheetError::InvalidZip(
                    "central directory entry exceeds central directory bounds",
                ));
            }

            let name = core::str::from_utf8(&src[name_start..extra_start])
                .map_err(|_| SheetError::InvalidZip("ZIP entry name is not valid UTF-8"))?;
            validate_zip_entry_path(name)?;

            if (flags & FLAG_ENCRYPTED) != 0 {
                return Err(SheetError::Unsupported(
                    "encrypted ZIP entries are not supported",
                ));
            }

            let cd_extra_raw = &src[extra_start..comment_start];
            let need_uncomp = uncomp_size == 0xFFFF_FFFF;
            let need_comp = comp_size == 0xFFFF_FFFF;
            let need_off = local_offset == 0xFFFF_FFFF;
            let need_disk = disk_start == 0xFFFF;
            if need_uncomp || need_comp || need_off || need_disk {
                parse_cd_zip64_extra(
                    cd_extra_raw,
                    need_uncomp,
                    need_comp,
                    need_off,
                    need_disk,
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

            // Validate Local File Header and compute exact payload span.
            let lfh_off = usize::try_from(local_offset)
                .map_err(|_| SheetError::InvalidZip("local header offset overflow"))?;
            if lfh_off + 30 > cd_off || rd_u32(src, lfh_off) != SIG_LFH {
                return Err(SheetError::InvalidZip(
                    "invalid or out-of-bounds local file header",
                ));
            }
            let lfh_name_len = usize::from(rd_u16(src, lfh_off + 26));
            let lfh_extra_len = usize::from(rd_u16(src, lfh_off + 28));
            let lfh_extra_start = lfh_off + 30 + lfh_name_len;
            let data_off = lfh_extra_start
                .checked_add(lfh_extra_len)
                .filter(|&o| o <= cd_off)
                .ok_or(SheetError::InvalidZip(
                    "local file header extends past central directory",
                ))?;
            let comp_usize = usize::try_from(comp_size)
                .map_err(|_| SheetError::InvalidZip("compressed entry size overflow"))?;
            let data_end = data_off
                .checked_add(comp_usize)
                .filter(|&e| e <= cd_off)
                .ok_or(SheetError::InvalidZip(
                    "entry payload extends past central directory",
                ))?;

            let lfh_extra_raw = &src[lfh_extra_start..data_off];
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
                lfh_extra: strip_zip64_extra(lfh_extra_raw),
                cd_extra: strip_zip64_extra(cd_extra_raw),
            });
            pos = next_pos;
        }

        // Reject overlapping local entry payload ranges (zip-overlap bomb defense).
        let mut spans: Vec<(u64, u64)> = entries
            .iter()
            .filter(|e| e.data_end > e.data_offset)
            .map(|e| (e.data_offset, e.data_end))
            .collect();
        spans.sort_unstable();
        for w in spans.windows(2) {
            if w[0].1 > w[1].0 {
                return Err(SheetError::InvalidZip(
                    "overlapping ZIP entry data payloads detected",
                ));
            }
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
        let already = self.cumulative_inflated.get();
        let remaining = self.max_uncompressed_bytes.saturating_sub(already);
        if entry.uncomp_size > remaining as u64 {
            return Err(SheetError::LimitExceeded(
                "ZIP uncompressed size exceeds cumulative decompression budget",
            ));
        }
        let raw = self.raw_entry_bytes(entry);
        let out = match entry.method {
            METHOD_STORE => {
                if raw.len() as u64 != entry.uncomp_size {
                    return Err(SheetError::InvalidZip(
                        "STORED entry compressed and uncompressed sizes differ",
                    ));
                }
                if raw.len() > remaining {
                    return Err(SheetError::LimitExceeded(
                        "ZIP uncompressed size exceeds cumulative decompression budget",
                    ));
                }
                raw.to_vec()
            }
            METHOD_DEFLATE => {
                let expected = usize::try_from(entry.uncomp_size)
                    .map_err(|_| SheetError::LimitExceeded("ZIP entry size overflow"))?;
                inflate_raw_bounded(raw, expected, remaining)?
            }
            _ => {
                return Err(SheetError::Unsupported(
                    "unsupported ZIP compression method (only STORED and DEFLATE are supported)",
                ));
            }
        };
        if out.len() as u64 != entry.uncomp_size {
            return Err(SheetError::InvalidZip(
                "ZIP entry actual uncompressed size mismatches header",
            ));
        }
        let actual_crc = crc32_ieee(&out);
        if actual_crc != entry.crc32 {
            return Err(SheetError::InvalidZip("ZIP entry CRC-32 checksum mismatch"));
        }
        self.cumulative_inflated
            .set(already.saturating_add(out.len()));
        Ok(out)
    }

    /// Reads an entry by path name, returning `Ok(None)` if absent.
    pub fn read_entry_by_name(&self, name: &str) -> Result<Option<Vec<u8>>, SheetError> {
        match self.find_entry(name) {
            Some(entry) => self.read_entry(entry).map(Some),
            None => Ok(None),
        }
    }
}

/// Validates a ZIP entry path against zip-slip traversal (`..`), absolute paths, drive letters,
/// NUL bytes, and backslashes.
pub(crate) fn validate_zip_entry_path(name: &str) -> Result<(), SheetError> {
    if name.is_empty() {
        return Err(SheetError::InvalidZip("empty ZIP entry name"));
    }
    let bytes = name.as_bytes();
    if bytes.contains(&0) {
        return Err(SheetError::InvalidZip("NUL byte in ZIP entry path"));
    }
    if bytes[0] == b'/' || bytes[0] == b'\\' {
        return Err(SheetError::InvalidZip(
            "absolute path rejected in ZIP entry (zip-slip)",
        ));
    }
    if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
        return Err(SheetError::InvalidZip(
            "Windows drive path rejected in ZIP entry (zip-slip)",
        ));
    }
    for comp in name.split(['/', '\\']) {
        if comp == ".." {
            return Err(SheetError::InvalidZip(
                "parent directory traversal '..' rejected in ZIP entry (zip-slip)",
            ));
        }
    }
    Ok(())
}

fn locate_central_directory(src: &[u8]) -> Result<(u64, u64, u64), SheetError> {
    let min_pos = src.len().saturating_sub(22 + 65_535);
    for p in (min_pos..=src.len() - 22).rev() {
        if rd_u32(src, p) != SIG_EOCD {
            continue;
        }
        let comment_len = usize::from(rd_u16(src, p + 20));
        if comment_len != src.len() - p - 22 {
            continue;
        }
        let disk_num = rd_u16(src, p + 4);
        let cd_disk = rd_u16(src, p + 6);
        let entries_disk = rd_u16(src, p + 8);
        let entries_total = rd_u16(src, p + 10);
        let cd_size = rd_u32(src, p + 12);
        let cd_off = rd_u32(src, p + 16);

        let has_sentinel = disk_num == 0xFFFF
            || cd_disk == 0xFFFF
            || entries_disk == 0xFFFF
            || entries_total == 0xFFFF
            || cd_size == 0xFFFF_FFFF
            || cd_off == 0xFFFF_FFFF;

        if has_sentinel {
            if p < 20 || rd_u32(src, p - 20) != SIG_LOC64 {
                continue;
            }
            let loc_cd_disk = rd_u32(src, p - 20 + 4);
            let eocd64_off = rd_u64(src, p - 20 + 8);
            let total_disks = rd_u32(src, p - 20 + 16);
            if loc_cd_disk != 0 || total_disks > 1 {
                continue;
            }
            let loc_pos = (p - 20) as u64;
            if eocd64_off > loc_pos || loc_pos - eocd64_off < 56 {
                continue;
            }
            let e64 = eocd64_off as usize;
            if rd_u32(src, e64) != SIG_EOCD64 {
                continue;
            }
            let rec_size = rd_u64(src, e64 + 4);
            if rec_size < 44 || rec_size > loc_pos - eocd64_off - 12 {
                continue;
            }
            let e64_disk = rd_u32(src, e64 + 16);
            let e64_cd_disk = rd_u32(src, e64 + 20);
            let e64_entries_disk = rd_u64(src, e64 + 24);
            let e64_entries = rd_u64(src, e64 + 32);
            let e64_cd_size = rd_u64(src, e64 + 40);
            let e64_cd_off = rd_u64(src, e64 + 48);
            if e64_disk != 0 || e64_cd_disk != 0 || e64_entries_disk != e64_entries {
                continue;
            }
            if e64_cd_off
                .checked_add(e64_cd_size)
                .is_none_or(|end| end > eocd64_off)
            {
                continue;
            }
            return Ok((e64_entries, e64_cd_size, e64_cd_off));
        }

        if disk_num != 0 || cd_disk != 0 || entries_disk != entries_total {
            continue;
        }
        let off64 = u64::from(cd_off);
        let size64 = u64::from(cd_size);
        if off64.checked_add(size64).is_none_or(|end| end > p as u64) {
            continue;
        }
        return Ok((u64::from(entries_total), size64, off64));
    }
    Err(SheetError::InvalidZip(
        "could not locate valid ZIP End-of-Central-Directory record",
    ))
}

#[allow(clippy::too_many_arguments)]
fn parse_cd_zip64_extra(
    extra: &[u8],
    need_uncomp: bool,
    need_comp: bool,
    need_off: bool,
    need_disk: bool,
    uncomp: &mut u64,
    comp: &mut u64,
    local_off: &mut u64,
    disk_start: &mut u32,
) -> Result<(), SheetError> {
    let need_bytes = (if need_uncomp { 8 } else { 0 })
        + (if need_comp { 8 } else { 0 })
        + (if need_off { 8 } else { 0 })
        + (if need_disk { 4 } else { 0 });
    let mut pos = 0usize;
    while pos + 4 <= extra.len() {
        let id = rd_u16(extra, pos);
        let sz = usize::from(rd_u16(extra, pos + 2));
        let data_off = pos + 4;
        if sz > extra.len() - data_off {
            break;
        }
        if id == EXTRA_ZIP64 {
            if sz < need_bytes {
                return Err(SheetError::InvalidZip("truncated ZIP64 extra field"));
            }
            let mut c = data_off;
            if need_uncomp {
                *uncomp = rd_u64(extra, c);
                c += 8;
            }
            if need_comp {
                *comp = rd_u64(extra, c);
                c += 8;
            }
            if need_off {
                *local_off = rd_u64(extra, c);
                c += 8;
            }
            if need_disk {
                *disk_start = rd_u32(extra, c);
            }
            return Ok(());
        }
        pos = data_off + sz;
    }
    Err(SheetError::InvalidZip(
        "missing ZIP64 extra field for 64-bit sentinel",
    ))
}

fn strip_zip64_extra(extra: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= extra.len() {
        let id = rd_u16(extra, pos);
        let sz = usize::from(rd_u16(extra, pos + 2));
        let data_off = pos + 4;
        if sz > extra.len() - data_off {
            break;
        }
        if id != EXTRA_ZIP64 {
            out.extend_from_slice(&extra[pos..data_off + sz]);
        }
        pos = data_off + sz;
    }
    out
}

/// Raw DEFLATE decompression bounded by `max_bytes` using `zlib-rs` on native targets and
/// `miniz_oxide` on WebAssembly / Miri.
fn inflate_raw_bounded(
    src: &[u8],
    expected_len: usize,
    max_bytes: usize,
) -> Result<Vec<u8>, SheetError> {
    if expected_len > max_bytes {
        return Err(SheetError::LimitExceeded(
            "DEFLATE output exceeds decompression budget",
        ));
    }
    #[cfg(all(not(target_family = "wasm"), not(miri)))]
    {
        let mut out = Vec::new();
        out.try_reserve_exact(expected_len)
            .map_err(|_| SheetError::OutOfMemory)?;
        out.resize(expected_len, 0);
        let (written, rc) =
            zlib_rs::decompress_slice(&mut out, src, zlib_rs::InflateConfig { window_bits: -15 });
        if rc != zlib_rs::ReturnCode::Ok {
            return Err(SheetError::InvalidZip(
                "raw DEFLATE decompression failed or exceeded expected length",
            ));
        }
        let actual_len = written.len();
        out.truncate(actual_len);
        Ok(out)
    }
    #[cfg(any(target_family = "wasm", miri))]
    {
        let limit = expected_len.min(max_bytes);
        miniz_oxide::inflate::decompress_to_vec_with_limit(src, limit)
            .map_err(|_| SheetError::InvalidZip("raw DEFLATE decompression failed"))
    }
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

struct WrittenEntry {
    name: String,
    version_made_by: u16,
    version_needed: u16,
    flags: u16,
    method: u16,
    mod_time: u16,
    mod_date: u16,
    crc32: u32,
    internal_attrs: u16,
    external_attrs: u32,
    comp_size: u64,
    uncomp_size: u64,
    local_offset: u64,
    cd_extra: Vec<u8>,
}

/// Streaming ZIP / ZIP64 archive writer supporting fresh entries and verbatim raw passthrough copy.
#[derive(Default)]
pub struct ZipWriter {
    buf: Vec<u8>,
    entries: Vec<WrittenEntry>,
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

    /// Appends an uncompressed (`STORED`) entry (required for ODF `mimetype`).
    pub fn add_stored(&mut self, name: &str, data: &[u8]) -> Result<(), SheetError> {
        validate_zip_entry_path(name)?;
        let crc = crc32_ieee(data);
        let flags = if name.is_ascii() { 0 } else { FLAG_UTF8 };
        self.write_entry_raw(
            name,
            data,
            data.len() as u64,
            METHOD_STORE,
            crc,
            flags,
            20,
            20,
            0,
            0,
            0,
            0,
            &[],
            &[],
        )
    }

    /// Appends a raw-DEFLATE compressed entry (automatically falling back to STORED if empty).
    pub fn add_deflated(&mut self, name: &str, data: &[u8]) -> Result<(), SheetError> {
        validate_zip_entry_path(name)?;
        let crc = crc32_ieee(data);
        let flags = if name.is_ascii() { 0 } else { FLAG_UTF8 };
        if data.is_empty() {
            return self.write_entry_raw(
                name,
                &[],
                0,
                METHOD_STORE,
                crc,
                flags,
                20,
                20,
                0,
                0,
                0,
                0,
                &[],
                &[],
            );
        }
        let compressed = deflate_raw(data)?;
        self.write_entry_raw(
            name,
            &compressed,
            data.len() as u64,
            METHOD_DEFLATE,
            crc,
            flags,
            20,
            20,
            0,
            0,
            0,
            0,
            &[],
            &[],
        )
    }

    /// Copies an untouched entry from `archive` byte-for-byte without decompressing or
    /// recompressing its payload.
    pub fn copy_raw_entry(
        &mut self,
        archive: &ZipArchive<'_>,
        entry: &ZipEntry,
    ) -> Result<(), SheetError> {
        let raw = archive.raw_entry_bytes(entry);
        // Clear DATA_DESC flag because we write exact crc/sizes in the Local File Header.
        let clean_flags = entry.flags & !FLAG_DATA_DESC;
        self.write_entry_raw(
            &entry.name,
            raw,
            entry.uncomp_size,
            entry.method,
            entry.crc32,
            clean_flags,
            entry.version_made_by,
            entry.version_needed,
            entry.mod_time,
            entry.mod_date,
            entry.internal_attrs,
            entry.external_attrs,
            &entry.lfh_extra,
            &entry.cd_extra,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn write_entry_raw(
        &mut self,
        name: &str,
        payload: &[u8],
        uncomp_size: u64,
        method: u16,
        crc32: u32,
        flags: u16,
        version_made_by: u16,
        version_needed: u16,
        mod_time: u16,
        mod_date: u16,
        internal_attrs: u16,
        external_attrs: u32,
        lfh_extra_base: &[u8],
        cd_extra_base: &[u8],
    ) -> Result<(), SheetError> {
        let comp_size = payload.len() as u64;
        let local_offset = self.buf.len() as u64;
        let name_bytes = name.as_bytes();
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| SheetError::InvalidZip("ZIP entry name exceeds 65535 bytes"))?;

        let need_lfh_z64 = comp_size >= 0xFFFF_FFFF || uncomp_size >= 0xFFFF_FFFF;
        let mut lfh_extra = Vec::with_capacity(lfh_extra_base.len() + 20);
        lfh_extra.extend_from_slice(lfh_extra_base);
        if need_lfh_z64 {
            push_u16(&mut lfh_extra, EXTRA_ZIP64);
            push_u16(&mut lfh_extra, 16);
            push_u64(&mut lfh_extra, uncomp_size);
            push_u64(&mut lfh_extra, comp_size);
        }
        let lfh_extra_len = u16::try_from(lfh_extra.len())
            .map_err(|_| SheetError::InvalidZip("ZIP local extra field exceeds 65535 bytes"))?;
        let eff_ver_needed = if need_lfh_z64 {
            version_needed.max(45)
        } else {
            version_needed.max(20)
        };

        push_u32(&mut self.buf, SIG_LFH);
        push_u16(&mut self.buf, eff_ver_needed);
        push_u16(&mut self.buf, flags);
        push_u16(&mut self.buf, method);
        push_u16(&mut self.buf, mod_time);
        push_u16(&mut self.buf, mod_date);
        push_u32(&mut self.buf, crc32);
        push_u32(
            &mut self.buf,
            if need_lfh_z64 {
                0xFFFF_FFFF
            } else {
                comp_size as u32
            },
        );
        push_u32(
            &mut self.buf,
            if need_lfh_z64 {
                0xFFFF_FFFF
            } else {
                uncomp_size as u32
            },
        );
        push_u16(&mut self.buf, name_len);
        push_u16(&mut self.buf, lfh_extra_len);
        self.buf.extend_from_slice(name_bytes);
        self.buf.extend_from_slice(&lfh_extra);
        self.buf.extend_from_slice(payload);

        self.entries.push(WrittenEntry {
            name: name.to_string(),
            version_made_by: version_made_by.max(20),
            version_needed: eff_ver_needed,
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
            cd_extra: cd_extra_base.to_vec(),
        });
        Ok(())
    }

    /// Finalizes the Central Directory (and ZIP64 EOCD if needed) and returns the finished ZIP bytes.
    pub fn finish(mut self) -> Result<Vec<u8>, SheetError> {
        let cd_offset = self.buf.len() as u64;
        for e in &self.entries {
            let need_u = e.uncomp_size >= 0xFFFF_FFFF;
            let need_c = e.comp_size >= 0xFFFF_FFFF;
            let need_o = e.local_offset >= 0xFFFF_FFFF;
            let mut cd_extra = e.cd_extra.clone();
            if need_u || need_c || need_o {
                let sz = (if need_u { 8 } else { 0 })
                    + (if need_c { 8 } else { 0 })
                    + (if need_o { 8 } else { 0 });
                push_u16(&mut cd_extra, EXTRA_ZIP64);
                push_u16(&mut cd_extra, sz as u16);
                if need_u {
                    push_u64(&mut cd_extra, e.uncomp_size);
                }
                if need_c {
                    push_u64(&mut cd_extra, e.comp_size);
                }
                if need_o {
                    push_u64(&mut cd_extra, e.local_offset);
                }
            }
            let ver_needed = if need_u || need_c || need_o {
                e.version_needed.max(45)
            } else {
                e.version_needed
            };
            push_u32(&mut self.buf, SIG_CDFH);
            push_u16(&mut self.buf, e.version_made_by);
            push_u16(&mut self.buf, ver_needed);
            push_u16(&mut self.buf, e.flags);
            push_u16(&mut self.buf, e.method);
            push_u16(&mut self.buf, e.mod_time);
            push_u16(&mut self.buf, e.mod_date);
            push_u32(&mut self.buf, e.crc32);
            push_u32(
                &mut self.buf,
                if need_c {
                    0xFFFF_FFFF
                } else {
                    e.comp_size as u32
                },
            );
            push_u32(
                &mut self.buf,
                if need_u {
                    0xFFFF_FFFF
                } else {
                    e.uncomp_size as u32
                },
            );
            push_u16(&mut self.buf, e.name.len() as u16);
            push_u16(&mut self.buf, cd_extra.len() as u16);
            push_u16(&mut self.buf, 0); // comment len
            push_u16(&mut self.buf, 0); // disk start
            push_u16(&mut self.buf, e.internal_attrs);
            push_u32(&mut self.buf, e.external_attrs);
            push_u32(
                &mut self.buf,
                if need_o {
                    0xFFFF_FFFF
                } else {
                    e.local_offset as u32
                },
            );
            self.buf.extend_from_slice(e.name.as_bytes());
            self.buf.extend_from_slice(&cd_extra);
        }

        let cd_size = (self.buf.len() as u64) - cd_offset;
        let count = self.entries.len() as u64;
        let need_eocd64 = count >= 0xFFFF || cd_size >= 0xFFFF_FFFF || cd_offset >= 0xFFFF_FFFF;
        if need_eocd64 {
            let eocd64_off = self.buf.len() as u64;
            push_u32(&mut self.buf, SIG_EOCD64);
            push_u64(&mut self.buf, 44);
            push_u16(&mut self.buf, 45);
            push_u16(&mut self.buf, 45);
            push_u32(&mut self.buf, 0);
            push_u32(&mut self.buf, 0);
            push_u64(&mut self.buf, count);
            push_u64(&mut self.buf, count);
            push_u64(&mut self.buf, cd_size);
            push_u64(&mut self.buf, cd_offset);

            push_u32(&mut self.buf, SIG_LOC64);
            push_u32(&mut self.buf, 0);
            push_u64(&mut self.buf, eocd64_off);
            push_u32(&mut self.buf, 1);
        }

        push_u32(&mut self.buf, SIG_EOCD);
        push_u16(&mut self.buf, 0);
        push_u16(&mut self.buf, 0);
        push_u16(&mut self.buf, count.min(0xFFFF) as u16);
        push_u16(&mut self.buf, count.min(0xFFFF) as u16);
        push_u32(&mut self.buf, cd_size.min(0xFFFF_FFFF) as u32);
        push_u32(&mut self.buf, cd_offset.min(0xFFFF_FFFF) as u32);
        push_u16(&mut self.buf, 0);
        Ok(self.buf)
    }
}

#[inline]
fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn rd_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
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
