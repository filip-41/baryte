//! Immutable `.sidx` full-text / BM25F / byte-trigram search segment (`STYS` v1.0),
//! Russ Cox trigram query planner, BM25F scoring, and in-memory [`MemSearchDelta`].

#![forbid(unsafe_code)]
#![allow(dead_code)] // Wave 1 standalone engine; wired into db.rs/query.rs in Wave 2.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;

use crate::host::{IoError, ReadAt, SyncLock, WriteAt};
use crate::io::checksum::{compute_masked_crc, verify_masked_crc, xxh64_seed0};
use crate::model::columnar::Sbbf256;
use crate::model::columnar::encoding::{pack32_u32, read_uleb128, unpack32_u32, write_uleb128};

use super::DbError;

pub const SIDX_MAGIC: [u8; 4] = *b"STYS";
pub const SIDX_VERSION: u16 = 1;
pub const SIDX_HEADER_LEN: usize = 64;
pub const SIDX_TRAILER_LEN: usize = 64;
pub const SIDX_SECTION_ALIGN: usize = 64;
pub const TERM_DICT_BLOCK_LEN: usize = 256;
pub const TRIGRAM_ENTRY_LEN: usize = 12;
pub const POSTINGS_BLOCK_DOCS: usize = 128;
pub const MAX_TOKEN_BYTES: usize = 128;
const MAX_TERM_KEY_BYTES: usize = 240;
pub const HIGH_FREQ_ELIDED_BIT: u32 = 1 << 31;
pub const MODE_HAS_TERMS: u16 = 1 << 0;
pub const MODE_HAS_TRIGRAMS: u16 = 1 << 1;
pub const MODE_HAS_POSITIONS: u16 = 1 << 2;
pub const MODE_HAS_SBBF: u16 = 1 << 3;
const KNOWN_FLAGS: u16 = MODE_HAS_TERMS | MODE_HAS_TRIGRAMS | MODE_HAS_POSITIONS | MODE_HAS_SBBF;

type MemTermPostings = BTreeMap<String, BTreeMap<Vec<u8>, Vec<(usize, u32)>>>;
type DocTermAccum<K> = BTreeMap<K, (u64, Vec<(usize, usize, u32)>)>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SidxError {
    Io(IoError),
    Corrupt(&'static str),
    ChecksumMismatch(&'static str),
    InvalidArgument(&'static str),
    OutOfMemory,
}
impl fmt::Display for SidxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "sidx I/O: {e}"),
            Self::Corrupt(m) => write!(f, "sidx corrupt: {m}"),
            Self::ChecksumMismatch(m) => write!(f, "sidx crc: {m}"),
            Self::InvalidArgument(m) => write!(f, "sidx arg: {m}"),
            Self::OutOfMemory => f.write_str("sidx oom"),
        }
    }
}
impl core::error::Error for SidxError {}
impl From<IoError> for SidxError {
    fn from(e: IoError) -> Self {
        if matches!(e, IoError::OutOfMemory) {
            Self::OutOfMemory
        } else {
            Self::Io(e)
        }
    }
}
impl From<SidxError> for DbError {
    fn from(e: SidxError) -> Self {
        match e {
            SidxError::Io(i) => Self::from(i),
            SidxError::Corrupt(m) => Self::CorruptIndex(m),
            SidxError::ChecksumMismatch(m) => Self::ChecksumMismatch(m),
            SidxError::InvalidArgument(m) => Self::InvalidArgument(m),
            SidxError::OutOfMemory => Self::OutOfMemory,
        }
    }
}

macro_rules! ok {
    ($c:expr, $m:expr) => {
        if !($c) {
            return Err(SidxError::Corrupt($m));
        }
    };
    ($c:expr, $e:expr, @e) => {
        if !($c) {
            return Err($e);
        }
    };
}
macro_rules! push_le {
    ($o:expr, $($v:expr),+ $(,)?) => {{ $($o.extend_from_slice(&($v).to_le_bytes());)+ }};
}
macro_rules! def_le {
    ($($f:ident => $t:ty : $n:expr),+ $(,)?) => {
        $(fn $f(s: &[u8], o: usize) -> Result<$t, SidxError> {
            let b = s.get(o..o + $n).ok_or(SidxError::Corrupt("eof"))?;
            Ok(<$t>::from_le_bytes(b.as_chunks::<$n>().0[0]))
        })+
    };
}
def_le!(le_u16 => u16: 2, le_u32 => u32: 4, le_u64 => u64: 8);

fn try_res<T>(v: &mut Vec<T>, n: usize) -> Result<(), SidxError> {
    v.try_reserve_exact(n).map_err(|_| SidxError::OutOfMemory)
}
fn alloc_zeroed(n: usize) -> Result<Vec<u8>, SidxError> {
    let mut v = Vec::new();
    try_res(&mut v, n)?;
    v.resize(n, 0);
    Ok(v)
}
fn pad_align(buf: &mut Vec<u8>, align: usize) -> Result<(), SidxError> {
    let rem = buf.len() % align;
    if rem != 0 {
        try_res(buf, align - rem)?;
        buf.resize(buf.len() + align - rem, 0);
    }
    Ok(())
}
fn to_usize(v: u64) -> Result<usize, SidxError> {
    usize::try_from(v).map_err(|_| SidxError::OutOfMemory)
}
fn cadd(a: usize, b: usize) -> Result<usize, SidxError> {
    a.checked_add(b).ok_or(SidxError::Corrupt("ovf"))
}
fn cmul(a: usize, b: usize) -> Result<usize, SidxError> {
    a.checked_mul(b).ok_or(SidxError::Corrupt("ovf"))
}
fn uleb_u32(s: &[u8], p: &mut usize) -> Result<u32, SidxError> {
    u32::try_from(read_uleb128(s, p).map_err(|_| SidxError::Corrupt("uleb"))?)
        .map_err(|_| SidxError::Corrupt("uleb"))
}
fn step_doc(prev: Option<u32>, g: u32, max: u32) -> Result<u32, SidxError> {
    let d = match prev {
        None => g,
        Some(p) => p
            .checked_add(1)
            .and_then(|x| x.checked_add(g))
            .ok_or(SidxError::Corrupt("ovf"))?,
    };
    ok!(d < max, "doc OOB");
    Ok(d)
}

/// 64-byte header at offset `0x0000`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchSegmentHeader {
    pub version: u16,
    pub mode_flags: u16,
    pub segment_id: u64,
    pub bound_sty_id: u64,
    pub min_seq: u64,
    pub max_seq: u64,
    pub doc_count: u32,
    pub index_id: u32,
    pub term_cnt: u32,
    pub tri_cnt: u32,
}
impl SearchSegmentHeader {
    #[must_use]
    pub fn encode(&self) -> [u8; 64] {
        let mut v = Vec::with_capacity(64);
        v.extend_from_slice(&SIDX_MAGIC);
        push_le!(
            v,
            self.version,
            self.mode_flags,
            self.segment_id,
            self.bound_sty_id,
            self.min_seq,
            self.max_seq,
            self.doc_count,
            self.index_id,
            self.term_cnt,
            self.tri_cnt,
            0u32
        );
        push_le!(v, compute_masked_crc(&v));
        v.as_chunks::<64>().0[0]
    }
    pub fn decode(r: &[u8; 64]) -> Result<Self, SidxError> {
        ok!(r[0..4] == SIDX_MAGIC, "bad magic");
        ok!(verify_masked_crc(&r[0..60], le_u32(r, 60)?), SidxError::ChecksumMismatch("hdr"), @e);
        let (ver, flg, mn, mx) = (le_u16(r, 4)?, le_u16(r, 6)?, le_u64(r, 24)?, le_u64(r, 32)?);
        ok!(
            ver == SIDX_VERSION && (flg & !KNOWN_FLAGS) == 0 && le_u32(r, 56)? == 0 && mn <= mx,
            "hdr"
        );
        Ok(Self {
            version: ver,
            mode_flags: flg,
            segment_id: le_u64(r, 8)?,
            bound_sty_id: le_u64(r, 16)?,
            min_seq: mn,
            max_seq: mx,
            doc_count: le_u32(r, 40)?,
            index_id: le_u32(r, 44)?,
            term_cnt: le_u32(r, 48)?,
            tri_cnt: le_u32(r, 52)?,
        })
    }
}

/// 12-byte section span descriptor inside [`SearchSegmentTrailer`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SectionSpan {
    pub blk64: u32,
    pub byte_len: u32,
    pub crc: u32,
}
impl SectionSpan {
    pub(crate) const fn is_empty(self) -> bool {
        self.byte_len == 0
    }
    pub(crate) const fn offset(self) -> u64 {
        (self.blk64 as u64) * 64
    }
}

/// 64-byte trailer at `EOF - 64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchSegmentTrailer {
    pub sbbf: SectionSpan,
    pub term_dict: SectionSpan,
    pub trigram_dict: SectionSpan,
    pub postings: SectionSpan,
    pub total_file_bytes: u64,
}
impl SearchSegmentTrailer {
    #[must_use]
    pub fn encode(&self) -> [u8; 64] {
        let mut v = Vec::with_capacity(64);
        for s in [self.sbbf, self.term_dict, self.trigram_dict, self.postings] {
            push_le!(v, s.blk64, s.byte_len, s.crc);
        }
        push_le!(v, self.total_file_bytes);
        push_le!(v, compute_masked_crc(&v));
        v.extend_from_slice(&SIDX_MAGIC);
        v.as_chunks::<64>().0[0]
    }
    pub fn decode(r: &[u8; 64]) -> Result<Self, SidxError> {
        ok!(r[60..64] == SIDX_MAGIC, "bad trailer magic");
        ok!(verify_masked_crc(&r[0..56], le_u32(r, 56)?), SidxError::ChecksumMismatch("trl"), @e);
        let sp = |o| -> Result<SectionSpan, SidxError> {
            Ok(SectionSpan {
                blk64: le_u32(r, o)?,
                byte_len: le_u32(r, o + 4)?,
                crc: le_u32(r, o + 8)?,
            })
        };
        Ok(Self {
            sbbf: sp(0)?,
            term_dict: sp(12)?,
            trigram_dict: sp(24)?,
            postings: sp(36)?,
            total_file_bytes: le_u64(r, 48)?,
        })
    }
}

/// Tokenizes `s` into Unicode alphanumeric case-folded tokens (`<= 128` UTF-8 bytes).
pub(crate) fn tokenize_utf8(s: &str, out: &mut Vec<String>) {
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            cur.extend(ch.to_lowercase());
        } else if !cur.is_empty() {
            if cur.len() <= MAX_TOKEN_BYTES {
                out.push(core::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if !cur.is_empty() && cur.len() <= MAX_TOKEN_BYTES {
        out.push(cur);
    }
}

#[must_use]
pub(crate) fn make_term_key(token: &str, field: Option<&str>) -> String {
    match field {
        None => String::from(token),
        Some(col) => [token, "\0", col].concat(),
    }
}

fn collect_trigrams(bytes: &[u8], out: &mut Vec<u32>) {
    if bytes.len() < 3 {
        return;
    }
    let (mut b0, mut b1) = (bytes[0].to_ascii_lowercase(), bytes[1].to_ascii_lowercase());
    for &raw in &bytes[2..] {
        let b2 = raw.to_ascii_lowercase();
        out.push((u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2));
        (b0, b1) = (b1, b2);
    }
}

const LOG_BASE: f64 = 1.06;
fn enc_dl(dl: u32) -> u8 {
    if dl <= 64 {
        return dl as u8;
    }
    let q = 64.0 + libm::log(f64::from(dl) / 64.0) / libm::log(LOG_BASE);
    (libm::round(q) as i64).clamp(65, 255) as u8
}
fn dec_dl(q: u8) -> f64 {
    if q <= 64 {
        f64::from(q)
    } else {
        64.0 * libm::exp(f64::from(q - 64) * libm::log(LOG_BASE))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidxBuildSpec {
    pub segment_id: u64,
    pub bound_sty_id: u64,
    pub min_seq: u64,
    pub max_seq: u64,
    pub index_id: u32,
    pub field_names: Vec<String>,
    pub enable_terms: bool,
    pub enable_trigrams: bool,
    pub enable_sbbf: bool,
}
impl SidxBuildSpec {
    #[must_use]
    pub fn standard(
        segment_id: u64,
        bound_sty_id: u64,
        min_seq: u64,
        max_seq: u64,
        index_id: u32,
        field_names: Vec<String>,
    ) -> Self {
        Self {
            segment_id,
            bound_sty_id,
            min_seq,
            max_seq,
            index_id,
            field_names,
            enable_terms: true,
            enable_trigrams: true,
            enable_sbbf: true,
        }
    }
}

pub struct SidxWriter;
impl SidxWriter {
    pub fn write_to_vec<D: AsRef<[S]>, S: AsRef<str>>(
        spec: &SidxBuildSpec,
        docs: &[D],
    ) -> Result<Vec<u8>, SidxError> {
        let arg = SidxError::InvalidArgument;
        let fc = spec.field_names.len();
        ok!(spec.min_seq <= spec.max_seq && (1..=65535).contains(&fc), arg("spec"), @e);
        for (i, n) in spec.field_names.iter().enumerate() {
            let v = !n.is_empty()
                && !n.contains('\0')
                && n.len() < MAX_TERM_KEY_BYTES - MAX_TOKEN_BYTES
                && !spec.field_names[..i].iter().any(|p| p == n);
            ok!(v, arg("field name"), @e);
        }
        let doc_count = u32::try_from(docs.len()).map_err(|_| arg("too many docs"))?;
        let (mut tpost, mut tripost) = (
            BTreeMap::<String, Vec<(u32, u32)>>::new(),
            BTreeMap::<u32, Vec<u32>>::new(),
        );
        let mut fsums = vec![0u64; fc];
        let mut norms = if spec.enable_terms {
            alloc_zeroed(cmul(fc, docs.len()).map_err(|_| SidxError::OutOfMemory)?)?
        } else {
            Vec::new()
        };
        let (mut tbuf, mut dtf, mut dtris) =
            (Vec::new(), BTreeMap::<String, u32>::new(), Vec::new());

        for (di, fields) in docs.iter().enumerate() {
            let row = fields.as_ref();
            ok!(row.len() == fc, arg("field count"), @e);
            dtris.clear();
            for (fi, cell) in row.iter().enumerate() {
                let text = cell.as_ref();
                if spec.enable_terms {
                    tbuf.clear();
                    tokenize_utf8(text, &mut tbuf);
                    let dl = u32::try_from(tbuf.len()).unwrap_or(u32::MAX);
                    fsums[fi] = fsums[fi].saturating_add(u64::from(dl));
                    norms[fi * docs.len() + di] = enc_dl(dl);
                    dtf.clear();
                    for tok in tbuf.drain(..) {
                        *dtf.entry(tok).or_insert(0) += 1;
                    }
                    let col = (fc > 1).then_some(spec.field_names[fi].as_str());
                    for (tok, &tf) in &dtf {
                        tpost
                            .entry(make_term_key(tok, col))
                            .or_default()
                            .push((di as u32, tf));
                    }
                }
                if spec.enable_trigrams {
                    collect_trigrams(text.as_bytes(), &mut dtris);
                }
            }
            if spec.enable_trigrams && !dtris.is_empty() {
                dtris.sort_unstable();
                dtris.dedup();
                for &tri in &dtris {
                    tripost.entry(tri).or_default().push(di as u32);
                }
            }
        }

        let mut postings = Vec::new();
        if spec.enable_terms {
            push_le!(postings, fc as u16, 0u16);
            for &s in &fsums {
                let avg = if doc_count == 0 {
                    0
                } else {
                    let n = u128::from(s) * 16 + u128::from(doc_count / 2);
                    u32::try_from(n / u128::from(doc_count)).unwrap_or(u32::MAX)
                };
                push_le!(postings, avg);
            }
            postings.extend_from_slice(&norms);
            pad_align(&mut postings, 8)?;
        }

        let (mut term_dict, mut sbbf_bytes) = (Vec::new(), Vec::new());
        let term_cnt = u32::try_from(tpost.len()).map_err(|_| arg("too many terms"))?;
        if spec.enable_terms && term_cnt > 0 {
            let mut sbbf = spec
                .enable_sbbf
                .then(|| Sbbf256::with_ndv_parquet(tpost.len()));
            let (mut used, mut prev, mut ent) = (0usize, &[][..], Vec::with_capacity(256));
            for (key, list) in &tpost {
                let kb = key.as_bytes();
                if let Some(ref mut f) = sbbf {
                    f.insert_hash(xxh64_seed0(kb));
                }
                let off = postings.len() as u64;
                encode_postings(
                    list.len(),
                    |i| list[i].0,
                    Some(|i: usize| list[i].1),
                    &mut postings,
                )?;
                let df = list.len() as u32;
                let tf_sum: u64 = list.iter().map(|&(_, tf)| u64::from(tf)).sum();
                let avg = ((u128::from(tf_sum) * 256) / u128::from(df)).min(65535) as u16;
                let mut sh = if used == 0 {
                    0
                } else {
                    kb.iter()
                        .zip(prev)
                        .take_while(|(a, b)| a == b)
                        .count()
                        .min(255)
                };
                loop {
                    ent.clear();
                    ent.extend_from_slice(&[sh as u8, (kb.len() - sh) as u8]);
                    ent.extend_from_slice(&kb[sh..]);
                    write_uleb128(u64::from(df), &mut ent);
                    write_uleb128(off, &mut ent);
                    push_le!(ent, avg);
                    if used > 0 && used + ent.len() > 256 {
                        term_dict.resize(term_dict.len() + 256 - used, 0);
                        (used, sh) = (0, 0);
                    } else {
                        break;
                    }
                }
                ok!(ent.len() <= 256, arg("term > 256B"), @e);
                term_dict.extend_from_slice(&ent);
                (used, prev) = (used + ent.len(), kb);
            }
            if used > 0 {
                term_dict.resize(term_dict.len() + 256 - used, 0);
            }
            if let Some(mut f) = sbbf {
                f.fold_to_target_fpp(tpost.len(), 0.01);
                sbbf_bytes.extend_from_slice(f.as_bytes());
            }
        }

        let mut tri_dict = Vec::new();
        let tri_cnt = u32::try_from(tripost.len()).map_err(|_| arg("too many trigrams"))?;
        if spec.enable_trigrams && tri_cnt > 0 {
            try_res(&mut tri_dict, tripost.len() * 12)?;
            for (&tri, dlist) in &tripost {
                let df = dlist.len() as u32;
                let (tf, off) = if doc_count >= 16 && u64::from(df) * 5 >= u64::from(doc_count) * 4
                {
                    (tri | HIGH_FREQ_ELIDED_BIT, 0u32)
                } else {
                    let o = u32::try_from(postings.len()).map_err(|_| arg("postings > 4G"))?;
                    encode_postings(
                        dlist.len(),
                        |i| dlist[i],
                        None::<fn(usize) -> u32>,
                        &mut postings,
                    )?;
                    (tri, o)
                };
                push_le!(tri_dict, tf, df, off);
            }
        }

        let mode_flags = (if spec.enable_terms { MODE_HAS_TERMS } else { 0 })
            | (if spec.enable_trigrams {
                MODE_HAS_TRIGRAMS
            } else {
                0
            })
            | (if !sbbf_bytes.is_empty() {
                MODE_HAS_SBBF
            } else {
                0
            });
        let hdr = SearchSegmentHeader {
            version: SIDX_VERSION,
            mode_flags,
            segment_id: spec.segment_id,
            bound_sty_id: spec.bound_sty_id,
            min_seq: spec.min_seq,
            max_seq: spec.max_seq,
            doc_count,
            index_id: spec.index_id,
            term_cnt,
            tri_cnt,
        };
        let mut out = hdr.encode().to_vec();
        let sbbf = append_section(&mut out, &sbbf_bytes)?;
        let term_dict = append_section(&mut out, &term_dict)?;
        let trigram_dict = append_section(&mut out, &tri_dict)?;
        let postings = append_section(&mut out, &postings)?;
        let total = (out.len() as u64)
            .checked_add(64)
            .ok_or(SidxError::OutOfMemory)?;
        let trl = SearchSegmentTrailer {
            sbbf,
            term_dict,
            trigram_dict,
            postings,
            total_file_bytes: total,
        };
        out.extend_from_slice(&trl.encode());
        Ok(out)
    }
    pub fn write<D: AsRef<[S]>, S: AsRef<str>>(
        spec: &SidxBuildSpec,
        docs: &[D],
        out: &dyn WriteAt,
    ) -> Result<u64, SidxError> {
        let buf = Self::write_to_vec(spec, docs)?;
        out.write_all_at(0, &buf)?;
        Ok(buf.len() as u64)
    }
}

fn append_section(out: &mut Vec<u8>, data: &[u8]) -> Result<SectionSpan, SidxError> {
    if data.is_empty() {
        return Ok(SectionSpan::default());
    }
    pad_align(out, 64)?;
    let blk64 = u32::try_from(out.len() / 64).map_err(|_| SidxError::InvalidArgument("ovf"))?;
    let byte_len = u32::try_from(data.len()).map_err(|_| SidxError::InvalidArgument("> 4G"))?;
    try_res(out, data.len())?;
    out.extend_from_slice(data);
    pad_align(out, 64)?;
    Ok(SectionSpan {
        blk64,
        byte_len,
        crc: compute_masked_crc(data),
    })
}

fn pack_128(vals: &[u32; 128], bw: u8, out: &mut Vec<u8>) {
    if bw == 0 {
        return;
    }
    let (start, stride) = (out.len(), 4 * usize::from(bw));
    out.resize(start + 4 * stride, 0);
    for (i, ch) in vals.as_chunks::<32>().0.iter().enumerate() {
        pack32_u32(
            ch,
            bw,
            &mut out[start + i * stride..start + (i + 1) * stride],
        );
    }
}
fn unpack_128(src: &[u8], bw: u8, out: &mut [u32; 128]) -> Result<usize, SidxError> {
    let total = 16 * usize::from(bw);
    ok!(bw <= 32 && src.len() >= total, "bad packed block");
    if bw == 0 {
        out.fill(0);
        return Ok(0);
    }
    let stride = 4 * usize::from(bw);
    for (i, ch) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        unpack32_u32(&src[i * stride..(i + 1) * stride], bw, ch);
    }
    Ok(total)
}

fn encode_postings(
    len: usize,
    doc_at: impl Fn(usize) -> u32,
    tf_at: Option<impl Fn(usize) -> u32>,
    out: &mut Vec<u8>,
) -> Result<(), SidxError> {
    let full = len / 128;
    let (mut blks, mut skips, mut prev) = (Vec::new(), Vec::with_capacity(full), None);
    for b in 0..full {
        let off = u32::try_from(blks.len()).map_err(|_| SidxError::InvalidArgument("> 4G"))?;
        let docs: [u32; 128] = core::array::from_fn(|i| doc_at(b * 128 + i));
        let (mut gaps, mut mx, mut p) = ([0u32; 128], 0u32, prev);
        for (dst, &d) in gaps.iter_mut().zip(&docs) {
            let g = p.map_or(d, |v| d - v - 1);
            (*dst, mx, p) = (g, mx | g, Some(d));
        }
        let (bw, d0, span) = (
            (32 - mx.leading_zeros()) as u8,
            docs[0],
            docs[127] - docs[0],
        );
        let words = ((span as usize) / 64) + 1;
        if span < 1024 && (2..=16).contains(&words) && 4 + 8 * words < 16 * usize::from(bw) {
            blks.push((-(words as i8)) as u8);
            push_le!(blks, d0);
            let mut bits = [0u64; 16];
            for &d in &docs {
                let o = (d - d0) as usize;
                bits[o >> 6] |= 1u64 << (o & 63);
            }
            for &w in &bits[..words] {
                push_le!(blks, w);
            }
        } else {
            blks.push(bw);
            pack_128(&gaps, bw, &mut blks);
        }
        if let Some(ref f) = tf_at {
            let tfs: [u32; 128] = core::array::from_fn(|i| f(b * 128 + i).saturating_sub(1));
            let tf_bw = (32 - tfs.iter().fold(0u32, |a, &v| a | v).leading_zeros()) as u8;
            blks.push(tf_bw);
            pack_128(&tfs, tf_bw, &mut blks);
        }
        skips.push((docs[127], off));
        prev = Some(docs[127]);
    }
    for (last, off) in skips {
        push_le!(out, last, off);
    }
    out.extend_from_slice(&blks);
    for i in full * 128..len {
        let d = doc_at(i);
        write_uleb128(u64::from(prev.map_or(d, |p| d - p - 1)), out);
        if let Some(ref f) = tf_at {
            write_uleb128(u64::from(f(i).saturating_sub(1)), out);
        }
        prev = Some(d);
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TermEntry {
    pub doc_freq: u32,
    pub postings_rel_off: u64,
    pub avg_tf_norm_q8: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CandidateDocs {
    All(u32),
    Docs(Vec<u32>),
}
impl CandidateDocs {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        match self {
            Self::All(n) => *n == 0,
            Self::Docs(v) => v.is_empty(),
        }
    }
    #[must_use]
    pub fn into_vec(self) -> Vec<u32> {
        match self {
            Self::All(n) => (0..n).collect(),
            Self::Docs(v) => v,
        }
    }
    #[must_use]
    pub fn intersect(self, other: Self) -> Self {
        match (self, other) {
            (Self::All(a), Self::All(b)) => Self::All(a.min(b)),
            (Self::All(_), d @ Self::Docs(_)) | (d @ Self::Docs(_), Self::All(_)) => d,
            (Self::Docs(a), Self::Docs(b)) => Self::Docs(intersect_sorted(&a, &b)),
        }
    }
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        match (self, other) {
            (Self::All(a), Self::All(b)) => Self::All(a.max(b)),
            (Self::All(n), Self::Docs(_)) | (Self::Docs(_), Self::All(n)) => Self::All(n),
            (Self::Docs(a), Self::Docs(b)) => Self::Docs(union_sorted(&a, &b)),
        }
    }
}

fn intersect_sorted(a: &[u32], b: &[u32]) -> Vec<u32> {
    let (mut out, mut i, mut j) = (Vec::with_capacity(a.len().min(b.len()).min(64)), 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                out.push(a[i]);
                (i, j) = (i + 1, j + 1);
            }
        }
    }
    out
}

fn union_sorted(a: &[u32], b: &[u32]) -> Vec<u32> {
    let (mut out, mut i, mut j) = (Vec::with_capacity(a.len() + b.len()), 0, 0);
    while i < a.len() && j < b.len() {
        let (x, y) = (a[i], b[j]);
        out.push(x.min(y));
        (i, j) = (i + usize::from(x <= y), j + usize::from(y <= x));
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

pub struct SidxReader {
    reader: Arc<dyn ReadAt>,
    header: SearchSegmentHeader,
    trailer: SearchSegmentTrailer,
    sbbf: Option<Sbbf256>,
    sections: SyncLock<[Option<Arc<[u8]>>; 3]>,
}

impl SidxReader {
    pub fn open(
        reader: Arc<dyn ReadAt>,
        exp_seg: Option<u64>,
        exp_sty: Option<u64>,
    ) -> Result<Self, SidxError> {
        let flen = reader.len();
        ok!(flen >= 128, "sidx < 128B");
        let (mut hb, mut tb) = ([0u8; 64], [0u8; 64]);
        reader.read_exact_at(0, &mut hb)?;
        reader.read_exact_at(flen - 64, &mut tb)?;
        let (header, trailer) = (
            SearchSegmentHeader::decode(&hb)?,
            SearchSegmentTrailer::decode(&tb)?,
        );
        let id_ok = exp_seg.is_none_or(|e| header.segment_id == e)
            && exp_sty.is_none_or(|e| header.bound_sty_id == e)
            && trailer.total_file_bytes == flen;
        ok!(id_ok, "identity/size mismatch");
        let (limit, mut cur) = (flen - 64, 64u64);
        for sp in [
            trailer.sbbf,
            trailer.term_dict,
            trailer.trigram_dict,
            trailer.postings,
        ] {
            if sp.is_empty() {
                ok!(sp.blk64 == 0 && sp.crc == 0, "empty span");
                continue;
            }
            let end = sp
                .offset()
                .checked_add(u64::from(sp.byte_len))
                .ok_or(SidxError::Corrupt("ovf"))?;
            ok!(sp.offset() >= cur && end <= limit, "section overlap");
            cur = end
                .checked_next_multiple_of(64)
                .ok_or(SidxError::Corrupt("ovf"))?;
        }
        let exp_tri = u64::from(header.tri_cnt)
            .checked_mul(12)
            .ok_or(SidxError::Corrupt("ovf"))?;
        let td = trailer.term_dict;
        let ok_sec = (header.term_cnt == 0
            || ((header.mode_flags & MODE_HAS_TERMS) != 0 && !td.is_empty()))
            && (td.is_empty()
                || ((td.byte_len as usize).is_multiple_of(256) && header.term_cnt > 0))
            && u64::from(trailer.trigram_dict.byte_len) == exp_tri
            && (header.tri_cnt == 0 || (header.mode_flags & MODE_HAS_TRIGRAMS) != 0)
            && ((header.mode_flags & MODE_HAS_SBBF) == 0 || !trailer.sbbf.is_empty());
        ok!(ok_sec, "section mismatch");
        let sbbf = if !trailer.sbbf.is_empty() {
            let raw = read_section(reader.as_ref(), trailer.sbbf, "sbbf")?;
            Some(Sbbf256::from_bytes_parquet(&raw).ok_or(SidxError::Corrupt("sbbf"))?)
        } else {
            None
        };
        Ok(Self {
            reader,
            header,
            trailer,
            sbbf,
            sections: SyncLock::new([None, None, None]),
        })
    }

    #[must_use]
    pub const fn header(&self) -> SearchSegmentHeader {
        self.header
    }
    #[must_use]
    pub const fn trailer(&self) -> SearchSegmentTrailer {
        self.trailer
    }
    #[must_use]
    pub fn may_contain_term_key(&self, key: &[u8]) -> bool {
        self.header.term_cnt > 0
            && self
                .sbbf
                .as_ref()
                .is_none_or(|f| f.contains_hash(xxh64_seed0(key)))
    }

    fn load(
        &self,
        slot: usize,
        span: SectionSpan,
        ctx: &'static str,
    ) -> Result<Arc<[u8]>, SidxError> {
        if let Some(b) = self.sections.with(|s| s[slot].clone()) {
            return Ok(b);
        }
        let a: Arc<[u8]> = Arc::from(read_section(self.reader.as_ref(), span, ctx)?);
        self.sections.with(|s| {
            s[slot].get_or_insert_with(|| Arc::clone(&a));
        });
        Ok(a)
    }

    fn norms<'a>(&self, p: &'a [u8]) -> Result<(u16, usize, &'a [u8]), SidxError> {
        if (self.header.mode_flags & MODE_HAS_TERMS) == 0 {
            return Ok((0, 0, &[]));
        }
        ok!(p.len() >= 4 && le_u16(p, 2)? == 0, "norms");
        let fc = le_u16(p, 0)?;
        let noff = cadd(4, cmul(usize::from(fc), 4)?)?;
        let nend = cadd(noff, cmul(usize::from(fc), self.header.doc_count as usize)?)?;
        let plen = nend
            .checked_next_multiple_of(8)
            .ok_or(SidxError::Corrupt("ovf"))?;
        ok!(plen <= p.len(), "norms OOB");
        Ok((fc, plen, &p[noff..nend]))
    }

    pub fn field_count(&self) -> Result<u16, SidxError> {
        if (self.header.mode_flags & MODE_HAS_TERMS) == 0 {
            return Ok(0);
        }
        Ok(self
            .norms(&self.load(2, self.trailer.postings, "postings")?)?
            .0)
    }
    pub fn avg_dl_x16(&self) -> Result<Vec<u32>, SidxError> {
        if (self.header.mode_flags & MODE_HAS_TERMS) == 0 {
            return Ok(Vec::new());
        }
        let p = self.load(2, self.trailer.postings, "postings")?;
        (0..usize::from(self.norms(&p)?.0))
            .map(|i| le_u32(&p, 4 + i * 4))
            .collect()
    }
    pub fn doc_len(&self, field_idx: usize, doc_id: u32) -> Result<f64, SidxError> {
        let p = self.load(2, self.trailer.postings, "postings")?;
        let (fc, _, norms) = self.norms(&p)?;
        ok!(field_idx < usize::from(fc) && doc_id < self.header.doc_count, SidxError::InvalidArgument("OOB"), @e);
        Ok(dec_dl(
            norms[field_idx * (self.header.doc_count as usize) + doc_id as usize],
        ))
    }

    pub fn lookup_term(&self, key: &[u8]) -> Result<Option<TermEntry>, SidxError> {
        if !self.may_contain_term_key(key) {
            return Ok(None);
        }
        let dict = self.load(0, self.trailer.term_dict, "term_dict")?;
        let blks = dict.as_chunks::<256>().0;
        let (mut lo, mut hi) = (0usize, blks.len());
        while lo < hi {
            let m = lo + (hi - lo) / 2;
            let (b, sl) = (&blks[m], usize::from(blks[m][1]));
            ok!(b[0] == 0 && sl > 0 && 2 + sl <= 256, "dict blk0");
            match b[2..2 + sl].cmp(key) {
                Ordering::Less => lo = m + 1,
                Ordering::Greater => hi = m,
                Ordering::Equal => {
                    lo = m + 1;
                    break;
                }
            }
        }
        let mut found = None;
        if lo > 0 {
            scan_term_block(&blks[lo - 1], false, |k, e| {
                if k == key {
                    found = Some(e);
                }
                Ok(k < key)
            })?;
        }
        Ok(found)
    }

    pub fn read_term_postings(&self, key: &[u8]) -> Result<Vec<(u32, u32)>, SidxError> {
        let Some(e) = self.lookup_term(key)? else {
            return Ok(Vec::new());
        };
        let p = self.load(2, self.trailer.postings, "postings")?;
        let (_, plen, _) = self.norms(&p)?;
        let off = to_usize(e.postings_rel_off)?;
        ok!(off >= plen, "posting in norms");
        decode_postings(&p, off, e.doc_freq, self.header.doc_count, true, None)
    }

    pub fn eval_trigram(&self, query: &TrigramQuery) -> Result<CandidateDocs, SidxError> {
        if (self.header.mode_flags & MODE_HAS_TRIGRAMS) == 0 {
            return Ok(CandidateDocs::All(self.header.doc_count));
        }
        let td = self.load(1, self.trailer.trigram_dict, "trigram_dict")?;
        let p = self.load(2, self.trailer.postings, "postings")?;
        let (_, plen, _) = self.norms(&p)?;
        self.eval_tri_rec(query, &td, &p, plen)
    }

    fn eval_tri_rec(
        &self,
        q: &TrigramQuery,
        td: &[u8],
        p: &[u8],
        plen: usize,
    ) -> Result<CandidateDocs, SidxError> {
        let dc = self.header.doc_count;
        match q {
            TrigramQuery::All => Ok(CandidateDocs::All(dc)),
            TrigramQuery::None => Ok(CandidateDocs::Docs(Vec::new())),
            TrigramQuery::Tri(tri) => match lookup_trigram(td, *tri)? {
                None => Ok(CandidateDocs::Docs(Vec::new())),
                Some(None) => Ok(CandidateDocs::All(dc)),
                Some(Some((df, off))) => {
                    ok!(off as usize >= plen, "tri in norms");
                    Ok(CandidateDocs::Docs(
                        decode_postings(p, off as usize, df, dc, false, None)?
                            .into_iter()
                            .map(|(x, _)| x)
                            .collect(),
                    ))
                }
            },
            TrigramQuery::And(children) => {
                let (mut leaves, mut rest) = (Vec::new(), Vec::new());
                for ch in children {
                    if let TrigramQuery::Tri(t) = ch {
                        match lookup_trigram(td, *t)? {
                            None => return Ok(CandidateDocs::Docs(Vec::new())),
                            Some(None) => {}
                            Some(Some(pair)) => leaves.push(pair),
                        }
                    } else {
                        rest.push(ch);
                    }
                }
                leaves.sort_unstable_by_key(|&(df, _)| df);
                let mut acc = CandidateDocs::All(dc);
                for (df, off) in leaves {
                    ok!(off as usize >= plen, "tri in norms");
                    let flt = match &acc {
                        CandidateDocs::All(_) => None,
                        CandidateDocs::Docs(v) => Some(v.as_slice()),
                    };
                    acc = CandidateDocs::Docs(
                        decode_postings(p, off as usize, df, dc, false, flt)?
                            .into_iter()
                            .map(|(x, _)| x)
                            .collect(),
                    );
                    if acc.is_empty() {
                        return Ok(acc);
                    }
                }
                for ch in rest {
                    acc = acc.intersect(self.eval_tri_rec(ch, td, p, plen)?);
                    if acc.is_empty() {
                        return Ok(acc);
                    }
                }
                Ok(acc)
            }
            TrigramQuery::Or(children) => {
                let mut acc = CandidateDocs::Docs(Vec::new());
                for ch in children {
                    acc = acc.union(self.eval_tri_rec(ch, td, p, plen)?);
                    if matches!(acc, CandidateDocs::All(_)) {
                        return Ok(acc);
                    }
                }
                Ok(acc)
            }
        }
    }

    pub fn eval_fulltext_and(&self, query: &str, fields: &[&str]) -> Result<Vec<u32>, SidxError> {
        let mut toks = Vec::new();
        tokenize_utf8(query, &mut toks);
        toks.sort();
        toks.dedup();
        if toks.is_empty() || self.header.doc_count == 0 || self.header.term_cnt == 0 {
            return Ok(Vec::new());
        }
        let m = fields.len() > 1;
        if toks.iter().any(|t| {
            !fields
                .iter()
                .any(|&c| self.may_contain_term_key(make_term_key(t, m.then_some(c)).as_bytes()))
        }) {
            return Ok(Vec::new());
        }
        Ok(self
            .collect_bm25f_candidates(&toks, fields, true)?
            .1
            .into_iter()
            .map(|c| c.key)
            .collect())
    }

    pub fn collect_bm25f_candidates(
        &self,
        toks: &[String],
        fields: &[&str],
        req_all: bool,
    ) -> Result<(Vec<u64>, Vec<Bm25fDocInput<u32>>), SidxError> {
        let mut dfs = vec![0u64; toks.len()];
        if toks.is_empty() || self.header.doc_count == 0 || self.header.term_cnt == 0 {
            return Ok((dfs, Vec::new()));
        }
        let p = self.load(2, self.trailer.postings, "postings")?;
        let (fc, plen, norms) = self.norms(&p)?;
        let fcu = usize::from(fc);
        ok!(fcu == fields.len(), SidxError::InvalidArgument("fields"), @e);
        let (mut map, mut seen) = (DocTermAccum::<u32>::new(), Vec::new());
        for (ti, tok) in toks.iter().enumerate() {
            seen.clear();
            for (fi, &col) in fields.iter().enumerate() {
                let Some(e) =
                    self.lookup_term(make_term_key(tok, (fcu > 1).then_some(col)).as_bytes())?
                else {
                    continue;
                };
                let off = to_usize(e.postings_rel_off)?;
                ok!(off >= plen, "posting in norms");
                for (d, tf) in
                    decode_postings(&p, off, e.doc_freq, self.header.doc_count, true, None)?
                {
                    seen.push(d);
                    let r = map.entry(d).or_default();
                    if ti < 64 {
                        r.0 |= 1u64 << ti;
                    }
                    r.1.push((ti, fi, tf));
                }
            }
            seen.sort_unstable();
            seen.dedup();
            dfs[ti] = seen.len() as u64;
        }
        let dc = self.header.doc_count as usize;
        let out = map
            .into_iter()
            .filter_map(|(d, (mask, tfs))| {
                if req_all && !all_hit(toks.len(), mask, &tfs) {
                    return None;
                }
                let lens = (0..fcu)
                    .map(|fi| dec_dl(norms[fi * dc + d as usize]))
                    .collect();
                Some(Bm25fDocInput {
                    key: d,
                    field_lens: lens,
                    term_field_tfs: tfs,
                })
            })
            .collect();
        Ok((dfs, out))
    }

    pub fn verify(&self) -> Result<(), SidxError> {
        if !self.trailer.sbbf.is_empty() {
            let raw = read_section(self.reader.as_ref(), self.trailer.sbbf, "sbbf")?;
            ok!(Sbbf256::from_bytes_parquet(&raw).is_some(), "sbbf");
        }
        let p = self.load(2, self.trailer.postings, "postings")?;
        let (_, plen, _) = self.norms(&p)?;
        let dict = self.load(0, self.trailer.term_dict, "term_dict")?;
        let (mut seen, mut prev, dc) = (0u32, Vec::<u8>::new(), self.header.doc_count);
        for blk in dict.as_chunks::<256>().0 {
            scan_term_block(blk, true, |k, e| {
                let good =
                    e.doc_freq > 0 && e.doc_freq <= dc && (prev.is_empty() || prev.as_slice() < k);
                ok!(
                    good && self
                        .sbbf
                        .as_ref()
                        .is_none_or(|f| f.contains_hash(xxh64_seed0(k))),
                    "term_dict"
                );
                prev.clear();
                prev.extend_from_slice(k);
                let off = to_usize(e.postings_rel_off)?;
                ok!(off >= plen, "posting in norms");
                let _ = decode_postings(&p, off, e.doc_freq, dc, true, None)?;
                seen += 1;
                Ok(true)
            })?;
        }
        ok!(seen == self.header.term_cnt, "term_cnt");
        let td = self.load(1, self.trailer.trigram_dict, "trigram_dict")?;
        let mut ptri: Option<u32> = None;
        for ch in td.as_chunks::<12>().0 {
            let (tf, df, off) = (le_u32(ch, 0)?, le_u32(ch, 4)?, le_u32(ch, 8)?);
            let tri = tf & 0x00FF_FFFF;
            ok!(
                (tf & 0x7F00_0000) == 0 && ptri.is_none_or(|x| x < tri) && df > 0 && df <= dc,
                "trigram"
            );
            ptri = Some(tri);
            if (tf & HIGH_FREQ_ELIDED_BIT) != 0 {
                ok!(off == 0, "elided off");
            } else {
                ok!(off as usize >= plen, "tri in norms");
                let _ = decode_postings(&p, off as usize, df, dc, false, None)?;
            }
        }
        Ok(())
    }
}

fn all_hit(n: usize, mask: u64, tfs: &[(usize, usize, u32)]) -> bool {
    if n <= 64 {
        mask == if n == 64 { u64::MAX } else { (1u64 << n) - 1 }
    } else {
        (0..n).all(|ti| tfs.iter().any(|&(t, _, _)| t == ti))
    }
}

fn read_section(
    reader: &dyn ReadAt,
    span: SectionSpan,
    ctx: &'static str,
) -> Result<Vec<u8>, SidxError> {
    if span.is_empty() {
        return Ok(Vec::new());
    }
    let mut buf = alloc_zeroed(to_usize(u64::from(span.byte_len))?)?;
    reader.read_exact_at(span.offset(), &mut buf)?;
    ok!(verify_masked_crc(&buf, span.crc), SidxError::ChecksumMismatch(ctx), @e);
    Ok(buf)
}

fn scan_term_block(
    blk: &[u8; 256],
    strict: bool,
    mut f: impl FnMut(&[u8], TermEntry) -> Result<bool, SidxError>,
) -> Result<(), SidxError> {
    let (mut cur, mut clen, mut pos, mut first) = ([0u8; 256], 0usize, 0usize, true);
    while pos + 2 <= 256 {
        let (sh, sl) = (usize::from(blk[pos]), usize::from(blk[pos + 1]));
        if sl == 0 {
            ok!(!strict || blk[pos..].iter().all(|&b| b == 0), "pad");
            return Ok(());
        }
        ok!(
            (!first || sh == 0) && sh <= clen && sh + sl <= 255 && pos + 2 + sl <= 256,
            "term"
        );
        first = false;
        cur[sh..sh + sl].copy_from_slice(&blk[pos + 2..pos + 2 + sl]);
        (clen, pos) = (sh + sl, pos + 2 + sl);
        let doc_freq = uleb_u32(blk, &mut pos)?;
        let postings_rel_off =
            read_uleb128(blk, &mut pos).map_err(|_| SidxError::Corrupt("off"))?;
        let avg_tf_norm_q8 = le_u16(blk, pos)?;
        pos += 2;
        if !f(
            &cur[..clen],
            TermEntry {
                doc_freq,
                postings_rel_off,
                avg_tf_norm_q8,
            },
        )? {
            return Ok(());
        }
    }
    ok!(!strict || blk[pos..].iter().all(|&b| b == 0), "tail");
    Ok(())
}

fn lookup_trigram(td: &[u8], target: u32) -> Result<Option<Option<(u32, u32)>>, SidxError> {
    let ents = td.as_chunks::<12>().0;
    let (mut lo, mut hi) = (0usize, ents.len());
    while lo < hi {
        let m = lo + (hi - lo) / 2;
        let tf = le_u32(&ents[m], 0)?;
        ok!((tf & 0x7F00_0000) == 0, "tri flags");
        match (tf & 0x00FF_FFFF).cmp(&target) {
            Ordering::Less => lo = m + 1,
            Ordering::Greater => hi = m,
            Ordering::Equal => {
                let p = ((tf & HIGH_FREQ_ELIDED_BIT) == 0)
                    .then_some((le_u32(&ents[m], 4)?, le_u32(&ents[m], 8)?));
                return Ok(Some(p));
            }
        }
    }
    Ok(None)
}

fn decode_block(
    src: &[u8],
    pos: &mut usize,
    prev: Option<u32>,
    dc: u32,
    docs: &mut [u32; 128],
    tfs: Option<&mut [u32; 128]>,
) -> Result<u32, SidxError> {
    let tag = *src.get(*pos).ok_or(SidxError::Corrupt("tag"))? as i8;
    *pos += 1;
    if tag < 0 {
        let w = (-i32::from(tag)) as usize;
        ok!((2..=16).contains(&w), "bs words");
        let base = le_u32(src, *pos)?;
        *pos += 4;
        ok!(prev.is_none_or(|p| base > p), "bs order");
        let raw = src
            .get(*pos..*pos + w * 8)
            .ok_or(SidxError::Corrupt("bs"))?;
        *pos += w * 8;
        let mut idx = 0usize;
        for (wi, ch) in raw.as_chunks::<8>().0.iter().enumerate() {
            let mut word = u64::from_le_bytes(*ch);
            while word != 0 {
                ok!(idx < 128, "bs > 128");
                let d = base
                    .checked_add((wi as u32) * 64 + word.trailing_zeros())
                    .ok_or(SidxError::Corrupt("ovf"))?;
                ok!(d < dc, "bs OOB");
                docs[idx] = d;
                idx += 1;
                word &= word - 1;
            }
        }
        ok!(idx == 128, "bs != 128");
    } else {
        let mut gaps = [0u32; 128];
        *pos += unpack_128(
            src.get(*pos..).ok_or(SidxError::Corrupt("gaps"))?,
            tag as u8,
            &mut gaps,
        )?;
        let mut p = prev;
        for (dst, &g) in docs.iter_mut().zip(&gaps) {
            let d = step_doc(p, g, dc)?;
            (*dst, p) = (d, Some(d));
        }
    }
    if let Some(t) = tfs {
        let bw = *src.get(*pos).ok_or(SidxError::Corrupt("tf_bw"))?;
        *pos += 1;
        *pos += unpack_128(src.get(*pos..).ok_or(SidxError::Corrupt("tf"))?, bw, t)?;
        for v in t.iter_mut() {
            *v = v.checked_add(1).ok_or(SidxError::Corrupt("tf"))?;
        }
    }
    Ok(docs[127])
}

fn probe_bitset(
    p: &[u8],
    bstart: usize,
    words: usize,
    cands: &[u32],
    out: &mut Vec<(u32, u32)>,
) -> Result<usize, SidxError> {
    ok!((2..=16).contains(&words), "bs words");
    let d0 = le_u32(p, bstart + 1)?;
    let end = bstart + 5 + words * 8;
    let ch = p
        .get(bstart + 5..end)
        .ok_or(SidxError::Corrupt("bs"))?
        .as_chunks::<8>()
        .0;
    for &d in cands {
        if let Some(o) = d.checked_sub(d0)
            && o < (words as u32) * 64
            && ((u64::from_le_bytes(ch[(o >> 6) as usize]) >> (o & 63)) & 1) != 0
        {
            out.push((d, 1));
        }
    }
    Ok(end)
}

fn decode_postings(
    p: &[u8],
    rel_off: usize,
    df: u32,
    dc: u32,
    has_tf: bool,
    flt: Option<&[u32]>,
) -> Result<Vec<(u32, u32)>, SidxError> {
    let dfu = df as usize;
    ok!(dfu <= dc as usize, "df > dc");
    if flt.is_some_and(<[u32]>::is_empty) {
        return Ok(Vec::new());
    }
    let full = dfu / 128;
    let base = cadd(rel_off, cmul(full, 8)?)?;
    ok!(base <= p.len(), "skip eof");
    let mut out = Vec::new();
    if flt.is_none() {
        try_res(&mut out, dfu)?;
    }
    let (mut pos, mut prev, mut ci, mut docs, mut tfs) =
        (base, None, 0usize, [0u32; 128], [1u32; 128]);

    for b in 0..full {
        let (slast, soff) = (
            le_u32(p, rel_off + b * 8)?,
            le_u32(p, rel_off + b * 8 + 4)? as usize,
        );
        let bstart = cadd(base, soff)?;
        if let Some(cands) = flt {
            if ci < cands.len() && cands[ci] <= slast {
                let end = ci + cands[ci..].partition_point(|&d| d <= slast);
                let tag = *p.get(bstart).ok_or(SidxError::Corrupt("tag"))? as i8;
                if !has_tf && tag < 0 {
                    pos = probe_bitset(
                        p,
                        bstart,
                        (-i32::from(tag)) as usize,
                        &cands[ci..end],
                        &mut out,
                    )?;
                } else {
                    pos = bstart;
                    ok!(
                        decode_block(p, &mut pos, prev, dc, &mut docs, None)? == slast,
                        "skip last"
                    );
                    out.extend(
                        intersect_sorted(&cands[ci..end], &docs)
                            .into_iter()
                            .map(|d| (d, 1)),
                    );
                }
                ci = end;
            } else if b + 1 == full && ci < cands.len() {
                pos = bstart;
                let _ = decode_block(p, &mut pos, prev, dc, &mut docs, None)?;
            }
            prev = Some(slast);
        } else {
            ok!(bstart == pos, "skip off");
            let last = decode_block(p, &mut pos, prev, dc, &mut docs, has_tf.then_some(&mut tfs))?;
            ok!(last == slast, "skip last");
            for i in 0..128 {
                out.push((docs[i], if has_tf { tfs[i] } else { 1 }));
            }
            prev = Some(last);
        }
    }
    if flt.is_none_or(|c| ci < c.len()) {
        for _ in 0..(dfu % 128) {
            let g = uleb_u32(p, &mut pos)?;
            let tf = if has_tf {
                uleb_u32(p, &mut pos)?
                    .checked_add(1)
                    .ok_or(SidxError::Corrupt("tf"))?
            } else {
                1
            };
            let d = step_doc(prev, g, dc)?;
            if let Some(cands) = flt {
                while ci < cands.len() && cands[ci] < d {
                    ci += 1;
                }
                if ci < cands.len() && cands[ci] == d {
                    out.push((d, 1));
                    ci += 1;
                }
            } else {
                out.push((d, tf));
            }
            prev = Some(d);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Monotone Trigram Query Planner (LIKE / ILIKE / contains / Russ Cox Regex)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrigramQuery {
    All,
    None,
    Tri(u32),
    And(Vec<Self>),
    Or(Vec<Self>),
}
impl TrigramQuery {
    #[must_use]
    pub fn and(items: Vec<Self>) -> Self {
        combine_q(items, true)
    }
    #[must_use]
    pub fn or(items: Vec<Self>) -> Self {
        combine_q(items, false)
    }
    #[must_use]
    pub fn from_contains(lit: &str) -> Self {
        q_bytes(lit.as_bytes())
    }
    #[must_use]
    pub fn from_like(pat: &str) -> Self {
        Self::from_like_mode(pat, None, false)
    }
    #[must_use]
    pub fn from_like_mode(pat: &str, escape: Option<char>, ci: bool) -> Self {
        let (mut parts, mut run, mut chars) = (Vec::new(), Vec::new(), pat.chars());
        while let Some(ch) = chars.next() {
            let lit = if escape == Some(ch) {
                chars.next()
            } else {
                (!matches!(ch, '%' | '_')).then_some(ch)
            };
            match lit {
                Some(c) if !ci || c.is_ascii() => {
                    run.extend_from_slice(c.encode_utf8(&mut [0u8; 4]).as_bytes())
                }
                _ => {
                    if run.len() >= 3 {
                        parts.push(q_bytes(&run));
                    }
                    run.clear();
                }
            }
        }
        if run.len() >= 3 {
            parts.push(q_bytes(&run));
        }
        Self::and(parts)
    }
    #[must_use]
    pub fn from_regex(pat: &str) -> Self {
        Self::from_regex_mode(pat, false)
    }
    #[must_use]
    pub fn from_regex_mode(pat: &str, ci: bool) -> Self {
        let mut p = ReParser {
            ch: pat.chars().collect(),
            pos: 0,
            ci,
            dep: 0,
        };
        match p.alt() {
            Some(i) if p.pos == p.ch.len() => i.q,
            _ => Self::All,
        }
    }
}

fn combine_q(items: Vec<TrigramQuery>, and: bool) -> TrigramQuery {
    let mut flat = Vec::new();
    for it in items {
        match (and, it) {
            (true, TrigramQuery::None) => return TrigramQuery::None,
            (false, TrigramQuery::All) => return TrigramQuery::All,
            (true, TrigramQuery::All) | (false, TrigramQuery::None) => {}
            (true, TrigramQuery::And(s)) | (false, TrigramQuery::Or(s)) => flat.extend(s),
            (_, o) => flat.push(o),
        }
    }
    let mut i = 0;
    while i < flat.len() {
        if flat[..i].contains(&flat[i]) {
            flat.remove(i);
        } else {
            i += 1;
        }
    }
    match flat.len() {
        0 => {
            if and {
                TrigramQuery::All
            } else {
                TrigramQuery::None
            }
        }
        1 => flat.pop().unwrap(),
        _ => {
            if and {
                TrigramQuery::And(flat)
            } else {
                TrigramQuery::Or(flat)
            }
        }
    }
}
fn q_bytes(b: &[u8]) -> TrigramQuery {
    let mut tris = Vec::new();
    collect_trigrams(b, &mut tris);
    TrigramQuery::and(tris.into_iter().map(TrigramQuery::Tri).collect())
}

const RE_MAX: usize = 32;
fn norm(mut s: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
    s.sort();
    s.dedup();
    s
}
fn cross(a: &[Vec<u8>], b: &[Vec<u8>]) -> Vec<Vec<u8>> {
    norm(
        a.iter()
            .flat_map(|x| b.iter().map(move |y| [x.as_slice(), y.as_slice()].concat()))
            .collect(),
    )
}
fn cap_affix(mut s: Vec<Vec<u8>>, pfx: bool) -> Vec<Vec<u8>> {
    s = norm(s);
    if s.len() <= RE_MAX {
        return s;
    }
    for lim in [2usize, 1] {
        for v in &mut s {
            if v.len() > lim {
                if pfx {
                    v.truncate(lim);
                } else {
                    v.drain(..v.len() - lim);
                }
            }
        }
        s = norm(s);
        if s.len() <= RE_MAX {
            return s;
        }
    }
    vec![Vec::new()]
}

#[derive(Clone)]
enum ReSet {
    Exact(Vec<Vec<u8>>),
    Split(Vec<Vec<u8>>, Vec<Vec<u8>>),
}
impl ReSet {
    fn pfx(&self) -> &[Vec<u8>] {
        match self {
            Self::Exact(s) | Self::Split(s, _) => s,
        }
    }
    fn sfx(&self) -> &[Vec<u8>] {
        match self {
            Self::Exact(s) | Self::Split(_, s) => s,
        }
    }
    fn exact(&self) -> Option<&[Vec<u8>]> {
        match self {
            Self::Exact(s) => Some(s),
            Self::Split(..) => None,
        }
    }
    fn into_split(self) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
        match self {
            Self::Exact(s) => (s.clone(), s),
            Self::Split(p, s) => (p, s),
        }
    }
}

#[derive(Clone)]
struct ReInfo {
    set: ReSet,
    q: TrigramQuery,
}
impl ReInfo {
    fn empty() -> Self {
        Self {
            set: ReSet::Exact(vec![Vec::new()]),
            q: TrigramQuery::All,
        }
    }
    fn any() -> Self {
        Self {
            set: ReSet::Split(vec![Vec::new()], vec![Vec::new()]),
            q: TrigramQuery::All,
        }
    }
    fn exact(s: Vec<Vec<u8>>) -> Self {
        let s = norm(s);
        if s.is_empty() || s.len() > RE_MAX {
            return Self::any();
        }
        let q = TrigramQuery::or(s.iter().map(|v| q_bytes(v)).collect());
        Self {
            set: ReSet::Exact(s),
            q,
        }
    }
    fn concat(a: Self, b: Self) -> Self {
        if let (Some(ea), Some(eb)) = (a.set.exact(), b.set.exact())
            && ea.len().saturating_mul(eb.len()) <= RE_MAX
        {
            return Self::exact(cross(ea, eb));
        }
        let cq = if a.set.sfx().len().saturating_mul(b.set.pfx().len()) <= RE_MAX {
            TrigramQuery::or(
                cross(a.set.sfx(), b.set.pfx())
                    .iter()
                    .map(|v| q_bytes(v))
                    .collect(),
            )
        } else {
            TrigramQuery::All
        };
        let pfx = a
            .set
            .exact()
            .filter(|e| e.len().saturating_mul(b.set.pfx().len()) <= RE_MAX)
            .map_or_else(
                || a.set.pfx().to_vec(),
                |e| cap_affix(cross(e, b.set.pfx()), true),
            );
        let sfx = b
            .set
            .exact()
            .filter(|e| a.set.sfx().len().saturating_mul(e.len()) <= RE_MAX)
            .map_or_else(
                || b.set.sfx().to_vec(),
                |e| cap_affix(cross(a.set.sfx(), e), false),
            );
        Self {
            set: ReSet::Split(pfx, sfx),
            q: TrigramQuery::and(vec![a.q, b.q, cq]),
        }
    }
    fn alt(a: Self, b: Self) -> Self {
        let q = TrigramQuery::or(vec![a.q, b.q]);
        if let (ReSet::Exact(ea), ReSet::Exact(eb)) = (&a.set, &b.set)
            && ea.len() + eb.len() <= RE_MAX
        {
            let mut merged = ea.clone();
            merged.extend_from_slice(eb);
            let u = norm(merged);
            if u.len() <= RE_MAX {
                return Self {
                    set: ReSet::Exact(u),
                    q,
                };
            }
        }
        let ((mut p, mut s), (bp, bs)) = (a.set.into_split(), b.set.into_split());
        p.extend(bp);
        s.extend(bs);
        Self {
            set: ReSet::Split(cap_affix(p, true), cap_affix(s, false)),
            q,
        }
    }
}

struct ReParser {
    ch: Vec<char>,
    pos: usize,
    ci: bool,
    dep: usize,
}
impl ReParser {
    fn peek(&self) -> Option<char> {
        self.ch.get(self.pos).copied()
    }
    fn next(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }
    fn alt(&mut self) -> Option<ReInfo> {
        let mut lhs = self.concat()?;
        while self.peek() == Some('|') {
            self.pos += 1;
            lhs = ReInfo::alt(lhs, self.concat()?);
        }
        Some(lhs)
    }
    fn concat(&mut self) -> Option<ReInfo> {
        let mut acc: Option<ReInfo> = None;
        while let Some(c) = self.peek()
            && !matches!(c, ')' | '|')
        {
            let it = self.quant()?;
            acc = Some(acc.map_or(it.clone(), |p| ReInfo::concat(p, it)));
        }
        Some(acc.unwrap_or_else(ReInfo::empty))
    }
    fn quant(&mut self) -> Option<ReInfo> {
        let mut a = self.atom()?;
        while let Some(q) = self.peek() {
            match q {
                '?' | '*' | '+' => {
                    self.pos += 1;
                    self.pos += usize::from(self.peek() == Some('?'));
                    a = match q {
                        '?' => ReInfo::alt(ReInfo::empty(), a),
                        '*' => ReInfo::any(),
                        _ => {
                            let (p, s) = a.set.into_split();
                            ReInfo {
                                set: ReSet::Split(p, s),
                                q: a.q,
                            }
                        }
                    };
                }
                '{' => {
                    let sv = self.pos;
                    if let Some((lo, hi)) = self.brace() {
                        self.pos += usize::from(self.peek() == Some('?'));
                        a = if lo == 0 {
                            if hi == Some(0) {
                                ReInfo::empty()
                            } else {
                                ReInfo::any()
                            }
                        } else {
                            let mut acc = a.clone();
                            for _ in 1..lo.min(4) {
                                acc = ReInfo::concat(acc, a.clone());
                            }
                            if hi == Some(lo) && lo <= 4 {
                                acc
                            } else {
                                ReInfo {
                                    set: ReSet::Split(acc.set.pfx().to_vec(), a.set.sfx().to_vec()),
                                    q: acc.q,
                                }
                            }
                        };
                    } else {
                        self.pos = sv;
                        break;
                    }
                }
                _ => break,
            }
        }
        Some(a)
    }
    fn brace(&mut self) -> Option<(usize, Option<usize>)> {
        let num = |s: &mut Self| -> Option<usize> {
            let (st, mut v) = (s.pos, 0usize);
            while let Some(d) = s.peek().and_then(|c| c.to_digit(10)) {
                (v, s.pos) = (v.saturating_mul(10).saturating_add(d as usize), s.pos + 1);
            }
            (s.pos > st).then_some(v)
        };
        self.pos += 1;
        let lo = num(self)?;
        let hi = match self.peek()? {
            '}' => {
                self.pos += 1;
                Some(lo)
            }
            ',' => {
                self.pos += 1;
                if self.peek() == Some('}') {
                    self.pos += 1;
                    None
                } else {
                    let h = num(self)?;
                    if self.next()? != '}' || h < lo {
                        return None;
                    }
                    Some(h)
                }
            }
            _ => return None,
        };
        Some((lo, hi))
    }
    fn ch_info(&self, c: char) -> ReInfo {
        if self.ci && !c.is_ascii() {
            ReInfo::any()
        } else {
            ReInfo::exact(vec![c.encode_utf8(&mut [0u8; 4]).as_bytes().to_vec()])
        }
    }
    fn atom(&mut self) -> Option<ReInfo> {
        let esc = |c: char| match c {
            'n' => Some('\n'),
            'r' => Some('\r'),
            't' => Some('\t'),
            '.' | '\\' | '+' | '*' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '^' | '$'
            | '/' | '-' => Some(c),
            _ => None,
        };
        match self.next()? {
            '.' => Some(ReInfo::any()),
            '^' | '$' => Some(ReInfo::empty()),
            '\\' => match self.next()? {
                'A' | 'z' | 'Z' | 'b' | 'B' => Some(ReInfo::empty()),
                e @ ('d' | 'D' | 'w' | 'W' | 's' | 'S' | 'p' | 'P') => {
                    if matches!(e, 'p' | 'P') && self.peek() == Some('{') {
                        while self.next().is_some_and(|c| c != '}') {}
                    }
                    Some(ReInfo::any())
                }
                '0'..='9' => None,
                c => Some(esc(c).map_or_else(ReInfo::any, |l| self.ch_info(l))),
            },
            '(' => {
                if self.dep >= RE_MAX {
                    return None;
                }
                self.dep += 1;
                let (saved, mut scoped) = (self.ci, false);
                if self.peek() == Some('?') {
                    self.pos += 1;
                    match self.peek()? {
                        ':' => self.pos += 1,
                        'i' | 'm' | 's' | 'u' | 'U' | 'R' | '-' | 'x' => {
                            let (mut neg, mut nci) = (false, self.ci);
                            loop {
                                match self.next()? {
                                    '-' => neg = true,
                                    'i' => nci = !neg,
                                    'x' if !neg => return None,
                                    'm' | 's' | 'u' | 'U' | 'R' | 'x' => {}
                                    ')' => {
                                        (self.ci, self.dep) = (nci, self.dep - 1);
                                        return Some(ReInfo::empty());
                                    }
                                    ':' => {
                                        (self.ci, scoped) = (nci, true);
                                        break;
                                    }
                                    _ => return None,
                                }
                            }
                        }
                        _ => return None,
                    }
                }
                let inner = self.alt()?;
                if self.next() != Some(')') {
                    return None;
                }
                if scoped {
                    self.ci = saved;
                }
                self.dep -= 1;
                Some(inner)
            }
            '[' => {
                let neg = self.peek() == Some('^');
                self.pos += usize::from(neg);
                let (mut it, mut unk, mut first) = (Vec::new(), neg, true);
                let push = |v: &mut Vec<Vec<u8>>, c: char, ci: bool, u: &mut bool| {
                    if *u || (ci && !c.is_ascii()) || v.len() >= RE_MAX {
                        *u = true;
                    } else {
                        v.push(c.encode_utf8(&mut [0u8; 4]).as_bytes().to_vec());
                    }
                };
                while let Some(c) = self.next() {
                    if c == ']' && !first {
                        return Some(if unk || it.is_empty() || it.len() > RE_MAX {
                            ReInfo::any()
                        } else {
                            ReInfo::exact(it)
                        });
                    }
                    first = false;
                    if c == '\\' {
                        match esc(self.next()?) {
                            Some(l) => push(&mut it, l, self.ci, &mut unk),
                            None => unk = true,
                        }
                    } else if self.peek() == Some('-')
                        && self.ch.get(self.pos + 1).is_some_and(|&n| n != ']')
                    {
                        self.pos += 1;
                        let hi = self.next()?;
                        if hi == '\\' {
                            let _ = self.next()?;
                            unk = true;
                        } else if !unk
                            && c.is_ascii()
                            && hi.is_ascii()
                            && c <= hi
                            && it.len() + ((hi as usize) - (c as usize) + 1) <= RE_MAX
                        {
                            it.extend(((c as u8)..=(hi as u8)).map(|b| vec![b]));
                        } else {
                            unk = true;
                        }
                    } else {
                        push(&mut it, c, self.ci, &mut unk);
                    }
                }
                None
            }
            c => Some(self.ch_info(c)),
        }
    }
}

// ---------------------------------------------------------------------------
// BM25F Multi-Segment Scoring & In-Memory Delta (`MemSearchDelta`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct SearchOptions {
    pub limit: Option<usize>,
    pub k1: f64,
    pub b: f64,
    pub field_weights: Vec<f64>,
    pub require_all_terms: bool,
}
impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            limit: None,
            k1: 1.2,
            b: 0.75,
            field_weights: Vec::new(),
            require_all_terms: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Bm25fDocInput<K> {
    pub key: K,
    pub field_lens: Vec<f64>,
    pub term_field_tfs: Vec<(usize, usize, u32)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScoredDoc<K> {
    pub key: K,
    pub score: f64,
}

#[must_use]
pub fn bm25f_merge_hits<K: Ord>(
    total_docs: u64,
    term_dfs: &[u64],
    avg_field_lens: &[f64],
    candidates: impl IntoIterator<Item = Bm25fDocInput<K>>,
    opts: &SearchOptions,
) -> Vec<ScoredDoc<K>> {
    if total_docs == 0 || term_dfs.is_empty() {
        return Vec::new();
    }
    let (n, k1, b) = (total_docs as f64, opts.k1.max(0.0), opts.b.clamp(0.0, 1.0));
    let idfs: Vec<f64> = term_dfs
        .iter()
        .map(|&df| libm::log(1.0 + ((n - df as f64 + 0.5) / (df as f64 + 0.5)).max(0.0)))
        .collect();
    let (mut eff, mut hits) = (vec![0.0f64; term_dfs.len()], Vec::new());
    for doc in candidates {
        eff.fill(0.0);
        for &(ti, fi, tf) in &doc.term_field_tfs {
            if ti >= eff.len() || tf == 0 {
                continue;
            }
            let w = opts.field_weights.get(fi).copied().unwrap_or(1.0).max(0.0);
            let dl = doc.field_lens.get(fi).copied().unwrap_or(0.0).max(0.0);
            let avg = avg_field_lens.get(fi).copied().unwrap_or(0.0);
            let ratio = if avg > 0.0 { dl / avg } else { 1.0 };
            eff[ti] += w * f64::from(tf) / ((1.0 - b) + b * ratio).max(1e-9);
        }
        if opts.require_all_terms && eff.iter().any(|&v| v <= 0.0) {
            continue;
        }
        let score: f64 = idfs
            .iter()
            .zip(&eff)
            .filter(|&(_, &t)| t > 0.0)
            .map(|(&i, &t)| i * t / (k1 + t))
            .sum();
        if score > 0.0 {
            hits.push(ScoredDoc {
                key: doc.key,
                score,
            });
        }
    }
    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.key.cmp(&b.key)));
    if let Some(lim) = opts.limit {
        hits.truncate(lim);
    }
    hits
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemCorpusStats {
    pub doc_count: u64,
    pub field_len_sums: Vec<u64>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemTrigramResult {
    All,
    Keys(BTreeSet<Vec<u8>>),
}
#[derive(Debug, Clone)]
struct MemDocEntry {
    field_lens: Vec<u32>,
    terms: Vec<String>,
    trigrams: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct MemSearchDelta {
    field_names: Vec<String>,
    docs: BTreeMap<Vec<u8>, MemDocEntry>,
    term_postings: MemTermPostings,
    trigram_postings: BTreeMap<u32, BTreeSet<Vec<u8>>>,
    field_len_sums: Vec<u64>,
}

impl MemSearchDelta {
    #[must_use]
    pub fn new(field_names: Vec<String>) -> Self {
        let fc = field_names.len();
        Self {
            field_names,
            docs: BTreeMap::new(),
            term_postings: BTreeMap::new(),
            trigram_postings: BTreeMap::new(),
            field_len_sums: vec![0u64; fc],
        }
    }
    #[must_use]
    pub fn doc_count(&self) -> u64 {
        self.docs.len() as u64
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }
    #[must_use]
    pub fn contains_doc(&self, k: &[u8]) -> bool {
        self.docs.contains_key(k)
    }
    #[must_use]
    pub fn field_names(&self) -> &[String] {
        &self.field_names
    }
    #[must_use]
    pub fn term_df(&self, tok: &str) -> u64 {
        self.term_postings.get(tok).map_or(0, |m| m.len() as u64)
    }
    #[must_use]
    pub fn corpus_stats(&self) -> MemCorpusStats {
        MemCorpusStats {
            doc_count: self.doc_count(),
            field_len_sums: self.field_len_sums.clone(),
        }
    }

    pub fn upsert_doc(&mut self, doc_key: Vec<u8>, field_texts: &[&str]) {
        self.remove_doc(&doc_key);
        let fc = self.field_names.len();
        let (mut flens, mut terms, mut tris, mut tbuf, mut tfm) = (
            vec![0u32; fc],
            Vec::new(),
            Vec::new(),
            Vec::new(),
            BTreeMap::<String, u32>::new(),
        );
        for (fi, &text) in field_texts.iter().take(fc).enumerate() {
            tbuf.clear();
            tokenize_utf8(text, &mut tbuf);
            let dl = u32::try_from(tbuf.len()).unwrap_or(u32::MAX);
            flens[fi] = dl;
            self.field_len_sums[fi] = self.field_len_sums[fi].saturating_add(u64::from(dl));
            tfm.clear();
            for tok in tbuf.drain(..) {
                *tfm.entry(tok).or_insert(0) += 1;
            }
            for (tok, &tf) in &tfm {
                terms.push(tok.clone());
                self.term_postings
                    .entry(tok.clone())
                    .or_default()
                    .entry(doc_key.clone())
                    .or_default()
                    .push((fi, tf));
            }
            collect_trigrams(text.as_bytes(), &mut tris);
        }
        terms.sort();
        terms.dedup();
        tris.sort_unstable();
        tris.dedup();
        for &tri in &tris {
            self.trigram_postings
                .entry(tri)
                .or_default()
                .insert(doc_key.clone());
        }
        self.docs.insert(
            doc_key,
            MemDocEntry {
                field_lens: flens,
                terms,
                trigrams: tris,
            },
        );
    }

    pub fn remove_doc(&mut self, doc_key: &[u8]) -> bool {
        let Some(old) = self.docs.remove(doc_key) else {
            return false;
        };
        for (fi, &dl) in old.field_lens.iter().enumerate() {
            self.field_len_sums[fi] = self.field_len_sums[fi].saturating_sub(u64::from(dl));
        }
        for tok in old.terms {
            if let Some(p) = self.term_postings.get_mut(&tok) {
                p.remove(doc_key);
                if p.is_empty() {
                    self.term_postings.remove(&tok);
                }
            }
        }
        for tri in old.trigrams {
            if let Some(s) = self.trigram_postings.get_mut(&tri) {
                s.remove(doc_key);
                if s.is_empty() {
                    self.trigram_postings.remove(&tri);
                }
            }
        }
        true
    }

    pub fn clear(&mut self) {
        self.docs.clear();
        self.term_postings.clear();
        self.trigram_postings.clear();
        self.field_len_sums.fill(0);
    }

    #[must_use]
    pub fn eval_trigram(&self, query: &TrigramQuery) -> MemTrigramResult {
        match query {
            TrigramQuery::All => MemTrigramResult::All,
            TrigramQuery::None => MemTrigramResult::Keys(BTreeSet::new()),
            TrigramQuery::Tri(t) => {
                MemTrigramResult::Keys(self.trigram_postings.get(t).cloned().unwrap_or_default())
            }
            TrigramQuery::And(children) => {
                let mut acc = MemTrigramResult::All;
                for ch in children {
                    acc = match (acc, self.eval_trigram(ch)) {
                        (MemTrigramResult::All, s) | (s, MemTrigramResult::All) => s,
                        (MemTrigramResult::Keys(a), MemTrigramResult::Keys(b)) => {
                            MemTrigramResult::Keys(a.intersection(&b).cloned().collect())
                        }
                    };
                    if matches!(&acc, MemTrigramResult::Keys(k) if k.is_empty()) {
                        return acc;
                    }
                }
                acc
            }
            TrigramQuery::Or(children) => {
                let mut acc = BTreeSet::new();
                for ch in children {
                    match self.eval_trigram(ch) {
                        MemTrigramResult::All => return MemTrigramResult::All,
                        MemTrigramResult::Keys(k) => acc.extend(k),
                    }
                }
                MemTrigramResult::Keys(acc)
            }
        }
    }

    #[must_use]
    pub fn eval_terms(&self, tokens: &[String], require_all: bool) -> Vec<Bm25fDocInput<Vec<u8>>> {
        if tokens.is_empty() || self.docs.is_empty() {
            return Vec::new();
        }
        let mut by_doc: DocTermAccum<&[u8]> = BTreeMap::new();
        for (ti, tok) in tokens.iter().enumerate() {
            let Some(post) = self.term_postings.get(tok) else {
                if require_all {
                    return Vec::new();
                }
                continue;
            };
            for (k, field_tfs) in post {
                let r = by_doc.entry(k.as_slice()).or_default();
                if ti < 64 {
                    r.0 |= 1u64 << ti;
                }
                for &(fi, tf) in field_tfs {
                    r.1.push((ti, fi, tf));
                }
            }
        }
        by_doc
            .into_iter()
            .filter_map(|(k, (mask, tfs))| {
                if require_all && !all_hit(tokens.len(), mask, &tfs) {
                    return None;
                }
                let e = self.docs.get(k)?;
                Some(Bm25fDocInput {
                    key: k.to_vec(),
                    field_lens: e.field_lens.iter().map(|&l| f64::from(l)).collect(),
                    term_field_tfs: tfs,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::{OwnedReadAt, StoreVfs};
    use crate::ops::store::test_vfs::MemStoreVfs;
    use alloc::format;

    fn open_bytes(
        bytes: Vec<u8>,
        seg_id: Option<u64>,
        sty_id: Option<u64>,
    ) -> Result<SidxReader, SidxError> {
        let ra: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(bytes.into()));
        SidxReader::open(ra, seg_id, sty_id)
    }

    #[test]
    fn roundtrip_empty_and_single_doc_and_all_block_boundaries() {
        for n in [0usize, 1, 127, 128, 129, 512] {
            let docs: Vec<Vec<String>> = (0..n)
                .map(|i| {
                    let mut s = format!("commonword doc{i:04}");
                    if i % 3 == 0 {
                        s.push_str(" alphabeta");
                    }
                    if i % 17 == 0 {
                        s.push_str(" raretoken");
                    }
                    vec![s]
                })
                .collect();
            let spec = SidxBuildSpec::standard(10, 20, 1, 100, 7, vec![String::from("body")]);
            let vfs = MemStoreVfs::new();
            let f = vfs.create_file("SRCH-000000000000000a.sidx").unwrap();
            let written = SidxWriter::write(&spec, &docs, f.as_ref()).unwrap();
            let ro = vfs.open_read_only("SRCH-000000000000000a.sidx").unwrap();
            assert_eq!(ro.len(), written);
            let reader = SidxReader::open(Arc::from(ro), Some(10), Some(20)).unwrap();
            reader.verify().unwrap();
            assert_eq!(reader.header().doc_count, n as u32);
            assert_eq!(reader.field_count().unwrap(), 1);
            if n > 0 {
                assert!(reader.doc_len(0, 0).unwrap() >= 2.0);
                assert_eq!(
                    reader
                        .eval_fulltext_and("COMMONWORD", &["body"])
                        .unwrap()
                        .len(),
                    n
                );
                let exp_rare: Vec<u32> = (0..n as u32).filter(|d| d % 17 == 0).collect();
                assert_eq!(
                    reader.eval_fulltext_and("raretoken", &["body"]).unwrap(),
                    exp_rare
                );
                let exp_and: Vec<u32> = (0..n as u32)
                    .filter(|d| d % 3 == 0 && d % 17 == 0)
                    .collect();
                assert_eq!(
                    reader
                        .eval_fulltext_and("ALPHABETA raretoken", &["body"])
                        .unwrap(),
                    exp_and
                );
                assert!(
                    reader
                        .eval_fulltext_and("neverpresentxyz", &["body"])
                        .unwrap()
                        .is_empty()
                );
                assert_eq!(
                    reader
                        .eval_trigram(&TrigramQuery::from_contains("raretoken"))
                        .unwrap()
                        .into_vec(),
                    exp_rare
                );
            }
        }
    }

    #[test]
    fn dense_bitset_blocks_and_high_freq_elision_over_2000_docs() {
        let n = 2000usize;
        let is_dense = |i: usize| (i % 104) < 64;
        let docs: Vec<[String; 1]> = (0..n)
            .map(|i| {
                let mut s = String::new();
                if i % 10 != 0 {
                    s.push_str("ubiquitous ");
                }
                if is_dense(i) {
                    s.push_str("denseblk ");
                }
                if i % 15 == 0 {
                    s.push_str("sparseblk ");
                }
                [s]
            })
            .collect();
        let spec = SidxBuildSpec::standard(42, 99, 5, 50, 3, vec![String::from("txt")]);
        let bytes = SidxWriter::write_to_vec(&spec, &docs).unwrap();
        let reader = open_bytes(bytes, Some(42), Some(99)).unwrap();
        reader.verify().unwrap();

        assert!(matches!(
            reader
                .eval_trigram(&TrigramQuery::from_contains("ubiquitous"))
                .unwrap(),
            CandidateDocs::All(2000)
        ));
        let both_q = TrigramQuery::and(vec![
            TrigramQuery::from_contains("denseblk"),
            TrigramQuery::from_contains("sparseblk"),
        ]);
        let exp_both: Vec<u32> = (0..n as u32)
            .filter(|&d| is_dense(d as usize) && d % 15 == 0)
            .collect();
        assert_eq!(reader.eval_trigram(&both_q).unwrap().into_vec(), exp_both);

        let dense_post = reader.read_term_postings(b"denseblk").unwrap();
        assert_eq!(dense_post.len(), (0..n).filter(|&i| is_dense(i)).count());
        let entry = reader.lookup_term(b"denseblk").unwrap().unwrap();
        let postings = reader.load(2, reader.trailer.postings, "postings").unwrap();
        let full_blocks = entry.doc_freq as usize / POSTINGS_BLOCK_DOCS;
        let first_blk_tag = postings[entry.postings_rel_off as usize + full_blocks * 8] as i8;
        assert!(
            first_blk_tag < 0,
            "expected dense bitset block tag < 0, got {first_blk_tag}"
        );
    }

    #[test]
    fn multi_col_bm25f_field_weights_and_tie_break() {
        let docs = [
            ["rust database engine", "general overview of storage"],
            ["storage overview", "rust rust rust database notes"],
            ["rust database engine", "general overview of storage"],
        ];
        let spec = SidxBuildSpec::standard(
            1,
            2,
            1,
            3,
            1,
            vec![String::from("title"), String::from("body")],
        );
        let bytes = SidxWriter::write_to_vec(&spec, &docs).unwrap();
        let reader = open_bytes(bytes, Some(1), Some(2)).unwrap();
        reader.verify().unwrap();
        assert_eq!(reader.field_count().unwrap(), 2);

        let tokens = vec![String::from("rust"), String::from("database")];
        let (dfs, cands) = reader
            .collect_bm25f_candidates(&tokens, &["title", "body"], true)
            .unwrap();
        assert_eq!(dfs, vec![3, 3]);
        let avg_lens: Vec<f64> = reader
            .avg_dl_x16()
            .unwrap()
            .into_iter()
            .map(|v| f64::from(v) / 16.0)
            .collect();
        let opts = SearchOptions {
            field_weights: vec![5.0, 1.0],
            require_all_terms: true,
            ..SearchOptions::default()
        };
        let hits = bm25f_merge_hits(3, &dfs, &avg_lens, cands, &opts);
        assert_eq!(hits.len(), 3);
        assert_eq!((hits[0].key, hits[1].key, hits[2].key), (0, 2, 1));
        assert!((hits[0].score - hits[1].score).abs() < 1e-12);
        assert!(hits[0].score > hits[2].score);
    }

    #[test]
    fn bit_rot_across_every_section_rejected_without_panic() {
        let docs: Vec<[String; 1]> = (0..160)
            .map(|i| [format!("alpha{i} bravo charlie delta{}", i % 7)])
            .collect();
        let spec = SidxBuildSpec::standard(77, 88, 1, 10, 5, vec![String::from("c")]);
        let clean = SidxWriter::write_to_vec(&spec, &docs).unwrap();
        let trl = open_bytes(clean.clone(), Some(77), Some(88))
            .unwrap()
            .trailer();

        assert!(matches!(
            open_bytes(clean.clone(), Some(78), Some(88)),
            Err(SidxError::Corrupt(_))
        ));
        assert!(matches!(
            open_bytes(clean.clone(), Some(77), Some(89)),
            Err(SidxError::Corrupt(_))
        ));

        let mut offsets = vec![0usize, 10, 59, 63, clean.len() - 1, clean.len() - 10];
        for span in [trl.sbbf, trl.term_dict, trl.trigram_dict, trl.postings] {
            if !span.is_empty() {
                let (s, l) = (span.offset() as usize, span.byte_len as usize);
                offsets.extend([s, s + l / 2, s + l - 1]);
            }
        }
        for off in offsets {
            let mut corrupted = clean.clone();
            corrupted[off] ^= 0x01;
            match open_bytes(corrupted, Some(77), Some(88)) {
                Err(SidxError::Corrupt(_) | SidxError::ChecksumMismatch(_)) => {}
                Ok(r) => assert!(
                    matches!(
                        r.verify(),
                        Err(SidxError::Corrupt(_) | SidxError::ChecksumMismatch(_))
                    ),
                    "bit flip at {off} escaped verify()"
                ),
                Err(other) => panic!("unexpected err at {off}: {other:?}"),
            }
        }
        for trunc in [0usize, 1, 63, 64, 127, clean.len() - 1] {
            assert!(open_bytes(clean[..trunc].to_vec(), None, None).is_err());
        }
    }

    #[test]
    fn trigram_query_zero_false_negatives_like_contains_and_regex() {
        let corpus = [
            "Hello World 2026",
            "ERROR: timeout after 30s",
            "WARN: retry attempt 4",
            "foobar bazqux",
            "barbaz 123",
            "Über Café naïve",
            "ÜBER CAFÉ NAÏVE",
            "a_b%c literal",
            "acde bcde ccde",
            "",
        ];
        let mut delta = MemSearchDelta::new(vec![String::from("c")]);
        for (i, &s) in corpus.iter().enumerate() {
            delta.upsert_doc(vec![i as u8], &[s]);
        }
        let eval_keys = |q: &TrigramQuery| -> BTreeSet<usize> {
            match delta.eval_trigram(q) {
                MemTrigramResult::All => (0..corpus.len()).collect(),
                MemTrigramResult::Keys(ks) => ks.into_iter().map(|k| k[0] as usize).collect(),
            }
        };

        assert!(eval_keys(&TrigramQuery::from_like("%World%")).contains(&0));
        for (pat, ci) in [
            ("%World%", false),
            ("%world%", true),
            ("%ERROR%30s", false),
            ("%über%", true),
            ("%ÜBER%", true),
            ("%Café%", false),
            ("%a\\_b\\%c%", false),
        ] {
            let esc = pat.contains('\\').then_some('\\');
            let cands = eval_keys(&TrigramQuery::from_like_mode(pat, esc, ci));
            for (i, &doc) in corpus.iter().enumerate() {
                let matched = if ci {
                    doc.to_lowercase()
                        .contains(pat.trim_matches('%').to_lowercase().as_str())
                } else if esc.is_none() && !pat.trim_matches('%').contains('%') {
                    doc.contains(pat.trim_matches('%'))
                } else {
                    false
                };
                if matched {
                    assert!(cands.contains(&i), "LIKE FN: pat={pat} ci={ci} doc={doc}");
                }
            }
        }
        assert!(eval_keys(&TrigramQuery::from_contains("timeout")).contains(&1));
        assert!(!eval_keys(&TrigramQuery::from_contains("timeout")).contains(&0));

        assert_eq!(
            eval_keys(&TrigramQuery::from_regex("(ERROR|WARN):.*(timeout|retry)")),
            BTreeSet::from([1, 2])
        );
        assert_eq!(
            eval_keys(&TrigramQuery::from_regex("[ab]cde")),
            BTreeSet::from([8])
        );
        assert_eq!(
            eval_keys(&TrigramQuery::from_regex("(?i)hello.*world")),
            BTreeSet::from([0])
        );
        assert_eq!(
            eval_keys(&TrigramQuery::from_regex("(foo|bar)baz")),
            BTreeSet::from([3, 4])
        );
        assert_eq!(TrigramQuery::from_regex("a*"), TrigramQuery::All);
        assert_eq!(TrigramQuery::from_regex("foo|a"), TrigramQuery::All);
        assert_eq!(TrigramQuery::from_regex("(?x) foo bar "), TrigramQuery::All);
        assert_eq!(TrigramQuery::from_regex("(?=foo)bar"), TrigramQuery::All);

        #[cfg(feature = "query-core")]
        {
            use regex_automata::nfa::thompson::pikevm::PikeVM;
            for pat in [
                "ERROR|WARN",
                "(?i)über.*naïve",
                "^Hello.*2026$",
                "(foo|bar){1,2}baz",
                "[a-c]cde",
                "a_b%c",
                "\\w+\\s+timeout",
                "baz(qux|123)",
                "(?:retry|attempt)\\s+[0-9]",
            ] {
                let vm = PikeVM::new(pat).unwrap();
                let mut cache = vm.create_cache();
                let cands = eval_keys(&TrigramQuery::from_regex(pat));
                for (i, &doc) in corpus.iter().enumerate() {
                    if vm.is_match(&mut cache, doc) {
                        assert!(cands.contains(&i), "regex FN: pat={pat} doc={doc}");
                    }
                }
            }
        }
    }

    #[test]
    fn mem_search_delta_upsert_overwrite_remove_clear_parity() {
        let mut d = MemSearchDelta::new(vec![String::from("title"), String::from("body")]);
        assert_eq!(
            d.field_names(),
            &[String::from("title"), String::from("body")]
        );
        d.upsert_doc(b"k1".to_vec(), &["rust engine", "fast storage"]);
        d.upsert_doc(b"k2".to_vec(), &["python script", "slow storage"]);
        assert!(d.contains_doc(b"k1"));
        assert_eq!(
            (d.doc_count(), d.term_df("storage"), d.term_df("rust")),
            (2, 2, 1)
        );

        d.upsert_doc(b"k1".to_vec(), &["zig compiler", "fast binary"]);
        assert_eq!(
            (
                d.doc_count(),
                d.term_df("rust"),
                d.term_df("storage"),
                d.term_df("zig")
            ),
            (2, 0, 1, 1)
        );
        assert_eq!(
            d.eval_trigram(&TrigramQuery::from_contains("rust")),
            MemTrigramResult::Keys(BTreeSet::new())
        );
        assert_eq!(
            d.eval_trigram(&TrigramQuery::from_contains("compiler")),
            MemTrigramResult::Keys(BTreeSet::from([b"k1".to_vec()]))
        );

        assert!(d.remove_doc(b"k2"));
        assert!(!d.remove_doc(b"k2"));
        assert!(!d.contains_doc(b"k2"));
        assert_eq!(d.corpus_stats().field_len_sums, vec![2, 2]);
        let hits = d.eval_terms(&[String::from("zig"), String::from("binary")], true);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].key, b"k1");

        d.clear();
        assert!(d.is_empty());
        assert_eq!(
            (d.corpus_stats().field_len_sums, d.term_df("zig")),
            (vec![0, 0], 0)
        );
    }
}
