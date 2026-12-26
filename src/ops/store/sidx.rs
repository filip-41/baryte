//! Immutable `.sidx` full-text / BM25F / byte-trigram search segment (`STYS` v1.0),
//! Russ Cox trigram query planner, BM25F scoring, and in-memory [`MemSearchDelta`].

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
#[cfg(any(feature = "query-core", test))]
use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::host::{ReadAt, SyncLock};
use crate::io::checksum::{compute_masked_crc, verify_masked_crc, xxh64_seed0};
use crate::model::columnar::Sbbf256;
use crate::model::columnar::encoding::{pack32_u32, read_uleb128, unpack32_u32, write_uleb128};

use super::DbError;
use super::wire::{push_le, vec_zeroed};
use DbError::{ChecksumMismatch, CorruptSearch as Corrupt, InvalidArgument, OutOfMemory};

const SIDX_MAGIC: [u8; 4] = *b"STYS";
const SIDX_VERSION: u16 = 1;
const MAX_TOKEN_BYTES: usize = 128;
const MAX_KEY_BYTES: usize = 240;
pub(crate) const MAX_SEARCH_FIELD_NAME_BYTES: usize = MAX_KEY_BYTES - MAX_TOKEN_BYTES;
const HIGH_FREQ_ELIDED_BIT: u32 = 1 << 31;
pub(crate) const MODE_HAS_TERMS: u16 = 1 << 0;
const MODE_HAS_TRIGRAMS: u16 = 1 << 1;
const MODE_HAS_SBBF: u16 = 1 << 3;
const KNOWN_FLAGS: u16 = MODE_HAS_TERMS | MODE_HAS_TRIGRAMS | MODE_HAS_SBBF;

type MemPostMap = BTreeMap<String, BTreeMap<Vec<u8>, Vec<(usize, u32)>>>;
type BlockProbe<'a> = (&'a [u32], &'a mut Vec<(u32, u32)>);
type SidxRes<T> = Result<T, DbError>;

macro_rules! put_le {
    ($b:expr, $p:expr, $($v:expr),+) => {{
        $({ let s = ($v).to_le_bytes(); $b[$p..$p + s.len()].copy_from_slice(&s); $p += s.len(); })+
    }};
}
macro_rules! def_le {
    ($($f:ident => $t:ty : $n:expr),+) => {
        $(fn $f(s: &[u8], o: usize) -> SidxRes<$t> {
            let b = s.get(o..o + $n).ok_or(Corrupt("eof"))?.as_chunks::<$n>().0[0];
            Ok(<$t>::from_le_bytes(b))
        })+
    };
}
def_le!(le_u16 => u16: 2, le_u32 => u32: 4);

fn chk(c: bool, m: &'static str) -> SidxRes<()> {
    c.then_some(()).ok_or(Corrupt(m))
}
fn chk_arg(c: bool, m: &'static str) -> SidxRes<()> {
    c.then_some(()).ok_or(InvalidArgument(m))
}
fn pad_align(buf: &mut Vec<u8>, align: usize) -> SidxRes<()> {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.try_reserve_exact(align - rem)
            .map_err(|_| OutOfMemory)?;
        buf.resize(buf.len() + align - rem, 0);
    }
    Ok(())
}
fn uleb_u32(s: &[u8], p: &mut usize) -> SidxRes<u32> {
    let v = read_uleb128(s, p).map_err(|_| Corrupt("uleb"))?;
    u32::try_from(v).map_err(|_| Corrupt("uleb"))
}
fn step_doc(prev: Option<u32>, g: u32, max: u32) -> SidxRes<u32> {
    let d = prev.map_or(Some(g), |p| p.checked_add(1)?.checked_add(g));
    let d = d.ok_or(Corrupt("ovf"))?;
    chk(d < max, "doc OOB")?;
    Ok(d)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SearchSegmentHeader {
    pub(crate) mode_flags: u16,
    pub(crate) segment_id: u64,
    pub(crate) bound_sty_id: u64,
    pub(crate) min_seq: u64,
    pub(crate) max_seq: u64,
    pub(crate) doc_count: u32,
    pub(crate) index_id: u32,
    pub(crate) term_cnt: u32,
    pub(crate) tri_cnt: u32,
}
impl SearchSegmentHeader {
    #[must_use]
    fn encode(&self) -> [u8; 64] {
        let (mut b, mut p) = ([0u8; 64], 4usize);
        b[0..4].copy_from_slice(&SIDX_MAGIC);
        put_le!(b, p, SIDX_VERSION, self.mode_flags, self.segment_id);
        put_le!(b, p, self.bound_sty_id, self.min_seq, self.max_seq);
        put_le!(
            b,
            p,
            self.doc_count,
            self.index_id,
            self.term_cnt,
            self.tri_cnt,
            0u32
        );
        debug_assert_eq!(p, 60);
        let crc = compute_masked_crc(&b[..60]);
        b[60..64].copy_from_slice(&crc.to_le_bytes());
        b
    }
    fn decode(r: &[u8; 64]) -> SidxRes<Self> {
        let (w, q) = (r.as_chunks::<4>().0, r.as_chunks::<8>().0);
        let u32_ = |i: usize| u32::from_le_bytes(w[i]);
        let u64_ = |i: usize| u64::from_le_bytes(q[i]);
        chk(w[0] == SIDX_MAGIC, "bad magic")?;
        verify_masked_crc(&r[..60], u32_(15))
            .then_some(())
            .ok_or(ChecksumMismatch("hdr"))?;
        let version = u16::from_le_bytes([r[4], r[5]]);
        let mode_flags = u16::from_le_bytes([r[6], r[7]]);
        let (min_seq, max_seq) = (u64_(3), u64_(4));
        let ok = version == SIDX_VERSION && (mode_flags & !KNOWN_FLAGS) == 0 && u32_(14) == 0;
        chk(ok && min_seq <= max_seq, "hdr")?;
        Ok(Self {
            mode_flags,
            segment_id: u64_(1),
            bound_sty_id: u64_(2),
            min_seq,
            max_seq,
            doc_count: u32_(10),
            index_id: u32_(11),
            term_cnt: u32_(12),
            tri_cnt: u32_(13),
        })
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct SectionSpan {
    blk64: u32,
    byte_len: u32,
    crc: u32,
}
impl SectionSpan {
    const fn is_empty(self) -> bool {
        self.byte_len == 0
    }
    const fn offset(self) -> u64 {
        (self.blk64 as u64) * 64
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SearchSegmentTrailer {
    sbbf: SectionSpan,
    term_dict: SectionSpan,
    trigram_dict: SectionSpan,
    postings: SectionSpan,
    total_file_bytes: u64,
}
impl SearchSegmentTrailer {
    #[must_use]
    fn encode(&self) -> [u8; 64] {
        let (mut b, mut p) = ([0u8; 64], 0usize);
        for s in [self.sbbf, self.term_dict, self.trigram_dict, self.postings] {
            put_le!(b, p, s.blk64, s.byte_len, s.crc);
        }
        put_le!(b, p, self.total_file_bytes);
        debug_assert_eq!(p, 56);
        let crc = compute_masked_crc(&b[..56]);
        b[56..60].copy_from_slice(&crc.to_le_bytes());
        b[60..64].copy_from_slice(&SIDX_MAGIC);
        b
    }
    fn decode(r: &[u8; 64]) -> SidxRes<Self> {
        let (w, q) = (r.as_chunks::<4>().0, r.as_chunks::<8>().0);
        let u32_ = |i: usize| u32::from_le_bytes(w[i]);
        chk(w[15] == SIDX_MAGIC, "trailer magic")?;
        verify_masked_crc(&r[..56], u32_(14))
            .then_some(())
            .ok_or(ChecksumMismatch("trl"))?;
        let sp = |i| SectionSpan {
            blk64: u32_(i),
            byte_len: u32_(i + 1),
            crc: u32_(i + 2),
        };
        Ok(Self {
            sbbf: sp(0),
            term_dict: sp(3),
            trigram_dict: sp(6),
            postings: sp(9),
            total_file_bytes: u64::from_le_bytes(q[6]),
        })
    }
}

pub(crate) fn tokenize_utf8(s: &str, out: &mut Vec<String>) {
    if s.is_ascii() {
        let b = s.as_bytes();
        let mut i = 0usize;
        while i < b.len() {
            while i < b.len() && !b[i].is_ascii_alphanumeric() {
                i += 1;
            }
            let start = i;
            while i < b.len() && b[i].is_ascii_alphanumeric() {
                i += 1;
            }
            let len = i - start;
            if len > 0 && len <= MAX_TOKEN_BYTES {
                let mut tok = String::with_capacity(len);
                for &ch in &b[start..i] {
                    tok.push(ch.to_ascii_lowercase() as char);
                }
                out.push(tok);
            }
        }
        return;
    }
    let (mut cur, mut over) = (String::new(), false);
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            if !over {
                cur.extend(ch.to_lowercase());
                if cur.len() > MAX_TOKEN_BYTES {
                    cur.clear();
                    over = true;
                }
            }
        } else {
            if !cur.is_empty() {
                out.push(core::mem::take(&mut cur));
            }
            over = false;
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
}

pub(crate) fn tokenize_unique(q: &str) -> Vec<String> {
    let mut toks = Vec::new();
    tokenize_utf8(q, &mut toks);
    toks.sort();
    toks.dedup();
    toks
}

#[must_use]
fn make_term_key(token: &str, field: Option<&str>) -> String {
    field.map_or_else(|| String::from(token), |c| [token, "\0", c].concat())
}

fn collect_trigrams(bytes: &[u8], out: &mut Vec<u32>) {
    let lo = |b: u8| u32::from(b.to_ascii_lowercase());
    for w in bytes.windows(3) {
        out.push((lo(w[0]) << 16) | (lo(w[1]) << 8) | lo(w[2]));
    }
}

fn enc_dl(dl: u32) -> u8 {
    if dl <= 64 {
        return dl as u8;
    }
    let q = libm::round(64.0 + libm::log(f64::from(dl) / 64.0) / libm::log(1.06)) as i64;
    q.clamp(65, 255) as u8
}
fn dec_dl(q: u8) -> f64 {
    if q <= 64 {
        f64::from(q)
    } else {
        64.0 * libm::exp(f64::from(q - 64) * libm::log(1.06))
    }
}

fn tokenize_field_tfs(text: &str, tbuf: &mut Vec<String>, tfm: &mut BTreeMap<String, u32>) -> u32 {
    tbuf.clear();
    tokenize_utf8(text, tbuf);
    let dl = u32::try_from(tbuf.len()).unwrap_or(u32::MAX);
    tfm.clear();
    for tok in tbuf.drain(..) {
        *tfm.entry(tok).or_insert(0) += 1;
    }
    dl
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SidxBuildSpec {
    pub(crate) segment_id: u64,
    pub(crate) bound_sty_id: u64,
    pub(crate) min_seq: u64,
    pub(crate) max_seq: u64,
    pub(crate) index_id: u32,
    pub(crate) field_names: Vec<String>,
}
impl SidxBuildSpec {
    #[must_use]
    pub(crate) fn standard(
        seg: u64,
        sty: u64,
        min: u64,
        max: u64,
        idx: u32,
        fields: Vec<String>,
    ) -> Self {
        Self {
            segment_id: seg,
            bound_sty_id: sty,
            min_seq: min,
            max_seq: max,
            index_id: idx,
            field_names: fields,
        }
    }
}

pub(crate) struct SidxWriter;
impl SidxWriter {
    pub(crate) fn write_to_vec<D: AsRef<[S]>, S: AsRef<str>>(
        spec: &SidxBuildSpec,
        docs: &[D],
    ) -> SidxRes<Vec<u8>> {
        let fc = spec.field_names.len();
        let names_ok = spec.field_names.iter().enumerate().all(|(i, n)| {
            !n.is_empty()
                && !n.contains('\0')
                && n.len() < MAX_SEARCH_FIELD_NAME_BYTES
                && !spec.field_names[..i].contains(n)
        });
        chk_arg(
            spec.min_seq <= spec.max_seq && (1..=65535).contains(&fc) && names_ok,
            "spec",
        )?;
        let doc_count = u32::try_from(docs.len()).map_err(|_| InvalidArgument("too many docs"))?;
        let mut tpost = BTreeMap::<String, Vec<(u32, u32)>>::new();
        let mut tripost = BTreeMap::<u32, Vec<u32>>::new();
        let mut fsums = vec![0u64; fc];
        let mut norms = vec_zeroed(fc.checked_mul(docs.len()).ok_or(OutOfMemory)?)?;
        let (mut tbuf, mut dtf, mut dtris) =
            (Vec::new(), BTreeMap::<String, u32>::new(), Vec::new());
        for (di, fields) in docs.iter().enumerate() {
            let row = fields.as_ref();
            chk_arg(row.len() == fc, "field count")?;
            dtris.clear();
            for (fi, cell) in row.iter().enumerate() {
                let text = cell.as_ref();
                let dl = tokenize_field_tfs(text, &mut tbuf, &mut dtf);
                fsums[fi] = fsums[fi].saturating_add(u64::from(dl));
                norms[fi * docs.len() + di] = enc_dl(dl);
                let col = (fc > 1).then_some(spec.field_names[fi].as_str());
                for (tok, &tf) in &dtf {
                    tpost
                        .entry(make_term_key(tok, col))
                        .or_default()
                        .push((di as u32, tf));
                }
                collect_trigrams(text.as_bytes(), &mut dtris);
            }
            dtris.sort_unstable();
            dtris.dedup();
            for &tri in &dtris {
                tripost.entry(tri).or_default().push(di as u32);
            }
        }

        let mut postings = Vec::new();
        push_le!(postings, fc as u16, 0u16);
        for &s in &fsums {
            let n = u128::from(s) * 16 + u128::from(doc_count / 2);
            let q = n.checked_div(u128::from(doc_count)).unwrap_or(0);
            push_le!(postings, u32::try_from(q).unwrap_or(u32::MAX));
        }
        postings.extend_from_slice(&norms);
        pad_align(&mut postings, 8)?;

        let (mut term_dict, mut sbbf_bytes) = (Vec::new(), Vec::new());
        let term_cnt = u32::try_from(tpost.len()).map_err(|_| InvalidArgument("too many terms"))?;
        if term_cnt > 0 {
            let mut sbbf = Sbbf256::with_ndv_parquet(tpost.len());
            let (mut prev, mut tail) = (&[][..], Vec::with_capacity(24));
            for (key, list) in &tpost {
                let kb = key.as_bytes();
                sbbf.insert_hash(xxh64_seed0(kb));
                let off = postings.len() as u64;
                encode_postings(list.len(), |i| list[i], true, &mut postings)?;
                let df = list.len() as u32;
                let tf_sum: u64 = list.iter().map(|&(_, tf)| u64::from(tf)).sum();
                let avg = ((u128::from(tf_sum) * 256) / u128::from(df)).min(65535) as u16;
                tail.clear();
                write_uleb128(u64::from(df), &mut tail);
                write_uleb128(off, &mut tail);
                push_le!(tail, avg);
                let used = term_dict.len() % 256;
                let sh0 = kb
                    .iter()
                    .zip(prev)
                    .take_while(|(a, b)| a == b)
                    .count()
                    .min(255);
                let mut sh = if used == 0 { 0 } else { sh0 };
                if used > 0 && used + 2 + (kb.len() - sh) + tail.len() > 256 {
                    pad_align(&mut term_dict, 256)?;
                    sh = 0;
                }
                chk_arg(2 + (kb.len() - sh) + tail.len() <= 256, "term > 256B")?;
                term_dict.extend_from_slice(&[sh as u8, (kb.len() - sh) as u8]);
                term_dict.extend_from_slice(&kb[sh..]);
                term_dict.extend_from_slice(&tail);
                prev = kb;
            }
            pad_align(&mut term_dict, 256)?;
            sbbf.fold_to_target_fpp(tpost.len(), 0.01);
            sbbf_bytes.extend_from_slice(sbbf.as_bytes());
        }

        let mut tri_dict = Vec::new();
        let tri_cnt = u32::try_from(tripost.len()).map_err(|_| InvalidArgument("too many tris"))?;
        if tri_cnt > 0 {
            tri_dict
                .try_reserve_exact(tripost.len() * 12)
                .map_err(|_| OutOfMemory)?;
            for (&tri, dlist) in &tripost {
                let df = dlist.len() as u32;
                let elide = doc_count >= 16 && u64::from(df) * 5 >= u64::from(doc_count) * 4;
                let (tf, off) = if elide {
                    (tri | HIGH_FREQ_ELIDED_BIT, 0u32)
                } else {
                    let o = u32::try_from(postings.len()).map_err(|_| InvalidArgument("> 4G"))?;
                    encode_postings(dlist.len(), |i| (dlist[i], 0), false, &mut postings)?;
                    (tri, o)
                };
                push_le!(tri_dict, tf, df, off);
            }
        }

        let mode_flags = MODE_HAS_TERMS
            | MODE_HAS_TRIGRAMS
            | (u16::from(!sbbf_bytes.is_empty()) * MODE_HAS_SBBF);
        let mut out = SearchSegmentHeader {
            mode_flags,
            segment_id: spec.segment_id,
            bound_sty_id: spec.bound_sty_id,
            min_seq: spec.min_seq,
            max_seq: spec.max_seq,
            doc_count,
            index_id: spec.index_id,
            term_cnt,
            tri_cnt,
        }
        .encode()
        .to_vec();
        let mut sp = [SectionSpan::default(); 4];
        for (dst, data) in sp
            .iter_mut()
            .zip([&sbbf_bytes, &term_dict, &tri_dict, &postings])
        {
            *dst = append_section(&mut out, data)?;
        }
        let total = (out.len() as u64).checked_add(64).ok_or(OutOfMemory)?;
        let trl = SearchSegmentTrailer {
            sbbf: sp[0],
            term_dict: sp[1],
            trigram_dict: sp[2],
            postings: sp[3],
            total_file_bytes: total,
        };
        out.extend_from_slice(&trl.encode());
        Ok(out)
    }
}

fn append_section(out: &mut Vec<u8>, data: &[u8]) -> SidxRes<SectionSpan> {
    if data.is_empty() {
        return Ok(SectionSpan::default());
    }
    pad_align(out, 64)?;
    let blk64 = u32::try_from(out.len() / 64).map_err(|_| InvalidArgument("ovf"))?;
    let byte_len = u32::try_from(data.len()).map_err(|_| InvalidArgument("> 4G"))?;
    out.try_reserve_exact(data.len()).map_err(|_| OutOfMemory)?;
    out.extend_from_slice(data);
    pad_align(out, 64)?;
    Ok(SectionSpan {
        blk64,
        byte_len,
        crc: compute_masked_crc(data),
    })
}

fn pack_128(vals: &[u32; 128], bw: u8, out: &mut Vec<u8>) {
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

fn unpack_128(src: &[u8], bw: u8, out: &mut [u32; 128]) -> SidxRes<usize> {
    let total = 16 * usize::from(bw);
    chk(bw <= 32 && src.len() >= total, "packed block")?;
    let stride = 4 * usize::from(bw);
    for (i, ch) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        unpack32_u32(&src[i * stride..(i + 1) * stride], bw, ch);
    }
    Ok(total)
}

fn encode_postings(
    len: usize,
    at: impl Fn(usize) -> (u32, u32),
    has_tf: bool,
    out: &mut Vec<u8>,
) -> SidxRes<()> {
    let full = len / 128;
    let (mut blks, mut skips, mut prev) = (Vec::new(), Vec::with_capacity(full), None);
    for b in 0..full {
        let off = u32::try_from(blks.len()).map_err(|_| InvalidArgument("> 4G"))?;
        let (mut docs, mut tfs, mut gaps, mut mx) = ([0u32; 128], [0u32; 128], [0u32; 128], 0u32);
        let mut p = prev;
        for i in 0..128 {
            let (d, tf) = at(b * 128 + i);
            let g = p.map_or(d, |v| d - v - 1);
            (docs[i], tfs[i], gaps[i], mx, p) = (d, tf.saturating_sub(1), g, mx | g, Some(d));
        }
        let bw = (32 - mx.leading_zeros()) as u8;
        let (d0, span) = (docs[0], docs[127] - docs[0]);
        let words = (span as usize) / 64 + 1;
        if span < 1024 && (2..=16).contains(&words) && 4 + 8 * words < 16 * usize::from(bw) {
            blks.push((-(words as i8)) as u8);
            push_le!(blks, d0);
            let mut bits = [0u64; 16];
            for &d in &docs {
                bits[((d - d0) >> 6) as usize] |= 1u64 << ((d - d0) & 63);
            }
            for &w in &bits[..words] {
                push_le!(blks, w);
            }
        } else {
            blks.push(bw);
            pack_128(&gaps, bw, &mut blks);
        }
        if has_tf {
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
        let (d, tf) = at(i);
        write_uleb128(u64::from(prev.map_or(d, |p| d - p - 1)), out);
        if has_tf {
            write_uleb128(u64::from(tf.saturating_sub(1)), out);
        }
        prev = Some(d);
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TermEntry {
    doc_freq: u32,
    postings_rel_off: u64,
}

#[cfg(any(feature = "query-core", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CandidateDocs {
    All(u32),
    Docs(Vec<u32>),
}
#[cfg(any(feature = "query-core", test))]
impl CandidateDocs {
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        matches!(self, Self::All(0)) || matches!(self, Self::Docs(v) if v.is_empty())
    }
    #[must_use]
    pub(crate) fn intersect(self, other: Self) -> Self {
        match (self, other) {
            (Self::All(0), _) | (_, Self::All(0)) => Self::All(0),
            (Self::All(a), Self::All(b)) => Self::All(a.min(b)),
            (Self::All(_), d) | (d, Self::All(_)) => d,
            (Self::Docs(a), Self::Docs(b)) => Self::Docs(intersect_sorted(&a, &b)),
        }
    }
    #[must_use]
    fn union(self, other: Self) -> Self {
        match (self, other) {
            (Self::All(a), Self::All(b)) => Self::All(a.max(b)),
            (Self::All(n), _) | (_, Self::All(n)) => Self::All(n),
            (Self::Docs(a), Self::Docs(b)) => Self::Docs(union_sorted(&a, &b)),
        }
    }
}

fn intersect_sorted(a: &[u32], b: &[u32]) -> Vec<u32> {
    let (mut out, mut i, mut j) = (Vec::with_capacity(a.len().min(b.len()).min(64)), 0, 0);
    while i < a.len() && j < b.len() {
        let (x, y) = (a[i], b[j]);
        if x == y {
            out.push(x);
        }
        (i, j) = (i + usize::from(x <= y), j + usize::from(y <= x));
    }
    out
}

#[cfg(any(feature = "query-core", test))]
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

pub(crate) struct SidxReader {
    reader: Arc<dyn ReadAt>,
    header: SearchSegmentHeader,
    trailer: SearchSegmentTrailer,
    sbbf: Option<Sbbf256>,
    sections: SyncLock<[Option<Arc<[u8]>>; 3]>,
}

impl SidxReader {
    pub(crate) fn open(
        reader: Arc<dyn ReadAt>,
        exp_seg: Option<u64>,
        exp_sty: Option<u64>,
    ) -> SidxRes<Self> {
        let flen = reader.len();
        chk(flen >= 128, "sidx < 128B")?;
        let (mut hb, mut tb) = ([0u8; 64], [0u8; 64]);
        reader.read_exact_at(0, &mut hb)?;
        reader.read_exact_at(flen - 64, &mut tb)?;
        let header = SearchSegmentHeader::decode(&hb)?;
        let trailer = SearchSegmentTrailer::decode(&tb)?;
        let id_ok = exp_seg.is_none_or(|e| header.segment_id == e)
            && exp_sty.is_none_or(|e| header.bound_sty_id == e)
            && trailer.total_file_bytes == flen;
        chk(id_ok, "identity/size")?;
        let mut cur = 64u64;
        for sp in [
            trailer.sbbf,
            trailer.term_dict,
            trailer.trigram_dict,
            trailer.postings,
        ] {
            if sp.is_empty() {
                chk(sp.blk64 == 0 && sp.crc == 0, "empty span")?;
            } else {
                let end = sp.offset() + u64::from(sp.byte_len);
                chk(sp.offset() >= cur && end <= flen - 64, "section overlap")?;
                cur = end.next_multiple_of(64);
            }
        }
        let (mf, td) = (header.mode_flags, trailer.term_dict);
        let has_t = (mf & MODE_HAS_TERMS) != 0;
        let has_tri = (mf & MODE_HAS_TRIGRAMS) != 0;
        let td_ok =
            td.is_empty() || ((td.byte_len as usize).is_multiple_of(256) && header.term_cnt > 0);
        let sec_ok = (header.doc_count > 0 || (header.term_cnt == 0 && header.tri_cnt == 0))
            && (header.term_cnt == 0 || (has_t && !td.is_empty()))
            && (!has_t || !trailer.postings.is_empty())
            && (trailer.postings.is_empty() || has_t || has_tri)
            && td_ok
            && u64::from(trailer.trigram_dict.byte_len) == u64::from(header.tri_cnt) * 12
            && (header.tri_cnt == 0 || has_tri)
            && (((mf & MODE_HAS_SBBF) != 0) != trailer.sbbf.is_empty())
            && (header.term_cnt > 0 || trailer.sbbf.is_empty());
        chk(sec_ok, "section mismatch")?;
        let sbbf = (!trailer.sbbf.is_empty())
            .then(|| {
                let raw = read_section(reader.as_ref(), trailer.sbbf, "sbbf")?;
                Sbbf256::from_bytes_parquet(&raw).ok_or(Corrupt("sbbf"))
            })
            .transpose()?;
        let sections = SyncLock::new([None, None, None]);
        Ok(Self {
            reader,
            header,
            trailer,
            sbbf,
            sections,
        })
    }

    #[must_use]
    pub(crate) const fn header(&self) -> SearchSegmentHeader {
        self.header
    }
    #[must_use]
    fn may_contain_term_key(&self, key: &[u8]) -> bool {
        let h = xxh64_seed0(key);
        self.header.term_cnt > 0 && self.sbbf.as_ref().is_none_or(|f| f.contains_hash(h))
    }

    fn load(&self, slot: usize, span: SectionSpan, ctx: &'static str) -> SidxRes<Arc<[u8]>> {
        if let Some(b) = self.sections.with(|s| s[slot].clone()) {
            return Ok(b);
        }
        let a: Arc<[u8]> = Arc::from(read_section(self.reader.as_ref(), span, ctx)?);
        self.sections.with(|s| {
            s[slot].get_or_insert_with(|| Arc::clone(&a));
        });
        Ok(a)
    }

    fn postings(&self) -> SidxRes<Arc<[u8]>> {
        self.load(2, self.trailer.postings, "postings")
    }

    fn norms<'a>(&self, p: &'a [u8]) -> SidxRes<(u16, usize, &'a [u8])> {
        if (self.header.mode_flags & MODE_HAS_TERMS) == 0 {
            return Ok((0, 0, &[]));
        }
        chk(p.len() >= 4 && le_u16(p, 2)? == 0, "norms")?;
        let fc = le_u16(p, 0)?;
        chk(fc > 0, "fc == 0")?;
        let (fcu, noff) = (usize::from(fc), 4 + usize::from(fc) * 4);
        let nlen = fcu
            .checked_mul(self.header.doc_count as usize)
            .ok_or(Corrupt("ovf"))?;
        let nend = noff.checked_add(nlen).ok_or(Corrupt("ovf"))?;
        let plen = nend.checked_next_multiple_of(8).ok_or(Corrupt("ovf"))?;
        chk(plen <= p.len(), "norms OOB")?;
        Ok((fc, plen, &p[noff..nend]))
    }

    pub(crate) fn field_count(&self) -> SidxRes<u16> {
        Ok(self.norms(&self.postings()?)?.0)
    }
    pub(crate) fn avg_dl_x16(&self) -> SidxRes<Vec<u32>> {
        let p = self.postings()?;
        (0..usize::from(self.norms(&p)?.0))
            .map(|i| le_u32(&p, 4 + i * 4))
            .collect()
    }
    pub(crate) fn sum_doc_lens(
        &self,
        ords: impl IntoIterator<Item = u32>,
        fl_sums: &mut [f64],
    ) -> SidxRes<()> {
        let p = self.postings()?;
        let (fc, _, norms) = self.norms(&p)?;
        let (fcu, dc) = (usize::from(fc), self.header.doc_count);
        chk_arg(fcu == fl_sums.len(), "fields")?;
        let dcu = dc as usize;
        for ord in ords {
            chk_arg(ord < dc, "OOB")?;
            let o = ord as usize;
            for (fi, sum) in fl_sums.iter_mut().enumerate() {
                *sum += dec_dl(norms[fi * dcu + o]);
            }
        }
        Ok(())
    }

    fn lookup_term_in_dict(&self, dict: &[u8], key: &[u8]) -> SidxRes<Option<TermEntry>> {
        if !self.may_contain_term_key(key) {
            return Ok(None);
        }
        let blks = dict.as_chunks::<256>().0;
        let (mut lo, mut hi) = (0usize, blks.len());
        while lo < hi {
            let m = lo + (hi - lo) / 2;
            let (b, sl) = (&blks[m], usize::from(blks[m][1]));
            chk(b[0] == 0 && sl > 0 && 2 + sl <= 256, "dict blk0")?;
            if b[2..2 + sl].cmp(key) == Ordering::Greater {
                hi = m;
            } else {
                lo = m + 1;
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

    fn lookup_term(&self, key: &[u8]) -> SidxRes<Option<TermEntry>> {
        if !self.may_contain_term_key(key) {
            return Ok(None);
        }
        let dict = self.load(0, self.trailer.term_dict, "term_dict")?;
        self.lookup_term_in_dict(&dict, key)
    }

    #[cfg(any(feature = "query-core", test))]
    pub(crate) fn eval_trigram(&self, query: &TrigramQuery) -> SidxRes<CandidateDocs> {
        if (self.header.mode_flags & MODE_HAS_TRIGRAMS) == 0 {
            return Ok(CandidateDocs::All(self.header.doc_count));
        }
        let td = self.load(1, self.trailer.trigram_dict, "trigram_dict")?;
        let p = self.postings()?;
        self.eval_tri_rec(query, &td, &p, self.norms(&p)?.1)
    }

    #[cfg(any(feature = "query-core", test))]
    fn eval_tri_rec(
        &self,
        q: &TrigramQuery,
        td: &[u8],
        p: &[u8],
        plen: usize,
    ) -> SidxRes<CandidateDocs> {
        use CandidateDocs as Cd;
        use TrigramQuery as Tq;
        let dc = self.header.doc_count;
        let read_tri = |df, off: u32, flt: Option<&[u32]>| -> SidxRes<CandidateDocs> {
            chk(off as usize >= plen, "tri in norms")?;
            let list = decode_postings(p, off as usize, df, dc, false, flt)?;
            Ok(Cd::Docs(list.into_iter().map(|(x, _)| x).collect()))
        };
        match q {
            Tq::All => Ok(Cd::All(dc)),
            Tq::None => Ok(Cd::Docs(Vec::new())),
            Tq::Tri(tri) => match lookup_trigram(td, *tri, dc)? {
                None => Ok(Cd::Docs(Vec::new())),
                Some(None) => Ok(Cd::All(dc)),
                Some(Some((df, off))) => read_tri(df, off, None),
            },
            Tq::And(ch) => {
                let (mut leaves, mut rest) = (Vec::new(), Vec::new());
                for c in ch {
                    match c {
                        Tq::Tri(t) => match lookup_trigram(td, *t, dc)? {
                            None => return Ok(Cd::Docs(Vec::new())),
                            Some(None) => {}
                            Some(Some(x)) => leaves.push(x),
                        },
                        _ => rest.push(c),
                    }
                }
                leaves.sort_unstable_by_key(|&(df, _)| df);
                let mut acc = Cd::All(dc);
                for (df, off) in leaves {
                    let flt = match &acc {
                        Cd::All(_) => None,
                        Cd::Docs(v) => Some(v.as_slice()),
                    };
                    acc = read_tri(df, off, flt)?;
                    if acc.is_empty() {
                        return Ok(acc);
                    }
                }
                for c in rest {
                    if acc.is_empty() {
                        break;
                    }
                    acc = acc.intersect(self.eval_tri_rec(c, td, p, plen)?);
                }
                Ok(acc)
            }
            Tq::Or(ch) => {
                let mut acc = Cd::Docs(Vec::new());
                for c in ch {
                    acc = acc.union(self.eval_tri_rec(c, td, p, plen)?);
                    if matches!(acc, Cd::All(_)) {
                        break;
                    }
                }
                Ok(acc)
            }
        }
    }

    #[cfg(any(feature = "query-core", test))]
    pub(crate) fn eval_col_fulltext_and(
        &self,
        query: &str,
        col: Option<&str>,
    ) -> SidxRes<Vec<u32>> {
        let toks = tokenize_unique(query);
        if toks.is_empty() || self.header.doc_count == 0 || self.header.term_cnt == 0 {
            return Ok(Vec::new());
        }
        let mut terms = Vec::with_capacity(toks.len());
        for tok in &toks {
            let key = make_term_key(tok, col);
            let Some(e) = self.lookup_term(key.as_bytes())? else {
                return Ok(Vec::new());
            };
            terms.push(e);
        }
        terms.sort_unstable_by_key(|e| e.doc_freq);
        let p = self.postings()?;
        let (_, plen, _) = self.norms(&p)?;
        let dc = self.header.doc_count;
        let mut acc: Option<Vec<u32>> = None;
        for e in terms {
            let off = posting_off(e, plen)?;
            let list = decode_postings(&p, off, e.doc_freq, dc, true, acc.as_deref())?;
            let ids: Vec<u32> = list.into_iter().map(|(d, _)| d).collect();
            if ids.is_empty() {
                return Ok(Vec::new());
            }
            acc = Some(ids);
        }
        Ok(acc.unwrap_or_default())
    }

    /// Fast direct single-segment BM25F scoring without intermediate `BTreeMap` or per-doc `Vec`
    /// allocations, producing scores and ordering identical to `collect_bm25f_candidates` +
    /// `bm25f_merge_hits`.
    pub(crate) fn search_bm25f(
        &self,
        toks: &[String],
        fields: &[&str],
        opts: &SearchOptions,
    ) -> SidxRes<Vec<ScoredDoc<u32>>> {
        let dc = self.header.doc_count;
        if toks.is_empty() || dc == 0 || self.header.term_cnt == 0 {
            return Ok(Vec::new());
        }
        let p = self.postings()?;
        let (fc, plen, norms) = self.norms(&p)?;
        let fcu = usize::from(fc);
        chk_arg(fcu == fields.len(), "fields")?;
        let dict = self.load(0, self.trailer.term_dict, "term_dict")?;

        let mut term_entries: Vec<Vec<(usize, TermEntry)>> = Vec::with_capacity(toks.len());
        let mut key_buf = [0u8; MAX_KEY_BYTES + 16];
        for tok in toks {
            let tb = tok.as_bytes();
            let mut per_field = Vec::with_capacity(fcu);
            for (fi, &col) in fields.iter().enumerate() {
                let kslice: &[u8] = if fcu > 1 {
                    let cb = col.as_bytes();
                    let need = tb.len() + 1 + cb.len();
                    if need <= key_buf.len() {
                        key_buf[..tb.len()].copy_from_slice(tb);
                        key_buf[tb.len()] = 0;
                        key_buf[tb.len() + 1..need].copy_from_slice(cb);
                        &key_buf[..need]
                    } else {
                        continue;
                    }
                } else {
                    tb
                };
                if let Some(e) = self.lookup_term_in_dict(&dict, kslice)? {
                    per_field.push((fi, e));
                }
            }
            if opts.require_all_terms && per_field.is_empty() {
                return Ok(Vec::new());
            }
            term_entries.push(per_field);
        }

        let k1 = if opts.k1.is_finite() {
            opts.k1.max(0.0)
        } else {
            1.2
        };
        let b = if opts.b.is_finite() {
            opts.b.clamp(0.0, 1.0)
        } else {
            0.75
        };
        let fin =
            |s: &[f64], i: usize, d: f64| s.get(i).copied().filter(|x| x.is_finite()).unwrap_or(d);
        let mut weights = Vec::with_capacity(fcu);
        let mut avg_fls = Vec::with_capacity(fcu);
        for fi in 0..fcu {
            weights.push(fin(&opts.field_weights, fi, 1.0).max(0.0));
            avg_fls.push(f64::from(le_u32(&p, 4 + fi * 4)?) / 16.0);
        }

        let dcu = dc as usize;
        let field_eff = |fi: usize, d: u32, tf: u32| -> f64 {
            let w = weights[fi];
            if tf == 0 || w == 0.0 {
                return 0.0;
            }
            let dl = dec_dl(norms[fi * dcu + d as usize]).max(0.0);
            let avg = avg_fls[fi];
            let ratio = if avg > 0.0 { dl / avg } else { 1.0 };
            w * f64::from(tf) / ((1.0 - b) + b * ratio).max(1e-9)
        };

        let n_f64 = f64::from(dc);
        let idf_of = |df: u64| {
            let df_c = df.min(u64::from(dc)) as f64;
            libm::log(1.0 + ((n_f64 - df_c + 0.5) / (df_c + 0.5)).max(0.0))
        };
        let sat = |idf: f64, eff: f64| -> f64 {
            if eff <= 0.0 {
                0.0
            } else if eff.is_infinite() {
                idf
            } else {
                idf * eff / (k1 + eff)
            }
        };

        let mut scratch = Vec::new();
        let mut merged_tmp = Vec::new();
        let mut term_scores: Vec<Vec<(u32, f64)>> = Vec::with_capacity(toks.len());
        for per_field in term_entries {
            if per_field.is_empty() {
                continue;
            }
            let mut acc: Vec<(u32, f64)> = Vec::new();
            for (fi, e) in per_field {
                let off = posting_off(e, plen)?;
                scratch.clear();
                decode_postings_into(&p, off, e.doc_freq, dc, true, &mut scratch)?;
                if acc.is_empty() {
                    acc.reserve(scratch.len());
                    for &(d, tf) in &scratch {
                        acc.push((d, field_eff(fi, d, tf)));
                    }
                } else {
                    merged_tmp.clear();
                    merged_tmp.reserve(acc.len() + scratch.len());
                    let (mut i, mut j) = (0usize, 0usize);
                    while i < acc.len() && j < scratch.len() {
                        let (da, ea) = acc[i];
                        let (db, tfb) = scratch[j];
                        match da.cmp(&db) {
                            Ordering::Less => {
                                merged_tmp.push((da, ea));
                                i += 1;
                            }
                            Ordering::Greater => {
                                merged_tmp.push((db, field_eff(fi, db, tfb)));
                                j += 1;
                            }
                            Ordering::Equal => {
                                merged_tmp.push((da, ea + field_eff(fi, db, tfb)));
                                i += 1;
                                j += 1;
                            }
                        }
                    }
                    merged_tmp.extend_from_slice(&acc[i..]);
                    for &(db, tfb) in &scratch[j..] {
                        merged_tmp.push((db, field_eff(fi, db, tfb)));
                    }
                    core::mem::swap(&mut acc, &mut merged_tmp);
                }
            }
            let df = acc.len() as u64;
            let idf = idf_of(df);
            if opts.require_all_terms {
                acc.retain_mut(|(_, eff)| {
                    if *eff > 0.0 {
                        *eff = sat(idf, *eff);
                        true
                    } else {
                        false
                    }
                });
                if acc.is_empty() {
                    return Ok(Vec::new());
                }
            } else {
                for (_, eff) in &mut acc {
                    *eff = sat(idf, *eff);
                }
            }
            term_scores.push(acc);
        }

        if term_scores.is_empty() {
            return Ok(Vec::new());
        }

        let mut final_scores: Vec<(u32, f64)> = if opts.require_all_terms {
            if term_scores.len() == 1 {
                term_scores.pop().unwrap()
            } else if term_scores.len() == 2 {
                let mut it = term_scores.into_iter();
                let (a, b) = (it.next().unwrap(), it.next().unwrap());
                let (mut acc, other) = if a.len() <= b.len() { (a, b) } else { (b, a) };
                let (mut i, mut j, mut w) = (0usize, 0usize, 0usize);
                while i < acc.len() && j < other.len() {
                    let (da, sa) = acc[i];
                    let (db, sb) = other[j];
                    match da.cmp(&db) {
                        Ordering::Less => i += 1,
                        Ordering::Greater => j += 1,
                        Ordering::Equal => {
                            acc[w] = (da, sa + sb);
                            w += 1;
                            i += 1;
                            j += 1;
                        }
                    }
                }
                acc.truncate(w);
                if acc.is_empty() {
                    return Ok(Vec::new());
                }
                acc
            } else {
                let mut order: Vec<usize> = (0..term_scores.len()).collect();
                order.sort_unstable_by_key(|&i| term_scores[i].len());
                let mut surviving: Vec<u32> =
                    term_scores[order[0]].iter().map(|&(d, _)| d).collect();
                for &idx in &order[1..] {
                    let other = &term_scores[idx];
                    let (mut i, mut j, mut w) = (0usize, 0usize, 0usize);
                    while i < surviving.len() && j < other.len() {
                        let da = surviving[i];
                        let db = other[j].0;
                        match da.cmp(&db) {
                            Ordering::Less => i += 1,
                            Ordering::Greater => j += 1,
                            Ordering::Equal => {
                                surviving[w] = da;
                                w += 1;
                                i += 1;
                                j += 1;
                            }
                        }
                    }
                    surviving.truncate(w);
                    if surviving.is_empty() {
                        return Ok(Vec::new());
                    }
                }
                let mut acc: Vec<(u32, f64)> = Vec::with_capacity(surviving.len());
                let first = &term_scores[0];
                let mut j = 0usize;
                for &d in &surviving {
                    while first[j].0 < d {
                        j += 1;
                    }
                    acc.push((d, first[j].1));
                    j += 1;
                }
                for other in &term_scores[1..] {
                    let mut j = 0usize;
                    for (d, s) in &mut acc {
                        while other[j].0 < *d {
                            j += 1;
                        }
                        *s += other[j].1;
                        j += 1;
                    }
                }
                acc
            }
        } else {
            let mut it = term_scores.into_iter();
            let mut acc = it.next().unwrap();
            let mut next = Vec::new();
            for other in it {
                next.clear();
                next.reserve(acc.len() + other.len());
                let (mut i, mut j) = (0usize, 0usize);
                while i < acc.len() && j < other.len() {
                    let (da, sa) = acc[i];
                    let (db, sb) = other[j];
                    match da.cmp(&db) {
                        Ordering::Less => {
                            next.push((da, sa));
                            i += 1;
                        }
                        Ordering::Greater => {
                            next.push((db, sb));
                            j += 1;
                        }
                        Ordering::Equal => {
                            next.push((da, sa + sb));
                            i += 1;
                            j += 1;
                        }
                    }
                }
                next.extend_from_slice(&acc[i..]);
                next.extend_from_slice(&other[j..]);
                core::mem::swap(&mut acc, &mut next);
            }
            acc
        };

        let mut hits: Vec<ScoredDoc<u32>> = final_scores
            .drain(..)
            .filter_map(|(key, score)| (score > 0.0).then_some(ScoredDoc { key, score }))
            .collect();
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.key.cmp(&b.key)));
        if let Some(lim) = opts.limit {
            hits.truncate(lim);
        }
        Ok(hits)
    }

    pub(crate) fn collect_bm25f_candidates(
        &self,
        toks: &[String],
        fields: &[&str],
        req_all: bool,
    ) -> SidxRes<(Vec<u64>, Vec<Bm25fDocInput<u32>>)> {
        let mut dfs = vec![0u64; toks.len()];
        if toks.is_empty() || self.header.doc_count == 0 || self.header.term_cnt == 0 {
            return Ok((dfs, Vec::new()));
        }
        let p = self.postings()?;
        let (fc, plen, norms) = self.norms(&p)?;
        let fcu = usize::from(fc);
        chk_arg(fcu == fields.len(), "fields")?;
        let (mut map, mut seen, dc) = (
            BTreeMap::<u32, Vec<_>>::new(),
            Vec::new(),
            self.header.doc_count,
        );
        for (ti, tok) in toks.iter().enumerate() {
            seen.clear();
            for (fi, &col) in fields.iter().enumerate() {
                let key = make_term_key(tok, (fcu > 1).then_some(col));
                let Some(e) = self.lookup_term(key.as_bytes())? else {
                    continue;
                };
                let off = posting_off(e, plen)?;
                for (d, tf) in decode_postings(&p, off, e.doc_freq, dc, true, None)? {
                    seen.push(d);
                    map.entry(d).or_default().push((ti, fi, tf));
                }
            }
            seen.sort_unstable();
            seen.dedup();
            dfs[ti] = seen.len() as u64;
        }
        let dcu = dc as usize;
        let mut out = Vec::new();
        for (d, tfs) in map {
            if !req_all || all_terms_hit(toks.len(), &tfs) {
                let field_lens = (0..fcu)
                    .map(|fi| dec_dl(norms[fi * dcu + d as usize]))
                    .collect();
                out.push(Bm25fDocInput {
                    key: d,
                    field_lens,
                    term_field_tfs: tfs,
                });
            }
        }
        Ok((dfs, out))
    }

    pub(crate) fn verify(&self) -> SidxRes<()> {
        let p = self.postings()?;
        let (_, plen, _) = self.norms(&p)?;
        let dict = self.load(0, self.trailer.term_dict, "term_dict")?;
        let (mut seen, mut prev, dc) = (0u32, Vec::<u8>::new(), self.header.doc_count);
        for blk in dict.as_chunks::<256>().0 {
            scan_term_block(blk, true, |k, e| {
                let in_sbbf = self
                    .sbbf
                    .as_ref()
                    .is_none_or(|f| f.contains_hash(xxh64_seed0(k)));
                let ord = prev.is_empty() || prev.as_slice() < k;
                chk(
                    e.doc_freq > 0 && e.doc_freq <= dc && ord && in_sbbf,
                    "term_dict",
                )?;
                prev.clear();
                prev.extend_from_slice(k);
                let off = posting_off(e, plen)?;
                decode_postings(&p, off, e.doc_freq, dc, true, None)?;
                seen += 1;
                Ok(true)
            })?;
        }
        chk(seen == self.header.term_cnt, "term_cnt")?;
        let td = self.load(1, self.trailer.trigram_dict, "trigram_dict")?;
        let mut ptri: Option<u32> = None;
        for ch in td.as_chunks::<12>().0 {
            let (tf, df, off) = (le_u32(ch, 0)?, le_u32(ch, 4)?, le_u32(ch, 8)?);
            let tri = tf & 0x00FF_FFFF;
            let ok = (tf & 0x7F00_0000) == 0 && ptri.is_none_or(|x| x < tri) && df > 0 && df <= dc;
            chk(ok, "tri")?;
            ptri = Some(tri);
            if (tf & HIGH_FREQ_ELIDED_BIT) != 0 {
                chk(off == 0, "elided off")?;
            } else {
                chk(off as usize >= plen, "tri in norms")?;
                decode_postings(&p, off as usize, df, dc, false, None)?;
            }
        }
        Ok(())
    }
}

fn posting_off(e: TermEntry, plen: usize) -> SidxRes<usize> {
    let off = usize::try_from(e.postings_rel_off).map_err(|_| OutOfMemory)?;
    chk(off >= plen, "posting in norms")?;
    Ok(off)
}

fn all_terms_hit(n: usize, tfs: &[(usize, usize, u32)]) -> bool {
    tfs.iter()
        .fold(0usize, |exp, &(t, _, _)| exp + usize::from(t == exp))
        == n
}

fn read_section(reader: &dyn ReadAt, span: SectionSpan, ctx: &'static str) -> SidxRes<Vec<u8>> {
    if span.is_empty() {
        return Ok(Vec::new());
    }
    let len = usize::try_from(u64::from(span.byte_len)).map_err(|_| OutOfMemory)?;
    let mut buf = vec_zeroed(len)?;
    reader.read_exact_at(span.offset(), &mut buf)?;
    verify_masked_crc(&buf, span.crc)
        .then_some(buf)
        .ok_or(ChecksumMismatch(ctx))
}

fn scan_term_block(
    blk: &[u8; 256],
    strict: bool,
    mut f: impl FnMut(&[u8], TermEntry) -> SidxRes<bool>,
) -> SidxRes<()> {
    let (mut cur, mut clen, mut pos, mut first) = ([0u8; 256], 0usize, 0usize, true);
    while pos + 2 <= 256 {
        let (sh, sl) = (usize::from(blk[pos]), usize::from(blk[pos + 1]));
        if sl == 0 {
            return chk(
                !first && (!strict || blk[pos..].iter().all(|&b| b == 0)),
                "pad",
            );
        }
        let ok = (!first || sh == 0) && sh <= clen && sh + sl <= 255 && pos + 2 + sl <= 256;
        chk(ok, "term")?;
        first = false;
        cur[sh..sh + sl].copy_from_slice(&blk[pos + 2..pos + 2 + sl]);
        (clen, pos) = (sh + sl, pos + 2 + sl);
        let doc_freq = uleb_u32(blk, &mut pos)?;
        let postings_rel_off = read_uleb128(blk, &mut pos).map_err(|_| Corrupt("off"))?;
        let _avg_tf_norm_q8 = le_u16(blk, pos)?;
        pos += 2;
        if !f(
            &cur[..clen],
            TermEntry {
                doc_freq,
                postings_rel_off,
            },
        )? {
            return Ok(());
        }
    }
    chk(
        !first && (!strict || blk[pos..].iter().all(|&b| b == 0)),
        "tail",
    )
}

#[cfg(any(feature = "query-core", test))]
fn lookup_trigram(td: &[u8], target: u32, dc: u32) -> SidxRes<Option<Option<(u32, u32)>>> {
    let ents = td.as_chunks::<12>().0;
    let (mut lo, mut hi) = (0usize, ents.len());
    while lo < hi {
        let m = lo + (hi - lo) / 2;
        let tf = le_u32(&ents[m], 0)?;
        chk((tf & 0x7F00_0000) == 0, "tri flags")?;
        match (tf & 0x00FF_FFFF).cmp(&target) {
            Ordering::Less => lo = m + 1,
            Ordering::Greater => hi = m,
            Ordering::Equal => {
                let (df, off) = (le_u32(&ents[m], 4)?, le_u32(&ents[m], 8)?);
                chk(df > 0 && df <= dc, "tri df")?;
                if (tf & HIGH_FREQ_ELIDED_BIT) != 0 {
                    chk(off == 0, "elided off")?;
                    return Ok(Some(None));
                }
                return Ok(Some(Some((df, off))));
            }
        }
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn decode_block(
    src: &[u8],
    pos: &mut usize,
    prev: Option<u32>,
    slast: u32,
    dc: u32,
    docs: &mut [u32; 128],
    tfs: Option<&mut [u32; 128]>,
    probe: Option<BlockProbe<'_>>,
) -> SidxRes<()> {
    let tag = *src.get(*pos).ok_or(Corrupt("tag"))? as i8;
    *pos += 1;
    if tag < 0 {
        let w = (-i32::from(tag)) as usize;
        chk((2..=16).contains(&w), "bs words")?;
        let base = le_u32(src, *pos)?;
        *pos += 4;
        chk(prev.is_none_or(|p| base > p) && base <= slast, "bs order")?;
        let raw = src
            .get(*pos..*pos + w * 8)
            .ok_or(Corrupt("bs"))?
            .as_chunks::<8>()
            .0;
        *pos += w * 8;
        if tfs.is_none()
            && let Some((cands, out)) = probe
        {
            for &d in cands {
                if let Some(o) = d.checked_sub(base)
                    && o < (w as u32) * 64
                    && ((u64::from_le_bytes(raw[(o >> 6) as usize]) >> (o & 63)) & 1) != 0
                {
                    out.push((d, 1));
                }
            }
        } else {
            let mut idx = 0usize;
            for (wi, ch) in raw.iter().enumerate() {
                let mut word = u64::from_le_bytes(*ch);
                while word != 0 {
                    chk(idx < 128, "bs > 128")?;
                    let d = base.checked_add((wi as u32) * 64 + word.trailing_zeros());
                    let d = d.ok_or(Corrupt("ovf"))?;
                    chk(d < dc, "bs OOB")?;
                    docs[idx] = d;
                    idx += 1;
                    word &= word - 1;
                }
            }
            chk(idx == 128 && docs[127] == slast, "bs last")?;
            if let Some((cands, out)) = probe {
                out.extend(intersect_sorted(cands, docs).into_iter().map(|d| (d, 1)));
            }
        }
    } else {
        let mut gaps = [0u32; 128];
        *pos += unpack_128(
            src.get(*pos..).ok_or(Corrupt("gaps"))?,
            tag as u8,
            &mut gaps,
        )?;
        let mut p = prev;
        for (dst, &g) in docs.iter_mut().zip(&gaps) {
            let d = step_doc(p, g, dc)?;
            (*dst, p) = (d, Some(d));
        }
        chk(docs[127] == slast, "skip last")?;
        if let Some((cands, out)) = probe {
            out.extend(intersect_sorted(cands, docs).into_iter().map(|d| (d, 1)));
        }
    }
    if let Some(t) = tfs {
        let bw = *src.get(*pos).ok_or(Corrupt("tf_bw"))?;
        *pos += 1;
        *pos += unpack_128(src.get(*pos..).ok_or(Corrupt("tf"))?, bw, t)?;
        for v in t.iter_mut() {
            *v = v.checked_add(1).ok_or(Corrupt("tf"))?;
        }
    }
    Ok(())
}

fn decode_postings_into(
    p: &[u8],
    rel_off: usize,
    df: u32,
    dc: u32,
    has_tf: bool,
    out: &mut Vec<(u32, u32)>,
) -> SidxRes<()> {
    let dfu = df as usize;
    chk(dfu <= dc as usize, "df > dc")?;
    let (full, rem) = (dfu / 128, dfu % 128);
    let base = rel_off.checked_add(full * 8).ok_or(Corrupt("ovf"))?;
    let min_body = (full + rem)
        .checked_mul(1 + usize::from(has_tf))
        .ok_or(Corrupt("ovf"))?;
    chk(
        base.checked_add(min_body).is_some_and(|e| e <= p.len()),
        "postings eof",
    )?;
    out.try_reserve(dfu.min(4096)).map_err(|_| OutOfMemory)?;
    let (mut pos, mut prev) = (base, None);
    let (mut docs, mut tfs) = ([0u32; 128], [1u32; 128]);
    for b in 0..full {
        let slast = le_u32(p, rel_off + b * 8)?;
        chk(slast < dc && prev.is_none_or(|pr| slast > pr), "skip order")?;
        let soff = le_u32(p, rel_off + b * 8 + 4)? as usize;
        let bstart = base.checked_add(soff).ok_or(Corrupt("ovf"))?;
        chk(bstart == pos, "skip off")?;
        let tbuf = has_tf.then_some(&mut tfs);
        decode_block(p, &mut pos, prev, slast, dc, &mut docs, tbuf, None)?;
        if has_tf {
            out.extend(docs.iter().copied().zip(tfs.iter().copied()));
        } else {
            out.extend(docs.iter().copied().map(|d| (d, 1)));
        }
        prev = Some(slast);
    }
    for _ in 0..rem {
        let d = step_doc(prev, uleb_u32(p, &mut pos)?, dc)?;
        let tf = if has_tf {
            uleb_u32(p, &mut pos)?.checked_add(1).ok_or(Corrupt("tf"))?
        } else {
            1
        };
        prev = Some(d);
        out.push((d, tf));
    }
    Ok(())
}

fn decode_postings(
    p: &[u8],
    rel_off: usize,
    df: u32,
    dc: u32,
    has_tf: bool,
    flt: Option<&[u32]>,
) -> SidxRes<Vec<(u32, u32)>> {
    let dfu = df as usize;
    chk(dfu <= dc as usize, "df > dc")?;
    if flt.is_some_and(<[u32]>::is_empty) {
        return Ok(Vec::new());
    }
    let (full, rem) = (dfu / 128, dfu % 128);
    let base = rel_off.checked_add(full * 8).ok_or(Corrupt("ovf"))?;
    let min_body = (full + rem)
        .checked_mul(1 + usize::from(has_tf))
        .ok_or(Corrupt("ovf"))?;
    chk(
        base.checked_add(min_body).is_some_and(|e| e <= p.len()),
        "postings eof",
    )?;
    let mut out = Vec::new();
    if flt.is_none() {
        out.try_reserve_exact(dfu.min(4096))
            .map_err(|_| OutOfMemory)?;
    }
    let (mut pos, mut prev, mut ci) = (base, None, 0usize);
    let (mut docs, mut tfs) = ([0u32; 128], [1u32; 128]);
    for b in 0..full {
        let slast = le_u32(p, rel_off + b * 8)?;
        chk(slast < dc && prev.is_none_or(|pr| slast > pr), "skip order")?;
        let soff = le_u32(p, rel_off + b * 8 + 4)? as usize;
        let bstart = base.checked_add(soff).ok_or(Corrupt("ovf"))?;
        let mut pr: Option<BlockProbe<'_>> = None;
        if let Some(cands) = flt {
            let end = ci + cands[ci..].partition_point(|&d| d <= slast);
            if ci < end {
                pr = Some((&cands[ci..end], &mut out));
                ci = end;
            } else if !(b + 1 == full && rem > 0 && ci < cands.len()) {
                prev = Some(slast);
                continue;
            }
            pos = bstart;
        } else {
            chk(bstart == pos, "skip off")?;
        }
        let tbuf = has_tf.then_some(&mut tfs);
        decode_block(p, &mut pos, prev, slast, dc, &mut docs, tbuf, pr)?;
        if flt.is_none() {
            out.extend((0..128).map(|i| (docs[i], if has_tf { tfs[i] } else { 1 })));
        }
        prev = Some(slast);
    }
    for _ in 0..rem {
        if flt.is_some_and(|c| ci >= c.len()) {
            break;
        }
        let d = step_doc(prev, uleb_u32(p, &mut pos)?, dc)?;
        let tf = if has_tf {
            uleb_u32(p, &mut pos)?.checked_add(1).ok_or(Corrupt("tf"))?
        } else {
            1
        };
        prev = Some(d);
        if let Some(c) = flt {
            ci += c[ci..].partition_point(|&x| x < d);
            if c.get(ci) == Some(&d) {
                out.push((d, 1));
                ci += 1;
            }
        } else {
            out.push((d, tf));
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Monotone Trigram Query Planner (LIKE / ILIKE / contains / Russ Cox Regex)
// ---------------------------------------------------------------------------

#[cfg(any(feature = "query-core", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TrigramQuery {
    All,
    None,
    Tri(u32),
    And(Vec<Self>),
    Or(Vec<Self>),
}
#[cfg(any(feature = "query-core", test))]
impl TrigramQuery {
    #[must_use]
    pub(crate) fn and(items: Vec<Self>) -> Self {
        combine_q(items, true)
    }
    #[must_use]
    pub(crate) fn or(items: Vec<Self>) -> Self {
        combine_q(items, false)
    }
    #[must_use]
    pub(crate) fn from_contains(lit: &str) -> Self {
        q_bytes(lit.as_bytes())
    }
    #[must_use]
    pub(crate) fn from_like_mode(pat: &str, escape: Option<char>, ci: bool) -> Self {
        let (mut parts, mut run, mut chars) = (Vec::new(), Vec::new(), pat.chars());
        let is_esc = |c: char| {
            escape.is_some_and(|e| {
                if ci {
                    c.to_lowercase().eq(e.to_lowercase())
                } else {
                    c == e
                }
            })
        };
        while let Some(ch) = chars.next() {
            let lit = if is_esc(ch) {
                chars.next()
            } else {
                (!matches!(ch, '%' | '_')).then_some(ch)
            };
            if let Some(c) =
                lit.filter(|&c| !ci || (c.is_ascii() && !matches!(c, 'i' | 'I' | 'k' | 'K')))
            {
                run.extend_from_slice(c.encode_utf8(&mut [0u8; 4]).as_bytes());
            } else {
                if run.len() >= 3 {
                    parts.push(q_bytes(&run));
                }
                run.clear();
            }
        }
        if run.len() >= 3 {
            parts.push(q_bytes(&run));
        }
        Self::and(parts)
    }
    #[must_use]
    pub(crate) fn from_regex(pat: &str) -> Self {
        let mut p = ReParser {
            ch: pat.chars().collect(),
            pos: 0,
            ci: false,
            dep: 0,
        };
        match p.alt() {
            Some(i) if p.pos == p.ch.len() => i.1,
            _ => Self::All,
        }
    }
}

#[cfg(any(feature = "query-core", test))]
fn combine_q(items: Vec<TrigramQuery>, and: bool) -> TrigramQuery {
    use TrigramQuery as Tq;
    let mut uniq = Vec::new();
    let mut push = |x: Tq| {
        if !uniq.contains(&x) {
            uniq.push(x);
        }
    };
    for it in items {
        match (and, it) {
            (true, Tq::None) => return Tq::None,
            (false, Tq::All) => return Tq::All,
            (true, Tq::All) | (false, Tq::None) => {}
            (true, Tq::And(s)) | (false, Tq::Or(s)) => s.into_iter().for_each(&mut push),
            (_, o) => push(o),
        }
    }
    match (uniq.len(), and) {
        (0, true) => Tq::All,
        (0, false) => Tq::None,
        (1, _) => uniq.pop().unwrap(),
        (_, true) => Tq::And(uniq),
        (_, false) => Tq::Or(uniq),
    }
}

#[cfg(any(feature = "query-core", test))]
fn q_bytes(b: &[u8]) -> TrigramQuery {
    let mut tris = Vec::new();
    collect_trigrams(b, &mut tris);
    TrigramQuery::and(tris.into_iter().map(TrigramQuery::Tri).collect())
}

#[cfg(any(feature = "query-core", test))]
const RE_MAX: usize = 32;
#[cfg(any(feature = "query-core", test))]
const RE_ANY: ReInfo = ReInfo(None, TrigramQuery::All);

#[cfg(any(feature = "query-core", test))]
#[derive(Clone)]
struct ReInfo(Option<Vec<Vec<u8>>>, TrigramQuery);
#[cfg(any(feature = "query-core", test))]
impl ReInfo {
    fn empty() -> Self {
        Self(Some(vec![Vec::new()]), TrigramQuery::All)
    }
    fn exact(mut v: Vec<Vec<u8>>) -> Self {
        v.sort();
        v.dedup();
        if v.is_empty() || v.len() > RE_MAX {
            return RE_ANY;
        }
        let q = TrigramQuery::or(v.iter().map(|b| q_bytes(b)).collect());
        Self(Some(v), q)
    }
    fn concat(a: Self, b: Self) -> Self {
        if let (Some(ea), Some(eb)) = (&a.0, &b.0)
            && ea.len().saturating_mul(eb.len()) <= RE_MAX
        {
            let mut v = Vec::with_capacity(ea.len() * eb.len());
            for x in ea {
                for y in eb {
                    v.push([x.as_slice(), y.as_slice()].concat());
                }
            }
            return Self::exact(v);
        }
        Self(None, TrigramQuery::and(vec![a.1, b.1]))
    }
    fn alt(a: Self, b: Self) -> Self {
        if let (Some(mut ea), Some(eb)) = (a.0, b.0)
            && ea.len() + eb.len() <= RE_MAX
        {
            ea.extend(eb);
            return Self::exact(ea);
        }
        Self(None, TrigramQuery::or(vec![a.1, b.1]))
    }
}

#[cfg(any(feature = "query-core", test))]
fn re_esc(c: char) -> Option<char> {
    match c {
        'n' => Some('\n'),
        'r' => Some('\r'),
        't' => Some('\t'),
        c if ".\\+*?()[]{}|^$/-".contains(c) => Some(c),
        _ => None,
    }
}

#[cfg(any(feature = "query-core", test))]
fn push_re_char(dst: &mut Vec<Vec<u8>>, c: char, ci: bool) -> bool {
    if ci && !c.is_ascii() {
        return false;
    }
    let ex: Option<&[u8]> = match (ci, c) {
        (true, 'k' | 'K') => Some("\u{212a}".as_bytes()),
        (true, 's' | 'S') => Some("\u{017f}".as_bytes()),
        _ => None,
    };
    if dst.len() + 1 + usize::from(ex.is_some()) > RE_MAX {
        return false;
    }
    dst.push(c.encode_utf8(&mut [0u8; 4]).as_bytes().to_vec());
    if let Some(b) = ex {
        dst.push(b.to_vec());
    }
    true
}

#[cfg(any(feature = "query-core", test))]
struct ReParser {
    ch: Vec<char>,
    pos: usize,
    ci: bool,
    dep: usize,
}
#[cfg(any(feature = "query-core", test))]
impl ReParser {
    fn peek(&self) -> Option<char> {
        self.ch.get(self.pos).copied()
    }
    fn next(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }
    fn ch_info(&self, c: char) -> ReInfo {
        let mut v = Vec::new();
        if push_re_char(&mut v, c, self.ci) {
            ReInfo::exact(v)
        } else {
            RE_ANY
        }
    }
    fn alt(&mut self) -> Option<ReInfo> {
        let saved = self.ci;
        let mut lhs = self.concat()?;
        while self.peek() == Some('|') {
            self.pos += 1;
            self.ci |= saved;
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
                    self.pos += 1 + usize::from(self.ch.get(self.pos + 1) == Some(&'?'));
                    a = match q {
                        '?' => ReInfo::alt(ReInfo::empty(), a),
                        '*' => RE_ANY,
                        _ => ReInfo(None, a.1),
                    };
                }
                '{' => {
                    let mut i = self.pos + 1;
                    let d0 = i;
                    while self.ch.get(i).is_some_and(char::is_ascii_digit) {
                        i += 1;
                    }
                    if i == d0 {
                        return None;
                    }
                    if self.ch.get(i) == Some(&',') {
                        i += 1;
                        while self.ch.get(i).is_some_and(char::is_ascii_digit) {
                            i += 1;
                        }
                    }
                    if self.ch.get(i) != Some(&'}') {
                        return None;
                    }
                    self.pos = i + 1 + usize::from(self.ch.get(i + 1) == Some(&'?'));
                    a = RE_ANY;
                }
                _ => break,
            }
        }
        Some(a)
    }
    fn atom(&mut self) -> Option<ReInfo> {
        match self.next()? {
            '.' => Some(RE_ANY),
            '^' | '$' => Some(ReInfo::empty()),
            '\\' => match self.next()? {
                'A' | 'z' | 'Z' => Some(ReInfo::empty()),
                'b' | 'B' => (self.peek() != Some('{')).then(ReInfo::empty),
                'd' | 'D' | 'w' | 'W' | 's' | 'S' => Some(RE_ANY),
                'p' | 'P' => {
                    if self.peek() == Some('{') {
                        self.pos += 1;
                        while self.next()? != '}' {}
                    } else {
                        self.next()?;
                    }
                    Some(RE_ANY)
                }
                c => Some(self.ch_info(re_esc(c)?)),
            },
            '(' => self.group(),
            '[' => self.class(),
            c => Some(self.ch_info(c)),
        }
    }
    fn group(&mut self) -> Option<ReInfo> {
        (self.dep < RE_MAX).then_some(())?;
        self.dep += 1;
        let saved = self.ci;
        if self.peek() == Some('?') {
            self.pos += 1;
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
                        self.ci = nci;
                        break;
                    }
                    _ => return None,
                }
            }
        }
        let inner = self.alt()?;
        (self.next() == Some(')')).then_some(())?;
        self.ci = saved;
        self.dep -= 1;
        Some(inner)
    }
    fn class(&mut self) -> Option<ReInfo> {
        let neg = self.peek() == Some('^');
        self.pos += usize::from(neg);
        let (mut it, mut unk, mut first) = (Vec::new(), neg, true);
        while let Some(c) = self.next() {
            if c == ']' && !first {
                return Some(if unk || it.is_empty() {
                    RE_ANY
                } else {
                    ReInfo::exact(it)
                });
            }
            if c == '[' || (matches!(c, '&' | '-' | '~') && self.peek() == Some(c)) {
                return None;
            }
            first = false;
            let lo = if c == '\\' {
                let ec = self.next()?;
                if re_esc(ec).is_none() && !matches!(ec, 'd' | 'D' | 'w' | 'W' | 's' | 'S') {
                    return None;
                }
                unk = true;
                None
            } else {
                Some(c)
            };
            if self.peek() == Some('-') && self.ch.get(self.pos + 1).is_some_and(|&n| n != ']') {
                self.pos += 1;
                let hi = self.next()?;
                if hi == '[' {
                    return None;
                }
                if hi == '\\' {
                    let ec = self.next()?;
                    re_esc(ec)?;
                    unk = true;
                } else if !unk
                    && let Some(a) = lo
                    && a.is_ascii()
                    && hi.is_ascii()
                    && a <= hi
                {
                    for b in a as u8..=hi as u8 {
                        if !push_re_char(&mut it, b as char, self.ci) {
                            unk = true;
                            break;
                        }
                    }
                } else {
                    unk = true;
                }
            } else if !unk
                && let Some(ch) = lo
                && !push_re_char(&mut it, ch, self.ci)
            {
                unk = true;
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// BM25F Multi-Segment Scoring & In-Memory Delta (`MemSearchDelta`)
// ---------------------------------------------------------------------------

/// Ranking and filtering options for [`super::ReadTx::search`] BM25F queries.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchOptions {
    /// Optional maximum number of top-ranked hits to return.
    pub limit: Option<usize>,
    /// BM25F term-frequency saturation parameter (`k1`, default `1.2`).
    pub k1: f64,
    /// BM25F field-length normalization parameter (`b` in `[0, 1]`, default `0.75`).
    pub b: f64,
    /// Optional per-field BM25F weights overriding the index's configured `col_weights`.
    pub field_weights: Vec<f64>,
    /// When `true`, every query token must appear in at least one indexed field (AND semantics).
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
pub(crate) struct Bm25fDocInput<K> {
    pub(crate) key: K,
    pub(crate) field_lens: Vec<f64>,
    pub(crate) term_field_tfs: Vec<(usize, usize, u32)>,
}
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ScoredDoc<K> {
    pub(crate) key: K,
    pub(crate) score: f64,
}

#[must_use]
pub(crate) fn bm25f_merge_hits<K: Ord>(
    total_docs: u64,
    term_dfs: &[u64],
    avg_field_lens: &[f64],
    candidates: impl IntoIterator<Item = Bm25fDocInput<K>>,
    opts: &SearchOptions,
) -> Vec<ScoredDoc<K>> {
    if total_docs == 0 || term_dfs.is_empty() {
        return Vec::new();
    }
    let n = total_docs as f64;
    let k1 = if opts.k1.is_finite() {
        opts.k1.max(0.0)
    } else {
        1.2
    };
    let b = if opts.b.is_finite() {
        opts.b.clamp(0.0, 1.0)
    } else {
        0.75
    };
    let idf = |df: u64| {
        let df_c = df.min(total_docs) as f64;
        libm::log(1.0 + ((n - df_c + 0.5) / (df_c + 0.5)).max(0.0))
    };
    let idfs: Vec<f64> = term_dfs.iter().map(|&df| idf(df)).collect();
    let fin =
        |s: &[f64], i: usize, d: f64| s.get(i).copied().filter(|x| x.is_finite()).unwrap_or(d);
    let (mut eff, mut hits) = (vec![0.0f64; term_dfs.len()], Vec::new());
    for doc in candidates {
        eff.fill(0.0);
        for &(ti, fi, tf) in &doc.term_field_tfs {
            if ti >= eff.len() || tf == 0 {
                continue;
            }
            let w = fin(&opts.field_weights, fi, 1.0).max(0.0);
            let dl = fin(&doc.field_lens, fi, 0.0).max(0.0);
            let avg = fin(avg_field_lens, fi, 0.0);
            let ratio = if avg > 0.0 { dl / avg } else { 1.0 };
            eff[ti] += w * f64::from(tf) / ((1.0 - b) + b * ratio).max(1e-9);
        }
        if opts.require_all_terms && eff.iter().any(|&v| v <= 0.0) {
            continue;
        }
        let mut score = 0.0;
        for (&i, &t) in idfs.iter().zip(&eff) {
            if t > 0.0 {
                score += if t.is_infinite() { i } else { i * t / (k1 + t) };
            }
        }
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

#[cfg(any(feature = "query-core", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MemTrigramResult {
    All,
    Keys(BTreeSet<Vec<u8>>),
}
#[derive(Debug, Clone)]
struct MemDocEntry {
    field_lens: Vec<u32>,
    terms: Vec<String>,
    #[cfg(any(feature = "query-core", test))]
    trigrams: Vec<u32>,
}

#[derive(Debug, Clone)]
pub(crate) struct MemSearchDelta {
    field_count: usize,
    docs: BTreeMap<Vec<u8>, MemDocEntry>,
    term_postings: MemPostMap,
    #[cfg(any(feature = "query-core", test))]
    trigram_postings: BTreeMap<u32, BTreeSet<Vec<u8>>>,
    field_len_sums: Vec<u64>,
}

impl MemSearchDelta {
    #[must_use]
    pub(crate) fn new(field_count: usize) -> Self {
        Self {
            field_count,
            docs: BTreeMap::new(),
            term_postings: BTreeMap::new(),
            #[cfg(any(feature = "query-core", test))]
            trigram_postings: BTreeMap::new(),
            field_len_sums: vec![0u64; field_count],
        }
    }
    #[must_use]
    pub(crate) fn contains_doc(&self, k: &[u8]) -> bool {
        self.docs.contains_key(k)
    }
    #[must_use]
    pub(crate) fn term_df(&self, tok: &str) -> u64 {
        self.term_postings.get(tok).map_or(0, |m| m.len() as u64)
    }
    #[must_use]
    pub(crate) fn field_len_sums(&self) -> &[u64] {
        &self.field_len_sums
    }

    pub(crate) fn upsert_doc(&mut self, doc_key: Vec<u8>, field_texts: &[&str]) {
        self.remove_doc(&doc_key);
        let fc = self.field_count;
        let (mut flens, mut terms) = (vec![0u32; fc], Vec::new());
        #[cfg(any(feature = "query-core", test))]
        let mut tris = Vec::new();
        let (mut tbuf, mut tfm) = (Vec::new(), BTreeMap::<String, u32>::new());
        for (fi, &text) in field_texts.iter().take(fc).enumerate() {
            let dl = tokenize_field_tfs(text, &mut tbuf, &mut tfm);
            flens[fi] = dl;
            self.field_len_sums[fi] = self.field_len_sums[fi].saturating_add(u64::from(dl));
            for (tok, &tf) in &tfm {
                terms.push(tok.clone());
                let p = self.term_postings.entry(tok.clone()).or_default();
                p.entry(doc_key.clone()).or_default().push((fi, tf));
            }
            #[cfg(any(feature = "query-core", test))]
            collect_trigrams(text.as_bytes(), &mut tris);
        }
        terms.sort();
        terms.dedup();
        #[cfg(any(feature = "query-core", test))]
        {
            tris.sort_unstable();
            tris.dedup();
            for &tri in &tris {
                self.trigram_postings
                    .entry(tri)
                    .or_default()
                    .insert(doc_key.clone());
            }
        }
        let entry = MemDocEntry {
            field_lens: flens,
            terms,
            #[cfg(any(feature = "query-core", test))]
            trigrams: tris,
        };
        self.docs.insert(doc_key, entry);
    }

    pub(crate) fn remove_doc(&mut self, doc_key: &[u8]) -> bool {
        let Some(old) = self.docs.remove(doc_key) else {
            return false;
        };
        for (s, dl) in self.field_len_sums.iter_mut().zip(old.field_lens) {
            *s = s.saturating_sub(u64::from(dl));
        }
        for tok in old.terms {
            if let Some(p) = self.term_postings.get_mut(&tok) {
                p.remove(doc_key);
                if p.is_empty() {
                    self.term_postings.remove(&tok);
                }
            }
        }
        #[cfg(any(feature = "query-core", test))]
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

    #[cfg(any(feature = "query-core", test))]
    #[must_use]
    pub(crate) fn eval_trigram(&self, query: &TrigramQuery) -> MemTrigramResult {
        use MemTrigramResult as Mtr;
        use TrigramQuery as Tq;
        match query {
            Tq::All => Mtr::All,
            Tq::None => Mtr::Keys(BTreeSet::new()),
            Tq::Tri(t) => Mtr::Keys(self.trigram_postings.get(t).cloned().unwrap_or_default()),
            Tq::And(ch) => {
                let mut acc = Mtr::All;
                for c in ch {
                    acc = match (acc, self.eval_trigram(c)) {
                        (Mtr::All, s) | (s, Mtr::All) => s,
                        (Mtr::Keys(a), Mtr::Keys(b)) => {
                            Mtr::Keys(a.intersection(&b).cloned().collect())
                        }
                    };
                    if matches!(&acc, Mtr::Keys(k) if k.is_empty()) {
                        break;
                    }
                }
                acc
            }
            Tq::Or(ch) => {
                let mut acc = BTreeSet::new();
                for c in ch {
                    match self.eval_trigram(c) {
                        Mtr::All => return Mtr::All,
                        Mtr::Keys(k) => acc.extend(k),
                    }
                }
                Mtr::Keys(acc)
            }
        }
    }

    #[must_use]
    pub(crate) fn eval_terms(
        &self,
        tokens: &[String],
        require_all: bool,
    ) -> Vec<Bm25fDocInput<Vec<u8>>> {
        if tokens.is_empty() || self.docs.is_empty() {
            return Vec::new();
        }
        let mut by_doc: BTreeMap<&[u8], Vec<(usize, usize, u32)>> = BTreeMap::new();
        for (ti, tok) in tokens.iter().enumerate() {
            let Some(post) = self.term_postings.get(tok) else {
                if require_all {
                    return Vec::new();
                }
                continue;
            };
            for (k, field_tfs) in post {
                let dst = by_doc.entry(k.as_slice()).or_default();
                for &(fi, tf) in field_tfs {
                    dst.push((ti, fi, tf));
                }
            }
        }
        let mut out = Vec::new();
        for (k, tfs) in by_doc {
            if !require_all || all_terms_hit(tokens.len(), &tfs) {
                let lens = self.docs[k]
                    .field_lens
                    .iter()
                    .map(|&l| f64::from(l))
                    .collect();
                out.push(Bm25fDocInput {
                    key: k.to_vec(),
                    field_lens: lens,
                    term_field_tfs: tfs,
                });
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::{OwnedReadAt, StoreVfs, WriteAt};
    use crate::ops::store::test_vfs::MemStoreVfs;
    use alloc::format;

    fn open_bytes(bytes: Vec<u8>, seg_id: Option<u64>, sty_id: Option<u64>) -> SidxRes<SidxReader> {
        let ra: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(bytes.into()));
        SidxReader::open(ra, seg_id, sty_id)
    }

    fn cands_vec(c: CandidateDocs) -> Vec<u32> {
        match c {
            CandidateDocs::All(n) => (0..n).collect(),
            CandidateDocs::Docs(v) => v,
        }
    }

    #[test]
    fn roundtrip_empty_and_single_doc_and_all_block_boundaries() {
        let sizes: &[usize] = if cfg!(miri) {
            &[0, 1, 129]
        } else {
            &[0, 1, 127, 128, 129, 512]
        };
        for &n in sizes {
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
            let buf = SidxWriter::write_to_vec(&spec, &docs).unwrap();
            f.write_all_at(0, &buf).unwrap();
            let ro = vfs.open_read_only("SRCH-000000000000000a.sidx").unwrap();
            assert_eq!(ro.len(), buf.len() as u64);
            let reader = SidxReader::open(Arc::from(ro), Some(10), Some(20)).unwrap();
            reader.verify().unwrap();
            assert_eq!(reader.header().doc_count, n as u32);
            assert_eq!(reader.field_count().unwrap(), 1);
            if n > 0 {
                let mut sums = [0.0f64; 1];
                reader.sum_doc_lens(core::iter::once(0), &mut sums).unwrap();
                assert!(sums[0] >= 2.0);
                assert_eq!(
                    reader
                        .eval_col_fulltext_and("COMMONWORD", None)
                        .unwrap()
                        .len(),
                    n
                );
                let exp_rare: Vec<u32> = (0..n as u32).filter(|d| d % 17 == 0).collect();
                assert_eq!(
                    reader.eval_col_fulltext_and("raretoken", None).unwrap(),
                    exp_rare
                );
                let exp_and: Vec<u32> = (0..n as u32)
                    .filter(|d| d % 3 == 0 && d % 17 == 0)
                    .collect();
                assert_eq!(
                    reader
                        .eval_col_fulltext_and("ALPHABETA raretoken", None)
                        .unwrap(),
                    exp_and
                );
                assert!(
                    reader
                        .eval_col_fulltext_and("neverpresentxyz", None)
                        .unwrap()
                        .is_empty()
                );
                assert_eq!(
                    cands_vec(
                        reader
                            .eval_trigram(&TrigramQuery::from_contains("raretoken"))
                            .unwrap()
                    ),
                    exp_rare
                );
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)] // Safe-Rust 2,000-doc dense bitset scale test; runs natively & under ASan.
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
        assert_eq!(cands_vec(reader.eval_trigram(&both_q).unwrap()), exp_both);

        let entry = reader.lookup_term(b"denseblk").unwrap().unwrap();
        assert_eq!(
            entry.doc_freq as usize,
            (0..n).filter(|&i| is_dense(i)).count()
        );
        let postings = reader.load(2, reader.trailer.postings, "postings").unwrap();
        let full_blocks = entry.doc_freq as usize / 128;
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
            .trailer;

        assert!(matches!(
            open_bytes(clean.clone(), Some(78), Some(88)),
            Err(Corrupt(_))
        ));
        assert!(matches!(
            open_bytes(clean.clone(), Some(77), Some(89)),
            Err(Corrupt(_))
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
                Err(Corrupt(_) | ChecksumMismatch(_)) => {}
                Ok(r) => assert!(
                    matches!(r.verify(), Err(Corrupt(_) | ChecksumMismatch(_))),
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
        let mut delta = MemSearchDelta::new(1);
        for (i, &s) in corpus.iter().enumerate() {
            delta.upsert_doc(vec![i as u8], &[s]);
        }
        let eval_keys = |q: &TrigramQuery| -> BTreeSet<usize> {
            match delta.eval_trigram(q) {
                MemTrigramResult::All => (0..corpus.len()).collect(),
                MemTrigramResult::Keys(ks) => ks.into_iter().map(|k| k[0] as usize).collect(),
            }
        };

        assert!(eval_keys(&TrigramQuery::from_like_mode("%World%", None, false)).contains(&0));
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
    fn adversarial_zero_fn_and_wire_hardening_regressions() {
        // P0 #1-#5: Unicode case-fold, multi-char escapes, nested/escaped classes,
        // group-scoped (?-i), and case-insensitive LIKE ESCAPE.
        let docs = [
            "Kelvin",
            "baİ",
            "ſtop",
            "Abcd",
            "afoo",
            "foo",
            "a{3}",
            "aÜBER",
            "xyz%",
            "(?-i)ÜBER",
        ];
        let mut d = MemSearchDelta::new(1);
        for (i, &s) in docs.iter().enumerate() {
            d.upsert_doc(vec![i as u8], &[s]);
        }
        let hits = |q: &TrigramQuery| -> BTreeSet<usize> {
            match d.eval_trigram(q) {
                MemTrigramResult::All => (0..docs.len()).collect(),
                MemTrigramResult::Keys(ks) => ks.into_iter().map(|k| k[0] as usize).collect(),
            }
        };
        assert!(hits(&TrigramQuery::from_like_mode("%kelvin%", None, true)).contains(&0));
        assert!(hits(&TrigramQuery::from_like_mode("%bai%", None, true)).contains(&1));
        assert!(hits(&TrigramQuery::from_like_mode("xyzA%", Some('a'), true)).contains(&8));
        assert!(hits(&TrigramQuery::from_regex("(?i)kelvin")).contains(&0));
        assert!(hits(&TrigramQuery::from_regex("(?i)stop")).contains(&2));
        assert!(hits(&TrigramQuery::from_regex("(?i)[a-z]top")).contains(&2));
        assert!(hits(&TrigramQuery::from_regex(r"\x41bcd")).contains(&3));
        assert!(hits(&TrigramQuery::from_regex(r"\pLfoo")).contains(&4));
        assert!(hits(&TrigramQuery::from_regex(r"\b{start}foo")).contains(&5));
        assert!(hits(&TrigramQuery::from_regex(r"\Qa{3}\E")).contains(&6));
        assert!(hits(&TrigramQuery::from_regex(r"(?i)\Q(?-i)\Eüber")).contains(&9));
        assert!(hits(&TrigramQuery::from_regex("[[:alpha:]]foo")).contains(&4));
        assert!(hits(&TrigramQuery::from_regex(r"[a-z&&[^c]]foo")).contains(&4));
        assert!(hits(&TrigramQuery::from_regex(r"[\n-z]foo")).contains(&4));
        assert!(hits(&TrigramQuery::from_regex("(?i)((?-i)a)über")).contains(&7));
        assert!(hits(&TrigramQuery::from_regex("(?i)(?:(?-i)a)über")).contains(&7));
        #[cfg(feature = "query-core")]
        {
            use regex_automata::nfa::thompson::pikevm::PikeVM;
            for pat in [
                "(?i)kelvin",
                "(?i)stop",
                "(?i)[a-z]top",
                r"\x41bcd",
                r"\pLfoo",
                r"\b{start}foo",
                "[[:alpha:]]foo",
                r"[a-z&&[^c]]foo",
                r"[\n-z]foo",
                "(?i)((?-i)a)über",
                "(?i)(?:(?-i)a)über",
            ] {
                let vm = PikeVM::new(pat).unwrap();
                let mut cache = vm.create_cache();
                let cands = hits(&TrigramQuery::from_regex(pat));
                for (i, &doc) in docs.iter().enumerate() {
                    if vm.is_match(&mut cache, doc) {
                        assert!(
                            cands.contains(&i),
                            "adversarial regex FN: pat={pat} doc={doc}"
                        );
                    }
                }
            }
        }

        // P0 #6: OOM amplification bomb in decode_postings rejected before allocating.
        let mut bomb_post = vec![0u8; 64];
        for b in 0..8usize {
            bomb_post[b * 8..b * 8 + 4].copy_from_slice(&((b as u32) * 128 + 127).to_le_bytes());
        }
        assert!(matches!(
            decode_postings(&bomb_post, 0, 1024, u32::MAX, false, None),
            Err(Corrupt(_))
        ));

        // P1 #7: all-zero 256B term_dict block rejected by verify().
        assert!(matches!(
            scan_term_block(&[0u8; 256], true, |_, _| Ok(true)),
            Err(Corrupt(_))
        ));

        // P0-2 (Wave 2b): non-quantifier `{...}` containing `|` must fall back to `All`.
        assert_eq!(TrigramQuery::from_regex("abcd{x|y}ef"), TrigramQuery::All);
        assert_eq!(TrigramQuery::from_regex("abcd{x|y}"), TrigramQuery::All);
        assert_eq!(
            TrigramQuery::from_regex("abcd{1,2x|y}ef"),
            TrigramQuery::All
        );
        assert_eq!(TrigramQuery::from_regex("abcd{,2}"), TrigramQuery::All);
        assert_ne!(TrigramQuery::from_regex("abcd{2,3}"), TrigramQuery::All);

        // P2-1 (Wave 2b): huge `field_weights` overflowing to `+inf` must not produce NaN.
        let inf_hits = bm25f_merge_hits(
            2,
            &[1],
            &[3.0],
            vec![Bm25fDocInput {
                key: 1u32,
                field_lens: vec![3.0],
                term_field_tfs: vec![(0, 0, 2)],
            }],
            &SearchOptions {
                field_weights: vec![f64::MAX],
                ..SearchOptions::default()
            },
        );
        assert_eq!(inf_hits.len(), 1);
        assert!(inf_hits[0].score.is_finite() && inf_hits[0].score > 0.0);

        // P1 #8: field_count == 0 in norms and unknown mode flag rejected.
        let mut bad_hdr = SearchSegmentHeader {
            mode_flags: 1 << 2,
            segment_id: 1,
            bound_sty_id: 1,
            min_seq: 1,
            max_seq: 1,
            doc_count: 1,
            index_id: 1,
            term_cnt: 0,
            tri_cnt: 0,
        };
        assert!(matches!(
            SearchSegmentHeader::decode(&bad_hdr.encode()),
            Err(Corrupt(_))
        ));
        bad_hdr.mode_flags = MODE_HAS_TERMS;
        let zero_norms = vec![0u8; 64];
        let mut craft = bad_hdr.encode().to_vec();
        let sp = append_section(&mut craft, &zero_norms).unwrap();
        let trl = SearchSegmentTrailer {
            sbbf: SectionSpan::default(),
            term_dict: SectionSpan::default(),
            trigram_dict: SectionSpan::default(),
            postings: sp,
            total_file_bytes: (craft.len() + 64) as u64,
        };
        craft.extend_from_slice(&trl.encode());
        let r = open_bytes(craft, Some(1), Some(1)).unwrap();
        assert!(matches!(r.field_count(), Err(Corrupt(_))));

        // P1 #10: df > N and NaN options still emit matches with positive score.
        let cands = vec![Bm25fDocInput {
            key: 1u32,
            field_lens: vec![3.0],
            term_field_tfs: vec![(0, 0, 2)],
        }];
        let opts = SearchOptions {
            k1: f64::NAN,
            b: f64::NAN,
            ..SearchOptions::default()
        };
        let hits_bm = bm25f_merge_hits(2, &[5], &[3.0], cands, &opts);
        assert_eq!(hits_bm.len(), 1);
        assert!(hits_bm[0].score > 0.0);

        // P2 #11: >128B token streaming guard drops overlong token without buffering it.
        let mut big = "a".repeat(20_000);
        big.push_str(" ok");
        let mut toks = Vec::new();
        tokenize_utf8(&big, &mut toks);
        assert_eq!(toks, vec![String::from("ok")]);

        // P2 #12: All(0) intersect Docs(...) is All(0).
        assert_eq!(
            CandidateDocs::All(0).intersect(CandidateDocs::Docs(vec![1, 2])),
            CandidateDocs::All(0)
        );
    }

    #[test]
    fn mem_search_delta_upsert_overwrite_remove_parity() {
        let mut d = MemSearchDelta::new(2);
        d.upsert_doc(b"k1".to_vec(), &["rust engine", "fast storage"]);
        d.upsert_doc(b"k2".to_vec(), &["python script", "slow storage"]);
        assert!(d.contains_doc(b"k1"));
        assert_eq!((d.term_df("storage"), d.term_df("rust")), (2, 1));

        d.upsert_doc(b"k1".to_vec(), &["zig compiler", "fast binary"]);
        assert_eq!(
            (d.term_df("rust"), d.term_df("storage"), d.term_df("zig")),
            (0, 1, 1)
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
        assert_eq!(d.field_len_sums(), &[2, 2]);
        let hits = d.eval_terms(&[String::from("zig"), String::from("binary")], true);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].key, b"k1");
    }
}
