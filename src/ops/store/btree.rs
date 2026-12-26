//! Unified 16 KiB Copy-on-Write slotted B+Tree (`INDEX-{id:016x}.idx`) with fence-key common
//! prefix compression, 4-byte `norm_prefix_be` search hints, parental masked CRC32C checks,
//! `FreeBitmap` page allocation, and MVCC `PendingFree` reclamation.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::host::{ReadAt, StoreFile};
use crate::io::checksum::{Crc32c, mask_crc32c};

use super::wire::{
    MAX_PAGE_SIZE_EXP, MIN_PAGE_SIZE_EXP, encode_mvcc_key, split_mvcc_key,
    try_reserve_exact_checked, wire_usize,
};
use super::{CommitSeq, DbError, PageId, TableId};

/// Owned `(key, value)` entry pair in a CoW B+Tree.
pub(crate) type KvEntry = (Vec<u8>, Vec<u8>);
/// Owned `(user_key, commit_seq, value)` visible MVCC entry.
pub(crate) type MvccEntry = (Vec<u8>, CommitSeq, Vec<u8>);
type PagePtr = (PageId, u32);
type BranchSep = (PageId, u32, Vec<u8>);
type BranchContents = (Vec<BranchSep>, PagePtr);
type PendingFreeScan = (Vec<PageId>, Vec<(CommitSeq, PageId)>);

/// Fixed 64-byte `BTreePageHeader` size at offset `0x0000` of every `INDEX-*.idx` page.
pub(crate) const PAGE_HEADER_LEN: usize = 64;
/// 4-byte ASCII magic prefix for every `DBPG` page header.
pub(crate) const PAGE_MAGIC: [u8; 4] = *b"DBPG";

const SLOT_LEN: usize = 8;
const BRANCH_PTR_LEN: usize = 16;
const MAX_TREE_LEVEL: u8 = 32;
const MAX_COMMON_PREFIX_LEN: usize = 256;
const KIND_LEAF: u8 = 1;
const KIND_BRANCH: u8 = 2;
const KIND_FREE_BITMAP: u8 = 3;
const KIND_HEADER: u8 = 4;
const DOMAIN_META: u8 = 0;

/// Logical B+Tree domain stored inside an `INDEX-{id:016x}.idx` page header.
#[allow(dead_code)] // Catalog & SecIdx are frozen M4.2a/b domains.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum PageDomain {
    Catalog = 1,
    Pk = 2,
    SecIdx = 3,
    PendingFree = 4,
}

impl PageDomain {
    const fn root_index(self) -> usize {
        match self {
            Self::Catalog => 0,
            Self::Pk => 1,
            Self::SecIdx => 2,
            Self::PendingFree => 4,
        }
    }
}

/// Five CoW root `(page_id, parental_crc32c_masked)` pairs anchored in `CURRENT`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct CowRoots {
    pub pages: [PageId; 5],
    pub crcs: [u32; 5],
}

impl CowRoots {
    #[inline]
    pub(crate) const fn root(&self, idx: usize) -> (PageId, u32) {
        (self.pages[idx], self.crcs[idx])
    }
    #[inline]
    pub(crate) const fn set_root(&mut self, idx: usize, root: (PageId, u32)) {
        (self.pages[idx], self.crcs[idx]) = root;
    }
}

#[derive(Clone, Copy)]
struct WriteCtx {
    domain: PageDomain,
    born_seq: CommitSeq,
}

#[derive(Clone, Copy)]
struct PageHeader {
    kind: u8,
    domain: u8,
    level: u8,
    page_id: PageId,
    slot_count: u16,
    heap_free_start: u16,
    heap_free_end: u16,
    common_prefix: (u16, u16),
    right_most: (PageId, u32),
}

#[derive(Clone, Copy)]
struct SlotEntry {
    off: u16,
    klen: u16,
    hint: u32,
}

fn ensure_idx(ok: bool, msg: &'static str) -> Result<(), DbError> {
    ok.then_some(()).ok_or(DbError::CorruptIndex(msg))
}
fn u16_le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}
fn u32_le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u32_be(b: &[u8], o: usize) -> u32 {
    u32::from_be_bytes(b[o..o + 4].try_into().unwrap())
}
fn u64_le(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn norm_prefix_be(suf: &[u8]) -> u32 {
    let mut b = [0u8; 4];
    let n = suf.len().min(4);
    b[..n].copy_from_slice(&suf[..n]);
    u32::from_be_bytes(b)
}
fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    a.iter()
        .zip(b)
        .take(MAX_COMMON_PREFIX_LEN)
        .take_while(|(x, y)| x == y)
        .count()
}
fn compute_page_crc(page: &[u8]) -> u32 {
    let mut c = Crc32c::new();
    c.update(&page[..60]);
    c.update(&page[PAGE_HEADER_LEN..]);
    mask_crc32c(c.finalize())
}
fn page_size_from_exp(exp: u8) -> Result<usize, DbError> {
    let ok = (MIN_PAGE_SIZE_EXP..=MAX_PAGE_SIZE_EXP).contains(&exp);
    ensure_idx(ok, "invalid page_size_exp")?;
    Ok(1usize << exp)
}
fn join_bytes(a: &[u8], b: &[u8]) -> Result<Vec<u8>, DbError> {
    let mut out = Vec::new();
    let len = a.len().checked_add(b.len()).ok_or(DbError::OutOfMemory)?;
    try_reserve_exact_checked(&mut out, len)?;
    out.extend_from_slice(a);
    out.extend_from_slice(b);
    Ok(out)
}
fn copy_vec(src: &[u8]) -> Result<Vec<u8>, DbError> {
    let mut v = Vec::new();
    try_reserve_exact_checked(&mut v, src.len())?;
    v.extend_from_slice(src);
    Ok(v)
}

impl PageHeader {
    const fn blank(kind: u8, domain: u8, level: u8, pid: PageId, ps: usize) -> Self {
        Self {
            kind,
            domain,
            level,
            page_id: pid,
            slot_count: 0,
            heap_free_start: PAGE_HEADER_LEN as u16,
            heap_free_end: ps as u16,
            common_prefix: (0, 0),
            right_most: (0, 0),
        }
    }

    fn encode_into(&self, p: &mut [u8], seq: CommitSeq, lo: (u16, u16), hi: (u16, u16)) -> u32 {
        p[0..4].copy_from_slice(&PAGE_MAGIC);
        (p[4], p[5], p[6], p[7]) = (self.kind, self.domain, self.level, 0);
        p[8..16].copy_from_slice(&self.page_id.to_le_bytes());
        p[16..24].copy_from_slice(&seq.to_le_bytes());
        p[24..28].fill(0);
        let u16s = [
            self.slot_count,
            0,
            self.heap_free_start,
            self.heap_free_end,
            self.common_prefix.0,
            self.common_prefix.1,
            lo.0,
            lo.1,
            hi.0,
            hi.1,
        ];
        for (i, v) in u16s.iter().enumerate() {
            p[28 + i * 2..30 + i * 2].copy_from_slice(&v.to_le_bytes());
        }
        p[48..56].copy_from_slice(&self.right_most.0.to_le_bytes());
        p[56..60].copy_from_slice(&self.right_most.1.to_le_bytes());
        let crc = compute_page_crc(p);
        p[60..64].copy_from_slice(&crc.to_le_bytes());
        crc
    }

    fn decode_verified(
        page: &[u8],
        exp_pid: PageId,
        exp_crc: Option<u32>,
    ) -> Result<Self, DbError> {
        ensure_idx(page.len() >= PAGE_HEADER_LEN, "truncated B+Tree page")?;
        let stored = u32_le(page, 60);
        if exp_crc.is_some_and(|e| stored != e) {
            return Err(DbError::ChecksumMismatch(
                "B+Tree parental page CRC mismatch",
            ));
        }
        if compute_page_crc(page) != stored {
            return Err(DbError::ChecksumMismatch("B+Tree page CRC32C mismatch"));
        }
        let (kind, domain, level, flags) = (page[4], page[5], page[6], page[7]);
        let meta_ok = page[0..4] == PAGE_MAGIC
            && (KIND_LEAF..=KIND_HEADER).contains(&kind)
            && domain <= PageDomain::PendingFree as u8
            && level <= MAX_TREE_LEVEL
            && flags == 0;
        ensure_idx(meta_ok, "invalid DBPG header metadata")?;
        let page_id = u64_le(page, 8);
        ensure_idx(page_id == exp_pid, "misdirected DBPG page_id")?;
        let (sc, hfs, hfe) = (u16_le(page, 28), u16_le(page, 32), u16_le(page, 34));
        let rm = (u64_le(page, 48), u32_le(page, 56));
        if kind == KIND_LEAF || kind == KIND_BRANCH {
            let min_s = PAGE_HEADER_LEN + usize::from(sc) * SLOT_LEN;
            let bounds_ok = usize::from(hfs) >= min_s
                && hfs <= hfe
                && usize::from(hfe) <= page.len()
                && (kind != KIND_LEAF || (level == 0 && rm.0 == 0))
                && (kind != KIND_BRANCH || (level > 0 && rm.0 > 0));
            ensure_idx(bounds_ok, "invalid DBPG slotted bounds")?;
        }
        Ok(Self {
            kind,
            domain,
            level,
            page_id,
            slot_count: sc,
            heap_free_start: hfs,
            heap_free_end: hfe,
            common_prefix: (u16_le(page, 36), u16_le(page, 38)),
            right_most: rm,
        })
    }

    fn common_prefix<'a>(&self, page: &'a [u8]) -> Result<&'a [u8], DbError> {
        let (s, len) = (
            usize::from(self.common_prefix.0),
            usize::from(self.common_prefix.1),
        );
        if len == 0 {
            return Ok(&[]);
        }
        ensure_idx(s >= PAGE_HEADER_LEN && s + len <= page.len(), "span OOB")?;
        Ok(&page[s..s + len])
    }

    fn slot(&self, page: &[u8], idx: usize) -> Result<SlotEntry, DbError> {
        ensure_idx(idx < usize::from(self.slot_count), "DBPG slot OOB")?;
        let o = PAGE_HEADER_LEN + idx * SLOT_LEN;
        Ok(SlotEntry {
            off: u16_le(page, o),
            klen: u16_le(page, o + 2),
            hint: u32_be(page, o + 4),
        })
    }
}

fn leaf_slot(page: &[u8], s: SlotEntry) -> Result<(&[u8], &[u8]), DbError> {
    let (st, ke) = (usize::from(s.off), usize::from(s.off) + usize::from(s.klen));
    ensure_idx(st >= PAGE_HEADER_LEN && ke + 2 <= page.len(), "leaf OOB")?;
    let ve = ke + 2 + usize::from(u16_le(page, ke));
    ensure_idx(ve <= page.len(), "leaf val OOB")?;
    Ok((&page[st..ke], &page[ke + 2..ve]))
}

fn branch_slot(page: &[u8], s: SlotEntry) -> Result<(PageId, u32, &[u8]), DbError> {
    let st = usize::from(s.off);
    let (ks, ke) = (
        st + BRANCH_PTR_LEN,
        st + BRANCH_PTR_LEN + usize::from(s.klen),
    );
    ensure_idx(st >= PAGE_HEADER_LEN && ke <= page.len(), "branch OOB")?;
    let (cp, cc, res) = (
        u64_le(page, st),
        u32_le(page, st + 8),
        u32_le(page, st + 12),
    );
    ensure_idx(cp != 0 && res == 0, "bad branch child")?;
    Ok((cp, cc, &page[ks..ke]))
}

fn lower_bound_slot(hdr: &PageHeader, page: &[u8], target: &[u8]) -> Result<usize, DbError> {
    let n = usize::from(hdr.slot_count);
    if n == 0 {
        return Ok(0);
    }
    let pfx = hdr.common_prefix(page)?;
    if !pfx.is_empty() {
        let cl = target.len().min(pfx.len());
        match target[..cl].cmp(&pfx[..cl]) {
            Ordering::Less => return Ok(0),
            Ordering::Greater => return Ok(n),
            Ordering::Equal if target.len() < pfx.len() => return Ok(0),
            Ordering::Equal => {}
        }
    }
    let (tsuf, is_br) = (&target[pfx.len()..], hdr.kind == KIND_BRANCH);
    let thint = norm_prefix_be(tsuf);
    let (mut lo, mut hi) = (0usize, n);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let sl = hdr.slot(page, mid)?;
        let ord = match sl.hint.cmp(&thint) {
            Ordering::Equal => {
                let suf = if is_br {
                    branch_slot(page, sl)?.2
                } else {
                    leaf_slot(page, sl)?.0
                };
                suf.cmp(tsuf)
            }
            ne => ne,
        };
        if ord == Ordering::Less {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Ok(lo)
}

fn read_verified_page(
    reader: &dyn ReadAt,
    ps: usize,
    pid: PageId,
    exp_crc: Option<u32>,
    buf: &mut Vec<u8>,
) -> Result<PageHeader, DbError> {
    let off = pid
        .checked_mul(ps as u64)
        .ok_or(DbError::CorruptIndex("page offset"))?;
    if buf.len() != ps {
        buf.clear();
        try_reserve_exact_checked(buf, ps)?;
        buf.resize(ps, 0);
    }
    reader.read_exact_at(off, buf)?;
    PageHeader::decode_verified(buf, pid, exp_crc)
}

fn encode_slotted(
    ps: usize,
    ctx: WriteCtx,
    meta: (u8, u8, PageId, (PageId, u32)),
    count: usize,
    fences: (&[u8], &[u8]),
    mut emit: impl FnMut(usize, usize, &mut [u8], usize) -> Result<(usize, usize, u32), DbError>,
) -> Result<(Vec<u8>, u32), DbError> {
    let (kind, level, pid, rm) = meta;
    let (first, last) = fences;
    let mut pg = Vec::new();
    try_reserve_exact_checked(&mut pg, ps)?;
    pg.resize(ps, 0);
    let sc = u16::try_from(count).map_err(|_| DbError::InvalidArgument("slot ovf"))?;
    let pl = if count >= 2 {
        common_prefix_len(first, last)
    } else {
        0
    };
    let mut he = ps;
    let mut push = |d: &[u8]| -> Result<u16, DbError> {
        if d.is_empty() {
            return Ok(0);
        }
        let st = he
            .checked_sub(d.len())
            .ok_or(DbError::InvalidArgument("heap ovf"))?;
        pg[st..he].copy_from_slice(d);
        he = st;
        Ok(st as u16)
    };
    let (poff, loff, hoff) = (push(&first[..pl])?, push(first)?, push(last)?);
    let slot_end = PAGE_HEADER_LEN + count * SLOT_LEN;
    for i in 0..count {
        let (st, slen, hint) = emit(i, pl, &mut pg, he)?;
        if st < slot_end {
            return Err(DbError::InvalidArgument("page out of space"));
        }
        he = st;
        let slen16 = u16::try_from(slen).map_err(|_| DbError::InvalidArgument("suffix > u16"))?;
        let so = PAGE_HEADER_LEN + i * SLOT_LEN;
        pg[so..so + 2].copy_from_slice(&(st as u16).to_le_bytes());
        pg[so + 2..so + 4].copy_from_slice(&slen16.to_le_bytes());
        pg[so + 4..so + 8].copy_from_slice(&hint.to_be_bytes());
    }
    let mut hdr = PageHeader::blank(kind, ctx.domain as u8, level, pid, ps);
    hdr.slot_count = sc;
    (hdr.heap_free_start, hdr.heap_free_end) = (slot_end as u16, he as u16);
    hdr.common_prefix = (poff, pl as u16);
    hdr.right_most = rm;
    let crc = hdr.encode_into(
        &mut pg,
        ctx.born_seq,
        (loff, first.len() as u16),
        (hoff, last.len() as u16),
    );
    Ok((pg, crc))
}

fn encode_leaf(
    ps: usize,
    pid: PageId,
    ctx: WriteCtx,
    entries: &[(Vec<u8>, Vec<u8>)],
) -> Result<(Vec<u8>, u32), DbError> {
    let f = (
        entries.first().map_or(&[][..], |(k, _)| k.as_slice()),
        entries.last().map_or(&[][..], |(k, _)| k.as_slice()),
    );
    encode_slotted(
        ps,
        ctx,
        (KIND_LEAF, 0, pid, (0, 0)),
        entries.len(),
        f,
        |i, pl, pg, he| {
            let (k, v) = &entries[i];
            let suf = &k[pl..];
            let vl = u16::try_from(v.len()).map_err(|_| DbError::InvalidArgument("val > u16"))?;
            let st = he
                .checked_sub(suf.len() + 2 + v.len())
                .ok_or(DbError::InvalidArgument("leaf full"))?;
            pg[st..st + suf.len()].copy_from_slice(suf);
            pg[st + suf.len()..st + suf.len() + 2].copy_from_slice(&vl.to_le_bytes());
            pg[st + suf.len() + 2..he].copy_from_slice(v);
            Ok((st, suf.len(), norm_prefix_be(suf)))
        },
    )
}

fn encode_branch(
    ps: usize,
    pid: PageId,
    ctx: WriteCtx,
    lvl: u8,
    seps: &[(PageId, u32, Vec<u8>)],
    rm: (PageId, u32),
) -> Result<(Vec<u8>, u32), DbError> {
    let f = (
        seps.first().map_or(&[][..], |(_, _, k)| k.as_slice()),
        seps.last().map_or(&[][..], |(_, _, k)| k.as_slice()),
    );
    encode_slotted(
        ps,
        ctx,
        (KIND_BRANCH, lvl, pid, rm),
        seps.len(),
        f,
        |i, pl, pg, he| {
            let (cp, cc, k) = &seps[i];
            let suf = &k[pl..];
            let st = he
                .checked_sub(BRANCH_PTR_LEN + suf.len())
                .ok_or(DbError::InvalidArgument("branch full"))?;
            pg[st..st + 8].copy_from_slice(&cp.to_le_bytes());
            pg[st + 8..st + 12].copy_from_slice(&cc.to_le_bytes());
            pg[st + 16..he].copy_from_slice(suf);
            Ok((st, suf.len(), norm_prefix_be(suf)))
        },
    )
}

fn entries_fit<T>(
    ps: usize,
    items: &[T],
    key: impl Fn(&T) -> &[u8],
    body: impl Fn(&T, usize) -> usize,
) -> bool {
    let Some(first) = items.first().map(&key) else {
        return true;
    };
    let last = key(&items[items.len() - 1]);
    let (p, mut need) = if items.len() == 1 {
        (0, PAGE_HEADER_LEN + first.len() * 2 + SLOT_LEN)
    } else {
        let p = common_prefix_len(first, last);
        (
            p,
            PAGE_HEADER_LEN + p + first.len() + last.len() + items.len() * SLOT_LEN,
        )
    };
    for it in items {
        need = need.saturating_add(body(it, p));
    }
    need <= ps
}
fn leaf_fits(ps: usize, entries: &[(Vec<u8>, Vec<u8>)]) -> bool {
    entries_fit(
        ps,
        entries,
        |(k, _)| k,
        |(k, v), p| k.len().saturating_sub(p) + 2 + v.len(),
    )
}
fn branch_fits(ps: usize, seps: &[(PageId, u32, Vec<u8>)]) -> bool {
    entries_fit(
        ps,
        seps,
        |(_, _, k)| k,
        |(_, _, k), p| BRANCH_PTR_LEN + k.len().saturating_sub(p),
    )
}

fn decode_leaf_all(hdr: &PageHeader, page: &[u8]) -> Result<Vec<KvEntry>, DbError> {
    let (pfx, n) = (hdr.common_prefix(page)?, usize::from(hdr.slot_count));
    let mut out = Vec::new();
    try_reserve_exact_checked(&mut out, n)?;
    for i in 0..n {
        let (ks, v) = leaf_slot(page, hdr.slot(page, i)?)?;
        out.push((join_bytes(pfx, ks)?, copy_vec(v)?));
    }
    Ok(out)
}

fn decode_branch_all(hdr: &PageHeader, page: &[u8]) -> Result<BranchContents, DbError> {
    let (pfx, n) = (hdr.common_prefix(page)?, usize::from(hdr.slot_count));
    let mut seps = Vec::new();
    try_reserve_exact_checked(&mut seps, n)?;
    for i in 0..n {
        let (cp, cc, ks) = branch_slot(page, hdr.slot(page, i)?)?;
        seps.push((cp, cc, join_bytes(pfx, ks)?));
    }
    Ok((seps, hdr.right_most))
}

// ============================================================================
// Lock-Free Read Helpers (used directly by ReadTx)
// ============================================================================

fn seek_first_ge(
    reader: &dyn ReadAt,
    exp: u8,
    mut cur: PagePtr,
    probe: &[u8],
) -> Result<Option<KvEntry>, DbError> {
    if cur.0 == 0 {
        return Ok(None);
    }
    let (ps, mut buf) = (page_size_from_exp(exp)?, Vec::new());
    for _ in 0..=MAX_TREE_LEVEL {
        let hdr = read_verified_page(reader, ps, cur.0, Some(cur.1), &mut buf)?;
        match hdr.kind {
            KIND_LEAF => {
                let idx = lower_bound_slot(&hdr, &buf, probe)?;
                if idx >= usize::from(hdr.slot_count) {
                    return Ok(None);
                }
                let (ks, val) = leaf_slot(&buf, hdr.slot(&buf, idx)?)?;
                return Ok(Some((
                    join_bytes(hdr.common_prefix(&buf)?, ks)?,
                    copy_vec(val)?,
                )));
            }
            KIND_BRANCH => {
                let idx = lower_bound_slot(&hdr, &buf, probe)?;
                cur = if idx < usize::from(hdr.slot_count) {
                    let (cp, cc, _) = branch_slot(&buf, hdr.slot(&buf, idx)?)?;
                    (cp, cc)
                } else {
                    hdr.right_most
                };
            }
            _ => return Err(DbError::CorruptIndex("unexpected page kind")),
        }
    }
    Err(DbError::CorruptIndex("B+Tree depth exceeded"))
}

/// Exact-key lookup over an immutable CoW B+Tree root.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn get_exact_from(
    reader: &dyn ReadAt,
    exp: u8,
    root: (PageId, u32),
    key: &[u8],
) -> Result<Option<Vec<u8>>, DbError> {
    Ok(seek_first_ge(reader, exp, root, key)?.and_then(|(k, v)| (k == key).then_some(v)))
}

/// Seeks the newest MVCC version of `user_key` with `commit_seq <= read_seq`.
pub(crate) fn seek_mvcc_from(
    reader: &dyn ReadAt,
    exp: u8,
    root: (PageId, u32),
    user_key: &[u8],
    read_seq: CommitSeq,
) -> Result<Option<(CommitSeq, Vec<u8>)>, DbError> {
    if root.0 == 0 {
        return Ok(None);
    }
    let mut probe = Vec::new();
    try_reserve_exact_checked(&mut probe, user_key.len().saturating_add(8))?;
    encode_mvcc_key(user_key, read_seq, &mut probe);
    let Some((fk, val)) = seek_first_ge(reader, exp, root, &probe)? else {
        return Ok(None);
    };
    let (fuk, fseq) = split_mvcc_key(&fk)?;
    Ok((fuk == user_key && fseq <= read_seq).then_some((fseq, val)))
}

pub(crate) fn prefix_upper_bound(prefix: &[u8]) -> Option<Vec<u8>> {
    let mut end = prefix.to_vec();
    while let Some(last) = end.pop() {
        if last < u8::MAX {
            end.push(last + 1);
            return Some(end);
        }
    }
    None
}

fn visit_range(
    reader: &dyn ReadAt,
    ps: usize,
    root: (PageId, u32),
    lo: &[u8],
    hi: Option<&[u8]>,
    mut on_page: impl FnMut(PageId),
    mut on_kv: impl FnMut(Vec<u8>, Vec<u8>) -> Result<(), DbError>,
) -> Result<(), DbError> {
    if root.0 == 0 {
        return Ok(());
    }
    let (mut stack, mut buf) = (vec![(root.0, root.1, 0u8)], Vec::new());
    while let Some((pid, crc, depth)) = stack.pop() {
        ensure_idx(depth <= MAX_TREE_LEVEL, "scan depth exceeded")?;
        on_page(pid);
        let hdr = read_verified_page(reader, ps, pid, Some(crc), &mut buf)?;
        let n = usize::from(hdr.slot_count);
        let first = if lo.is_empty() {
            0
        } else {
            lower_bound_slot(&hdr, &buf, lo)?
        };
        match hdr.kind {
            KIND_BRANCH => {
                let last = hi.map_or(n, |e| lower_bound_slot(&hdr, &buf, e).unwrap_or(n).min(n));
                for ci in (first..=last).rev() {
                    let (cp, cc) = if ci < n {
                        let (p, c, _) = branch_slot(&buf, hdr.slot(&buf, ci)?)?;
                        (p, c)
                    } else {
                        hdr.right_most
                    };
                    stack.push((cp, cc, depth + 1));
                }
            }
            KIND_LEAF => {
                let pfx = hdr.common_prefix(&buf)?;
                for i in first..n {
                    let (ks, v) = leaf_slot(&buf, hdr.slot(&buf, i)?)?;
                    let key = join_bytes(pfx, ks)?;
                    if hi.is_some_and(|e| key.as_slice() >= e) {
                        break;
                    }
                    on_kv(key, copy_vec(v)?)?;
                }
            }
            _ => return Err(DbError::CorruptIndex("unexpected page kind in scan")),
        }
    }
    Ok(())
}

/// Scans raw `(key, value)` entries in `[start_incl, end_excl)` in ascending key order.
pub(crate) fn scan_range_raw_from(
    reader: &dyn ReadAt,
    exp: u8,
    root: PagePtr,
    start_incl: &[u8],
    end_excl: Option<&[u8]>,
) -> Result<Vec<KvEntry>, DbError> {
    let ps = page_size_from_exp(exp)?;
    let mut out = Vec::new();
    visit_range(
        reader,
        ps,
        root,
        start_incl,
        end_excl,
        |_| {},
        |k, v| {
            out.push((k, v));
            Ok(())
        },
    )?;
    Ok(out)
}

/// Scans all raw `(key, value)` entries whose keys begin with `prefix`.
pub(crate) fn scan_prefix_from(
    reader: &dyn ReadAt,
    exp: u8,
    root: PagePtr,
    prefix: &[u8],
) -> Result<Vec<KvEntry>, DbError> {
    scan_range_raw_from(
        reader,
        exp,
        root,
        prefix,
        prefix_upper_bound(prefix).as_deref(),
    )
}

/// Scans newest visible MVCC version (`commit_seq <= read_seq`) per PK in `[start_pk, end_pk)`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn scan_range_visible_from(
    reader: &dyn ReadAt,
    exp: u8,
    root: PagePtr,
    table_id: TableId,
    start_pk: Option<&[u8]>,
    end_pk: Option<&[u8]>,
    read_seq: CommitSeq,
) -> Result<Vec<MvccEntry>, DbError> {
    let tid = table_id.to_be_bytes();
    let mut start = tid.to_vec();
    if let Some(sp) = start_pk {
        start.extend_from_slice(sp);
    }
    let end = end_pk.map_or_else(
        || prefix_upper_bound(&tid),
        |ep| Some([&tid[..], ep].concat()),
    );
    let (mut out, mut last_uk) = (Vec::new(), None::<Vec<u8>>);
    for (mk, val) in scan_range_raw_from(reader, exp, root, &start, end.as_deref())? {
        let (uk, seq) = split_mvcc_key(&mk)?;
        if seq <= read_seq && last_uk.as_deref() != Some(uk) {
            let u = uk.to_vec();
            last_uk = Some(u.clone());
            out.push((u, seq, val));
        }
    }
    Ok(out)
}

// ============================================================================
// FreeBitmap & PendingFree Allocator
// ============================================================================

struct PageAllocator<'a> {
    file: &'a dyn StoreFile,
    ps: usize,
    allocated_pages: u64,
    free_bits: Vec<u8>,
    protected: &'a BTreeSet<PageId>,
    retired: Vec<PageId>,
    scan_hint: usize,
}

impl PageAllocator<'_> {
    fn ensure_bits(&mut self, pages: u64) -> Result<(), DbError> {
        let bytes = wire_usize(pages.div_ceil(8), DbError::OutOfMemory)?;
        if self.free_bits.len() < bytes {
            let add = bytes - self.free_bits.len();
            try_reserve_exact_checked(&mut self.free_bits, add)?;
            self.free_bits.resize(bytes, 0);
        }
        Ok(())
    }

    fn set_free(&mut self, pid: PageId) -> Result<(), DbError> {
        ensure_idx(pid > 0 && pid < self.allocated_pages, "free OOB")?;
        self.ensure_bits(pid + 1)?;
        let idx = (pid / 8) as usize;
        self.free_bits[idx] |= 1u8 << (pid % 8);
        self.scan_hint = self.scan_hint.min(idx);
        Ok(())
    }

    fn alloc_page(&mut self) -> Result<PageId, DbError> {
        let lim = wire_usize(self.allocated_pages.div_ceil(8), DbError::OutOfMemory)?
            .min(self.free_bits.len());
        for bi in self.scan_hint..lim {
            let mut b = self.free_bits[bi];
            while b != 0 {
                let pid = (bi as u64) * 8 + (b.trailing_zeros() as u64);
                b &= b - 1;
                if pid > 0 && pid < self.allocated_pages && !self.protected.contains(&pid) {
                    self.free_bits[bi] &= !(1u8 << (pid % 8));
                    self.scan_hint = bi;
                    return Ok(pid);
                }
            }
        }
        let pid = self.allocated_pages;
        self.allocated_pages = pid
            .checked_add(1)
            .ok_or(DbError::CorruptIndex("alloc ovf"))?;
        self.ensure_bits(self.allocated_pages)?;
        Ok(pid)
    }

    fn write_page(&self, pid: PageId, data: &[u8]) -> Result<(), DbError> {
        let off = pid
            .checked_mul(self.ps as u64)
            .ok_or(DbError::CorruptIndex("write off"))?;
        self.file.write_all_at(off, data)?;
        Ok(())
    }

    fn read_page(&self, pid: PageId, crc: u32, buf: &mut Vec<u8>) -> Result<PageHeader, DbError> {
        read_verified_page(self.file, self.ps, pid, Some(crc), buf)
    }
}

fn load_free_bitmap(
    reader: &dyn ReadAt,
    ps: usize,
    mut cur: (PageId, u32),
    alloc_pages: u64,
) -> Result<(Vec<u8>, Vec<PageId>), DbError> {
    let total_b = wire_usize(alloc_pages.div_ceil(8), DbError::OutOfMemory)?;
    let (mut bits, mut visited, pay_b, mut buf) =
        (Vec::new(), Vec::new(), ps - PAGE_HEADER_LEN, Vec::new());
    try_reserve_exact_checked(&mut bits, total_b)?;
    while cur.0 != 0 {
        ensure_idx(!visited.contains(&cur.0), "FreeBitmap cycle")?;
        visited.push(cur.0);
        let hdr = read_verified_page(reader, ps, cur.0, Some(cur.1), &mut buf)?;
        ensure_idx(hdr.kind == KIND_FREE_BITMAP, "non-FreeBitmap page")?;
        let take = total_b.saturating_sub(bits.len()).min(pay_b);
        bits.extend_from_slice(&buf[PAGE_HEADER_LEN..PAGE_HEADER_LEN + take]);
        ensure_idx(
            take == pay_b || buf[PAGE_HEADER_LEN + take..].iter().all(|&b| b == 0),
            "non-zero past alloc",
        )?;
        cur = hdr.right_most;
    }
    ensure_idx(bits.len() >= total_b, "FreeBitmap chain too short")?;
    let rem = (alloc_pages % 8) as u8;
    ensure_idx(
        rem == 0 || bits.last().is_none_or(|&l| (l & !((1u8 << rem) - 1)) == 0),
        "trailing bitmap bits",
    )?;
    Ok((bits, visited))
}

fn write_free_bitmap_chain(
    alloc: &mut PageAllocator<'_>,
    seq: CommitSeq,
    freed: &[PageId],
) -> Result<(PageId, u32), DbError> {
    let pay_b = alloc.ps - PAGE_HEADER_LEN;
    let bpp = (pay_b as u64) * 8;
    let mut fb_pages = Vec::new();
    while fb_pages.len()
        < wire_usize(
            alloc.allocated_pages.div_ceil(bpp).max(1),
            DbError::OutOfMemory,
        )?
    {
        fb_pages.push(alloc.alloc_page()?);
    }
    for &pid in freed {
        alloc.set_free(pid)?;
    }
    let total_b = wire_usize(alloc.allocated_pages.div_ceil(8), DbError::OutOfMemory)?;
    alloc.ensure_bits(alloc.allocated_pages)?;
    let (mut next_ptr, mut page) = ((0u64, 0u32), Vec::new());
    try_reserve_exact_checked(&mut page, alloc.ps)?;
    for (idx, &pid) in fb_pages.iter().enumerate().rev() {
        page.clear();
        page.resize(alloc.ps, 0);
        let (s, e) = (idx * pay_b, ((idx + 1) * pay_b).min(total_b));
        if s < e {
            page[PAGE_HEADER_LEN..PAGE_HEADER_LEN + (e - s)]
                .copy_from_slice(&alloc.free_bits[s..e]);
        }
        let mut hdr = PageHeader::blank(KIND_FREE_BITMAP, DOMAIN_META, 0, pid, alloc.ps);
        hdr.right_most = next_ptr;
        let crc = hdr.encode_into(&mut page, seq, (0, 0), (0, 0));
        alloc.write_page(pid, &page)?;
        next_ptr = (pid, crc);
    }
    Ok(next_ptr)
}

fn encode_pf_key(seq: CommitSeq, pid: PageId) -> Vec<u8> {
    [seq.to_be_bytes(), pid.to_be_bytes()].concat()
}
fn decode_pf_key(k: &[u8]) -> Result<(CommitSeq, PageId), DbError> {
    ensure_idx(k.len() == 16, "PendingFree key len")?;
    Ok((
        u64::from_be_bytes(k[0..8].try_into().unwrap()),
        u64::from_be_bytes(k[8..16].try_into().unwrap()),
    ))
}

fn collect_pending_free(
    reader: &dyn ReadAt,
    ps: usize,
    root: PagePtr,
) -> Result<PendingFreeScan, DbError> {
    let (mut pages, mut entries) = (Vec::new(), Vec::new());
    visit_range(
        reader,
        ps,
        root,
        &[],
        None,
        |pid| pages.push(pid),
        |k, _| {
            entries.push(decode_pf_key(&k)?);
            Ok(())
        },
    )?;
    Ok((pages, entries))
}

// ============================================================================
// CoW B+Tree Bulk-Build & Recursive Batch Mutation
// ============================================================================

type BuiltNode = (PageId, u32, Vec<u8>);

fn max_fitting_end(
    start: usize,
    total: usize,
    min_take: usize,
    fits: impl Fn(usize, usize) -> bool,
) -> usize {
    if fits(start, total) {
        return total;
    }
    let (mut lo, mut hi) = ((start + min_take).min(total), total);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits(start, mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

fn emit_leaf_nodes(
    alloc: &mut PageAllocator<'_>,
    ctx: WriteCtx,
    entries: Vec<(Vec<u8>, Vec<u8>)>,
) -> Result<Vec<BuiltNode>, DbError> {
    let (mut out, mut start) = (Vec::new(), 0usize);
    while start < entries.len() {
        let mut end = max_fitting_end(start, entries.len(), 1, |s, e| {
            leaf_fits(alloc.ps, &entries[s..e])
        });
        if end < entries.len() && leaf_fits(alloc.ps, &entries[end..]) {
            let half = start + (entries.len() - start) / 2;
            if half > start
                && leaf_fits(alloc.ps, &entries[start..half])
                && leaf_fits(alloc.ps, &entries[half..])
            {
                end = half;
            }
        }
        let sl = &entries[start..end];
        if !leaf_fits(alloc.ps, sl) {
            return Err(DbError::InvalidArgument(
                "single B+Tree entry exceeds page size",
            ));
        }
        let pid = alloc.alloc_page()?;
        let (pg, crc) = encode_leaf(alloc.ps, pid, ctx, sl)?;
        alloc.write_page(pid, &pg)?;
        out.push((pid, crc, sl[sl.len() - 1].0.clone()));
        start = end;
    }
    Ok(out)
}

fn emit_branch_nodes(
    alloc: &mut PageAllocator<'_>,
    ctx: WriteCtx,
    level: u8,
    children: Vec<BuiltNode>,
) -> Result<Vec<BuiltNode>, DbError> {
    if children.len() <= 1 {
        return Ok(children);
    }
    let (mut out, mut start) = (Vec::new(), 0usize);
    while start < children.len() {
        let mut end = max_fitting_end(start, children.len(), 2, |s, e| {
            e - s <= 1 || branch_fits(alloc.ps, &children[s..e - 1])
        });
        if end + 1 == children.len() && end - start >= 3 {
            end -= 1;
        }
        let sl = &children[start..end];
        let last = &sl[sl.len() - 1];
        let pid = alloc.alloc_page()?;
        let (pg, crc) = encode_branch(
            alloc.ps,
            pid,
            ctx,
            level,
            &sl[..sl.len() - 1],
            (last.0, last.1),
        )?;
        alloc.write_page(pid, &pg)?;
        out.push((pid, crc, last.2.clone()));
        start = end;
    }
    Ok(out)
}

fn finish_root(
    alloc: &mut PageAllocator<'_>,
    ctx: WriteCtx,
    mut nodes: Vec<BuiltNode>,
    mut lvl: u8,
) -> Result<(PageId, u32), DbError> {
    if nodes.is_empty() {
        return Ok((0, 0));
    }
    while nodes.len() > 1 {
        ensure_idx(lvl <= MAX_TREE_LEVEL, "B+Tree height overflow")?;
        nodes = emit_branch_nodes(alloc, ctx, lvl, nodes)?;
        lvl += 1;
    }
    Ok((nodes[0].0, nodes[0].1))
}

fn build_tree(
    alloc: &mut PageAllocator<'_>,
    ctx: WriteCtx,
    entries: Vec<(Vec<u8>, Vec<u8>)>,
) -> Result<(PageId, u32), DbError> {
    let nodes = emit_leaf_nodes(alloc, ctx, entries)?;
    finish_root(alloc, ctx, nodes, 1)
}

fn merge_leaf_ops(
    existing: Vec<KvEntry>,
    ops: &[(&[u8], Option<&[u8]>)],
) -> Result<Vec<KvEntry>, DbError> {
    let mut merged = Vec::new();
    try_reserve_exact_checked(&mut merged, existing.len().saturating_add(ops.len()))?;
    let (mut i, mut j) = (0usize, 0usize);
    while i < existing.len() && j < ops.len() {
        match existing[i].0.as_slice().cmp(ops[j].0) {
            Ordering::Less => {
                merged.push(existing[i].clone());
                i += 1;
            }
            Ordering::Equal => {
                if let Some(v) = ops[j].1 {
                    merged.push((ops[j].0.to_vec(), v.to_vec()));
                }
                (i, j) = (i + 1, j + 1);
            }
            Ordering::Greater => {
                if let Some(v) = ops[j].1 {
                    merged.push((ops[j].0.to_vec(), v.to_vec()));
                }
                j += 1;
            }
        }
    }
    merged.extend(existing.into_iter().skip(i));
    for &(k, v) in &ops[j..] {
        if let Some(val) = v {
            merged.push((k.to_vec(), val.to_vec()));
        }
    }
    Ok(merged)
}

fn apply_ops_rec(
    alloc: &mut PageAllocator<'_>,
    node: (PageId, u32),
    ctx: WriteCtx,
    ops: &[(&[u8], Option<&[u8]>)],
    depth: u8,
) -> Result<Vec<BuiltNode>, DbError> {
    ensure_idx(depth <= MAX_TREE_LEVEL, "B+Tree depth exceeded")?;
    let mut buf = Vec::new();
    let hdr = alloc.read_page(node.0, node.1, &mut buf)?;
    alloc.retired.push(node.0);
    match hdr.kind {
        KIND_LEAF => {
            let merged = merge_leaf_ops(decode_leaf_all(&hdr, &buf)?, ops)?;
            emit_leaf_nodes(alloc, ctx, merged)
        }
        KIND_BRANCH => {
            let (level, (seps, right)) = (hdr.level, decode_branch_all(&hdr, &buf)?);
            let (mut new_ch, mut pos) = (Vec::new(), 0usize);
            for ci in 0..=seps.len() {
                let s = pos;
                if ci < seps.len() {
                    while pos < ops.len() && ops[pos].0 <= seps[ci].2.as_slice() {
                        pos += 1;
                    }
                } else {
                    pos = ops.len();
                }
                let child = if ci < seps.len() {
                    (seps[ci].0, seps[ci].1)
                } else {
                    right
                };
                if s == pos {
                    let mk = if ci < seps.len() {
                        seps[ci].2.clone()
                    } else {
                        find_max_key(alloc.file, alloc.ps, child)?
                    };
                    new_ch.push((child.0, child.1, mk));
                } else {
                    new_ch.extend(apply_ops_rec(alloc, child, ctx, &ops[s..pos], depth + 1)?);
                }
            }
            if level == 1 && new_ch.len() >= 2 && ops.iter().any(|(_, v)| v.is_none()) {
                new_ch = coalesce_leaves(alloc, ctx, new_ch)?;
            }
            emit_branch_nodes(alloc, ctx, level, new_ch)
        }
        _ => Err(DbError::CorruptIndex("unexpected page kind during update")),
    }
}

fn coalesce_leaves(
    alloc: &mut PageAllocator<'_>,
    ctx: WriteCtx,
    children: Vec<BuiltNode>,
) -> Result<Vec<BuiltNode>, DbError> {
    let quarter = alloc.ps / 4;
    let (mut out, mut ba, mut bb, mut i) = (
        Vec::with_capacity(children.len()),
        Vec::new(),
        Vec::new(),
        0,
    );
    while i < children.len() {
        if i + 1 < children.len() {
            let ((pa, ca, _), (pb, cb, _)) = (&children[i], &children[i + 1]);
            let ha = alloc.read_page(*pa, *ca, &mut ba)?;
            let hb = alloc.read_page(*pb, *cb, &mut bb)?;
            let ua = alloc.ps - usize::from(ha.heap_free_end - ha.heap_free_start);
            let ub = alloc.ps - usize::from(hb.heap_free_end - hb.heap_free_start);
            if ha.kind == KIND_LEAF && hb.kind == KIND_LEAF && (ua < quarter || ub < quarter) {
                let mut comb = decode_leaf_all(&ha, &ba)?;
                comb.extend(decode_leaf_all(&hb, &bb)?);
                if leaf_fits(alloc.ps, &comb) {
                    alloc.retired.extend([*pa, *pb]);
                    let pid = alloc.alloc_page()?;
                    let (pg, crc) = encode_leaf(alloc.ps, pid, ctx, &comb)?;
                    alloc.write_page(pid, &pg)?;
                    out.push((pid, crc, comb[comb.len() - 1].0.clone()));
                    i += 2;
                    continue;
                }
            }
        }
        out.push(children[i].clone());
        i += 1;
    }
    Ok(out)
}

fn find_max_key(
    reader: &dyn ReadAt,
    ps: usize,
    mut cur: (PageId, u32),
) -> Result<Vec<u8>, DbError> {
    let mut buf = Vec::new();
    for _ in 0..=MAX_TREE_LEVEL {
        let hdr = read_verified_page(reader, ps, cur.0, Some(cur.1), &mut buf)?;
        match hdr.kind {
            KIND_BRANCH => cur = hdr.right_most,
            KIND_LEAF => {
                let n = usize::from(hdr.slot_count);
                ensure_idx(n > 0, "empty leaf under branch")?;
                let (ks, _) = leaf_slot(&buf, hdr.slot(&buf, n - 1)?)?;
                return join_bytes(hdr.common_prefix(&buf)?, ks);
            }
            _ => return Err(DbError::CorruptIndex("invalid page kind in max_key")),
        }
    }
    Err(DbError::CorruptIndex("max_key depth exceeded"))
}

// ============================================================================
// CowBTreeStore & Full Structural + Zero-Leak Audit
// ============================================================================

/// Paged Copy-on-Write B+Tree store backed by `INDEX-{id:016x}.idx`.
pub(crate) struct CowBTreeStore {
    reader: Arc<dyn ReadAt>,
    writer: Option<Arc<dyn StoreFile>>,
    page_size_exp: u8,
    page_size: usize,
    protected_pages: BTreeSet<PageId>,
}

impl CowBTreeStore {
    /// Bootstraps a fresh `INDEX-*.idx` with Page 0 header and Page 1 `FreeBitmap` (`alloc = 2`).
    pub(crate) fn bootstrap(
        file: Arc<dyn StoreFile>,
        reader: Arc<dyn ReadAt>,
        page_size_exp: u8,
    ) -> Result<(Self, CowRoots, u64), DbError> {
        let ps = page_size_from_exp(page_size_exp)?;
        let mut pg = Vec::new();
        try_reserve_exact_checked(&mut pg, ps)?;
        pg.resize(ps, 0);
        let _ = PageHeader::blank(KIND_HEADER, DOMAIN_META, 0, 0, ps).encode_into(
            &mut pg,
            0,
            (0, 0),
            (0, 0),
        );
        file.write_all_at(0, &pg)?;
        pg.fill(0);
        let crc1 = PageHeader::blank(KIND_FREE_BITMAP, DOMAIN_META, 0, 1, ps).encode_into(
            &mut pg,
            0,
            (0, 0),
            (0, 0),
        );
        file.write_all_at(ps as u64, &pg)?;
        file.sync_data()?;
        let mut roots = CowRoots::default();
        roots.set_root(3, (1, crc1));
        Ok((
            Self {
                reader,
                writer: Some(file),
                page_size_exp,
                page_size: ps,
                protected_pages: BTreeSet::new(),
            },
            roots,
            2,
        ))
    }

    /// Opens an existing `INDEX-*.idx`, truncating any uncheckpointed CoW tail (P2) and verifying roots.
    pub(crate) fn open_verified(
        reader: Arc<dyn ReadAt>,
        writer: Option<Arc<dyn StoreFile>>,
        page_size_exp: u8,
        alloc_pages: u64,
        roots: CowRoots,
    ) -> Result<Self, DbError> {
        let ps = page_size_from_exp(page_size_exp)?;
        let exp_len = verify_roots_header(reader.as_ref(), ps, alloc_pages, roots)?;
        if reader.len() > exp_len
            && let Some(ref wf) = writer
        {
            wf.set_len(exp_len)?;
            wf.sync_data()?;
        }
        Ok(Self {
            reader,
            writer,
            page_size_exp,
            page_size: ps,
            protected_pages: BTreeSet::new(),
        })
    }

    #[inline]
    pub(crate) fn reader_arc(&self) -> Arc<dyn ReadAt> {
        Arc::clone(&self.reader)
    }
    #[inline]
    pub(crate) const fn page_size_exp(&self) -> u8 {
        self.page_size_exp
    }
    #[inline]
    pub(crate) fn on_superblock_synced(&mut self) {
        self.protected_pages.clear();
    }
    pub(crate) fn sync_data(&self) -> Result<(), DbError> {
        self.writer
            .as_ref()
            .ok_or(DbError::ReadOnly)?
            .sync_data()
            .map_err(DbError::from)
    }

    /// Atomically applies `(key, Option<val>)` mutations, reclaims `PendingFree` `< gc_horizon`,
    /// and writes a fresh CoW `FreeBitmap`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_batch(
        &mut self,
        roots: CowRoots,
        alloc_pages: u64,
        domain: PageDomain,
        commit_seq: CommitSeq,
        ops: &[(Vec<u8>, Option<Vec<u8>>)],
        gc_horizon: CommitSeq,
    ) -> Result<(CowRoots, u64, u64), DbError> {
        let writer = self.writer.as_ref().ok_or(DbError::ReadOnly)?;
        let r = self.reader.as_ref();
        let (free_bits, old_fb) = load_free_bitmap(r, self.page_size, roots.root(3), alloc_pages)?;
        let (old_pf_pages, old_pf_entries) =
            collect_pending_free(r, self.page_size, roots.root(4))?;
        let mut alloc = PageAllocator {
            file: writer.as_ref(),
            ps: self.page_size,
            allocated_pages: alloc_pages,
            free_bits,
            protected: &self.protected_pages,
            retired: Vec::new(),
            scan_hint: 0,
        };
        let (mut kept_pf, mut reclaimed) = (Vec::new(), 0u64);
        for (ret_seq, pid) in old_pf_entries {
            if ret_seq < gc_horizon {
                alloc.set_free(pid)?;
                reclaimed += 1;
            } else {
                kept_pf.push((ret_seq, pid));
            }
        }
        let mut dedup: BTreeMap<&[u8], Option<&[u8]>> = BTreeMap::new();
        for (k, v) in ops {
            dedup.insert(k.as_slice(), v.as_deref());
        }
        let sorted_ops: Vec<_> = dedup.into_iter().collect();

        let mut new_roots = roots;
        let ctx = WriteCtx {
            domain,
            born_seq: commit_seq,
        };
        if !sorted_ops.is_empty() {
            let cur = roots.root(domain.root_index());
            let target = if cur.0 == 0 {
                let ins = sorted_ops
                    .into_iter()
                    .filter_map(|(k, v)| v.map(|b| (k.to_vec(), b.to_vec())))
                    .collect();
                build_tree(&mut alloc, ctx, ins)?
            } else {
                let nodes = apply_ops_rec(&mut alloc, cur, ctx, &sorted_ops, 0)?;
                let mut b = Vec::new();
                let lvl = alloc
                    .read_page(cur.0, cur.1, &mut b)?
                    .level
                    .saturating_add(1);
                finish_root(&mut alloc, ctx, nodes, lvl)?
            };
            new_roots.set_root(domain.root_index(), target);
        }

        let mut free_after = [old_fb, old_pf_pages].concat();
        let newly_retired = core::mem::take(&mut alloc.retired);
        if commit_seq < gc_horizon {
            reclaimed = reclaimed.saturating_add(newly_retired.len() as u64);
            free_after.extend(newly_retired);
        } else {
            kept_pf.extend(newly_retired.into_iter().map(|pid| (commit_seq, pid)));
        }
        kept_pf.sort_unstable();
        kept_pf.dedup();
        let pf_kv = kept_pf
            .into_iter()
            .map(|(s, p)| (encode_pf_key(s, p), Vec::new()))
            .collect();
        let pf_ctx = WriteCtx {
            domain: PageDomain::PendingFree,
            born_seq: commit_seq,
        };
        new_roots.set_root(4, build_tree(&mut alloc, pf_ctx, pf_kv)?);
        let fb_root = write_free_bitmap_chain(&mut alloc, commit_seq, &free_after)?;
        new_roots.set_root(3, fb_root);
        let new_alloc = alloc.allocated_pages;
        self.protected_pages.extend(free_after);
        Ok((new_roots, new_alloc, reclaimed))
    }
}

struct VerifyCtx<'a> {
    reader: &'a dyn ReadAt,
    ps: usize,
    alloc: u64,
    reach: BTreeSet<PageId>,
    pending: BTreeSet<PageId>,
}

fn verify_roots_header(
    reader: &dyn ReadAt,
    ps: usize,
    alloc: u64,
    roots: CowRoots,
) -> Result<u64, DbError> {
    ensure_idx(alloc >= 2, "index_allocated_pages < 2")?;
    let exp = alloc
        .checked_mul(ps as u64)
        .ok_or(DbError::CorruptIndex("len ovf"))?;
    ensure_idx(reader.len() >= exp, "INDEX shorter than allocated pages")?;
    let mut buf = Vec::new();
    let h0 = read_verified_page(reader, ps, 0, None, &mut buf)?;
    ensure_idx(h0.kind == KIND_HEADER, "Page 0 not DBPG header")?;
    ensure_idx(roots.pages[3] != 0, "missing FreeBitmap root")?;
    for i in 0..5 {
        let (pid, crc) = roots.root(i);
        if pid != 0 {
            ensure_idx(pid < alloc, "CoW root OOB")?;
            let _ = read_verified_page(reader, ps, pid, Some(crc), &mut buf)?;
        } else {
            ensure_idx(crc == 0, "non-zero CRC for empty root")?;
        }
    }
    Ok(exp)
}

/// Full offline/lock-free verification of an `INDEX-*.idx` file.
///
/// Returns `(tree_reachable, pending_free, free_bitmap)` asserting exact partition of `0..alloc_pages`.
pub(crate) fn verify_index_file(
    reader: &dyn ReadAt,
    exp: u8,
    roots: CowRoots,
    alloc: u64,
) -> Result<(u64, u64, u64), DbError> {
    let ps = page_size_from_exp(exp)?;
    let _ = verify_roots_header(reader, ps, alloc, roots)?;
    let (free_bits, fb_pages) = load_free_bitmap(reader, ps, roots.root(3), alloc)?;
    let mut v = VerifyCtx {
        reader,
        ps,
        alloc,
        reach: BTreeSet::from([0u64]),
        pending: BTreeSet::new(),
    };
    for pid in fb_pages {
        ensure_idx(
            pid > 0 && pid < alloc && v.reach.insert(pid),
            "bad FreeBitmap page",
        )?;
    }
    for idx in [0usize, 1, 2, 4] {
        let root = roots.root(idx);
        if root.0 != 0 {
            verify_subtree(&mut v, root, None, None, 0, idx == 4)?;
        }
    }
    let mut free_cnt = 0u64;
    for pid in 0..alloc {
        let is_free = ((free_bits[(pid / 8) as usize] >> (pid % 8)) & 1) != 0;
        let m = u8::from(is_free)
            + u8::from(v.reach.contains(&pid))
            + u8::from(v.pending.contains(&pid));
        let msg = if m == 0 {
            "space leak in INDEX"
        } else {
            "double-accounting in INDEX"
        };
        ensure_idx(m == 1, msg)?;
        free_cnt += u64::from(is_free);
    }
    Ok((v.reach.len() as u64, v.pending.len() as u64, free_cnt))
}

fn verify_subtree(
    v: &mut VerifyCtx<'_>,
    node: (PageId, u32),
    lo: Option<&[u8]>,
    hi: Option<&[u8]>,
    depth: u8,
    is_pf: bool,
) -> Result<(), DbError> {
    let ok = depth <= MAX_TREE_LEVEL && node.0 > 0 && node.0 < v.alloc && v.reach.insert(node.0);
    ensure_idx(ok, "invalid/cyclic B+Tree page")?;
    let mut buf = Vec::new();
    let hdr = read_verified_page(v.reader, v.ps, node.0, Some(node.1), &mut buf)?;
    let pfx = hdr.common_prefix(&buf)?.to_vec();
    match hdr.kind {
        KIND_LEAF => {
            let mut prev: Option<Vec<u8>> = None;
            for (k, _) in decode_leaf_all(&hdr, &buf)? {
                let ks = k.as_slice();
                let ord_ok = k.starts_with(&pfx)
                    && prev.as_deref().is_none_or(|p| ks > p)
                    && lo.is_none_or(|l| ks > l)
                    && hi.is_none_or(|h| ks <= h);
                ensure_idx(ord_ok, "leaf key ordering/fence violation")?;
                if is_pf {
                    let (_, pid) = decode_pf_key(&k)?;
                    ensure_idx(
                        pid > 0 && pid < v.alloc && v.pending.insert(pid),
                        "bad PendingFree",
                    )?;
                }
                prev = Some(k);
            }
            Ok(())
        }
        KIND_BRANCH => {
            let (seps, right) = decode_branch_all(&hdr, &buf)?;
            let mut prev_s = lo;
            for (cp, cc, sep) in &seps {
                let ss = sep.as_slice();
                let ord_ok = sep.starts_with(&pfx)
                    && prev_s.is_none_or(|p| ss > p)
                    && hi.is_none_or(|h| ss <= h);
                ensure_idx(ord_ok, "branch separator ordering violation")?;
                verify_subtree(v, (*cp, *cc), prev_s, Some(ss), depth + 1, is_pf)?;
                prev_s = Some(ss);
            }
            verify_subtree(v, right, prev_s, hi, depth + 1, is_pf)
        }
        _ => Err(DbError::CorruptIndex("unexpected page kind")),
    }
}

/// Lock-free [`ReadAt`] adapter wrapping an `Arc<dyn StoreFile>`.
pub(crate) struct StoreFileReadAt(pub(crate) Arc<dyn StoreFile>);

impl ReadAt for StoreFileReadAt {
    #[inline]
    fn len(&self) -> u64 {
        self.0.len()
    }
    #[inline]
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, crate::host::IoError> {
        self.0.read_at(offset, buf)
    }
    #[inline]
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), crate::host::IoError> {
        self.0.read_exact_at(offset, buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::StoreVfs;
    use crate::model::columnar::ScalarValue;
    use crate::ops::store::seg_name_index;
    use crate::ops::store::test_vfs::MemStoreVfs;
    use crate::ops::store::wire::{encode_mvcc_key, encode_pk_key, encode_pk_scalar};

    fn make_store(page_size_exp: u8) -> (MemStoreVfs, CowBTreeStore, CowRoots, u64) {
        let vfs = MemStoreVfs::new();
        let f: Arc<dyn StoreFile> = Arc::from(vfs.create_file(&seg_name_index(2)).unwrap());
        let r: Arc<dyn ReadAt> = Arc::new(StoreFileReadAt(Arc::clone(&f)));
        let (store, roots, alloc) = CowBTreeStore::bootstrap(f, r, page_size_exp).unwrap();
        (vfs, store, roots, alloc)
    }

    #[test]
    fn btree_splits_merges_prefix_compression_range_bounds_and_zero_leaks() {
        let (_vfs, mut store, mut roots, mut alloc) = make_store(12);
        let count: i64 = if cfg!(miri) { 120 } else { 600 };

        let mut batch = Vec::new();
        for i in 0..count {
            let mut uk = Vec::new();
            encode_pk_key(
                7,
                &[
                    ScalarValue::Utf8(alloc::format!("shared_tenant_prefix_0001/row_{i:05}")),
                    ScalarValue::Int64(i),
                ],
                &mut uk,
            )
            .unwrap();
            let mut mk = Vec::new();
            encode_mvcc_key(&uk, 1, &mut mk);
            batch.push((mk, Some(i.to_le_bytes().to_vec())));
        }

        let (r1, a1, _) = store
            .apply_batch(roots, alloc, PageDomain::Pk, 1, &batch, 2)
            .unwrap();
        store.sync_data().unwrap();
        store.on_superblock_synced();
        (roots, alloc) = (r1, a1);

        let (reach, pend, free) =
            verify_index_file(store.reader.as_ref(), 12, roots, alloc).unwrap();
        assert_eq!(pend, 0);
        assert_eq!(reach + free, alloc);
        assert!(reach >= 3);

        assert_eq!(
            get_exact_from(store.reader.as_ref(), 12, roots.root(1), &batch[0].0).unwrap(),
            batch[0].1
        );
        for i in 0..count {
            let mut uk = Vec::new();
            encode_pk_key(
                7,
                &[
                    ScalarValue::Utf8(alloc::format!("shared_tenant_prefix_0001/row_{i:05}")),
                    ScalarValue::Int64(i),
                ],
                &mut uk,
            )
            .unwrap();
            assert_eq!(
                seek_mvcc_from(store.reader.as_ref(), 12, roots.root(1), &uk, 1).unwrap(),
                Some((1, i.to_le_bytes().to_vec()))
            );
        }
        let (mut s_pk, mut e_pk) = (Vec::new(), Vec::new());
        encode_pk_scalar(
            &ScalarValue::Utf8("shared_tenant_prefix_0001/row_00010".into()),
            &mut s_pk,
        )
        .unwrap();
        encode_pk_scalar(
            &ScalarValue::Utf8("shared_tenant_prefix_0001/row_00020".into()),
            &mut e_pk,
        )
        .unwrap();
        let bounded = scan_range_visible_from(
            store.reader.as_ref(),
            12,
            roots.root(1),
            7,
            Some(&s_pk),
            Some(&e_pk),
            1,
        )
        .unwrap();
        assert_eq!(bounded.len(), 10);

        let del_ops: Vec<_> = batch
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 10 != 0)
            .map(|(_, (k, _))| (k.clone(), None))
            .collect();
        let (r2, a2, reclaimed) = store
            .apply_batch(roots, alloc, PageDomain::Pk, 2, &del_ops, 3)
            .unwrap();
        store.sync_data().unwrap();
        store.on_superblock_synced();
        (roots, alloc) = (r2, a2);
        assert!(reclaimed > 0);
        let (reach2, pend2, free2) =
            verify_index_file(store.reader.as_ref(), 12, roots, alloc).unwrap();
        assert_eq!((pend2, reach2 + free2), (0, alloc));
        assert!(free2 > 0);
        assert_eq!(
            scan_range_visible_from(store.reader.as_ref(), 12, roots.root(1), 7, None, None, 2)
                .unwrap()
                .len(),
            (count as usize).div_ceil(10)
        );

        let rem_ops: Vec<_> = batch
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 10 == 0)
            .map(|(_, (k, _))| (k.clone(), None))
            .collect();
        let (r3, a3, _) = store
            .apply_batch(roots, alloc, PageDomain::Pk, 3, &rem_ops, 4)
            .unwrap();
        store.sync_data().unwrap();
        store.on_superblock_synced();
        assert_eq!(r3.root(1), (0, 0));
        let (reach3, pend3, free3) = verify_index_file(store.reader.as_ref(), 12, r3, a3).unwrap();
        assert_eq!((reach3, pend3, reach3 + free3), (2, 0, a3));
    }

    #[test]
    fn btree_pending_free_snapshot_isolation_and_misdirected_bitrot() {
        let (vfs, mut store, roots0, alloc0) = make_store(12);
        let mut uk = Vec::new();
        encode_pk_key(1, &[ScalarValue::Int64(42)], &mut uk).unwrap();
        let (mut mk1, mut mk2) = (Vec::new(), Vec::new());
        encode_mvcc_key(&uk, 1, &mut mk1);
        encode_mvcc_key(&uk, 2, &mut mk2);

        let (roots1, alloc1, _) = store
            .apply_batch(
                roots0,
                alloc0,
                PageDomain::Pk,
                1,
                &[(mk1, Some(b"v1".to_vec()))],
                2,
            )
            .unwrap();
        store.sync_data().unwrap();
        store.on_superblock_synced();

        let (roots2, alloc2, _) = store
            .apply_batch(
                roots1,
                alloc1,
                PageDomain::Pk,
                2,
                &[(mk2, Some(b"v2".to_vec()))],
                1,
            )
            .unwrap();
        store.sync_data().unwrap();
        store.on_superblock_synced();

        assert_eq!(
            seek_mvcc_from(store.reader.as_ref(), 12, roots1.root(1), &uk, 1).unwrap(),
            Some((1, b"v1".to_vec()))
        );
        assert_eq!(
            seek_mvcc_from(store.reader.as_ref(), 12, roots2.root(1), &uk, 2).unwrap(),
            Some((2, b"v2".to_vec()))
        );
        let (r2, p2, f2) = verify_index_file(store.reader.as_ref(), 12, roots2, alloc2).unwrap();
        assert!(p2 > 0 && r2 + p2 + f2 == alloc2);

        let (roots3, alloc3, reclaimed) = store
            .apply_batch(roots2, alloc2, PageDomain::Pk, 3, &[], 4)
            .unwrap();
        store.sync_data().unwrap();
        store.on_superblock_synced();
        assert!(reclaimed > 0);
        let (r3, p3, f3) = verify_index_file(store.reader.as_ref(), 12, roots3, alloc3).unwrap();
        assert_eq!((p3, r3 + f3), (0, alloc3));

        let name = seg_name_index(2);
        let mut raw = vfs.raw_bytes(&name).unwrap();
        let pk_off = (roots3.pages[1] as usize) * 4096;
        raw[pk_off + 8..pk_off + 16].copy_from_slice(&999u64.to_le_bytes());
        let bad_crc = compute_page_crc(&raw[pk_off..pk_off + 4096]);
        raw[pk_off + 60..pk_off + 64].copy_from_slice(&bad_crc.to_le_bytes());
        vfs.overwrite_raw(&name, raw);
        assert!(matches!(
            seek_mvcc_from(store.reader.as_ref(), 12, roots3.root(1), &uk, 2),
            Err(DbError::ChecksumMismatch(_))
        ));
        let mut fake = roots3;
        fake.crcs[1] = bad_crc;
        assert!(matches!(
            seek_mvcc_from(store.reader.as_ref(), 12, fake.root(1), &uk, 2),
            Err(DbError::CorruptIndex(_))
        ));
    }
}
