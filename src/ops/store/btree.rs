//! Unified 16 KiB Copy-on-Write slotted B+Tree (`INDEX-{id:016x}.idx`) with fence-key common
//! prefix compression, 4-byte `norm_prefix_be` search hints, parental masked CRC32C checks,
//! DAG/level anti-amplification guards, `FreeBitmap` page allocation, and MVCC `PendingFree`.

use alloc::collections::BTreeSet;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::host::{IoError, ReadAt, StoreFile, SyncLock};
use crate::io::checksum::{Crc32c, mask_crc32c};

use super::wire::{
    LeCursor, LeafValue, MAX_PAGE_SIZE_EXP, MIN_PAGE_SIZE_EXP, copy_vec, mvcc_key_inline,
    try_reserve_exact_checked, vec_zeroed, wire_usize,
};
use super::{CommitSeq, DbError, PageId};

type KvEntry = (Vec<u8>, Vec<u8>);
type PagePtr = (PageId, u32);
type BranchSep = (PageId, u32, Vec<u8>);
type BranchContents = (Vec<BranchSep>, PagePtr);
type PendingFreeScan = (Vec<PageId>, Vec<(CommitSeq, PageId)>);
pub(crate) type KvOp = (Vec<u8>, Option<Vec<u8>>);
const PAGE_HEADER_LEN: usize = 64;
const PAGE_MAGIC: [u8; 4] = *b"DBPG";
const SLOT_LEN: usize = 8;
const BRANCH_PTR_LEN: usize = 16;
const MAX_TREE_LEVEL: u8 = 32;
const MAX_COMMON_PREFIX_LEN: usize = 256;
const KIND_LEAF: u8 = 1;
const KIND_BRANCH: u8 = 2;
const KIND_FREE_BITMAP: u8 = 3;
const KIND_HEADER: u8 = 4;
const DOMAIN_META: u8 = 0;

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
    pub(crate) const fn root_index(self) -> usize {
        [0, 1, 2, 4][(self as usize) - 1]
    }
    const fn from_root_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Catalog),
            1 => Some(Self::Pk),
            2 => Some(Self::SecIdx),
            4 => Some(Self::PendingFree),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct CowRoots {
    pub pages: [PageId; 5],
    pub crcs: [u32; 5],
}

impl CowRoots {
    pub(crate) const fn root(&self, idx: usize) -> (PageId, u32) {
        (self.pages[idx], self.crcs[idx])
    }
    pub(crate) const fn set_root(&mut self, idx: usize, root: (PageId, u32)) {
        (self.pages[idx], self.crcs[idx]) = root;
    }
}

type WriteCtx = (PageDomain, CommitSeq);
type SlotEntry = (u16, u16, u32);

#[derive(Clone, Copy)]
struct PageHeader {
    kind: u8,
    domain: u8,
    level: u8,
    slot_count: u16,
    heap_free_start: u16,
    heap_free_end: u16,
    common_prefix: (u16, u16),
    right_most: (PageId, u32),
}

fn ensure_idx(ok: bool, msg: &'static str) -> Result<(), DbError> {
    ok.then_some(()).ok_or(DbError::CorruptIndex(msg))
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
    ensure_idx(
        (MIN_PAGE_SIZE_EXP..=MAX_PAGE_SIZE_EXP).contains(&exp),
        "invalid page_size_exp",
    )?;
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

impl PageHeader {
    const fn blank(kind: u8, domain: u8, level: u8, ps: usize) -> Self {
        Self {
            kind,
            domain,
            level,
            slot_count: 0,
            heap_free_start: PAGE_HEADER_LEN as u16,
            heap_free_end: ps as u16,
            common_prefix: (0, 0),
            right_most: (0, 0),
        }
    }

    fn encode_into(
        &self,
        p: &mut [u8],
        pid: PageId,
        seq: CommitSeq,
        lo: (u16, u16),
        hi: (u16, u16),
    ) -> u32 {
        p[0..4].copy_from_slice(&PAGE_MAGIC);
        (p[4], p[5], p[6], p[7]) = (self.kind, self.domain, self.level, 0);
        p[8..16].copy_from_slice(&pid.to_le_bytes());
        p[16..24].copy_from_slice(&seq.to_le_bytes());
        p[24..28].fill(0);
        for (i, v) in [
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
        ]
        .iter()
        .enumerate()
        {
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
        let stored = u32::from_le_bytes(page[60..64].as_chunks::<4>().0[0]);
        if exp_crc.is_some_and(|e| stored != e) || compute_page_crc(page) != stored {
            return Err(DbError::ChecksumMismatch("B+Tree page CRC mismatch"));
        }
        let mut c = LeCursor::new(&page[..60], DbError::CorruptIndex);
        let magic = c.array::<4>("m")?;
        let (kind, domain, level, flags) = (c.u8("k")?, c.u8("d")?, c.u8("l")?, c.u8("f")?);
        ensure_idx(
            magic == PAGE_MAGIC
                && (KIND_LEAF..=KIND_HEADER).contains(&kind)
                && domain <= PageDomain::PendingFree as u8
                && level <= MAX_TREE_LEVEL
                && flags == 0
                && c.u64("pid")? == exp_pid,
            "invalid DBPG header",
        )?;
        let _ = c.bytes(12, "seq_res")?;
        let sc = c.u16("sc")?;
        let _ = c.u16("r2")?;
        let (hfs, hfe) = (c.u16("hfs")?, c.u16("hfe")?);
        let common_prefix = (c.u16("po")?, c.u16("pl")?);
        let _ = c.bytes(8, "fences")?;
        let right_most = (c.u64("rmp")?, c.u32("rmc")?);
        if kind == KIND_LEAF || kind == KIND_BRANCH {
            let min_s = PAGE_HEADER_LEN + usize::from(sc) * SLOT_LEN;
            ensure_idx(
                usize::from(hfs) >= min_s
                    && hfs <= hfe
                    && usize::from(hfe) <= page.len()
                    && (kind != KIND_LEAF || (level == 0 && right_most.0 == 0))
                    && (kind != KIND_BRANCH || (level > 0 && right_most.0 > 0)),
                "invalid DBPG slotted bounds",
            )?;
        }
        Ok(Self {
            kind,
            domain,
            level,
            slot_count: sc,
            heap_free_start: hfs,
            heap_free_end: hfe,
            common_prefix,
            right_most,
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
        let sl = &page[PAGE_HEADER_LEN + idx * SLOT_LEN..PAGE_HEADER_LEN + (idx + 1) * SLOT_LEN];
        Ok((
            u16::from_le_bytes([sl[0], sl[1]]),
            u16::from_le_bytes([sl[2], sl[3]]),
            u32::from_be_bytes([sl[4], sl[5], sl[6], sl[7]]),
        ))
    }
}

fn leaf_slot(page: &[u8], (off, klen, _): SlotEntry) -> Result<(&[u8], &[u8]), DbError> {
    let (st, ke) = (usize::from(off), usize::from(off) + usize::from(klen));
    ensure_idx(st >= PAGE_HEADER_LEN && ke + 2 <= page.len(), "leaf OOB")?;
    let ve = ke + 2 + usize::from(u16::from_le_bytes([page[ke], page[ke + 1]]));
    ensure_idx(ve <= page.len(), "leaf val OOB")?;
    Ok((&page[st..ke], &page[ke + 2..ve]))
}

fn branch_slot(page: &[u8], (off, klen, _): SlotEntry) -> Result<(PageId, u32, &[u8]), DbError> {
    let st = usize::from(off);
    let (ks, ke) = (st + BRANCH_PTR_LEN, st + BRANCH_PTR_LEN + usize::from(klen));
    ensure_idx(st >= PAGE_HEADER_LEN && ke <= page.len(), "branch OOB")?;
    let mut c = LeCursor::new(&page[st..ks], DbError::CorruptIndex);
    let (cp, cc, res) = (c.u64("cp")?, c.u32("cc")?, c.u32("res")?);
    ensure_idx(cp != 0 && res == 0, "bad branch child")?;
    Ok((cp, cc, &page[ks..ke]))
}

fn branch_child_at(hdr: &PageHeader, page: &[u8], idx: usize) -> Result<PagePtr, DbError> {
    if idx < usize::from(hdr.slot_count) {
        let (cp, cc, _) = branch_slot(page, hdr.slot(page, idx)?)?;
        Ok((cp, cc))
    } else {
        Ok(hdr.right_most)
    }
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
        let ord = match sl.2.cmp(&thint) {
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
    if buf.len() != ps {
        buf.clear();
        try_reserve_exact_checked(buf, ps)?;
        buf.resize(ps, 0);
    }
    let off = pid
        .checked_mul(ps as u64)
        .ok_or(DbError::CorruptIndex("page offset"))?;
    reader.read_exact_at(off, buf)?;
    PageHeader::decode_verified(buf, pid, exp_crc)
}

fn check_tree_node(
    hdr: &PageHeader,
    exp_domain: PageDomain,
    exp_level: Option<u8>,
) -> Result<(), DbError> {
    ensure_idx(
        hdr.domain == exp_domain as u8,
        "B+Tree page domain mismatch",
    )?;
    if let Some(el) = exp_level {
        ensure_idx(hdr.level == el, "B+Tree child level mismatch")?;
    }
    Ok(())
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
    let mut pg = vec_zeroed(ps)?;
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
    let mut hdr = PageHeader::blank(kind, ctx.0 as u8, level, ps);
    hdr.slot_count = sc;
    (hdr.heap_free_start, hdr.heap_free_end) = (slot_end as u16, he as u16);
    hdr.common_prefix = (poff, pl as u16);
    hdr.right_most = rm;
    let crc = hdr.encode_into(
        &mut pg,
        pid,
        ctx.1,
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

/// Length of the longest prefix of sorted `items` that fits one page, in one pass over at most
/// that prefix plus one item. `body` is an item's heap bytes before fence-prefix stripping; every
/// key of a sorted run shares the first/last common prefix, so the run costs
/// `header + p + |first| + |last| + n * (slot - p) + sum(body)`.
fn fit_len<T>(
    ps: usize,
    items: &[T],
    key: impl Fn(&T) -> &[u8],
    body: impl Fn(&T) -> usize,
) -> usize {
    let Some(first) = items.first().map(&key) else {
        return 0;
    };
    let (mut sum, mut n) = (0usize, 0usize);
    for it in items {
        let (k, s) = (key(it), sum.saturating_add(body(it)));
        let p = if n == 0 {
            0
        } else {
            common_prefix_len(first, k)
        };
        let need = (PAGE_HEADER_LEN + p + first.len() + k.len() + (n + 1) * SLOT_LEN)
            .saturating_add(s)
            .saturating_sub((n + 1) * p);
        if need > ps {
            break;
        }
        (sum, n) = (s, n + 1);
    }
    n
}
fn leaf_fit_len(ps: usize, e: &[KvEntry]) -> usize {
    fit_len(ps, e, |(k, _)| k, |(k, v)| k.len() + 2 + v.len())
}
fn leaf_fits(ps: usize, e: &[KvEntry]) -> bool {
    leaf_fit_len(ps, e) == e.len()
}
fn branch_fit_len(ps: usize, s: &[BuiltNode]) -> usize {
    fit_len(ps, s, |(_, _, k)| k, |(_, _, k)| BRANCH_PTR_LEN + k.len())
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

#[cfg(test)]
enum SeekStep {
    Found(Option<KvEntry>),
    Next(PagePtr, u8),
}

#[cfg(test)]
fn seek_step(
    hdr: &PageHeader,
    buf: &[u8],
    domain: PageDomain,
    exp_lvl: Option<u8>,
    probe: &[u8],
) -> Result<SeekStep, DbError> {
    check_tree_node(hdr, domain, exp_lvl)?;
    match hdr.kind {
        KIND_LEAF => {
            let idx = lower_bound_slot(hdr, buf, probe)?;
            if idx >= usize::from(hdr.slot_count) {
                return Ok(SeekStep::Found(None));
            }
            let (ks, val) = leaf_slot(buf, hdr.slot(buf, idx)?)?;
            Ok(SeekStep::Found(Some((
                join_bytes(hdr.common_prefix(buf)?, ks)?,
                copy_vec(val)?,
            ))))
        }
        KIND_BRANCH => {
            let idx = lower_bound_slot(hdr, buf, probe)?;
            Ok(SeekStep::Next(
                branch_child_at(hdr, buf, idx)?,
                hdr.level - 1,
            ))
        }
        _ => Err(DbError::CorruptIndex("unexpected page kind")),
    }
}

/// Decodes `(user_key_matches, commit_seq)` from a split `(common_prefix, key_suffix)` MVCC leaf
/// key without allocating a combined `Vec<u8>`.
#[inline]
fn match_split_mvcc_key(
    pfx: &[u8],
    ks: &[u8],
    user_key: &[u8],
) -> Result<(bool, CommitSeq), DbError> {
    let total = pfx.len() + ks.len();
    let split = total
        .checked_sub(8)
        .ok_or(DbError::CorruptIndex("short MVCC key"))?;
    let seq = if ks.len() >= 8 {
        !u64::from_be_bytes(ks[ks.len() - 8..].as_chunks::<8>().0[0])
    } else {
        let mut tail = [0u8; 8];
        let from_pfx = 8 - ks.len();
        tail[..from_pfx].copy_from_slice(&pfx[pfx.len() - from_pfx..]);
        tail[from_pfx..].copy_from_slice(ks);
        !u64::from_be_bytes(tail)
    };
    if split != user_key.len() {
        return Ok((false, seq));
    }
    let uk_match = if pfx.len() <= split {
        pfx == &user_key[..pfx.len()] && ks[..split - pfx.len()] == user_key[pfx.len()..]
    } else {
        &pfx[..split] == user_key
    };
    Ok((uk_match, seq))
}

/// Core zero-alloc MVCC B+Tree seek invoking `on_val` on the matched leaf value slice.
fn seek_mvcc_cached_with<T>(
    cache: &IdxPageCache,
    domain: PageDomain,
    mut cur: (PageId, u32),
    user_key: &[u8],
    read_seq: CommitSeq,
    on_val: impl FnOnce(&[u8]) -> Result<T, DbError>,
) -> Result<Option<(CommitSeq, T)>, DbError> {
    if cur.0 == 0 {
        return Ok(None);
    }
    let mut stack_buf = [0u8; 72];
    let heap_buf;
    let probe: &[u8] = if let Some(s) = mvcc_key_inline(user_key, read_seq, &mut stack_buf) {
        s
    } else {
        heap_buf = super::wire::mvcc_key(user_key, read_seq)?;
        &heap_buf
    };
    let max_pages = cache.len() / (cache.ps as u64);
    let mut exp_lvl = None::<u8>;
    for _ in 0..=MAX_TREE_LEVEL {
        ensure_idx(cur.0 > 0 && cur.0 < max_pages, "B+Tree page_id OOB")?;
        let (hdr, page) = read_verified_page_cached(cache, cur.0, cur.1)?;
        check_tree_node(&hdr, domain, exp_lvl)?;
        match hdr.kind {
            KIND_LEAF => {
                let idx = lower_bound_slot(&hdr, &page, probe)?;
                if idx >= usize::from(hdr.slot_count) {
                    return Ok(None);
                }
                let (ks, val) = leaf_slot(&page, hdr.slot(&page, idx)?)?;
                let pfx = hdr.common_prefix(&page)?;
                let (matched, fseq) = match_split_mvcc_key(pfx, ks, user_key)?;
                return if matched && fseq <= read_seq {
                    Ok(Some((fseq, on_val(val)?)))
                } else {
                    Ok(None)
                };
            }
            KIND_BRANCH => {
                let idx = lower_bound_slot(&hdr, &page, probe)?;
                cur = branch_child_at(&hdr, &page, idx)?;
                exp_lvl = Some(hdr.level - 1);
            }
            _ => return Err(DbError::CorruptIndex("unexpected page kind")),
        }
    }
    Err(DbError::CorruptIndex("B+Tree depth exceeded"))
}

/// Seeks the newest MVCC version of `user_key` with `commit_seq <= read_seq` using `cache`,
/// skipping both `pread` and CRC recomputation on verified page-cache hits.
pub(crate) fn seek_mvcc_cached(
    cache: &IdxPageCache,
    domain: PageDomain,
    cur: (PageId, u32),
    user_key: &[u8],
    read_seq: CommitSeq,
) -> Result<Option<(CommitSeq, Vec<u8>)>, DbError> {
    seek_mvcc_cached_with(cache, domain, cur, user_key, read_seq, copy_vec)
}

/// Zero-allocation PK MVCC lookup decoding `LeafValue` directly from the cached leaf page.
pub(crate) fn seek_mvcc_pk_cached(
    cache: &IdxPageCache,
    cur: (PageId, u32),
    user_key: &[u8],
    read_seq: CommitSeq,
) -> Result<Option<(CommitSeq, LeafValue)>, DbError> {
    seek_mvcc_cached_with(
        cache,
        PageDomain::Pk,
        cur,
        user_key,
        read_seq,
        LeafValue::decode,
    )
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

#[allow(clippy::too_many_arguments)]
fn visit_range(
    reader: &dyn ReadAt,
    ps: usize,
    domain: PageDomain,
    root: (PageId, u32),
    lo: &[u8],
    hi: Option<&[u8]>,
    mut on_page: impl FnMut(PageId),
    mut on_kv: impl FnMut(Vec<u8>, Vec<u8>) -> Result<(), DbError>,
) -> Result<(), DbError> {
    if root.0 == 0 {
        return Ok(());
    }
    let max_pages = reader.len() / (ps as u64);
    let (mut visited, mut stack, mut buf) = (
        BTreeSet::new(),
        vec![(root.0, root.1, 0u8, None::<u8>)],
        Vec::new(),
    );
    while let Some((pid, crc, depth, exp_lvl)) = stack.pop() {
        ensure_idx(
            depth <= MAX_TREE_LEVEL && pid > 0 && pid < max_pages && visited.insert(pid),
            "invalid, cyclic, or DAG B+Tree page in scan",
        )?;
        on_page(pid);
        let hdr = read_verified_page(reader, ps, pid, Some(crc), &mut buf)?;
        check_tree_node(&hdr, domain, exp_lvl)?;
        let (n, pfx) = (usize::from(hdr.slot_count), hdr.common_prefix(&buf)?);
        let first = if lo.is_empty() {
            0
        } else {
            lower_bound_slot(&hdr, &buf, lo)?
        };
        match hdr.kind {
            KIND_BRANCH => {
                let last =
                    hi.map_or(Ok(n), |e| lower_bound_slot(&hdr, &buf, e).map(|v| v.min(n)))?;
                let (mut prev, mut ch) = (None::<Vec<u8>>, Vec::with_capacity(last - first + 1));
                for ci in first..=last {
                    let ptr = if ci < n {
                        let (p, c, ks) = branch_slot(&buf, hdr.slot(&buf, ci)?)?;
                        let sep = join_bytes(pfx, ks)?;
                        ensure_idx(
                            prev.as_deref().is_none_or(|s| sep.as_slice() > s),
                            "branch sep order",
                        )?;
                        prev = Some(sep);
                        (p, c)
                    } else {
                        hdr.right_most
                    };
                    ch.push(ptr);
                }
                for (cp, cc) in ch.into_iter().rev() {
                    stack.push((cp, cc, depth + 1, Some(hdr.level - 1)));
                }
            }
            KIND_LEAF => {
                let mut prev: Option<Vec<u8>> = None;
                for i in first..n {
                    let (ks, v) = leaf_slot(&buf, hdr.slot(&buf, i)?)?;
                    let key = join_bytes(pfx, ks)?;
                    ensure_idx(
                        prev.as_deref().is_none_or(|p| key.as_slice() > p),
                        "leaf key order",
                    )?;
                    if hi.is_some_and(|e| key.as_slice() >= e) {
                        break;
                    }
                    prev = Some(key.clone());
                    on_kv(key, copy_vec(v)?)?;
                }
            }
            _ => return Err(DbError::CorruptIndex("unexpected page kind in scan")),
        }
    }
    Ok(())
}

/// Scans all raw `(key, value)` entries in `domain` whose keys begin with `prefix`.
pub(crate) fn scan_prefix_in(
    reader: &dyn ReadAt,
    exp: u8,
    domain: PageDomain,
    root: PagePtr,
    prefix: &[u8],
) -> Result<Vec<KvEntry>, DbError> {
    let mut out = Vec::new();
    visit_range(
        reader,
        page_size_from_exp(exp)?,
        domain,
        root,
        prefix,
        prefix_upper_bound(prefix).as_deref(),
        |_| {},
        |k, v| {
            out.push((k, v));
            Ok(())
        },
    )?;
    Ok(out)
}

struct PageAllocator<'a> {
    file: &'a dyn StoreFile,
    cache: &'a IdxPageCache,
    ps: usize,
    allocated_pages: u64,
    free_bits: Vec<u8>,
    protected: &'a BTreeSet<PageId>,
    retired: BTreeSet<PageId>,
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
        let res = self.file.write_all_at(off, data);
        self.cache.invalidate(pid);
        Ok(res?)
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
        ensure_idx(
            cur.0 < alloc_pages && !visited.contains(&cur.0),
            "FreeBitmap cycle or OOB",
        )?;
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
    let mut page = vec_zeroed(alloc.ps)?;
    let mut next_ptr = (0u64, 0u32);
    for (idx, &pid) in fb_pages.iter().enumerate().rev() {
        page.fill(0);
        let (s, e) = (idx * pay_b, ((idx + 1) * pay_b).min(total_b));
        if s < e {
            page[PAGE_HEADER_LEN..PAGE_HEADER_LEN + (e - s)]
                .copy_from_slice(&alloc.free_bits[s..e]);
        }
        let mut hdr = PageHeader::blank(KIND_FREE_BITMAP, DOMAIN_META, 0, alloc.ps);
        hdr.right_most = next_ptr;
        let crc = hdr.encode_into(&mut page, pid, seq, (0, 0), (0, 0));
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
    let (chunks, _) = k.as_chunks::<8>();
    Ok((u64::from_be_bytes(chunks[0]), u64::from_be_bytes(chunks[1])))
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
        PageDomain::PendingFree,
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

type BuiltNode = (PageId, u32, Vec<u8>);

fn alloc_write_leaf(
    alloc: &mut PageAllocator<'_>,
    ctx: WriteCtx,
    entries: &[KvEntry],
) -> Result<BuiltNode, DbError> {
    let pid = alloc.alloc_page()?;
    let (pg, crc) = encode_leaf(alloc.ps, pid, ctx, entries)?;
    alloc.write_page(pid, &pg)?;
    Ok((pid, crc, entries[entries.len() - 1].0.clone()))
}

fn emit_leaf_nodes(
    alloc: &mut PageAllocator<'_>,
    ctx: WriteCtx,
    entries: Vec<(Vec<u8>, Vec<u8>)>,
) -> Result<Vec<BuiltNode>, DbError> {
    let (mut out, mut start) = (Vec::new(), 0usize);
    while start < entries.len() {
        let mut end = start + leaf_fit_len(alloc.ps, &entries[start..]).max(1);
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
        out.push(alloc_write_leaf(alloc, ctx, sl)?);
        start = end;
    }
    Ok(out)
}

fn emit_branch_nodes(
    alloc: &mut PageAllocator<'_>,
    ctx: WriteCtx,
    level: u8,
    children: Vec<BuiltNode>,
    allow_collapse: bool,
) -> Result<Vec<BuiltNode>, DbError> {
    if children.is_empty() {
        return Ok(Vec::new());
    }
    if children.len() == 1 && allow_collapse {
        return Ok(children);
    }
    let (mut out, mut start) = (Vec::new(), 0usize);
    while start < children.len() {
        // The last child of a node is its right-most pointer, not a separator.
        let seps = branch_fit_len(alloc.ps, &children[start..children.len() - 1]);
        let mut end = (start + seps.max(1) + 1).min(children.len());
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
        nodes = emit_branch_nodes(alloc, ctx, lvl, nodes, true)?;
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
            ord => {
                if let Some(v) = ops[j].1 {
                    merged.push((ops[j].0.to_vec(), v.to_vec()));
                }
                if ord == Ordering::Equal {
                    i += 1;
                }
                j += 1;
            }
        }
    }
    merged.extend(existing.into_iter().skip(i));
    merged.extend(
        ops[j..]
            .iter()
            .filter_map(|&(k, v)| v.map(|b| (k.to_vec(), b.to_vec()))),
    );
    Ok(merged)
}

fn apply_ops_rec(
    alloc: &mut PageAllocator<'_>,
    node: (PageId, u32),
    ctx: WriteCtx,
    ops: &[(&[u8], Option<&[u8]>)],
    depth: u8,
    exp_lvl: Option<u8>,
) -> Result<Vec<BuiltNode>, DbError> {
    ensure_idx(
        depth <= MAX_TREE_LEVEL && alloc.retired.insert(node.0),
        "B+Tree depth or DAG violation",
    )?;
    let (hdr, page) = read_verified_page_cached(alloc.cache, node.0, node.1)?;
    check_tree_node(&hdr, ctx.0, exp_lvl)?;
    match hdr.kind {
        KIND_LEAF => {
            let merged = merge_leaf_ops(decode_leaf_all(&hdr, &page)?, ops)?;
            emit_leaf_nodes(alloc, ctx, merged)
        }
        KIND_BRANCH => {
            let (level, (seps, right)) = (hdr.level, decode_branch_all(&hdr, &page)?);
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
                        find_max_key(alloc.cache, alloc.ps, ctx.0, child, Some(level - 1))?
                    };
                    new_ch.push((child.0, child.1, mk));
                } else {
                    new_ch.extend(apply_ops_rec(
                        alloc,
                        child,
                        ctx,
                        &ops[s..pos],
                        depth + 1,
                        Some(level - 1),
                    )?);
                }
            }
            if level == 1 && new_ch.len() >= 2 && ops.iter().any(|(_, v)| v.is_none()) {
                new_ch = coalesce_leaves(alloc, ctx, new_ch)?;
            }
            emit_branch_nodes(alloc, ctx, level, new_ch, depth == 0)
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
    let (mut out, mut i) = (Vec::with_capacity(children.len()), 0);
    while i < children.len() {
        if i + 1 < children.len() {
            let ((pa, ca, _), (pb, cb, _)) = (&children[i], &children[i + 1]);
            let (ha, ba) = read_verified_page_cached(alloc.cache, *pa, *ca)?;
            let (hb, bb) = read_verified_page_cached(alloc.cache, *pb, *cb)?;
            let ua = alloc.ps - usize::from(ha.heap_free_end - ha.heap_free_start);
            let ub = alloc.ps - usize::from(hb.heap_free_end - hb.heap_free_start);
            if ha.kind == KIND_LEAF && hb.kind == KIND_LEAF && (ua < quarter || ub < quarter) {
                let mut comb = decode_leaf_all(&ha, &ba)?;
                comb.extend(decode_leaf_all(&hb, &bb)?);
                if leaf_fits(alloc.ps, &comb) {
                    alloc.retired.extend([*pa, *pb]);
                    out.push(alloc_write_leaf(alloc, ctx, &comb)?);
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
    domain: PageDomain,
    mut cur: (PageId, u32),
    mut exp_lvl: Option<u8>,
) -> Result<Vec<u8>, DbError> {
    let mut buf = Vec::new();
    for _ in 0..=MAX_TREE_LEVEL {
        let hdr = read_verified_page(reader, ps, cur.0, Some(cur.1), &mut buf)?;
        check_tree_node(&hdr, domain, exp_lvl)?;
        match hdr.kind {
            KIND_BRANCH => {
                exp_lvl = Some(hdr.level - 1);
                cur = hdr.right_most;
            }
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

struct CachedSlot {
    pid: PageId,
    bytes: Arc<[u8]>,
    verified: Option<(u32, PageHeader)>,
}

/// Bytes of whole index pages kept by one store's [`IdxPageCache`].
const PAGE_CACHE_BYTES: usize = 4 << 20;

/// Bounded direct-mapped verified-page cache over a store's `INDEX-*.idx` reader.
///
/// Every store write drops its slot after hitting the file and bumps `gen`, so a reader that
/// sampled `gen` before the write never re-inserts stale bytes. `verify_index_file` reads a fresh
/// uncached handle so latent bit-rot on disk is always caught.
pub(crate) struct IdxPageCache {
    inner: Arc<dyn ReadAt>,
    ps: usize,
    slots: SyncLock<(u64, Vec<Option<CachedSlot>>)>,
}

type CacheHit = (Arc<[u8]>, Option<(u32, PageHeader)>);

impl IdxPageCache {
    fn new(inner: Arc<dyn ReadAt>, ps: usize) -> Self {
        let n = (PAGE_CACHE_BYTES / ps).max(1);
        Self {
            inner,
            ps,
            slots: SyncLock::new((0, (0..n).map(|_| None).collect())),
        }
    }
    fn invalidate(&self, pid: PageId) {
        self.slots.with(|(g, s)| {
            *g += 1;
            let n = s.len();
            s[(pid % n as u64) as usize] = None;
        });
    }
    fn lookup(&self, pid: PageId) -> (u64, Option<CacheHit>) {
        self.slots.with(|(g, s)| {
            let slot = s[(pid % s.len() as u64) as usize]
                .as_ref()
                .filter(|e| e.pid == pid)
                .map(|e| (Arc::clone(&e.bytes), e.verified));
            (*g, slot)
        })
    }
    fn insert_if_gen(
        &self,
        g0: u64,
        pid: PageId,
        bytes: Arc<[u8]>,
        verified: Option<(u32, PageHeader)>,
    ) {
        self.slots.with(|(g, s)| {
            if *g == g0 {
                let n = s.len();
                s[(pid % n as u64) as usize] = Some(CachedSlot {
                    pid,
                    bytes,
                    verified,
                });
            }
        });
    }
}

/// Reads and verifies index page `pid` against `exp_crc` via `cache`, skipping both I/O and CRC
/// recomputation when the cached page was already verified for the same `(pid, exp_crc)`.
fn read_verified_page_cached(
    cache: &IdxPageCache,
    pid: PageId,
    exp_crc: u32,
) -> Result<(PageHeader, Arc<[u8]>), DbError> {
    let (g0, hit) = cache.lookup(pid);
    if let Some((bytes, verified)) = hit {
        if let Some((crc, hdr)) = verified
            && crc == exp_crc
        {
            return Ok((hdr, bytes));
        }
        let hdr = PageHeader::decode_verified(&bytes, pid, Some(exp_crc))?;
        cache.insert_if_gen(g0, pid, Arc::clone(&bytes), Some((exp_crc, hdr)));
        return Ok((hdr, bytes));
    }
    let off = pid
        .checked_mul(cache.ps as u64)
        .ok_or(DbError::CorruptIndex("page offset"))?;
    let mut buf = vec_zeroed(cache.ps)?;
    cache.inner.read_exact_at(off, &mut buf)?;
    let hdr = PageHeader::decode_verified(&buf, pid, Some(exp_crc))?;
    let bytes = Arc::<[u8]>::from(buf);
    cache.insert_if_gen(g0, pid, Arc::clone(&bytes), Some((exp_crc, hdr)));
    Ok((hdr, bytes))
}

impl ReadAt for IdxPageCache {
    fn len(&self) -> u64 {
        self.inner.len()
    }
    fn read_exact_at(&self, off: u64, buf: &mut [u8]) -> Result<(), IoError> {
        if buf.len() != self.ps || !off.is_multiple_of(self.ps as u64) {
            return self.inner.read_exact_at(off, buf);
        }
        let pid = off / self.ps as u64;
        let (g0, hit) = self.lookup(pid);
        if let Some((b, _)) = hit {
            buf.copy_from_slice(&b);
            return Ok(());
        }
        self.inner.read_exact_at(off, buf)?;
        self.insert_if_gen(g0, pid, Arc::<[u8]>::from(&*buf), None);
        Ok(())
    }
}

pub(crate) struct CowBTreeStore {
    reader: Arc<IdxPageCache>,
    writer: Option<Arc<dyn StoreFile>>,
    page_size_exp: u8,
    page_size: usize,
    protected_pages: BTreeSet<PageId>,
}

impl CowBTreeStore {
    /// Bootstraps a fresh `INDEX-*.idx` with Page 0 header and Page 1 `FreeBitmap` (`alloc = 2`).
    pub(crate) fn bootstrap_opt_sync(
        file: Arc<dyn StoreFile>,
        reader: Arc<dyn ReadAt>,
        page_size_exp: u8,
        sync: bool,
    ) -> Result<(Self, CowRoots, u64), DbError> {
        let ps = page_size_from_exp(page_size_exp)?;
        let mut pg = vec_zeroed(ps)?;
        let mut init_page = |kind: u8, pid: PageId| -> Result<u32, DbError> {
            pg.fill(0);
            let crc = PageHeader::blank(kind, DOMAIN_META, 0, ps).encode_into(
                &mut pg,
                pid,
                0,
                (0, 0),
                (0, 0),
            );
            file.write_all_at(pid * (ps as u64), &pg)?;
            Ok(crc)
        };
        init_page(KIND_HEADER, 0)?;
        let crc1 = init_page(KIND_FREE_BITMAP, 1)?;
        if sync {
            file.sync_data()?;
        }
        let mut roots = CowRoots::default();
        roots.set_root(3, (1, crc1));
        Ok((
            Self {
                reader: Arc::new(IdxPageCache::new(reader, ps)),
                writer: Some(file),
                page_size_exp,
                page_size: ps,
                protected_pages: BTreeSet::new(),
            },
            roots,
            2,
        ))
    }

    /// Bootstraps a fresh `INDEX-*.idx` with Page 0 header and Page 1 `FreeBitmap` (`alloc = 2`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn bootstrap(
        file: Arc<dyn StoreFile>,
        reader: Arc<dyn ReadAt>,
        page_size_exp: u8,
    ) -> Result<(Self, CowRoots, u64), DbError> {
        Self::bootstrap_opt_sync(file, reader, page_size_exp, true)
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
            reader: Arc::new(IdxPageCache::new(reader, ps)),
            writer,
            page_size_exp,
            page_size: ps,
            protected_pages: BTreeSet::new(),
        })
    }

    pub(crate) fn reader_arc(&self) -> Arc<dyn ReadAt> {
        Arc::clone(&self.reader) as Arc<dyn ReadAt>
    }
    pub(crate) fn page_cache(&self) -> Arc<IdxPageCache> {
        Arc::clone(&self.reader)
    }
    pub(crate) const fn page_size_exp(&self) -> u8 {
        self.page_size_exp
    }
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

    /// Atomically applies multi-domain `(key, Option<val>)` batches through one shared
    /// `PageAllocator`, reclaiming `PendingFree` `< gc_horizon` and writing one fresh
    /// `PendingFree` + `FreeBitmap` so all domains flip atomically in a single `CURRENT` flip.
    pub(crate) fn apply_batches(
        &mut self,
        roots: CowRoots,
        alloc_pages: u64,
        commit_seq: CommitSeq,
        batches: &[(PageDomain, &[KvOp])],
        gc_horizon: CommitSeq,
    ) -> Result<(CowRoots, u64, u64), DbError> {
        let writer = self.writer.as_ref().ok_or(DbError::ReadOnly)?;
        let r = self.reader.as_ref();
        let (free_bits, old_fb) = load_free_bitmap(r, self.page_size, roots.root(3), alloc_pages)?;
        let (old_pf_pages, old_pf_entries) =
            collect_pending_free(r, self.page_size, roots.root(4))?;
        let mut alloc = PageAllocator {
            file: writer.as_ref(),
            cache: &self.reader,
            ps: self.page_size,
            allocated_pages: alloc_pages,
            free_bits,
            protected: &self.protected_pages,
            retired: BTreeSet::new(),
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

        let mut new_roots = roots;
        for &(domain, ops) in batches {
            // Stable sort (linear on the already-sorted flush input); the last op on a key wins.
            let mut sorted_ops: Vec<(&[u8], Option<&[u8]>)> = ops
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_deref()))
                .collect();
            sorted_ops.sort_by(|a, b| a.0.cmp(b.0));
            sorted_ops.dedup_by(|later, kept| {
                let dup = later.0 == kept.0;
                if dup {
                    *kept = *later;
                }
                dup
            });
            if sorted_ops.is_empty() {
                continue;
            }
            let ctx = (domain, commit_seq);
            let cur = new_roots.root(domain.root_index());
            let target = if cur.0 == 0 {
                let ins = sorted_ops
                    .into_iter()
                    .filter_map(|(k, v)| v.map(|b| (k.to_vec(), b.to_vec())))
                    .collect();
                build_tree(&mut alloc, ctx, ins)?
            } else {
                let nodes = apply_ops_rec(&mut alloc, cur, ctx, &sorted_ops, 0, None)?;
                let lvl = read_verified_page_cached(alloc.cache, cur.0, cur.1)?
                    .0
                    .level
                    .saturating_add(1);
                finish_root(&mut alloc, ctx, nodes, lvl)?
            };
            new_roots.set_root(domain.root_index(), target);
        }

        let free_after = [old_fb, old_pf_pages].concat();
        let newly_retired = core::mem::take(&mut alloc.retired);
        // Never bypass PendingFree before the caller publishes the new view & re-samples snapshots.
        kept_pf.extend(newly_retired.into_iter().map(|pid| (commit_seq, pid)));
        kept_pf.sort_unstable();
        kept_pf.dedup();
        let pf_kv = kept_pf
            .into_iter()
            .map(|(s, p)| (encode_pf_key(s, p), Vec::new()))
            .collect();
        new_roots.set_root(
            4,
            build_tree(&mut alloc, (PageDomain::PendingFree, commit_seq), pf_kv)?,
        );
        let fb_root = write_free_bitmap_chain(&mut alloc, commit_seq, &free_after)?;
        new_roots.set_root(3, fb_root);
        let new_alloc = alloc.allocated_pages;
        self.protected_pages.extend(free_after);
        Ok((new_roots, new_alloc, reclaimed))
    }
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
    ensure_idx(reader.len() >= exp, "INDEX shorter than alloc")?;
    let mut buf = Vec::new();
    ensure_idx(
        read_verified_page(reader, ps, 0, None, &mut buf)?.kind == KIND_HEADER,
        "Page 0",
    )?;
    ensure_idx(roots.pages[3] != 0, "missing FreeBitmap root")?;
    for i in 0..5 {
        let (pid, crc) = roots.root(i);
        if pid != 0 {
            ensure_idx(pid < alloc, "CoW root OOB")?;
            let hdr = read_verified_page(reader, ps, pid, Some(crc), &mut buf)?;
            ensure_idx(
                PageDomain::from_root_index(i).is_none_or(|d| hdr.domain == d as u8),
                "root dom",
            )?;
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
    let mut v = (reader, ps, alloc, BTreeSet::from([0u64]), BTreeSet::new());
    for pid in fb_pages {
        ensure_idx(
            pid > 0 && pid < alloc && v.3.insert(pid),
            "bad FreeBitmap page",
        )?;
    }
    for idx in [0usize, 1, 2, 4] {
        let root = roots.root(idx);
        if root.0 != 0 {
            verify_subtree(
                &mut v,
                PageDomain::from_root_index(idx).unwrap(),
                root,
                (None, None),
                0,
                None,
            )?;
        }
    }
    let mut free_cnt = 0u64;
    for pid in 0..alloc {
        let is_free = ((free_bits[(pid / 8) as usize] >> (pid % 8)) & 1) != 0;
        let m = u8::from(is_free) + u8::from(v.3.contains(&pid)) + u8::from(v.4.contains(&pid));
        ensure_idx(
            m == 1,
            if m == 0 {
                "space leak in INDEX"
            } else {
                "double-accounting in INDEX"
            },
        )?;
        free_cnt += u64::from(is_free);
    }
    Ok((v.3.len() as u64, v.4.len() as u64, free_cnt))
}

fn verify_subtree(
    v: &mut (&dyn ReadAt, usize, u64, BTreeSet<PageId>, BTreeSet<PageId>),
    domain: PageDomain,
    node: PagePtr,
    (lo, hi): (Option<&[u8]>, Option<&[u8]>),
    depth: u8,
    exp_lvl: Option<u8>,
) -> Result<(), DbError> {
    ensure_idx(
        depth <= MAX_TREE_LEVEL && node.0 > 0 && node.0 < v.2 && v.3.insert(node.0),
        "invalid/cyclic page",
    )?;
    let mut buf = Vec::new();
    let hdr = read_verified_page(v.0, v.1, node.0, Some(node.1), &mut buf)?;
    check_tree_node(&hdr, domain, exp_lvl)?;
    let pfx = hdr.common_prefix(&buf)?.to_vec();
    match hdr.kind {
        KIND_LEAF => {
            let mut prev: Option<Vec<u8>> = None;
            for (k, _) in decode_leaf_all(&hdr, &buf)? {
                let ks = k.as_slice();
                ensure_idx(
                    k.starts_with(&pfx)
                        && prev.as_deref().is_none_or(|p| ks > p)
                        && lo.is_none_or(|l| ks > l)
                        && hi.is_none_or(|h| ks <= h),
                    "leaf key ordering/fence violation",
                )?;
                if domain == PageDomain::PendingFree {
                    let (_, pid) = decode_pf_key(&k)?;
                    ensure_idx(pid > 0 && pid < v.2 && v.4.insert(pid), "bad PendingFree")?;
                }
                prev = Some(k);
            }
            Ok(())
        }
        KIND_BRANCH => {
            let (seps, right) = decode_branch_all(&hdr, &buf)?;
            let (mut prev_s, child_lvl) = (lo, Some(hdr.level - 1));
            for (cp, cc, sep) in &seps {
                let ss = sep.as_slice();
                ensure_idx(
                    sep.starts_with(&pfx)
                        && prev_s.is_none_or(|p| ss > p)
                        && hi.is_none_or(|h| ss <= h),
                    "branch separator ordering violation",
                )?;
                verify_subtree(
                    v,
                    domain,
                    (*cp, *cc),
                    (prev_s, Some(ss)),
                    depth + 1,
                    child_lvl,
                )?;
                prev_s = Some(ss);
            }
            verify_subtree(v, domain, right, (prev_s, hi), depth + 1, child_lvl)
        }
        _ => Err(DbError::CorruptIndex("unexpected page kind")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::StoreVfs;
    use crate::model::columnar::ScalarValue;
    use crate::ops::store::test_vfs::MemStoreVfs;
    use crate::ops::store::wire::{encode_pk_key, encode_pk_scalar, mvcc_key, split_mvcc_key};
    use crate::ops::store::{SegmentKind, TableId};

    fn seek_first_ge(
        reader: &dyn ReadAt,
        exp: u8,
        domain: PageDomain,
        mut cur: PagePtr,
        probe: &[u8],
    ) -> Result<Option<KvEntry>, DbError> {
        if cur.0 == 0 {
            return Ok(None);
        }
        let ps = page_size_from_exp(exp)?;
        let max_pages = reader.len() / (ps as u64);
        let mut buf = Vec::new();
        let mut exp_lvl = None::<u8>;
        for _ in 0..=MAX_TREE_LEVEL {
            ensure_idx(cur.0 > 0 && cur.0 < max_pages, "B+Tree page_id OOB")?;
            let hdr = read_verified_page(reader, ps, cur.0, Some(cur.1), &mut buf)?;
            match seek_step(&hdr, &buf, domain, exp_lvl, probe)? {
                SeekStep::Found(res) => return Ok(res),
                SeekStep::Next(next, lvl) => (cur, exp_lvl) = (next, Some(lvl)),
            }
        }
        Err(DbError::CorruptIndex("B+Tree depth exceeded"))
    }
    fn seek_mvcc_in(
        reader: &dyn ReadAt,
        exp: u8,
        domain: PageDomain,
        root: (PageId, u32),
        user_key: &[u8],
        read_seq: CommitSeq,
    ) -> Result<Option<(CommitSeq, Vec<u8>)>, DbError> {
        if root.0 == 0 {
            return Ok(None);
        }
        let probe = mvcc_key(user_key, read_seq)?;
        let Some((fk, val)) = seek_first_ge(reader, exp, domain, root, &probe)? else {
            return Ok(None);
        };
        let (fuk, fseq) = split_mvcc_key(&fk)?;
        Ok((fuk == user_key && fseq <= read_seq).then_some((fseq, val)))
    }

    impl CowBTreeStore {
        fn apply_batch(
            &mut self,
            roots: CowRoots,
            alloc_pages: u64,
            domain: PageDomain,
            commit_seq: CommitSeq,
            ops: &[KvOp],
            gc_horizon: CommitSeq,
        ) -> Result<(CowRoots, u64, u64), DbError> {
            self.apply_batches(roots, alloc_pages, commit_seq, &[(domain, ops)], gc_horizon)
        }
    }

    fn seek_mvcc_from(
        reader: &dyn ReadAt,
        exp: u8,
        root: (PageId, u32),
        user_key: &[u8],
        read_seq: CommitSeq,
    ) -> Result<Option<(CommitSeq, Vec<u8>)>, DbError> {
        seek_mvcc_in(reader, exp, PageDomain::Pk, root, user_key, read_seq)
    }

    fn scan_range_raw_from(
        reader: &dyn ReadAt,
        exp: u8,
        root: PagePtr,
        lo: &[u8],
        hi: Option<&[u8]>,
    ) -> Result<Vec<KvEntry>, DbError> {
        let mut out = Vec::new();
        visit_range(
            reader,
            page_size_from_exp(exp)?,
            PageDomain::Pk,
            root,
            lo,
            hi,
            |_| {},
            |k, v| {
                out.push((k, v));
                Ok(())
            },
        )?;
        Ok(out)
    }

    fn get_exact_from(
        reader: &dyn ReadAt,
        exp: u8,
        root: PagePtr,
        key: &[u8],
    ) -> Result<Option<Vec<u8>>, DbError> {
        Ok(seek_first_ge(reader, exp, PageDomain::Pk, root, key)?
            .and_then(|(k, v)| (k == key).then_some(v)))
    }

    type VisRow = (Vec<u8>, CommitSeq, Vec<u8>);

    fn scan_range_visible_from(
        reader: &dyn ReadAt,
        exp: u8,
        root: PagePtr,
        table_id: TableId,
        start_pk: Option<&[u8]>,
        end_pk: Option<&[u8]>,
        read_seq: CommitSeq,
    ) -> Result<Vec<VisRow>, DbError> {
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

    fn make_store(page_size_exp: u8) -> (MemStoreVfs, CowBTreeStore, CowRoots, u64) {
        let vfs = MemStoreVfs::new();
        let f: Arc<dyn StoreFile> =
            Arc::from(vfs.create_file(&SegmentKind::Index.file_name(2)).unwrap());
        let r: Arc<dyn ReadAt> = Arc::clone(&f) as Arc<dyn ReadAt>;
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
            batch.push((mvcc_key(&uk, 1).unwrap(), Some(i.to_le_bytes().to_vec())));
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

        let mut uk_mid = Vec::new();
        encode_pk_key(
            7,
            &[
                ScalarValue::Utf8(alloc::format!(
                    "shared_tenant_prefix_0001/row_{:05}",
                    count / 2
                )),
                ScalarValue::Int64(count / 2),
            ],
            &mut uk_mid,
        )
        .unwrap();
        let mk_mid = mvcc_key(&uk_mid, 1).unwrap();
        assert_eq!(
            get_exact_from(store.reader.as_ref(), 12, roots.root(1), &mk_mid).unwrap(),
            Some((count / 2).to_le_bytes().to_vec())
        );
        assert_eq!(
            seek_mvcc_from(store.reader.as_ref(), 12, roots.root(1), &uk_mid, 1).unwrap(),
            Some((1, (count / 2).to_le_bytes().to_vec()))
        );

        let mut lo_pk = Vec::new();
        encode_pk_scalar(
            &ScalarValue::Utf8(alloc::format!("shared_tenant_prefix_0001/row_{:05}", 10)),
            &mut lo_pk,
        )
        .unwrap();
        let mut hi_pk = Vec::new();
        encode_pk_scalar(
            &ScalarValue::Utf8(alloc::format!("shared_tenant_prefix_0001/row_{:05}", 25)),
            &mut hi_pk,
        )
        .unwrap();
        let vis = scan_range_visible_from(
            store.reader.as_ref(),
            12,
            roots.root(1),
            7,
            Some(&lo_pk),
            Some(&hi_pk),
            1,
        )
        .unwrap();
        assert_eq!(vis.len(), 15);

        let mut del_ops = Vec::new();
        for (mk, _) in batch.iter().take((count * 3 / 4) as usize) {
            del_ops.push((mk.clone(), None));
        }
        let (r2, a2, _) = store
            .apply_batch(roots, alloc, PageDomain::Pk, 2, &del_ops, 2)
            .unwrap();
        store.sync_data().unwrap();
        store.on_superblock_synced();
        let (reach2, pend2, free2) = verify_index_file(store.reader.as_ref(), 12, r2, a2).unwrap();
        assert!(pend2 > 0);
        assert_eq!(reach2 + pend2 + free2, a2);

        let (r3, a3, rec) = store
            .apply_batch(r2, a2, PageDomain::Pk, 3, &[], 4)
            .unwrap();
        store.sync_data().unwrap();
        store.on_superblock_synced();
        assert_eq!(rec, pend2);
        let (reach3, pend3, free3) = verify_index_file(store.reader.as_ref(), 12, r3, a3).unwrap();
        assert_eq!(pend3, 0);
        assert_eq!(reach3 + free3, a3);
    }

    #[test]
    fn btree_rejects_exponential_dag_bomb_immediately() {
        let (_vfs, store, mut roots, _alloc) = make_store(12);
        let ps = store.page_size;
        let ctx = (PageDomain::Pk, 1);
        let wf = store.writer.as_ref().unwrap();
        // Page 2 = leaf, Page 3 = branch pointing 10x to Page 2 (classic DAG diamond!).
        let (leaf_pg, leaf_crc) =
            encode_leaf(ps, 2, ctx, &[(b"k0".to_vec(), b"v0".to_vec())]).unwrap();
        wf.write_all_at(2 * ps as u64, &leaf_pg).unwrap();
        let seps: Vec<BranchSep> = (0..10u8)
            .map(|i| (2u64, leaf_crc, alloc::vec![b'k', b'0' + i]))
            .collect();
        let (br_pg, br_crc) = encode_branch(ps, 3, ctx, 1, &seps, (2, leaf_crc)).unwrap();
        wf.write_all_at(3 * ps as u64, &br_pg).unwrap();
        roots.set_root(1, (3, br_crc));

        // Scanning the DAG MUST fail immediately with CorruptIndex instead of looping exponentially!
        assert!(matches!(
            scan_range_raw_from(store.reader.as_ref(), 12, roots.root(1), &[], None),
            Err(DbError::CorruptIndex(_))
        ));
    }

    #[test]
    fn btree_apply_batches_multi_domain_and_domain_mismatch_guard() {
        let (_vfs, mut store, roots, alloc) = make_store(12);
        let pk_ops = alloc::vec![
            (mvcc_key(b"\0\0\0\x01k1", 1).unwrap(), Some(b"pk1".to_vec())),
            (mvcc_key(b"\0\0\0\x01k2", 1).unwrap(), Some(b"pk2".to_vec())),
        ];
        let sec_ops = alloc::vec![
            (
                mvcc_key(b"\0\0\0\x07s1", 1).unwrap(),
                Some(b"\x01pk1".to_vec())
            ),
            (
                mvcc_key(b"\0\0\0\x07s2", 1).unwrap(),
                Some(b"\x01pk2".to_vec())
            ),
        ];
        let (r1, a1, _) = store
            .apply_batches(
                roots,
                alloc,
                1,
                &[(PageDomain::Pk, &pk_ops), (PageDomain::SecIdx, &sec_ops)],
                1,
            )
            .unwrap();
        store.sync_data().unwrap();
        store.on_superblock_synced();

        assert_ne!(r1.pages[1], 0);
        assert_ne!(r1.pages[2], 0);
        let (reach, pend, free) = verify_index_file(store.reader.as_ref(), 12, r1, a1).unwrap();
        assert_eq!(reach + pend + free, a1);

        // Correct domain reads succeed; cross-domain probes MUST fail with CorruptIndex.
        assert_eq!(
            seek_mvcc_in(
                store.reader.as_ref(),
                12,
                PageDomain::Pk,
                r1.root(1),
                b"\0\0\0\x01k1",
                1
            )
            .unwrap(),
            Some((1, b"pk1".to_vec()))
        );
        assert_eq!(
            seek_mvcc_in(
                store.reader.as_ref(),
                12,
                PageDomain::SecIdx,
                r1.root(2),
                b"\0\0\0\x07s2",
                1,
            )
            .unwrap(),
            Some((1, b"\x01pk2".to_vec()))
        );
        assert!(matches!(
            seek_mvcc_in(
                store.reader.as_ref(),
                12,
                PageDomain::SecIdx,
                r1.root(1),
                b"\0\0\0\x01k1",
                1
            ),
            Err(DbError::CorruptIndex(_))
        ));
        assert!(matches!(
            scan_prefix_in(
                store.reader.as_ref(),
                12,
                PageDomain::Pk,
                r1.root(2),
                b"\0\0\0\x07"
            ),
            Err(DbError::CorruptIndex(_))
        ));
    }

    #[test]
    fn btree_height_ge3_non_root_branch_shrink_to_single_child_stays_valid() {
        // P0-3 regression: build a height >= 3 tree (root.level >= 2) on 4 KiB pages,
        // then delete keys from one non-root level-1 branch until it shrinks to 1 leaf
        // (and then 0 leaves), verifying zero "B+Tree child level mismatch" corruption.
        let (_vfs, mut store, mut roots, mut alloc) = make_store(12);
        let n = 1_400usize;
        let mk_key = |i: usize| {
            // Distinct 160-byte keys + 64-byte values force ~16 leaves per level-1 branch,
            // guaranteeing root.level >= 2 at ~1,400 entries on 4 KiB pages.
            let mut k = alloc::format!("k{i:06}_").into_bytes();
            k.resize(160, b'x');
            mvcc_key(&k, 1).unwrap()
        };
        let batch: Vec<KvOp> = (0..n)
            .map(|i| (mk_key(i), Some(alloc::vec![(i & 0xFF) as u8; 64])))
            .collect();
        let (r1, a1, _) = store
            .apply_batch(roots, alloc, PageDomain::Pk, 1, &batch, 2)
            .unwrap();
        store.sync_data().unwrap();
        store.on_superblock_synced();
        (roots, alloc) = (r1, a1);

        let mut buf = Vec::new();
        let root_hdr = read_verified_page(
            store.reader.as_ref(),
            4096,
            roots.pages[1],
            Some(roots.crcs[1]),
            &mut buf,
        )
        .unwrap();
        assert!(
            root_hdr.level >= 2,
            "expected height >= 3 (root.level >= 2), got level {}",
            root_hdr.level
        );
        verify_index_file(store.reader.as_ref(), 12, roots, alloc).unwrap();

        // Delete all but 1 key in the first ~120 keys so the leftmost level-1 branch shrinks to 1 leaf
        // while sibling level-1 branches remain multi-leaf under the level-2 root!
        let del1: Vec<KvOp> = (1..120).map(|i| (mk_key(i), None)).collect();
        let (r2, a2, _) = store
            .apply_batch(roots, alloc, PageDomain::Pk, 2, &del1, 3)
            .unwrap();
        store.sync_data().unwrap();
        store.on_superblock_synced();
        (roots, alloc) = (r2, a2);
        let (reach, pend, free) =
            verify_index_file(store.reader.as_ref(), 12, roots, alloc).unwrap();
        assert_eq!(reach + pend + free, alloc);
        let scan2 =
            scan_range_raw_from(store.reader.as_ref(), 12, roots.root(1), &[], None).unwrap();
        assert_eq!(scan2.len(), n - 119);
        assert_eq!(scan2[0].0, mk_key(0));
        assert_eq!(scan2[1].0, mk_key(120));
        assert!(
            get_exact_from(store.reader.as_ref(), 12, roots.root(1), &mk_key(0))
                .unwrap()
                .is_some()
        );
        assert!(
            get_exact_from(store.reader.as_ref(), 12, roots.root(1), &mk_key(50))
                .unwrap()
                .is_none()
        );

        // Delete key 0 too (emptying that non-root branch to 0 children) and shrink most of the tree!
        let mut del2: Vec<KvOp> = alloc::vec![(mk_key(0), None)];
        del2.extend((121..n).map(|i| (mk_key(i), None)));
        let (r3, a3, _) = store
            .apply_batch(roots, alloc, PageDomain::Pk, 3, &del2, 4)
            .unwrap();
        store.sync_data().unwrap();
        store.on_superblock_synced();
        (roots, alloc) = (r3, a3);
        verify_index_file(store.reader.as_ref(), 12, roots, alloc).unwrap();
        let scan3 =
            scan_range_raw_from(store.reader.as_ref(), 12, roots.root(1), &[], None).unwrap();
        assert_eq!(scan3.len(), 1);
        assert_eq!(scan3[0].0, mk_key(120));

        // Delete the final key -> empty tree cleanly!
        let (r4, a4, _) = store
            .apply_batch(roots, alloc, PageDomain::Pk, 4, &[(mk_key(120), None)], 5)
            .unwrap();
        store.sync_data().unwrap();
        store.on_superblock_synced();
        assert_eq!(r4.pages[1], 0);
        verify_index_file(store.reader.as_ref(), 12, r4, a4).unwrap();
    }

    #[test]
    fn idx_page_cache_serves_verified_hits_and_invalidates_on_write() {
        use core::sync::atomic::{AtomicUsize, Ordering};
        struct CountingRead {
            inner: Arc<dyn ReadAt>,
            reads: Arc<AtomicUsize>,
        }
        impl ReadAt for CountingRead {
            fn len(&self) -> u64 {
                self.inner.len()
            }
            fn read_exact_at(&self, off: u64, buf: &mut [u8]) -> Result<(), IoError> {
                self.reads.fetch_add(1, Ordering::Relaxed);
                self.inner.read_exact_at(off, buf)
            }
        }
        let reads = Arc::new(AtomicUsize::new(0));
        let vfs = MemStoreVfs::new();
        let f: Arc<dyn StoreFile> =
            Arc::from(vfs.create_file(&SegmentKind::Index.file_name(2)).unwrap());
        let raw_r: Arc<dyn ReadAt> = Arc::clone(&f) as Arc<dyn ReadAt>;
        let r: Arc<dyn ReadAt> = Arc::new(CountingRead {
            inner: Arc::clone(&raw_r),
            reads: Arc::clone(&reads),
        });
        let (mut store, roots, alloc) = CowBTreeStore::bootstrap(Arc::clone(&f), r, 12).unwrap();
        let batch: Vec<KvOp> = (0u32..500)
            .map(|i| {
                (
                    mvcc_key(&i.to_be_bytes(), 1).unwrap(),
                    Some(vec![i as u8; 16]),
                )
            })
            .collect();
        let (roots, alloc, _) = store
            .apply_batch(roots, alloc, PageDomain::Pk, 1, &batch, 2)
            .unwrap();
        store.sync_data().unwrap();
        store.on_superblock_synced();

        let cache = store.page_cache();
        let before = reads.load(Ordering::Relaxed);
        let k = 42u32.to_be_bytes();
        let first = seek_mvcc_cached(&cache, PageDomain::Pk, roots.root(1), &k, 1).unwrap();
        assert_eq!(first, Some((1, vec![42u8; 16])));
        let after_first = reads.load(Ordering::Relaxed);
        assert!(after_first > before);
        // Repeated lookup hits the verified cache with zero underlying reads.
        let second = seek_mvcc_cached(&cache, PageDomain::Pk, roots.root(1), &k, 1).unwrap();
        assert_eq!(second, first);
        assert_eq!(reads.load(Ordering::Relaxed), after_first);

        // Overwrite key 42 in a new commit; cached pages rewritten by CoW are invalidated.
        let upd = vec![(mvcc_key(&k, 2).unwrap(), Some(vec![99u8; 16]))];
        let (roots2, alloc2, _) = store
            .apply_batch(roots, alloc, PageDomain::Pk, 2, &upd, 3)
            .unwrap();
        let updated = seek_mvcc_cached(&cache, PageDomain::Pk, roots2.root(1), &k, 2).unwrap();
        assert_eq!(updated, Some((2, vec![99u8; 16])));

        // Flip a byte in the root page on disk: uncached `verify_index_file` must catch it.
        let off = roots2.pages[1] * 4096 + 80;
        let mut b = [0u8; 1];
        raw_r.read_exact_at(off, &mut b).unwrap();
        f.write_all_at(off, &[b[0] ^ 0xFF]).unwrap();
        assert!(verify_index_file(raw_r.as_ref(), 12, roots2, alloc2).is_err());
    }
}
