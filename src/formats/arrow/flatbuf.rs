//! Hand-written zero-dependency FlatBuffers verifier, zero-copy reader, and backwards-growing
//! builder (`#![forbid(unsafe_code)]`, `no_std + alloc`, Rust 1.89 lifetime-lint clean).

#![forbid(unsafe_code)]

use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::vec::Vec;

use super::{ArrowError, ensure};

const MAX_FB_TABLES: u32 = 65_536;
const MAX_FB_DEPTH: u16 = 64;

#[inline]
fn le16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
#[inline]
fn le32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
#[inline]
fn bad(m: &'static str) -> ArrowError {
    ArrowError::Corrupt(m)
}
#[inline]
fn fits(off: usize, len: usize, max: usize) -> bool {
    off.checked_add(len).is_some_and(|e| e <= max)
}

#[derive(Clone, Copy)]
pub(crate) struct FbTable<'buf> {
    buf: &'buf [u8],
    pos: usize,
    vtable: usize,
    vtable_len: usize,
    obj_len: usize,
}

pub(crate) struct FbVerifier<'buf> {
    buf: &'buf [u8],
    tables: u32,
    pub(crate) depth: u16,
    str_bytes: usize,
    max_str_bytes: usize,
    seen_fields: BTreeSet<usize>,
}

impl<'buf> FbVerifier<'buf> {
    #[inline]
    pub(crate) fn new(buf: &'buf [u8]) -> Self {
        Self {
            buf,
            tables: 0,
            depth: 0,
            str_bytes: 0,
            max_str_bytes: buf.len().saturating_mul(2).max(65_536),
            seen_fields: BTreeSet::new(),
        }
    }

    pub(crate) fn charge_str(&mut self, len: usize) -> Result<(), ArrowError> {
        let add = len.saturating_add(core::mem::size_of::<String>());
        self.str_bytes = self.str_bytes.saturating_add(add);
        ensure(self.str_bytes <= self.max_str_bytes, "FB str budget")
    }

    pub(crate) fn mark_field(&mut self, pos: usize) -> Result<(), ArrowError> {
        ensure(self.seen_fields.insert(pos), "aliased FB Field")
    }

    pub(crate) fn root_table(&mut self) -> Result<FbTable<'buf>, ArrowError> {
        ensure(self.buf.len() >= 8, "FB root")?;
        self.table_at(le32(self.buf, 0) as usize)
    }

    pub(crate) fn table_at(&mut self, pos: usize) -> Result<FbTable<'buf>, ArrowError> {
        self.tables = self.tables.saturating_add(1);
        let n = self.buf.len();
        ensure(
            self.tables <= MAX_FB_TABLES
                && self.depth < MAX_FB_DEPTH
                && (pos & 3) == 0
                && fits(pos, 4, n),
            "FB OOB",
        )?;
        let soff = (le32(self.buf, pos) as i32) as isize;
        let vt = (pos as isize)
            .checked_sub(soff)
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&v| (v & 1) == 0 && fits(v, 4, n))
            .ok_or(bad("FB vtable"))?;
        let (vlen, olen) = (le16(self.buf, vt) as usize, le16(self.buf, vt + 2) as usize);
        ensure(
            vlen >= 4 && (vlen & 1) == 0 && olen >= 4 && fits(vt, vlen, n) && fits(pos, olen, n),
            "FB bounds",
        )?;
        Ok(FbTable {
            buf: self.buf,
            pos,
            vtable: vt,
            vtable_len: vlen,
            obj_len: olen,
        })
    }
}

macro_rules! fb_scalars {
    ($($fn:ident : $ty:ty, $sz:expr);* $(;)?) => {$(
        #[inline]
        pub(crate) fn $fn(&self, vt: usize, def: $ty) -> Result<$ty, ArrowError> {
            let Some(p) = self.field_pos(vt, $sz, $sz)? else { return Ok(def); };
            Ok(<$ty>::from_le_bytes(self.buf[p..p + $sz].try_into().unwrap()))
        }
    )*};
}

impl<'buf> FbTable<'buf> {
    #[inline]
    pub(crate) const fn pos(&self) -> usize {
        self.pos
    }

    #[inline]
    fn field_pos(&self, vt: usize, sz: usize, align: usize) -> Result<Option<usize>, ArrowError> {
        if vt >= self.vtable_len {
            return Ok(None);
        }
        let foff = le16(self.buf, self.vtable + vt) as usize;
        if foff == 0 {
            return Ok(None);
        }
        ensure(foff >= 4 && fits(foff, sz, self.obj_len), "FB field")?;
        let abs = self.pos + foff;
        ensure((abs & (align - 1)) == 0, "FB align")?;
        Ok(Some(abs))
    }

    fb_scalars!(get_u8: u8, 1; get_i8: i8, 1; get_i16: i16, 2; get_i32: i32, 4; get_i64: i64, 8);

    #[inline]
    pub(crate) fn get_bool(&self, vt: usize, def: bool) -> Result<bool, ArrowError> {
        Ok(self.get_u8(vt, u8::from(def))? != 0)
    }

    fn uoffset(&self, vt: usize) -> Result<Option<usize>, ArrowError> {
        self.field_pos(vt, 4, 4)?
            .map(|p| p.checked_add(le32(self.buf, p) as usize).ok_or(bad("uoff")))
            .transpose()
    }

    pub(crate) fn get_str(
        &self,
        v: &mut FbVerifier<'buf>,
        vt: usize,
    ) -> Result<Option<&'buf str>, ArrowError> {
        let Some(sp) = self.uoffset(vt)? else {
            return Ok(None);
        };
        ensure((sp & 3) == 0 && fits(sp, 5, self.buf.len()), "FB str")?;
        let end = sp
            .checked_add(4)
            .and_then(|s| s.checked_add(le32(self.buf, sp) as usize))
            .filter(|&e| e < self.buf.len() && self.buf[e] == 0)
            .ok_or(bad("FB str"))?;
        let s = core::str::from_utf8(&self.buf[sp + 4..end]).map_err(|_| bad("UTF-8"))?;
        v.charge_str(s.len())?;
        Ok(Some(s))
    }

    pub(crate) fn get_table(
        &self,
        v: &mut FbVerifier<'buf>,
        vt: usize,
    ) -> Result<Option<FbTable<'buf>>, ArrowError> {
        self.uoffset(vt)?.map(|t| v.table_at(t)).transpose()
    }

    pub(crate) fn get_struct_bytes(
        &self,
        vt: usize,
        elem: usize,
        align: usize,
    ) -> Result<Option<(usize, &'buf [u8])>, ArrowError> {
        let Some(vp) = self.uoffset(vt)? else {
            return Ok(None);
        };
        ensure((vp & 3) == 0 && fits(vp, 4, self.buf.len()), "FB vec")?;
        let (count, start) = (le32(self.buf, vp) as usize, vp + 4);
        ensure(count == 0 || (start & (align - 1)) == 0, "vec align")?;
        let end = count
            .checked_mul(elem)
            .and_then(|n| start.checked_add(n))
            .filter(|&e| e <= self.buf.len())
            .ok_or(bad("vec OOB"))?;
        Ok(Some((count, &self.buf[start..end])))
    }

    pub(crate) fn get_vector_tables(
        &self,
        v: &mut FbVerifier<'buf>,
        vt: usize,
    ) -> Result<Vec<FbTable<'buf>>, ArrowError> {
        let Some((count, bytes)) = self.get_struct_bytes(vt, 4, 4)? else {
            return Ok(Vec::new());
        };
        let base = self.uoffset(vt)?.unwrap() + 4;
        let mut out = Vec::with_capacity(count.min(1024));
        for (i, c) in bytes.as_chunks::<4>().0.iter().enumerate() {
            let p = (base + i * 4)
                .checked_add(le32(c, 0) as usize)
                .ok_or(bad("vec tbl"))?;
            out.push(v.table_at(p)?);
        }
        Ok(out)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct FbBuilder {
    buf: Vec<u8>,
    head: usize,
    max_align: usize,
    slots: [u32; 16],
    num_slots: usize,
    table_end: u32,
}

impl FbBuilder {
    pub(crate) fn new() -> Self {
        Self {
            buf: alloc::vec![0u8; 512],
            head: 512,
            max_align: 8,
            slots: [0; 16],
            num_slots: 0,
            table_end: 0,
        }
    }
    pub(crate) fn reset(&mut self) {
        (self.head, self.max_align, self.num_slots) = (self.buf.len(), 8, 0);
    }
    #[inline]
    pub(crate) fn len(&self) -> u32 {
        (self.buf.len() - self.head) as u32
    }
    fn reserve(&mut self, needed: usize) {
        if self.head >= needed {
            return;
        }
        let used = self.buf.len() - self.head;
        let cap = (self.buf.len() * 2).max(used + needed + 256);
        let mut next = alloc::vec![0u8; cap];
        next[cap - used..].copy_from_slice(&self.buf[self.head..]);
        (self.buf, self.head) = (next, cap - used);
    }
    #[inline]
    pub(crate) fn align(&mut self, size: usize, extra: usize) {
        self.max_align = self.max_align.max(size);
        let pad = ((self.len() as usize) + extra).wrapping_neg() & (size - 1);
        if pad > 0 {
            self.reserve(pad);
            self.head -= pad;
            self.buf[self.head..self.head + pad].fill(0);
        }
    }
    #[inline]
    pub(crate) fn push(&mut self, src: &[u8]) {
        self.reserve(src.len());
        self.head -= src.len();
        self.buf[self.head..self.head + src.len()].copy_from_slice(src);
    }
    #[inline]
    pub(crate) fn push_uoffset(&mut self, target: u32) {
        self.align(4, 0);
        self.push(&((self.len() + 4) - target).to_le_bytes());
    }
    pub(crate) fn create_string(&mut self, s: &str) -> u32 {
        let b = s.as_bytes();
        self.align(4, b.len() + 1);
        self.push(&[0]);
        self.push(b);
        self.push(&(b.len() as u32).to_le_bytes());
        self.len()
    }
    pub(crate) fn create_uoffset_vector(&mut self, targets: &[u32]) -> u32 {
        self.align(4, targets.len() * 4);
        for &t in targets.iter().rev() {
            self.push_uoffset(t);
        }
        self.push(&(targets.len() as u32).to_le_bytes());
        self.len()
    }
    pub(crate) fn create_struct_vector(&mut self, raw: &[u8], count: u32, align: usize) -> u32 {
        self.align(align.max(4), raw.len());
        self.push(raw);
        self.push(&count.to_le_bytes());
        self.len()
    }
    pub(crate) fn start_table(&mut self, num_slots: usize) {
        self.num_slots = num_slots;
        self.slots[..num_slots].fill(0);
        self.table_end = self.len();
    }
    #[inline]
    pub(crate) fn slot(&mut self, s: usize, align: usize, b: &[u8]) {
        self.align(align, 0);
        self.push(b);
        self.slots[s] = self.len();
    }
    #[inline]
    pub(crate) fn slot_bool(&mut self, s: usize, v: bool) {
        if v {
            self.slot(s, 1, &[1]);
        }
    }
    #[inline]
    pub(crate) fn slot_nz_i64(&mut self, s: usize, v: i64) {
        if v != 0 {
            self.slot(s, 8, &v.to_le_bytes());
        }
    }
    #[inline]
    pub(crate) fn add_uoffset(&mut self, s: usize, target: u32) {
        self.push_uoffset(target);
        self.slots[s] = self.len();
    }
    #[inline]
    pub(crate) fn opt_uoffset(&mut self, s: usize, target: Option<u32>) {
        if let Some(t) = target {
            self.add_uoffset(s, t);
        }
    }

    pub(crate) fn end_table(&mut self) -> u32 {
        self.align(4, 0);
        self.push(&[0u8; 4]);
        let (tpos, mut eff) = (self.len(), self.num_slots);
        while eff > 0 && self.slots[eff - 1] == 0 {
            eff -= 1;
        }
        let vlen = (4 + eff * 2) as u16;
        let mut vt = [0u8; 36];
        vt[0..2].copy_from_slice(&vlen.to_le_bytes());
        vt[2..4].copy_from_slice(&((tpos - self.table_end) as u16).to_le_bytes());
        for i in 0..eff {
            let off = if self.slots[i] == 0 {
                0u16
            } else {
                (tpos - self.slots[i]) as u16
            };
            vt[4 + i * 2..6 + i * 2].copy_from_slice(&off.to_le_bytes());
        }
        self.align(2, vlen as usize);
        self.push(&vt[..vlen as usize]);
        let (at, diff) = (
            self.buf.len() - tpos as usize,
            (self.len() as i32) - (tpos as i32),
        );
        self.buf[at..at + 4].copy_from_slice(&diff.to_le_bytes());
        tpos
    }

    pub(crate) fn finish(&mut self, root: u32) -> &[u8] {
        self.align(self.max_align.max(8), 4);
        self.push_uoffset(root);
        &self.buf[self.head..]
    }
}
