//! RFC 8949 CBOR streaming writer (`FormatWriter`, deterministic §4.2.1 & non-deterministic).

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::host::ByteWrite;
use crate::model::binary_codec::{BinaryCodec, define_binary_writer, write_num_raw_shared};
use crate::model::facts::{FactKind, FactSpan, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{FormatWriter, WriteError, WriteOptions, WriteReport};
use crate::model::{Node, NodeKind, TreeTape};

use super::decode::read_head;
use super::{CborError, DEFAULT_MAX_DEPTH, encode_cbor_float_deterministic, strip_leading_zeros};

/// Options controlling CBOR serialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CborWriteOptions {
    /// Enforce RFC 8949 §4.2.1 Core Deterministic Encoding (shortest headers, shortest lossless
    /// floats, bignum unification, bytewise lexicographically sorted map keys, duplicate rejection).
    pub deterministic: bool,
    /// When `deterministic` is `true`, use RFC 7049 §3.9 length-first key order instead of RFC 8949
    /// §4.2.1 bytewise lexicographic order.
    pub legacy_length_first_keys: bool,
    /// Maximum nesting depth allowed during encoding (default `256`).
    pub max_depth: usize,
}

impl Default for CborWriteOptions {
    #[inline]
    fn default() -> Self {
        Self {
            deterministic: false,
            legacy_length_first_keys: false,
            max_depth: DEFAULT_MAX_DEPTH,
        }
    }
}

pub(super) struct CborCodec;

define_binary_writer!(CborWriter, CborCodec, CborWriteOptions, CborError, "CBOR");

/// Serializes `tape` (and optional `facts`) into an owned CBOR byte buffer.
pub fn to_bytes(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    det: bool,
) -> Result<Vec<u8>, CborError> {
    to_bytes_with_options(
        tape,
        facts,
        CborWriteOptions {
            deterministic: det,
            ..Default::default()
        },
    )
}

#[inline(always)]
fn write_head(mt: u8, arg: u64, out: &mut Vec<u8>) {
    let (m, be) = (mt << 5, arg.to_be_bytes());
    let (ai, st) = match arg {
        0..=23 => return out.push(m | arg as u8),
        24..=0xFF => (24, 7),
        0x100..=0xFFFF => (25, 6),
        0x1_0000..=0xFFFF_FFFF => (26, 4),
        _ => (27, 0),
    };
    out.push(m | ai);
    out.extend_from_slice(&be[st..]);
}

#[inline(always)]
fn write_bytes(mt: u8, bytes: &[u8], out: &mut Vec<u8>) {
    write_head(mt, bytes.len() as u64, out);
    out.extend_from_slice(bytes);
}

fn write_bignum(neg: bool, mag: &[u8], det: bool, out: &mut Vec<u8>) {
    let s = strip_leading_zeros(mag);
    if det && s.len() <= 8 {
        let mut be = [0u8; 8];
        be[8 - s.len()..].copy_from_slice(s);
        return write_head(u8::from(neg), u64::from_be_bytes(be), out);
    }
    write_head(6, 2 + u64::from(neg), out);
    write_bytes(2, s, out);
}

fn reencode_tag4_det(raw: &[u8], out: &mut Vec<u8>) -> Option<()> {
    let (4, _, _, alen) = read_head(raw, 0).ok()? else {
        return None;
    };
    let (emt, eai, earg, ehlen) = read_head(raw, alen).ok()?;
    let mpos = (emt <= 1 && eai != 31).then_some(alen + ehlen)?;
    let (mmt, mai, marg, mhlen) = read_head(raw, mpos).ok()?;
    let mut tmp = alloc::vec![0xC4, 0x82];
    write_head(emt, earg, &mut tmp);
    match (mmt, mai, marg) {
        (0 | 1, 0..=27, _) => write_head(mmt, marg, &mut tmp),
        (6, 0..=27, 2 | 3) => {
            let (mut cur, mut mag) = (mpos + mhlen, Vec::new());
            let (2, bai, barg, bhlen) = read_head(raw, cur).ok()? else {
                return None;
            };
            let mut push = |c: usize, hl: usize, a: u64| -> Option<usize> {
                let n = usize::try_from(a).ok()?;
                mag.extend_from_slice(raw.get(c + hl..c + hl + n)?);
                Some(c + hl + n)
            };
            if bai != 31 {
                push(cur, bhlen, barg)?;
            } else {
                cur += 1;
                while *raw.get(cur)? != 0xFF {
                    let (2, ai, arg, hl) = read_head(raw, cur).ok()? else {
                        return None;
                    };
                    cur = (ai != 31).then(|| push(cur, hl, arg)).flatten()?;
                }
            }
            write_bignum(marg == 3, &mag, true, &mut tmp);
        }
        _ => return None,
    }
    out.extend_from_slice(&tmp);
    Some(())
}

impl BinaryCodec for CborCodec {
    type WriteOpts = CborWriteOptions;
    type Err = CborError;
    type FactCtx = (Option<u64>, Option<FactSpan>);
    type MapEntry = (Vec<u8>, Vec<u8>);
    type CurKey = Vec<u8>;

    const FORMAT: FormatId = FormatId::Cbor;
    const NULL_BYTE: u8 = 0xF6;
    const FALSE_BYTE: u8 = 0xF4;
    const SUPPORTS_BIGNUM: bool = true;

    #[inline(always)]
    fn cfg(opts: Self::WriteOpts) -> (usize, bool) {
        (opts.max_depth, opts.deterministic)
    }
    #[inline(always)]
    fn from_wopts(opts: WriteOptions) -> Self::WriteOpts {
        CborWriteOptions {
            deterministic: opts.sort_keys,
            ..Default::default()
        }
    }
    #[inline(always)]
    fn err(depth_pos: Option<u64>) -> Self::Err {
        depth_pos.map_or(CborError::InvalidUtf8(0), CborError::DepthExceeded)
    }
    fn err_to_write(e: Self::Err) -> WriteError {
        match e {
            CborError::Io(io) => WriteError::from(io),
            CborError::DuplicateCanonicalKey => WriteError::UnsupportedValue("duplicate CBOR key"),
            CborError::DepthExceeded(_) => WriteError::UnsupportedValue("CBOR depth exceeded"),
            CborError::LimitExceeded(_) => WriteError::OutOfMemory,
            _ => WriteError::UnsupportedValue("CBOR serialization error"),
        }
    }
    #[inline(always)]
    fn write_i64(v: i64, out: &mut Vec<u8>) {
        let arg = if v >= 0 {
            v as u64
        } else {
            (-1i64).wrapping_sub(v) as u64
        };
        write_head(u8::from(v < 0), arg, out);
    }
    #[inline(always)]
    fn write_u64(v: u64, out: &mut Vec<u8>) {
        write_head(0, v, out);
    }
    #[inline(always)]
    fn write_i128(
        v: i128,
        opts: Self::WriteOpts,
        out: &mut Vec<u8>,
        _: &mut Vec<u8>,
    ) -> Result<(), Self::Err> {
        let (neg, mag) = if v >= 0 {
            (false, v as u128)
        } else {
            (true, (-1i128 - v) as u128)
        };
        match u64::try_from(mag) {
            Ok(u) => write_head(u8::from(neg), u, out),
            Err(_) => write_bignum(neg, &mag.to_be_bytes(), opts.deterministic, out),
        }
        Ok(())
    }
    #[inline(always)]
    fn write_float(val: f64, opts: Self::WriteOpts, out: &mut Vec<u8>) {
        if opts.deterministic {
            encode_cbor_float_deterministic(val, out);
        } else {
            out.push(0xFB);
            out.extend_from_slice(&val.to_be_bytes());
        }
    }
    #[inline(always)]
    fn write_str(s: &[u8], out: &mut Vec<u8>) -> Result<(), Self::Err> {
        write_bytes(3, s, out);
        Ok(())
    }
    #[inline(always)]
    fn write_bin(b: &[u8], out: &mut Vec<u8>) -> Result<(), Self::Err> {
        write_bytes(2, b, out);
        Ok(())
    }
    #[inline]
    fn write_temporal_or_dec(
        p: u64,
        m: u32,
        k: NodeKind,
        (inner, _): Self::FactCtx,
        opts: Self::WriteOpts,
        o: &mut Vec<u8>,
        s: &mut Vec<u8>,
    ) -> Result<(), Self::Err> {
        if k == NodeKind::Timestamp64 && inner == Some(1) {
            let (t, tps) = (i128::from(p as i64), 10i128.pow(3 * ((m >> 16) & 3)));
            o.push(0xC1);
            if t % tps == 0
                && let Ok(si) = i64::try_from(t / tps)
            {
                Self::write_i64(si, o);
            } else {
                Self::write_float(t as f64 / tps as f64, opts, o);
            }
        } else if k == NodeKind::Timestamp64 {
            o.push(0xC0);
            s.clear();
            crate::model::write::write_timestamp64_raw_bytes(p as i64, ((m >> 16) & 3) as u8, 1, s);
            write_bytes(3, s, o);
        } else {
            o.extend_from_slice(&[0xC4, 0x82]);
            Self::write_i64(-i64::from((m >> 8) as i8), o);
            Self::write_i64(p as i64, o);
        }
        Ok(())
    }
    #[inline(always)]
    fn write_container_head(is_map: bool, n: usize, out: &mut Vec<u8>) -> Result<(), Self::Err> {
        write_head(4 + u8::from(is_map), n as u64, out);
        Ok(())
    }
    #[inline(always)]
    fn patch_container(
        is_map: bool,
        n: usize,
        hp: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), Self::Err> {
        let mt = 4 + u8::from(is_map);
        if n < 24 {
            out[hp] = (mt << 5) | n as u8;
        } else {
            let mut h = Vec::with_capacity(9);
            write_head(mt, n as u64, &mut h);
            out.splice(hp..=hp, h);
        }
        Ok(())
    }
    fn finish_map(
        mut enc: Vec<Self::MapEntry>,
        opts: Self::WriteOpts,
        out: &mut Vec<u8>,
    ) -> Result<(), Self::Err> {
        write_head(5, enc.len() as u64, out);
        if opts.deterministic {
            if opts.legacy_length_first_keys {
                enc.sort_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(&b.0)));
            } else {
                enc.sort_by(|a, b| a.0.cmp(&b.0));
            }
            if enc.windows(2).any(|w| w[0].0 == w[1].0) {
                return Err(CborError::DuplicateCanonicalKey);
            }
        }
        for (kb, vb) in enc {
            out.extend_from_slice(&kb);
            out.extend_from_slice(&vb);
        }
        Ok(())
    }
    #[inline(always)]
    fn sink_cur_key(_: Option<bool>, _: &[u8], _: &[u8], enc: Vec<u8>) -> Self::CurKey {
        enc
    }
    #[inline(always)]
    fn sink_entry(cur: Self::CurKey, val: Vec<u8>) -> Self::MapEntry {
        (cur, val)
    }
    #[inline(always)]
    fn node_entry(
        _: &TreeTape<'_>,
        _: usize,
        kb: Vec<u8>,
        vb: Vec<u8>,
        _: &mut Vec<u8>,
    ) -> Self::MapEntry {
        (kb, vb)
    }
    #[inline(always)]
    fn str_entry(key: &[u8], vb: Vec<u8>) -> Result<Self::MapEntry, Self::Err> {
        let mut kb = Vec::with_capacity(key.len() + 5);
        write_bytes(3, key, &mut kb);
        Ok((kb, vb))
    }
    fn handle_facts(
        tape: &TreeTape<'_>,
        facts: &TreeFacts,
        idx: usize,
        opts: Self::WriteOpts,
        out: &mut Vec<u8>,
    ) -> Result<Option<Self::FactCtx>, Self::Err> {
        let node = tape.nodes()[idx];
        let (mut tags, mut raw_bi, mut raw_dec) = (Vec::new(), None, None);
        for e in facts.facts_for(idx as u32) {
            match e.kind {
                FactKind::CborTag(t) => tags.push(t),
                FactKind::RawBigInt(sp) => raw_bi = Some(sp),
                FactKind::RawDecimal(sp) => raw_dec = Some(sp),
                _ => {}
            }
        }
        let inner = tags.last().copied();
        let trim = matches!((inner, node.kind()), (Some(2 | 3), _) if raw_bi.is_some())
            || matches!((inner, node.kind()), (Some(4), _) if raw_dec.is_some())
            || matches!(
                (inner, node.kind()),
                (Some(0 | 1), Some(NodeKind::Timestamp64))
            );
        for &t in &tags[..tags.len() - usize::from(trim)] {
            write_head(6, t, out);
        }
        if let (Some(t @ (2 | 3)), Some(sp)) = (inner, raw_bi)
            && let Some(mag) = facts.resolve_span(sp, tape.src())
        {
            write_bignum(t == 3, mag, opts.deterministic, out);
            return Ok(None);
        }
        if let (Some(4), Some(sp)) = (inner, raw_dec)
            && let Some(raw) = facts.resolve_span(sp, tape.src())
        {
            if !opts.deterministic {
                out.push(0xC4);
                out.extend_from_slice(raw);
                return Ok(None);
            } else if node.kind() != Some(NodeKind::Decimal64)
                && reencode_tag4_det(raw, out).is_some()
            {
                return Ok(None);
            }
        }
        Ok(Some((inner, raw_bi)))
    }
    fn write_number_with_ctx(
        tape: &TreeTape<'_>,
        facts: Option<&TreeFacts>,
        node: Node,
        (_, raw_bi): Self::FactCtx,
        opts: Self::WriteOpts,
        out: &mut Vec<u8>,
        sc: &mut Vec<u8>,
    ) -> Result<(), Self::Err> {
        if let (Some(sp), Some(f)) = (raw_bi, facts)
            && let Some(mag) = f.resolve_span(sp, tape.src())
            && mag.len() <= 8
        {
            let mut be = [0u8; 8];
            be[8 - mag.len()..].copy_from_slice(mag);
            write_head(1, u64::from_be_bytes(be), out);
            Ok(())
        } else {
            write_num_raw_shared::<Self>(
                tape.raw_bytes(node).unwrap_or(b"0"),
                node.flags(),
                opts,
                out,
                sc,
            )
        }
    }
    #[cfg(feature = "__columnar")]
    #[inline(always)]
    fn write_decimal128(
        value: i128,
        scale: i8,
        opts: Self::WriteOpts,
        out: &mut Vec<u8>,
        sc: &mut Vec<u8>,
    ) -> Result<(), Self::Err> {
        out.extend_from_slice(&[0xC4, 0x82]);
        Self::write_i64(-i64::from(scale), out);
        Self::write_i128(value, opts, out, sc)
    }
}
