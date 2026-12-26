//! Streaming MessagePack writer implementing [`crate::model::write::FormatWriter`].

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::host::ByteWrite;
use crate::model::binary_codec::{BinaryCodec, define_binary_writer};
use crate::model::facts::{FactKind, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    FormatWriter, WriteError, WriteOptions, WriteReport, write_decimal128_bytes,
};
use crate::model::{NodeKind, TreeTape, node_flags};

use super::{DEFAULT_MAX_DEPTH, MsgPackError, encode_timestamp};

/// Options controlling MessagePack serialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MsgPackWriteOptions {
    /// Sort map keys lexicographically by UTF-8 key order (falling back to encoded bytes for
    /// non-string keys; default `false`).
    pub sort_keys: bool,
    /// Narrow `f64` values to `float32` (`0xCA`) when lossless (default `false`).
    pub compact_floats: bool,
    /// Maximum nesting depth allowed during encoding (default `256`).
    pub max_depth: usize,
}

impl Default for MsgPackWriteOptions {
    #[inline]
    fn default() -> Self {
        Self {
            sort_keys: false,
            compact_floats: false,
            max_depth: DEFAULT_MAX_DEPTH,
        }
    }
}

pub(super) struct MsgPackCodec;

define_binary_writer!(
    MsgPackWriter,
    MsgPackCodec,
    MsgPackWriteOptions,
    MsgPackError,
    "MessagePack"
);

/// Serializes `tape` (and optional `facts`) into an owned MessagePack byte buffer.
pub fn to_bytes(tape: &TreeTape<'_>, facts: Option<&TreeFacts>) -> Result<Vec<u8>, MsgPackError> {
    to_bytes_with_options(tape, facts, MsgPackWriteOptions::default())
}

#[inline(always)]
fn write_len(
    len: usize,
    fix: Option<(u8, u32)>,
    tags: [u8; 3],
    out: &mut Vec<u8>,
) -> Result<(), MsgPackError> {
    let len = u32::try_from(len).map_err(|_| MsgPackError::LimitExceeded(0))?;
    if let Some((base, max)) = fix
        && len <= max
    {
        out.push(base | len as u8);
        return Ok(());
    }
    let (tag, st) = match len {
        0..=0xFF if tags[0] != 0 => (tags[0], 3),
        0..=0xFFFF => (tags[1], 2),
        _ => (tags[2], 0),
    };
    out.push(tag);
    out.extend_from_slice(&len.to_be_bytes()[st..]);
    Ok(())
}

type SortKey = (bool, Vec<u8>);

impl BinaryCodec for MsgPackCodec {
    type WriteOpts = MsgPackWriteOptions;
    type Err = MsgPackError;
    type FactCtx = ();
    type MapEntry = (SortKey, Vec<u8>, Vec<u8>);
    type CurKey = (SortKey, Vec<u8>);

    const FORMAT: FormatId = FormatId::MsgPack;
    const NULL_BYTE: u8 = 0xC0;
    const FALSE_BYTE: u8 = 0xC2;
    const SUPPORTS_BIGNUM: bool = false;

    #[inline(always)]
    fn cfg(opts: Self::WriteOpts) -> (usize, bool) {
        (opts.max_depth, opts.sort_keys)
    }
    #[inline(always)]
    fn from_wopts(opts: WriteOptions) -> Self::WriteOpts {
        MsgPackWriteOptions {
            sort_keys: opts.sort_keys,
            ..Default::default()
        }
    }
    #[inline(always)]
    fn err(depth_pos: Option<u64>) -> Self::Err {
        depth_pos.map_or(MsgPackError::InvalidUtf8(0), MsgPackError::DepthExceeded)
    }
    fn err_to_write(e: Self::Err) -> WriteError {
        match e {
            MsgPackError::Io(io) => WriteError::from(io),
            MsgPackError::LimitExceeded(_) => WriteError::OutOfMemory,
            MsgPackError::DepthExceeded(_) => {
                WriteError::UnsupportedValue("MessagePack depth exceeded")
            }
            _ => WriteError::UnsupportedValue("MessagePack serialization error"),
        }
    }
    #[inline(always)]
    fn write_u64(v: u64, out: &mut Vec<u8>) {
        let be = v.to_be_bytes();
        let (tag, st) = match v {
            0..=127 => return out.push(v as u8),
            128..=0xFF => (0xCC, 7),
            0x100..=0xFFFF => (0xCD, 6),
            0x1_0000..=0xFFFF_FFFF => (0xCE, 4),
            _ => (0xCF, 0),
        };
        out.push(tag);
        out.extend_from_slice(&be[st..]);
    }
    #[inline(always)]
    fn write_i64(v: i64, out: &mut Vec<u8>) {
        if v >= 0 {
            return Self::write_u64(v as u64, out);
        }
        let be = v.to_be_bytes();
        let (tag, st) = match v {
            -32..=-1 => return out.push(v as u8),
            -128..=-33 => (0xD0, 7),
            -32768..=-129 => (0xD1, 6),
            -2147483648..=-32769 => (0xD2, 4),
            _ => (0xD3, 0),
        };
        out.push(tag);
        out.extend_from_slice(&be[st..]);
    }
    #[inline(always)]
    fn write_i128(
        v: i128,
        _: Self::WriteOpts,
        out: &mut Vec<u8>,
        sc: &mut Vec<u8>,
    ) -> Result<(), Self::Err> {
        if let Ok(iv) = i64::try_from(v) {
            Self::write_i64(iv, out);
        } else if let Ok(uv) = u64::try_from(v) {
            Self::write_u64(uv, out);
        } else {
            sc.clear();
            crate::model::write::write_i128_bytes(v, sc);
            Self::write_str(sc, out)?;
        }
        Ok(())
    }
    #[inline(always)]
    fn write_float(v: f64, opts: Self::WriteOpts, out: &mut Vec<u8>) {
        if opts.compact_floats && f64::from(v as f32).to_bits() == v.to_bits() {
            out.push(0xCA);
            return out.extend_from_slice(&(v as f32).to_be_bytes());
        }
        out.push(0xCB);
        out.extend_from_slice(&v.to_be_bytes());
    }
    #[inline(always)]
    fn write_str(s: &[u8], out: &mut Vec<u8>) -> Result<(), Self::Err> {
        write_len(s.len(), Some((0xA0, 31)), [0xD9, 0xDA, 0xDB], out)?;
        out.extend_from_slice(s);
        Ok(())
    }
    #[inline(always)]
    fn write_bin(b: &[u8], out: &mut Vec<u8>) -> Result<(), Self::Err> {
        write_len(b.len(), None, [0xC4, 0xC5, 0xC6], out)?;
        out.extend_from_slice(b);
        Ok(())
    }
    #[inline]
    fn write_temporal_or_dec(
        p: u64,
        m: u32,
        k: NodeKind,
        _: Self::FactCtx,
        _: Self::WriteOpts,
        out: &mut Vec<u8>,
        sc: &mut Vec<u8>,
    ) -> Result<(), Self::Err> {
        if k == NodeKind::Timestamp64 {
            let (tps, t) = (10i128.pow(3 * ((m >> 16) & 3)), i128::from(p as i64));
            let ns = (t.rem_euclid(tps) * (1_000_000_000 / tps)) as u32;
            encode_timestamp(t.div_euclid(tps) as i64, ns, out);
        } else {
            sc.clear();
            write_decimal128_bytes(i128::from(p as i64), ((m >> 8) & 0xFF) as i8, sc);
            Self::write_str(sc, out)?;
        }
        Ok(())
    }
    #[inline(always)]
    fn write_container_head(m: bool, n: usize, out: &mut Vec<u8>) -> Result<(), Self::Err> {
        let f = if m { 0x80 } else { 0x90 };
        let t = if m { [0, 0xDE, 0xDF] } else { [0, 0xDC, 0xDD] };
        write_len(n, Some((f, 15)), t, out)
    }
    #[inline(always)]
    fn patch_container(m: bool, n: usize, hp: usize, out: &mut Vec<u8>) -> Result<(), Self::Err> {
        if n <= 15 {
            out[hp] = (if m { 0x80 } else { 0x90 }) | n as u8;
        } else {
            let mut h = Vec::with_capacity(5);
            Self::write_container_head(m, n, &mut h)?;
            out.splice(hp..=hp, h);
        }
        Ok(())
    }
    fn finish_map(
        mut enc: Vec<Self::MapEntry>,
        opts: Self::WriteOpts,
        out: &mut Vec<u8>,
    ) -> Result<(), Self::Err> {
        Self::write_container_head(true, enc.len(), out)?;
        if opts.sort_keys {
            enc.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        }
        for (_, kb, vb) in enc {
            out.extend_from_slice(&kb);
            out.extend_from_slice(&vb);
        }
        Ok(())
    }
    #[inline(always)]
    fn sink_cur_key(sk: Option<bool>, raw: &[u8], sc: &[u8], enc: Vec<u8>) -> Self::CurKey {
        let k = sk.map_or_else(
            || (true, enc.clone()),
            |u| (false, if u { sc.to_vec() } else { raw.to_vec() }),
        );
        (k, enc)
    }
    #[inline(always)]
    fn sink_entry((k, kb): Self::CurKey, val: Vec<u8>) -> Self::MapEntry {
        (k, kb, val)
    }
    fn node_entry(
        tape: &TreeTape<'_>,
        key_idx: usize,
        kb: Vec<u8>,
        vb: Vec<u8>,
        sc: &mut Vec<u8>,
    ) -> Self::MapEntry {
        let kn = tape.nodes()[key_idx];
        let sk = match kn.kind() {
            Some(NodeKind::String) if (kn.flags() & node_flags::NEEDS_DECODE) != 0 => {
                let _ = tape.decode_string(kn, sc);
                (false, sc.clone())
            }
            Some(NodeKind::String | NodeKind::Text | NodeKind::Attr) => {
                (false, tape.raw_bytes(kn).unwrap_or(&[]).to_vec())
            }
            _ => (true, kb.clone()),
        };
        (sk, kb, vb)
    }
    #[inline(always)]
    fn str_entry(key: &[u8], vb: Vec<u8>) -> Result<Self::MapEntry, Self::Err> {
        let mut kb = Vec::with_capacity(key.len() + 5);
        Self::write_str(key, &mut kb)?;
        Ok(((false, key.to_vec()), kb, vb))
    }
    fn handle_facts(
        tape: &TreeTape<'_>,
        facts: &TreeFacts,
        idx: usize,
        _: Self::WriteOpts,
        out: &mut Vec<u8>,
    ) -> Result<Option<Self::FactCtx>, Self::Err> {
        for e in facts.facts_for(idx as u32) {
            if let FactKind::MsgPackExt { ext_type, data } = e.kind
                && let Some(raw) = facts.resolve_span(data, tape.src())
            {
                match raw.len() {
                    1 | 2 | 4 | 8 | 16 => out.extend_from_slice(&[
                        0xD4 + raw.len().trailing_zeros() as u8,
                        ext_type as u8,
                    ]),
                    n => {
                        write_len(n, None, [0xC7, 0xC8, 0xC9], out)?;
                        out.push(ext_type as u8);
                    }
                }
                out.extend_from_slice(raw);
                return Ok(None);
            }
        }
        Ok(Some(()))
    }
    #[cfg(feature = "__columnar")]
    #[inline(always)]
    fn write_decimal128(
        value: i128,
        scale: i8,
        _: Self::WriteOpts,
        out: &mut Vec<u8>,
        sc: &mut Vec<u8>,
    ) -> Result<(), Self::Err> {
        sc.clear();
        write_decimal128_bytes(value, scale, sc);
        Self::write_str(sc, out)
    }
}
