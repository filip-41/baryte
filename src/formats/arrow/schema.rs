//! Arrow IPC `Schema.fbs`, `Message.fbs`, and `File.fbs` FlatBuffers decoders and encoders.

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use crate::model::columnar::TimeUnit;

use super::flatbuf::{FbBuilder, FbTable, FbVerifier};
use super::{
    ArrowCompression, ArrowDictEncoding, ArrowError, ArrowField, ArrowSchema, ArrowType, ensure,
};

pub(crate) const METADATA_V5: i16 = 4;
pub(crate) const HDR_SCHEMA: u8 = 1;
pub(crate) const HDR_DICTIONARY_BATCH: u8 = 2;
pub(crate) const HDR_RECORD_BATCH: u8 = 3;
const EXT_NAME_KEY: &str = "ARROW:extension:name";
const EXT_META_KEY: &str = "ARROW:extension:metadata";
const VARIANT_EXT_NAME: &str = "arrow.parquet.variant";

#[inline]
fn bad(m: &'static str) -> ArrowError {
    ArrowError::Corrupt(m)
}
#[inline]
fn unsup(m: &'static str) -> ArrowError {
    ArrowError::Unsupported(m)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IpcBlock(pub(crate) i64, pub(crate) i32, pub(crate) i64);

impl IpcBlock {
    pub(crate) fn encode(self) -> [u8; 24] {
        let mut o = [0u8; 24];
        o[0..8].copy_from_slice(&self.0.to_le_bytes());
        o[8..12].copy_from_slice(&self.1.to_le_bytes());
        o[16..24].copy_from_slice(&self.2.to_le_bytes());
        o
    }
}

#[derive(Debug, Clone)]
pub(crate) struct RecordBatchMeta {
    pub(crate) length: usize,
    pub(crate) nodes: Vec<(i64, i64)>,
    pub(crate) buffers: Vec<(i64, i64)>,
    pub(crate) compression: ArrowCompression,
    pub(crate) variadic_counts: Vec<usize>,
}

#[derive(Debug, Clone)]
pub(crate) enum MessagePayload {
    Schema(ArrowSchema),
    RecordBatch(RecordBatchMeta),
    DictionaryBatch {
        id: i64,
        data: RecordBatchMeta,
        is_delta: bool,
    },
}

pub(crate) fn decode_footer(
    buf: &[u8],
) -> Result<(ArrowSchema, Vec<IpcBlock>, Vec<IpcBlock>), ArrowError> {
    let mut v = FbVerifier::new(buf);
    let root = v.root_table()?;
    let sch_t = root.get_table(&mut v, 6)?.ok_or(bad("Footer Schema"))?;
    let schema = decode_schema(&mut v, sch_t)?;
    let blocks = |vt| -> Result<Vec<IpcBlock>, ArrowError> {
        let Some((c, b)) = root.get_struct_bytes(vt, 24, 8)? else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(c.min(4096));
        for ch in b.as_chunks::<24>().0 {
            let blk = IpcBlock(
                i64::from_le_bytes(ch[0..8].try_into().unwrap()),
                i32::from_le_bytes(ch[8..12].try_into().unwrap()),
                i64::from_le_bytes(ch[16..24].try_into().unwrap()),
            );
            ensure(blk.0 >= 0 && blk.1 > 0 && blk.2 >= 0, "Block")?;
            out.push(blk);
        }
        Ok(out)
    };
    Ok((schema, blocks(8)?, blocks(10)?))
}

pub(crate) fn decode_message(buf: &[u8]) -> Result<(MessagePayload, u64), ArrowError> {
    let mut v = FbVerifier::new(buf);
    let root = v.root_table()?;
    let hdr_type = root.get_u8(6, 0)?;
    let hdr = root.get_table(&mut v, 8)?.ok_or(bad("Message header"))?;
    let blen = u64::try_from(root.get_i64(10, 0)?).map_err(|_| bad("len"))?;
    let payload = match hdr_type {
        HDR_SCHEMA => MessagePayload::Schema(decode_schema(&mut v, hdr)?),
        HDR_RECORD_BATCH => MessagePayload::RecordBatch(decode_rb(&mut v, hdr, blen)?),
        HDR_DICTIONARY_BATCH => {
            let dt = hdr.get_table(&mut v, 6)?.ok_or(bad("Dict data"))?;
            MessagePayload::DictionaryBatch {
                id: hdr.get_i64(4, 0)?,
                data: decode_rb(&mut v, dt, blen)?,
                is_delta: hdr.get_bool(8, false)?,
            }
        }
        _ => return Err(unsup("MessageHeader")),
    };
    Ok((payload, blen))
}

fn decode_schema<'b>(v: &mut FbVerifier<'b>, tbl: FbTable<'b>) -> Result<ArrowSchema, ArrowError> {
    let big_endian = tbl.get_i16(4, 0)? != 0;
    let fields = tbl
        .get_vector_tables(v, 6)?
        .into_iter()
        .map(|ft| decode_field(v, ft))
        .collect::<Result<_, _>>()?;
    Ok(ArrowSchema { fields, big_endian })
}

fn decode_field<'b>(v: &mut FbVerifier<'b>, tbl: FbTable<'b>) -> Result<ArrowField, ArrowError> {
    ensure(v.depth < 64, "FlatBuffer depth limit")?;
    v.depth += 1;
    let res = decode_field_inner(v, tbl);
    v.depth -= 1;
    res
}

fn decode_field_inner<'b>(
    v: &mut FbVerifier<'b>,
    tbl: FbTable<'b>,
) -> Result<ArrowField, ArrowError> {
    v.mark_field(tbl.pos())?;
    let (name, nullable) = (
        String::from(tbl.get_str(v, 4)?.unwrap_or("")),
        tbl.get_bool(6, false)?,
    );
    let (tag, ttbl) = (tbl.get_u8(8, 0)?, tbl.get_table(v, 10)?);
    let dictionary = tbl
        .get_table(v, 12)?
        .map(|dt| {
            let (bw, sgn) = match dt.get_table(v, 6)? {
                Some(it) => (it.get_i32(4, 32)?, it.get_bool(6, false)?),
                None => (32, true),
            };
            Ok::<_, ArrowError>(ArrowDictEncoding {
                id: dt.get_i64(4, 0)?,
                index_bit_width: bw,
                index_signed: sgn,
                is_ordered: dt.get_bool(8, false)?,
            })
        })
        .transpose()?;
    let children = tbl
        .get_vector_tables(v, 14)?
        .into_iter()
        .map(|ct| decode_field(v, ct))
        .collect::<Result<Vec<_>, _>>()?;
    let mut is_variant_ext = false;
    for kv in tbl.get_vector_tables(v, 16)? {
        if kv.get_str(v, 4)? == Some(EXT_NAME_KEY) && kv.get_str(v, 6)? == Some(VARIANT_EXT_NAME) {
            is_variant_ext = true;
        }
    }
    let req = || ttbl.ok_or(bad("missing type table"));
    let data_type = match tag {
        1 => ArrowType::Null,
        6 => ArrowType::Bool,
        4 => ArrowType::Binary,
        19 => ArrowType::LargeBinary,
        23 => ArrowType::BinaryView,
        5 => ArrowType::Utf8,
        20 => ArrowType::LargeUtf8,
        24 => ArrowType::Utf8View,
        2 => match (req()?.get_i32(4, 0)?, req()?.get_bool(6, false)?) {
            (8, true) => ArrowType::Int8,
            (16, true) => ArrowType::Int16,
            (32, true) => ArrowType::Int32,
            (64, true) => ArrowType::Int64,
            (8, false) => ArrowType::UInt8,
            (16, false) => ArrowType::UInt16,
            (32, false) => ArrowType::UInt32,
            (64, false) => ArrowType::UInt64,
            _ => return Err(unsup("Int width")),
        },
        3 => match req()?.get_i16(4, 0)? {
            1 => ArrowType::Float32,
            2 => ArrowType::Float64,
            _ => return Err(unsup("Float")),
        },
        8 if req()?.get_i16(4, 1)? == 0 => ArrowType::Date32,
        8 => return Err(unsup("Date32 only")),
        10 => {
            let tt = req()?;
            const U: [TimeUnit; 4] = [
                TimeUnit::Second,
                TimeUnit::Millisecond,
                TimeUnit::Microsecond,
                TimeUnit::Nanosecond,
            ];
            let unit = *U
                .get(usize::try_from(tt.get_i16(4, 0)?).unwrap_or(9))
                .ok_or(bad("Timestamp unit"))?;
            ArrowType::Timestamp {
                unit,
                timezone: tt
                    .get_str(v, 6)?
                    .filter(|s| !s.is_empty())
                    .map(String::from),
            }
        }
        7 => {
            let tt = req()?;
            let (p, s, bw) = (tt.get_i32(4, 0)?, tt.get_i32(6, 0)?, tt.get_i32(8, 128)?);
            if bw != 128 || !(1..=38).contains(&p) || !(-128..=127).contains(&s) {
                return Err(unsup("Decimal128(1..=38)"));
            }
            ArrowType::Decimal128 {
                precision: p as u8,
                scale: s as i8,
            }
        }
        12 => ArrowType::List(Box::new(
            children.into_iter().next().ok_or(bad("List child"))?,
        )),
        13 => {
            let is_bin_child = |c: &ArrowField| {
                c.dictionary.is_none()
                    && matches!(
                        c.data_type,
                        ArrowType::Binary | ArrowType::LargeBinary | ArrowType::BinaryView
                    )
            };
            let has_variant_pair = is_variant_ext
                && children.len() == 2
                && children.iter().all(is_bin_child)
                && children.iter().any(|c| c.name == "metadata")
                && children.iter().any(|c| c.name == "value");
            if has_variant_pair {
                ArrowType::Variant(children)
            } else {
                ArrowType::Struct(children)
            }
        }
        _ => return Err(unsup("Field Type")),
    };
    Ok(ArrowField {
        name,
        data_type,
        nullable,
        dictionary,
    })
}

fn decode_pairs(
    tbl: FbTable<'_>,
    vt: usize,
    mut ok: impl FnMut(i64, i64) -> bool,
) -> Result<Vec<(i64, i64)>, ArrowError> {
    let Some((c, b)) = tbl.get_struct_bytes(vt, 16, 8)? else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(c.min(4096));
    for ch in b.as_chunks::<16>().0 {
        let (a, d) = (
            i64::from_le_bytes(ch[0..8].try_into().unwrap()),
            i64::from_le_bytes(ch[8..16].try_into().unwrap()),
        );
        ensure(ok(a, d), "RB struct")?;
        out.push((a, d));
    }
    Ok(out)
}

fn decode_rb<'b>(
    v: &mut FbVerifier<'b>,
    tbl: FbTable<'b>,
    blen: u64,
) -> Result<RecordBatchMeta, ArrowError> {
    let length = usize::try_from(tbl.get_i64(4, 0)?).map_err(|_| bad("RB len"))?;
    let nodes = decode_pairs(tbl, 6, |l, nc| l >= 0 && nc >= -1 && nc <= l)?;
    let buffers = decode_pairs(tbl, 8, |o, l| {
        o >= 0 && l >= 0 && (o as u64).checked_add(l as u64).is_some_and(|e| e <= blen)
    })?;
    let compression = match tbl.get_table(v, 10)? {
        None => ArrowCompression::None,
        Some(ct) => {
            if ct.get_i8(6, 0)? != 0 {
                return Err(unsup("BUFFER method"));
            }
            match ct.get_i8(4, 0)? {
                0 => ArrowCompression::Lz4Frame,
                1 => ArrowCompression::Zstd,
                _ => return Err(unsup("BodyCompression codec")),
            }
        }
    };
    if compression != ArrowCompression::None && buffers.len() > 1 {
        let mut spans: Vec<(u64, u64)> = buffers
            .iter()
            .filter_map(|&(o, l)| (l > 0).then_some((o as u64, (o as u64) + (l as u64))))
            .collect();
        spans.sort_unstable();
        for w in spans.windows(2) {
            ensure(w[0].1 <= w[1].0, "overlapping compressed buffers")?;
        }
    }
    let variadic_counts = match tbl.get_struct_bytes(12, 8, 8)? {
        Some((_, b)) => b
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| usize::try_from(i64::from_le_bytes(c)).map_err(|_| bad("var")))
            .collect::<Result<_, _>>()?,
        None => Vec::new(),
    };
    Ok(RecordBatchMeta {
        length,
        nodes,
        buffers,
        compression,
        variadic_counts,
    })
}

fn push_i64_vec(fb: &mut FbBuilder, vals: &[i64]) -> u32 {
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    fb.create_struct_vector(&raw, vals.len() as u32, 8)
}

fn build_int_table(fb: &mut FbBuilder, bw: i32, sgn: bool) -> u32 {
    fb.start_table(2);
    fb.slot(0, 4, &bw.to_le_bytes());
    fb.slot_bool(1, sgn);
    fb.end_table()
}

pub(crate) fn build_schema_table(fb: &mut FbBuilder, sch: &ArrowSchema, feats: &[i64]) -> u32 {
    let offs: Vec<u32> = sch.fields.iter().map(|f| build_field(fb, f)).collect();
    let fvec = fb.create_uoffset_vector(&offs);
    let feat = (!feats.is_empty()).then(|| push_i64_vec(fb, feats));
    fb.start_table(4);
    if sch.big_endian {
        fb.slot(0, 2, &1i16.to_le_bytes());
    }
    fb.add_uoffset(1, fvec);
    fb.opt_uoffset(3, feat);
    fb.end_table()
}

fn build_kv(fb: &mut FbBuilder, k: &str, v: &str) -> u32 {
    let ko = fb.create_string(k);
    let vo = fb.create_string(v);
    fb.start_table(2);
    fb.add_uoffset(0, ko);
    fb.add_uoffset(1, vo);
    fb.end_table()
}

fn build_field(fb: &mut FbBuilder, f: &ArrowField) -> u32 {
    let name_off = fb.create_string(&f.name);
    let (tag, type_off, child_offs) = build_type(fb, &f.data_type);
    let cvec = fb.create_uoffset_vector(&child_offs);
    let dict = f.dictionary.as_ref().map(|d| {
        let idx = build_int_table(fb, d.index_bit_width, d.index_signed);
        fb.start_table(4);
        fb.slot_nz_i64(0, d.id);
        fb.add_uoffset(1, idx);
        fb.slot_bool(2, d.is_ordered);
        fb.end_table()
    });
    let custom_meta = matches!(f.data_type, ArrowType::Variant(_)).then(|| {
        let kv_name = build_kv(fb, EXT_NAME_KEY, VARIANT_EXT_NAME);
        let kv_meta = build_kv(fb, EXT_META_KEY, "");
        fb.create_uoffset_vector(&[kv_name, kv_meta])
    });
    fb.start_table(7);
    fb.add_uoffset(0, name_off);
    fb.slot_bool(1, f.nullable);
    fb.slot(2, 1, &[tag]);
    fb.add_uoffset(3, type_off);
    fb.opt_uoffset(4, dict);
    fb.add_uoffset(5, cvec);
    fb.opt_uoffset(6, custom_meta);
    fb.end_table()
}

fn build_type(fb: &mut FbBuilder, ty: &ArrowType) -> (u8, u32, Vec<u32>) {
    let empty = |tag, ch, fb: &mut FbBuilder| {
        fb.start_table(0);
        (tag, fb.end_table(), ch)
    };
    let int = |fb: &mut FbBuilder, bw, sgn| (2, build_int_table(fb, bw, sgn), Vec::new());
    match ty {
        ArrowType::Null => empty(1, Vec::new(), fb),
        ArrowType::Bool => empty(6, Vec::new(), fb),
        ArrowType::Binary => empty(4, Vec::new(), fb),
        ArrowType::Utf8 => empty(5, Vec::new(), fb),
        ArrowType::LargeBinary => empty(19, Vec::new(), fb),
        ArrowType::LargeUtf8 => empty(20, Vec::new(), fb),
        ArrowType::BinaryView => empty(23, Vec::new(), fb),
        ArrowType::Utf8View => empty(24, Vec::new(), fb),
        ArrowType::Int8 => int(fb, 8, true),
        ArrowType::Int16 => int(fb, 16, true),
        ArrowType::Int32 => int(fb, 32, true),
        ArrowType::Int64 => int(fb, 64, true),
        ArrowType::UInt8 => int(fb, 8, false),
        ArrowType::UInt16 => int(fb, 16, false),
        ArrowType::UInt32 => int(fb, 32, false),
        ArrowType::UInt64 => int(fb, 64, false),
        ArrowType::Float32 | ArrowType::Float64 | ArrowType::Date32 => {
            let (tag, v): (u8, i16) = match ty {
                ArrowType::Float32 => (3, 1),
                ArrowType::Float64 => (3, 2),
                _ => (8, 0),
            };
            fb.start_table(1);
            fb.slot(0, 2, &v.to_le_bytes());
            (tag, fb.end_table(), Vec::new())
        }
        ArrowType::Timestamp { unit, timezone } => {
            let tz = timezone
                .as_deref()
                .filter(|s| !s.is_empty())
                .map(|s| fb.create_string(s));
            fb.start_table(2);
            fb.slot(0, 2, &(*unit as i16).to_le_bytes());
            fb.opt_uoffset(1, tz);
            (10, fb.end_table(), Vec::new())
        }
        ArrowType::Decimal128 { precision, scale } => {
            fb.start_table(3);
            fb.slot(0, 4, &i32::from(*precision).to_le_bytes());
            fb.slot(1, 4, &i32::from(*scale).to_le_bytes());
            fb.slot(2, 4, &128i32.to_le_bytes());
            (7, fb.end_table(), Vec::new())
        }
        ArrowType::List(c) => empty(12, alloc::vec![build_field(fb, c)], fb),
        ArrowType::Struct(cs) | ArrowType::Variant(cs) => {
            empty(13, cs.iter().map(|c| build_field(fb, c)).collect(), fb)
        }
    }
}

fn wrap_msg(fb: &mut FbBuilder, ht: u8, hoff: u32, blen: i64) -> &[u8] {
    fb.start_table(5);
    fb.slot(0, 2, &METADATA_V5.to_le_bytes());
    fb.slot(1, 1, &[ht]);
    fb.add_uoffset(2, hoff);
    fb.slot_nz_i64(3, blen);
    let r = fb.end_table();
    fb.finish(r)
}

pub(crate) fn encode_schema_message<'a>(
    fb: &'a mut FbBuilder,
    sch: &ArrowSchema,
    f: &[i64],
) -> &'a [u8] {
    fb.reset();
    let s = build_schema_table(fb, sch, f);
    wrap_msg(fb, HDR_SCHEMA, s, 0)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_batch_message<'a>(
    fb: &'a mut FbBuilder,
    dict: Option<(i64, bool)>,
    length: i64,
    nodes: &[u8],
    bufs: &[u8],
    comp: ArrowCompression,
    var: &[i64],
    blen: i64,
) -> &'a [u8] {
    fb.reset();
    let nvec = fb.create_struct_vector(nodes, (nodes.len() / 16) as u32, 8);
    let bvec = fb.create_struct_vector(bufs, (bufs.len() / 16) as u32, 8);
    let co = (comp != ArrowCompression::None).then(|| {
        fb.start_table(2);
        fb.slot(0, 1, &[u8::from(comp == ArrowCompression::Zstd)]);
        fb.end_table()
    });
    let vv = (!var.is_empty()).then(|| push_i64_vec(fb, var));
    fb.start_table(5);
    fb.slot_nz_i64(0, length);
    fb.add_uoffset(1, nvec);
    fb.add_uoffset(2, bvec);
    fb.opt_uoffset(3, co);
    fb.opt_uoffset(4, vv);
    let rb = fb.end_table();
    match dict {
        None => wrap_msg(fb, HDR_RECORD_BATCH, rb, blen),
        Some((id, is_delta)) => {
            fb.start_table(3);
            fb.slot_nz_i64(0, id);
            fb.add_uoffset(1, rb);
            fb.slot_bool(2, is_delta);
            let db = fb.end_table();
            wrap_msg(fb, HDR_DICTIONARY_BATCH, db, blen)
        }
    }
}

pub(crate) fn encode_footer<'a>(
    fb: &'a mut FbBuilder,
    sch: &ArrowSchema,
    f: &[i64],
    dicts: &[IpcBlock],
    recs: &[IpcBlock],
) -> &'a [u8] {
    fb.reset();
    let s = build_schema_table(fb, sch, f);
    let dr: Vec<u8> = dicts.iter().flat_map(|b| b.encode()).collect();
    let rr: Vec<u8> = recs.iter().flat_map(|b| b.encode()).collect();
    let dvec = fb.create_struct_vector(&dr, dicts.len() as u32, 8);
    let rvec = fb.create_struct_vector(&rr, recs.len() as u32, 8);
    fb.start_table(5);
    fb.slot(0, 2, &METADATA_V5.to_le_bytes());
    fb.add_uoffset(1, s);
    fb.add_uoffset(2, dvec);
    fb.add_uoffset(3, rvec);
    let r = fb.end_table();
    fb.finish(r)
}
