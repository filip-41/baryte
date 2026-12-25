//! Conversions between [`ValueHandle`], owned [`ScalarValue`], and strict RFC 8259 JSON.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use crate::host::CancelToken;
use crate::model::columnar::{ScalarValue as SV, ScalarValue, TimeUnit};

use super::super::store::{MAX_JSON_DEPTH, VmStore};
use super::super::value::{ArenaSlotKind as ASK, ValueHandle as VH, ValueHandle, ValueTag as VT};
use super::json_ser::{NodeRef, UnpackedNode as U, unpack_node};
use super::{arena_kind, check_work};

fn scalar_from_leaf_handle(h: VH, store: &VmStore<'_>) -> SV {
    match h.tag() {
        VT::Null => SV::Null,
        VT::Absent => SV::Absent,
        VT::Bool => SV::Bool(h.as_bool().unwrap_or(false)),
        VT::Int => SV::Int64(h.as_i64().unwrap_or(0)),
        VT::UInt => SV::UInt64(h.as_u64().unwrap_or(0)),
        VT::Float => SV::Float64(h.as_f64().unwrap_or(0.0)),
        VT::Date32 => SV::Date32(h.as_date32().unwrap_or(0)),
        VT::Timestamp64 => {
            let (ticks, tz_id, unit) = h.as_timestamp64().unwrap_or((0, 0, TimeUnit::Microsecond));
            SV::Timestamp64 { ticks, tz_id, unit }
        }
        VT::Decimal64 => {
            let (v, precision, scale) = h.as_decimal64().unwrap_or((0, 18, 0));
            SV::Decimal128 {
                value: i128::from(v),
                precision,
                scale,
            }
        }
        VT::StrInline | VT::StrSpan => {
            SV::Utf8(String::from_utf8_lossy(store.str_bytes(&h)).into_owned())
        }
        VT::BytesInline | VT::BytesSpan => SV::Binary(store.str_bytes(&h).to_vec()),
        VT::ArenaBigInt => match arena_kind(h, store) {
            Some(ASK::BigInt(bi)) => bi
                .to_i128()
                .map_or_else(|| SV::Float64(bi.to_f64()), SV::Int128),
            _ => SV::Int64(0),
        },
        VT::ArenaDecimal128 => match arena_kind(h, store) {
            Some(&ASK::Decimal128 {
                value,
                precision,
                scale,
            }) => SV::Decimal128 {
                value,
                precision,
                scale,
            },
            _ => SV::Int64(0),
        },
        _ => SV::Null,
    }
}

/// Converts a [`ValueHandle`] into an owned [`ScalarValue`] iteratively (stack-safe to `MAX_JSON_DEPTH`).
#[must_use]
pub fn handle_to_scalar(root: ValueHandle, store: &VmStore<'_>) -> ScalarValue {
    handle_to_scalar_checked(root, store, usize::MAX, usize::MAX, None).unwrap_or(SV::Null)
}

/// Converts a [`ValueHandle`] into an owned [`ScalarValue`] iteratively while enforcing byte,
/// work, and cancellation ceilings (preventing DAG-bomb OOM/hang).
pub fn handle_to_scalar_checked(
    root: ValueHandle,
    store: &VmStore<'_>,
    max_bytes: usize,
    max_work: usize,
    cancel: Option<&dyn CancelToken>,
) -> Result<ScalarValue, String> {
    const NODE_BYTES: usize = core::mem::size_of::<SV>();
    const FIELD_BYTES: usize = NODE_BYTES + 16;
    enum Frame<'a> {
        List(Vec<NodeRef<'a>>, Vec<SV>),
        Struct(
            Vec<(Box<str>, NodeRef<'a>)>,
            Vec<(Box<str>, SV)>,
            Option<Box<str>>,
        ),
    }
    let charge = |est: &mut usize, add: usize| -> Result<(), String> {
        *est = est.saturating_add(add);
        if *est > max_bytes {
            Err(String::from("scalar output exceeds memory limit"))
        } else {
            Ok(())
        }
    };
    let (mut stack, mut cur, mut tmp): (Vec<Frame<'_>>, _, Vec<u8>) =
        (Vec::new(), NodeRef::Handle(root), Vec::new());
    let (mut work, mut est_bytes) = (0usize, 0usize);
    loop {
        check_work(
            &mut work,
            max_work,
            cancel,
            "scalar conversion work budget exceeded",
        )?;
        charge(&mut est_bytes, NODE_BYTES)?;
        let mut produced = if stack.len() >= MAX_JSON_DEPTH {
            Some(SV::Null)
        } else {
            match unpack_node(cur, store) {
                U::Scalar(h) => Some(scalar_from_leaf_handle(h, store)),
                U::Bytes(b) => {
                    charge(&mut est_bytes, b.len())?;
                    Some(SV::Binary(b.to_vec()))
                }
                U::Str(k) => {
                    let s = k.as_bytes(store, &mut tmp);
                    charge(&mut est_bytes, s.len())?;
                    Some(SV::Utf8(String::from_utf8_lossy(s).into_owned()))
                }
                U::Decimal16(value, scale) => Some(SV::Decimal128 {
                    value,
                    precision: 38,
                    scale,
                }),
                U::TreeNum(s, has_fe) => Some(if !has_fe {
                    s.parse::<i64>()
                        .map(SV::Int64)
                        .or_else(|_| s.parse::<i128>().map(SV::Int128))
                        .unwrap_or_else(|_| SV::Float64(s.parse().unwrap_or(0.0)))
                } else {
                    SV::Float64(s.parse().unwrap_or(0.0))
                }),
                U::Array(mut kids) => {
                    if est_bytes.saturating_add(kids.len().saturating_mul(NODE_BYTES)) > max_bytes {
                        return Err(String::from("scalar output exceeds memory limit"));
                    }
                    kids.reverse();
                    stack.push(Frame::List(kids, Vec::new()));
                    None
                }
                U::Object(pairs) => {
                    if est_bytes.saturating_add(pairs.len().saturating_mul(FIELD_BYTES)) > max_bytes
                    {
                        return Err(String::from("scalar output exceeds memory limit"));
                    }
                    let mut p = Vec::with_capacity(pairs.len());
                    for (k, v) in pairs.into_iter().rev() {
                        check_work(
                            &mut work,
                            max_work,
                            cancel,
                            "scalar conversion work budget exceeded",
                        )?;
                        let kb = k.as_bytes(store, &mut tmp);
                        charge(&mut est_bytes, kb.len().saturating_add(16))?;
                        p.push((String::from_utf8_lossy(kb).into_owned().into_boxed_str(), v));
                    }
                    stack.push(Frame::Struct(p, Vec::new(), None));
                    None
                }
            }
        };
        loop {
            if let Some(val) = produced.take() {
                match stack.last_mut() {
                    None => return Ok(val),
                    Some(Frame::List(_, es)) => es.push(val),
                    Some(Frame::Struct(_, fs, ck)) => fs.push((ck.take().unwrap(), val)),
                }
            }
            match stack.last_mut() {
                None => return Ok(SV::Null),
                Some(Frame::List(pend, _)) => {
                    if let Some(next) = pend.pop() {
                        cur = next;
                        break;
                    }
                    if let Some(Frame::List(_, es)) = stack.pop() {
                        produced = Some(SV::List(es));
                    }
                }
                Some(Frame::Struct(pend, _, ck)) => {
                    if let Some((k, next)) = pend.pop() {
                        *ck = Some(k);
                        cur = next;
                        break;
                    }
                    if let Some(Frame::Struct(_, fs, _)) = stack.pop() {
                        produced = Some(SV::Struct(fs));
                    }
                }
            }
        }
    }
}

/// Strict RFC 8259 JSON parser converting UTF-8 JSON bytes into a [`ValueHandle`].
/// When `src` borrows from `store`'s active chunk, attaches the parsed [`crate::model::TreeTape`]
/// zero-copy without eagerly promoting containers into [`crate::engine::vm::ValueArena`].
pub fn parse_json_strict_to_handle(
    src: &[u8],
    store: &mut VmStore<'_>,
) -> Result<ValueHandle, String> {
    #[cfg(feature = "fmt-json")]
    {
        let bytes = src.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(src);
        let opts = crate::formats::json::ParseOptions {
            max_depth: MAX_JSON_DEPTH,
            ..crate::formats::json::ParseOptions::default()
        };
        let fmt_err = |e: crate::model::ParseError| {
            let (mut line, mut col) = (1usize, 1usize);
            for &b in &bytes[..(e.offset as usize).min(bytes.len())] {
                if b == b'\n' {
                    (line, col) = (line + 1, 1);
                } else {
                    col += 1;
                }
            }
            if matches!(e.kind, crate::model::ParseErrorKind::DepthExceeded) {
                alloc::format!("line {line}, column {col}: Exceeds the depth limit")
            } else {
                alloc::format!("line {line}, column {col}: {:?}", e.kind)
            }
        };
        if let Some(chunk_bytes) = store.chunk_subslice(bytes) {
            let tape =
                crate::formats::json::build_with_options(chunk_bytes, opts).map_err(fmt_err)?;
            let tid = store.attach_owned_tape(tape);
            return Ok(VH::from_tree_node(tid, 0));
        }
        let tape = crate::formats::json::build_with_options(bytes, opts).map_err(fmt_err)?;
        store
            .promote_tape_node_owned(&tape, 0)
            .map_err(String::from)
    }
    #[cfg(not(feature = "fmt-json"))]
    {
        let _ = (src, store);
        Err(String::from(
            "JSON parsing requires the `fmt-json` crate feature",
        ))
    }
}
