//! jq string formatters (`@text`, `@json`, `@html`, `@uri`, `@csv`, `@tsv`, `@sh`, `@base64`,
//! `@base64d`, `@base32`, `@base32d`).

use alloc::string::String;
use alloc::vec::Vec;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64_STD;
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};

use crate::engine::stdlib::{html_escape_str, url_decode_bytes, url_encode_bytes};
use crate::ir::JqFormatKind as F;

use super::super::exec::unbox_primitive;
use super::super::store::VmStore;
use super::super::value::{ValueHandle as VH, ValueTag as VT};
use super::json_ser::{format_json_short, handle_to_json, write_handle_json_with_work};
use super::{EvalLimits, array_elements, err_val, promote_container};

const B64_JQ_DECODE: GeneralPurpose = GeneralPurpose::new(
    &base64::alphabet::STANDARD,
    GeneralPurposeConfig::new()
        .with_decode_padding_mode(DecodePaddingMode::Indifferent)
        .with_decode_allow_trailing_bits(true),
);

fn val_to_json_checked(
    val: VH,
    store: &VmStore<'_>,
    limits: EvalLimits<'_>,
) -> Result<String, String> {
    let mut out = String::new();
    let mut work = 0usize;
    let res = write_handle_json_with_work(
        val,
        store,
        &mut out,
        limits.str_limit(),
        &mut work,
        limits.max_work,
        limits.cancel,
    );
    limits.charge_work(work);
    res?;
    Ok(out)
}

fn val_as_text_bytes(
    val: VH,
    store: &VmStore<'_>,
    limits: EvalLimits<'_>,
) -> Result<Vec<u8>, String> {
    if matches!(val.tag(), VT::StrInline | VT::StrSpan) {
        let b = store.str_bytes(&val);
        if b.len() > limits.str_limit() {
            return Err(String::from("format output exceeds memory limit"));
        }
        Ok(b.to_vec())
    } else {
        Ok(val_to_json_checked(val, store, limits)?.into_bytes())
    }
}

/// Evaluates jq format operators `@text`..`@base32d`.
pub(crate) fn eval_jq_format(
    fmt: F,
    val: VH,
    store: &mut VmStore<'_>,
    limits: EvalLimits<'_>,
) -> Result<VH, String> {
    let val = unbox_primitive(val, store);
    let str_lim = limits.str_limit();
    match fmt {
        F::Text if matches!(val.tag(), VT::StrInline | VT::StrSpan) => Ok(val),
        F::Text | F::Json => {
            let s = val_to_json_checked(val, store, limits)?;
            Ok(store.alloc_owned_str(s.as_bytes()))
        }
        F::Uri => {
            let raw = val_as_text_bytes(val, store, limits)?;
            let enc = url_encode_bytes(&raw);
            if enc.len() > str_lim {
                return Err(String::from("format output exceeds memory limit"));
            }
            Ok(store.alloc_owned_str(&enc))
        }
        F::Urid => {
            let raw = val_as_text_bytes(val, store, limits)?;
            let dec = url_decode_bytes(&raw).ok_or_else(|| {
                alloc::format!(
                    "string ({}) is not a valid uri encoding",
                    format_json_short(val, store)
                )
            })?;
            Ok(store.alloc_owned_str(&dec))
        }
        F::Html => {
            let raw = val_as_text_bytes(val, store, limits)?;
            let esc = html_escape_str(&String::from_utf8_lossy(&raw), "&apos;");
            if esc.len() > str_lim {
                return Err(String::from("format output exceeds memory limit"));
            }
            Ok(store.alloc_owned_str(esc.as_bytes()))
        }
        F::Sh => {
            let vp = promote_container(val, store)?;
            let (mut out, mut work) = (String::new(), 0usize);
            let elems = array_elements(vp, store).unwrap_or_else(|| alloc::vec![vp]);
            for (i, e) in elems.into_iter().enumerate() {
                limits.check_work(&mut work, "format work budget exceeded")?;
                if i > 0 {
                    out.push(' ');
                }
                format_sh_scalar(e, store, &mut out)?;
                if out.len() > str_lim {
                    return Err(String::from("format output exceeds memory limit"));
                }
            }
            Ok(store.alloc_owned_str(out.as_bytes()))
        }
        F::Csv | F::Tsv => format_dsv(matches!(fmt, F::Tsv), val, store, limits),
        F::Base64 | F::Base32 => {
            let raw = if matches!(val.tag(), VT::BytesInline | VT::BytesSpan) {
                let b = store.str_bytes(&val);
                if b.len() > str_lim {
                    return Err(String::from("format output exceeds memory limit"));
                }
                b.to_vec()
            } else {
                val_as_text_bytes(val, store, limits)?
            };
            let enc = if matches!(fmt, F::Base64) {
                B64_STD.encode(&raw)
            } else {
                base32_encode(&raw)
            };
            if enc.len() > str_lim {
                return Err(String::from("format output exceeds memory limit"));
            }
            Ok(store.alloc_owned_str(enc.as_bytes()))
        }
        F::Base64d => {
            let s = store
                .str_ref(&val)
                .ok_or_else(|| err_val(val, store, "cannot be base64-decoded"))?;
            let dec = B64_JQ_DECODE
                .decode(s.split('=').next().unwrap_or(s))
                .map_err(|e| {
                    let tail = match e {
                        base64::DecodeError::InvalidLength(_) => "trailing base64 byte found",
                        _ => "is not valid base64 data",
                    };
                    alloc::format!("string ({}) {tail}", format_json_short(val, store))
                })?;
            Ok(store.alloc_owned_str(jq_utf8_lossy(&dec).as_bytes()))
        }
        F::Base32d => {
            let s = store
                .str_ref(&val)
                .ok_or_else(|| err_val(val, store, "cannot be base32-decoded"))?;
            let dec = base32_decode(s)
                .ok_or_else(|| alloc::format!("string (\"{s}\") is not valid base32 data"))?;
            core::str::from_utf8(&dec)
                .map_err(|_| String::from("decoded base32 is not valid UTF-8"))?;
            Ok(store.alloc_owned_str(&dec))
        }
    }
}

fn format_dsv(
    is_tsv: bool,
    val: VH,
    store: &mut VmStore<'_>,
    limits: EvalLimits<'_>,
) -> Result<VH, String> {
    let label = if is_tsv { "tsv" } else { "csv" };
    let vp = promote_container(val, store)?;
    let elems = array_elements(vp, store).ok_or_else(|| {
        err_val(
            vp,
            store,
            &alloc::format!("cannot be {label}-formatted, only array"),
        )
    })?;
    let (mut out, mut work, str_lim) = (String::new(), 0usize, limits.str_limit());
    for (i, e) in elems.into_iter().enumerate() {
        limits.check_work(&mut work, "format work budget exceeded")?;
        if i > 0 {
            out.push(if is_tsv { '\t' } else { ',' });
        }
        let e = unbox_primitive(e, store);
        match e.tag() {
            VT::Null | VT::Absent => {}
            VT::Bool | VT::Int | VT::UInt | VT::Float | VT::ArenaBigInt => {
                out.push_str(&handle_to_json(e, store));
            }
            VT::StrInline | VT::StrSpan => {
                let text = store.str_ref(&e).unwrap_or("");
                if is_tsv {
                    for ch in text.chars() {
                        match ch {
                            '\0' => out.push_str("\\0"),
                            '\t' => out.push_str("\\t"),
                            '\r' => out.push_str("\\r"),
                            '\n' => out.push_str("\\n"),
                            '\\' => out.push_str("\\\\"),
                            c => out.push(c),
                        }
                    }
                } else {
                    out.push('"');
                    out.push_str(&text.replace('"', "\"\""));
                    out.push('"');
                }
            }
            _ => {
                return Err(err_val(
                    e,
                    store,
                    &alloc::format!("is not valid in a {label} row"),
                ));
            }
        }
        if out.len() > str_lim {
            return Err(String::from("format output exceeds memory limit"));
        }
    }
    Ok(store.alloc_owned_str(out.as_bytes()))
}

fn format_sh_scalar(e: VH, store: &VmStore<'_>, out: &mut String) -> Result<(), String> {
    match e.tag() {
        VT::Null | VT::Absent => out.push_str("null"),
        VT::Bool | VT::Int | VT::UInt | VT::Float | VT::ArenaBigInt => {
            out.push_str(&handle_to_json(e, store));
        }
        VT::StrInline | VT::StrSpan => {
            out.push('\'');
            out.push_str(&store.str_ref(&e).unwrap_or("").replace('\'', "'\\''"));
            out.push('\'');
        }
        _ => return Err(err_val(e, store, "can not be escaped for shell")),
    }
    Ok(())
}

fn base32_encode(data: &[u8]) -> String {
    const ALPH: &[u8; 32] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
    let mut out = String::with_capacity(data.len().div_ceil(5) * 8);
    for ch in data.chunks(5) {
        let mut buf = [0u8; 5];
        buf[..ch.len()].copy_from_slice(ch);
        let n = buf.iter().fold(0u64, |a, &b| (a << 8) | u64::from(b));
        let count = [0, 2, 4, 5, 7, 8][ch.len()];
        for k in 0..8 {
            out.push(if k < count {
                ALPH[((n >> (35 - k * 5)) & 0x1F) as usize] as char
            } else {
                '='
            });
        }
    }
    out
}

fn base32_decode(s: &str) -> Option<Vec<u8>> {
    let b = s.as_bytes();
    if !b.len().is_multiple_of(8) {
        return None;
    }
    let mut out = Vec::with_capacity((b.len() / 8) * 5);
    for ch in b.chunks_exact(8) {
        let (mut acc, mut pad) = (0u64, 0usize);
        for &c in ch {
            acc <<= 5;
            if c == b'=' {
                pad += 1;
            } else if pad > 0 {
                return None;
            } else {
                acc |= u64::from(match c {
                    b'A'..=b'Z' => c - b'A',
                    b'a'..=b'z' => c - b'a',
                    b'2'..=b'7' => c - b'2' + 26,
                    _ => return None,
                });
            }
        }
        let nbytes = match pad {
            0 => 5,
            1 => 4,
            3 => 3,
            4 => 2,
            6 => 1,
            _ => return None,
        };
        for k in 0..nbytes {
            out.push(((acc >> (32 - k * 8)) & 0xFF) as u8);
        }
    }
    Some(out)
}

fn jq_utf8_lossy(bytes: &[u8]) -> String {
    let (mut out, mut i) = (String::with_capacity(bytes.len()), 0);
    while i < bytes.len() {
        match core::str::from_utf8(&bytes[i..]) {
            Ok(s) => {
                out.push_str(s);
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    out.push_str(core::str::from_utf8(&bytes[i..i + valid]).unwrap_or(""));
                    i += valid;
                }
                out.push('\u{FFFD}');
                let b0 = bytes[i];
                let expect = if b0 & 0xE0 == 0xC0 {
                    2
                } else if b0 & 0xF0 == 0xE0 {
                    3
                } else if b0 & 0xF8 == 0xF0 {
                    4
                } else {
                    1
                };
                if expect > 1 && i + expect > bytes.len() {
                    break;
                }
                i += e.error_len().unwrap_or(1);
            }
        }
    }
    out
}
