//! Streaming OpenDocument Spreadsheet (`.ods`) `content.xml` reader with strict repeated-cell
//! expansion budget enforcement.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::io::zip::ZipArchive;
use crate::model::columnar::parse_num::{parse_f64_fast, parse_i64_fast};
use crate::model::columnar::{
    BATCH_SIZE, BufferBacking, BufferBackingList, ColumnData, ColumnVector, LogicalType,
    OwnedBatch, StringView,
};

use super::dates::{OdsDuration, parse_iso_date_or_datetime, parse_ods_time_duration_days_checked};
use super::formula::normalize_formula;
use super::xml::{
    XmlAttr, XmlEvent, XmlScanner, append_xml_text, attr_opt, attr_str, attr_u32, find_attr,
    find_bytes, is_xml_ws, unescape_xml_append, xml_local_name,
};
use super::{
    CellCoord, CellData, CellValue, SheetColumn, SheetData, SheetError, SheetInfo, SheetLimits,
    SheetSchema, col_to_letters, make_batch, pack_sv, sheet_to_batches,
};

const MAX_SPACE_REPEAT: usize = 4096;
const CELL_OVERHEAD_BYTES: usize = 112;

fn charge_ods_bytes(total: &mut usize, add: usize, limit: usize) -> Result<(), SheetError> {
    *total = total.saturating_add(add);
    (*total <= limit)
        .then_some(())
        .ok_or(SheetError::LimitExceeded("ODS expansion exceeds budget"))
}

fn cell_mem_bytes(val: &CellValue, formula: Option<&str>) -> usize {
    let vb = match val {
        CellValue::Str(s) | CellValue::Error(s) => s.len(),
        _ => 0,
    };
    CELL_OVERHEAD_BYTES
        .saturating_add(vb)
        .saturating_add(formula.map_or(0, str::len))
}

#[allow(clippy::too_many_arguments)]
fn check_ods_repeat(
    cur: u32,
    rep_u64: u64,
    dim_limit: usize,
    exp_cells: usize,
    extra_bytes: Option<usize>,
    total_expanded: &mut usize,
    total_mat_bytes: &mut usize,
    limits: &SheetLimits,
) -> Result<(usize, u32), SheetError> {
    let rep = usize::try_from(rep_u64)
        .map_err(|_| SheetError::LimitExceeded("ODS repeat count overflow"))?;
    let end = (cur as usize)
        .checked_add(rep)
        .filter(|&e| e <= dim_limit)
        .ok_or(SheetError::LimitExceeded("ODS grid exceeds row/col limit"))?;
    if rep > 1 {
        *total_expanded = total_expanded.saturating_add(exp_cells);
        if *total_expanded > limits.max_repeat_cells {
            return Err(SheetError::LimitExceeded(
                "ODS repeated expansion exceeds max_repeat_cells budget",
            ));
        }
    }
    let add = extra_bytes.ok_or(SheetError::LimitExceeded("ODS memory expansion overflow"))?;
    charge_ods_bytes(total_mat_bytes, add, limits.max_uncompressed_bytes)?;
    Ok((rep, end as u32))
}

fn read_content_xml(archive: &ZipArchive<'_>, limits: &SheetLimits) -> Result<Vec<u8>, SheetError> {
    archive
        .read_entry_by_name_bounded("content.xml", limits.max_uncompressed_bytes)?
        .ok_or(SheetError::InvalidFormat("ODS archive missing content.xml"))
}

/// Decompresses `content.xml` once and lists all `<table:table>` worksheets using a zero-alloc
/// well-formedness XML tag scanner.
pub(crate) fn open_ods_content(
    archive: &ZipArchive<'_>,
    limits: &SheetLimits,
) -> Result<(Vec<u8>, Vec<SheetInfo>), SheetError> {
    let bytes = read_content_xml(archive, limits)?;
    let sheets = list_ods_sheets_bytes(&bytes, limits)?;
    Ok((bytes, sheets))
}

/// Zero-allocation XML well-formedness & `<table:table>` sheet-discovery scanner over `content.xml`.
fn list_ods_sheets_bytes(bytes: &[u8], limits: &SheetLimits) -> Result<Vec<SheetInfo>, SheetError> {
    let src = core::str::from_utf8(bytes)
        .map_err(|_| SheetError::InvalidXml("XML payload is not valid UTF-8"))?;
    let b = src.as_bytes();
    let max_depth = limits.max_xml_depth.max(1);
    let mut pos = usize::from(src.starts_with('\u{FEFF}')) * 3;
    let mut open_tags: Vec<&str> = Vec::with_capacity(16);
    let mut sheets = Vec::new();
    let mut table_depth = 0usize;

    while pos < b.len() {
        if b[pos] != b'<' {
            pos = memchr::memchr(b'<', &b[pos..]).map_or(b.len(), |r| pos + r);
            continue;
        }
        let rest = &b[pos..];
        if rest.starts_with(b"<!--") {
            let end_rel = find_bytes(&rest[4..], b"-->")
                .ok_or(SheetError::InvalidXml("unterminated XML comment"))?;
            pos += 4 + end_rel + 3;
            continue;
        }
        if rest.starts_with(b"<![CDATA[") {
            let end_rel = find_bytes(&rest[9..], b"]]>")
                .ok_or(SheetError::InvalidXml("unterminated CDATA section"))?;
            pos += 9 + end_rel + 3;
            continue;
        }
        if rest.starts_with(b"<?") {
            let end_rel = find_bytes(&rest[2..], b"?>")
                .ok_or(SheetError::InvalidXml("unterminated XML PI"))?;
            pos += 2 + end_rel + 2;
            continue;
        }
        if rest.starts_with(b"<!DOCTYPE") || rest.starts_with(b"<!doctype") {
            let mut quote = 0u8;
            pos += 9;
            let mut closed = false;
            while let Some(&ch) = b.get(pos) {
                pos += 1;
                match ch {
                    _ if quote != 0 => {
                        if ch == quote {
                            quote = 0;
                        }
                    }
                    b'"' | b'\'' => quote = ch,
                    b'[' => {
                        return Err(SheetError::InvalidXml(
                            "XML DOCTYPE internal subset forbidden",
                        ));
                    }
                    b'>' => {
                        closed = true;
                        break;
                    }
                    _ => {}
                }
            }
            if !closed {
                return Err(SheetError::InvalidXml("unterminated XML DOCTYPE"));
            }
            continue;
        }
        if rest.starts_with(b"</") {
            pos += 2;
            let nstart = pos;
            while pos < b.len()
                && !is_xml_ws(b[pos])
                && !matches!(b[pos], b'>' | b'/' | b'=' | b'<' | b'"' | b'\'')
            {
                pos += 1;
            }
            if pos == nstart {
                return Err(SheetError::InvalidXml("empty XML tag or attribute name"));
            }
            let name = &src[nstart..pos];
            while pos < b.len() && is_xml_ws(b[pos]) {
                pos += 1;
            }
            if b.get(pos) != Some(&b'>') {
                return Err(SheetError::InvalidXml("expected '>' in closing tag"));
            }
            pos += 1;
            if open_tags.pop() != Some(name) {
                return Err(SheetError::InvalidXml("mismatched XML closing tag"));
            }
            if table_depth > 0 && open_tags.len() < table_depth {
                table_depth = 0;
            }
            continue;
        }
        pos += 1;
        let nstart = pos;
        while pos < b.len()
            && !is_xml_ws(b[pos])
            && !matches!(b[pos], b'>' | b'/' | b'=' | b'<' | b'"' | b'\'')
        {
            pos += 1;
        }
        if pos == nstart {
            return Err(SheetError::InvalidXml("empty XML tag or attribute name"));
        }
        let name = &src[nstart..pos];
        let is_table = table_depth == 0 && xml_local_name(name) == "table";
        let mut table_name: Option<String> = None;
        let mut attr_count = 0usize;
        let self_closing = loop {
            while pos < b.len() && is_xml_ws(b[pos]) {
                pos += 1;
            }
            match b.get(pos) {
                None => return Err(SheetError::InvalidXml("unterminated start tag")),
                Some(&b'>') => {
                    pos += 1;
                    break false;
                }
                Some(&b'/') => {
                    if b.get(pos + 1) != Some(&b'>') {
                        return Err(SheetError::InvalidXml("expected '/>' in empty tag"));
                    }
                    pos += 2;
                    break true;
                }
                _ => {
                    if attr_count >= 4096 {
                        return Err(SheetError::LimitExceeded(
                            "XML start tag attribute count exceeded",
                        ));
                    }
                    attr_count += 1;
                    let astart = pos;
                    while pos < b.len()
                        && !is_xml_ws(b[pos])
                        && !matches!(b[pos], b'>' | b'/' | b'=' | b'<' | b'"' | b'\'')
                    {
                        pos += 1;
                    }
                    if pos == astart {
                        return Err(SheetError::InvalidXml("empty XML tag or attribute name"));
                    }
                    let aname = &src[astart..pos];
                    while pos < b.len() && is_xml_ws(b[pos]) {
                        pos += 1;
                    }
                    if b.get(pos) != Some(&b'=') {
                        return Err(SheetError::InvalidXml("expected '=' after attribute name"));
                    }
                    pos += 1;
                    while pos < b.len() && is_xml_ws(b[pos]) {
                        pos += 1;
                    }
                    let Some(&q @ (b'"' | b'\'')) = b.get(pos) else {
                        return Err(SheetError::InvalidXml("attribute value must be quoted"));
                    };
                    let vstart = pos + 1;
                    let rel = memchr::memchr(q, &b[vstart..])
                        .ok_or(SheetError::InvalidXml("unterminated attribute value"))?;
                    let vend = vstart + rel;
                    pos = vend + 1;
                    if is_table && table_name.is_none() && xml_local_name(aname) == "name" {
                        let mut dec = String::new();
                        unescape_xml_append(&src[vstart..vend], &mut dec)?;
                        table_name = Some(dec);
                    }
                }
            }
        };
        if !self_closing {
            if open_tags.len() >= max_depth {
                return Err(SheetError::LimitExceeded("XML nesting depth exceeded"));
            }
            open_tags.push(name);
        }
        if is_table {
            let index = sheets.len();
            let sname = table_name.unwrap_or_else(|| alloc::format!("Sheet{}", index + 1));
            sheets.push(SheetInfo {
                name: sname,
                path: String::from("content.xml"),
                index,
                hidden: false,
            });
            if !self_closing {
                table_depth = open_tags.len();
            }
        }
    }
    if !open_tags.is_empty() {
        return Err(SheetError::InvalidXml("unclosed XML element at EOF"));
    }
    Ok(sheets)
}

enum OdsCol {
    Bool(Vec<u8>),
    I64(Vec<i64>),
    F64(Vec<f64>),
    Str {
        views: Vec<StringView>,
        slab: Vec<u8>,
    },
}

fn ods_vec1<T>(x: T) -> Vec<T> {
    let mut v = Vec::with_capacity(BATCH_SIZE);
    v.push(x);
    v
}

#[inline(always)]
fn ods_trim_ws_start(mut b: &[u8]) -> &[u8] {
    while let Some(&c) = b.first() {
        if !is_xml_ws(c) {
            break;
        }
        b = &b[1..];
    }
    b
}

#[inline(always)]
fn ods_trim_ws_end(mut b: &[u8]) -> &[u8] {
    while let Some(&c) = b.last() {
        if !is_xml_ws(c) {
            break;
        }
        b = &b[..b.len() - 1];
    }
    b
}

#[inline(always)]
fn ods_open_tag<'a>(
    s: &'a [u8],
    tag: &[u8],
    mut f: impl FnMut(&'a [u8], &'a [u8]) -> Option<()>,
) -> Option<&'a [u8]> {
    let s = s.strip_prefix(tag)?;
    let first = *s.first()?;
    if !matches!(first, b' ' | b'\t' | b'\r' | b'\n' | b'>') {
        return None;
    }
    if first == b'>' {
        return Some(&s[1..]);
    }
    let gt = memchr::memchr(b'>', s)?;
    let (mut a, after) = (&s[..gt], &s[gt + 1..]);
    let mut seen: [&[u8]; 8] = [&[]; 8];
    let mut seen_len = 0usize;
    while {
        a = ods_trim_ws_start(a);
        !a.is_empty()
    } {
        let eq = memchr::memchr(b'=', a)?;
        let (an, r) = (ods_trim_ws_end(&a[..eq]), ods_trim_ws_start(&a[eq + 1..]));
        let q = *r.first().filter(|&&b| b == b'"' || b == b'\'')?;
        let ve = memchr::memchr(q, &r[1..])?;
        let val = &r[1..1 + ve];
        if an.is_empty()
            || an.iter().any(|&c| {
                matches!(
                    c,
                    b' ' | b'\t' | b'\r' | b'\n' | b'\x0C' | b'/' | b'<' | b'"' | b'\''
                )
            })
            || memchr::memchr(b'&', val).is_some()
            || seen_len == seen.len()
            || seen[..seen_len].contains(&an)
        {
            return None;
        }
        seen[seen_len] = an;
        seen_len += 1;
        f(an, val)?;
        a = &r[2 + ve..];
        if !a.is_empty() && !is_xml_ws(a[0]) {
            return None;
        }
    }
    Some(after)
}

/// Scans the XML prefix preceding `<office:spreadsheet>` with comment/CDATA/PI/DOCTYPE/tag-stack
/// awareness, returning the active element nesting depth on success or `None` if the prefix leaves
/// any construct unterminated, contains an earlier `<table>`, or exceeds `max_depth`.
fn ods_scan_prefix_depth(prefix: &[u8], max_depth: usize) -> Option<usize> {
    let mut pos = usize::from(prefix.starts_with(b"\xEF\xBB\xBF")) * 3;
    let mut open_tags: Vec<&[u8]> = Vec::with_capacity(8);
    while pos < prefix.len() {
        if prefix[pos] != b'<' {
            pos = memchr::memchr(b'<', &prefix[pos..]).map_or(prefix.len(), |r| pos + r);
            continue;
        }
        let rest = &prefix[pos..];
        if rest.starts_with(b"<!--") {
            let end_rel = find_bytes(&rest[4..], b"-->")?;
            pos += 4 + end_rel + 3;
            continue;
        }
        if rest.starts_with(b"<![CDATA[") {
            let end_rel = find_bytes(&rest[9..], b"]]>")?;
            pos += 9 + end_rel + 3;
            continue;
        }
        if rest.starts_with(b"<?") {
            let end_rel = find_bytes(&rest[2..], b"?>")?;
            pos += 2 + end_rel + 2;
            continue;
        }
        if rest.starts_with(b"<!DOCTYPE") || rest.starts_with(b"<!doctype") {
            let mut quote = 0u8;
            pos += 9;
            let mut closed = false;
            while let Some(&ch) = prefix.get(pos) {
                pos += 1;
                match ch {
                    _ if quote != 0 => {
                        if ch == quote {
                            quote = 0;
                        }
                    }
                    b'"' | b'\'' => quote = ch,
                    b'[' => return None,
                    b'>' => {
                        closed = true;
                        break;
                    }
                    _ => {}
                }
            }
            if !closed {
                return None;
            }
            continue;
        }
        if rest.starts_with(b"</") {
            pos += 2;
            let nstart = pos;
            while pos < prefix.len()
                && !is_xml_ws(prefix[pos])
                && !matches!(prefix[pos], b'>' | b'/' | b'=' | b'<' | b'"' | b'\'')
            {
                pos += 1;
            }
            if pos == nstart {
                return None;
            }
            let name = &prefix[nstart..pos];
            while pos < prefix.len() && is_xml_ws(prefix[pos]) {
                pos += 1;
            }
            if prefix.get(pos) != Some(&b'>') {
                return None;
            }
            pos += 1;
            if open_tags.pop() != Some(name) {
                return None;
            }
            continue;
        }
        pos += 1;
        let nstart = pos;
        while pos < prefix.len()
            && !is_xml_ws(prefix[pos])
            && !matches!(prefix[pos], b'>' | b'/' | b'=' | b'<' | b'"' | b'\'')
        {
            pos += 1;
        }
        if pos == nstart {
            return None;
        }
        let name = &prefix[nstart..pos];
        let local = memchr::memchr(b':', name).map_or(name, |c| &name[c + 1..]);
        if local == b"table" {
            return None;
        }
        let self_closing = loop {
            let ws_start = pos;
            while pos < prefix.len() && is_xml_ws(prefix[pos]) {
                pos += 1;
            }
            match prefix.get(pos) {
                None => return None,
                Some(&b'>') => {
                    pos += 1;
                    break false;
                }
                Some(&b'/') => {
                    if prefix.get(pos + 1) != Some(&b'>') {
                        return None;
                    }
                    pos += 2;
                    break true;
                }
                _ => {
                    if pos == ws_start {
                        return None;
                    }
                    let astart = pos;
                    while pos < prefix.len()
                        && !is_xml_ws(prefix[pos])
                        && !matches!(prefix[pos], b'>' | b'/' | b'=' | b'<' | b'"' | b'\'')
                    {
                        pos += 1;
                    }
                    if pos == astart {
                        return None;
                    }
                    while pos < prefix.len() && is_xml_ws(prefix[pos]) {
                        pos += 1;
                    }
                    if prefix.get(pos) != Some(&b'=') {
                        return None;
                    }
                    pos += 1;
                    while pos < prefix.len() && is_xml_ws(prefix[pos]) {
                        pos += 1;
                    }
                    let Some(&q @ (b'"' | b'\'')) = prefix.get(pos) else {
                        return None;
                    };
                    pos += 1;
                    let rel = memchr::memchr(q, &prefix[pos..])?;
                    pos += rel + 1;
                }
            }
        };
        if !self_closing {
            if open_tags.len() >= max_depth {
                return None;
            }
            open_tags.push(name);
        }
    }
    Some(open_tags.len())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OdsCellKind {
    None,
    Float,
    Bool,
    Str,
}

fn try_read_ods_batches_fast(
    xml_bytes: &[u8],
    sheet_idx: usize,
    sheet_name: &str,
    hdr: bool,
    lim: &SheetLimits,
) -> Result<Option<(SheetSchema, Vec<OwnedBatch>)>, SheetError> {
    if core::str::from_utf8(xml_bytes).is_err() {
        return Err(SheetError::InvalidXml("XML payload is not valid UTF-8"));
    }
    if lim.max_xml_depth < 5 || sheet_idx != 0 {
        return Ok(None);
    }
    let Some(ss_pos) = find_bytes(xml_bytes, b"<office:spreadsheet>") else {
        return Ok(None);
    };
    let Some(prefix_depth) = ods_scan_prefix_depth(&xml_bytes[..ss_pos], lim.max_xml_depth) else {
        return Ok(None);
    };
    if prefix_depth.saturating_add(5) > lim.max_xml_depth {
        return Ok(None);
    }
    let mut s = ods_trim_ws_start(&xml_bytes[ss_pos + 20..]);
    let Some(after_tbl) = ods_open_tag(s, b"<table:table", |_, _| Some(())) else {
        return Ok(None);
    };
    s = after_tbl;

    let mut headers: Vec<String> = Vec::new();
    let mut cols: Vec<OdsCol> = Vec::new();
    let mut batches: Vec<OwnedBatch> = Vec::new();
    let (mut row, mut len, mut mat) = (0u32, 0usize, 0usize);

    let flush_batch =
        |cols: &mut Vec<OdsCol>, batches: &mut Vec<OwnedBatch>, len: &mut usize, cap: usize| {
            let columns = cols
                .iter_mut()
                .map(|c| match c {
                    OdsCol::Bool(v) => ColumnVector::new(
                        LogicalType::Bool,
                        ColumnData::FlatBool(core::mem::replace(v, Vec::with_capacity(cap))),
                    ),
                    OdsCol::I64(v) => ColumnVector::new(
                        LogicalType::Int64,
                        ColumnData::FlatI64(core::mem::replace(v, Vec::with_capacity(cap))),
                    ),
                    OdsCol::F64(v) => ColumnVector::new(
                        LogicalType::Float64,
                        ColumnData::FlatF64(core::mem::replace(v, Vec::with_capacity(cap))),
                    ),
                    OdsCol::Str { views, slab } => {
                        let slab_vec = core::mem::take(slab);
                        let buffers = if slab_vec.is_empty() {
                            BufferBackingList::Empty
                        } else {
                            BufferBackingList::One(BufferBacking::from_vec(slab_vec))
                        };
                        ColumnVector::new(
                            LogicalType::Utf8,
                            ColumnData::StringView {
                                views: core::mem::replace(views, Vec::with_capacity(cap)),
                                buffers,
                            },
                        )
                    }
                })
                .collect();
            let batch_len = core::mem::take(len);
            let seq = batches.len() as u64;
            batches.push(make_batch(columns, batch_len, seq, None));
        };

    loop {
        s = ods_trim_ws_start(s);
        if s.starts_with(b"</table:table>") {
            break;
        }
        let mut bad_row_attr = false;
        let Some(after_row) = ods_open_tag(s, b"<table:table-row", |k, v| {
            if k == b"table:number-rows-repeated" && v != b"1" {
                bad_row_attr = true;
            }
            Some(())
        }) else {
            return Ok(None);
        };
        if bad_row_attr || row as usize >= lim.max_rows {
            return Ok(None);
        }
        s = after_row;
        let mut col = 0u32;
        let init = len == 0 && batches.is_empty();
        loop {
            s = ods_trim_ws_start(s);
            if let Some(after_end) = s.strip_prefix(b"</table:table-row>") {
                s = after_end;
                break;
            }
            let (mut kind, mut val_a, mut bool_a) =
                (OdsCellKind::None, b"".as_slice(), b"".as_slice());
            let Some(ci) = ods_open_tag(s, b"<table:table-cell", |k, v| {
                match k {
                    b"office:value-type" => {
                        kind = match v {
                            b"float" => OdsCellKind::Float,
                            b"string" => OdsCellKind::Str,
                            b"boolean" => OdsCellKind::Bool,
                            _ => return None,
                        };
                    }
                    b"office:value" => val_a = v,
                    b"office:boolean-value" => bool_a = v,
                    b"table:formula" | b"office:date-value" | b"office:time-value" => return None,
                    b"table:number-columns-repeated" if v != b"1" => return None,
                    _ => {}
                }
                Some(())
            }) else {
                return Ok(None);
            };
            if col as usize >= lim.max_cols {
                return Ok(None);
            }
            let Some(p_body) = ci.strip_prefix(b"<text:p>") else {
                return Ok(None);
            };
            let Some(e) = memchr::memchr2(b'<', b'&', p_body) else {
                return Ok(None);
            };
            let text_raw = &p_body[..e];
            let Some(after_cell) = p_body[e..].strip_prefix(b"</text:p></table:table-cell>") else {
                return Ok(None);
            };
            let ci_idx = col as usize;
            match kind {
                OdsCellKind::Str => {
                    charge_ods_bytes(&mut mat, text_raw.len(), lim.max_uncompressed_bytes)?;
                    if hdr && row == 0 {
                        headers.push(core::str::from_utf8(text_raw).unwrap_or("").into());
                    } else {
                        match cols.get_mut(ci_idx) {
                            Some(OdsCol::Str { views, slab }) => {
                                if slab.len().saturating_add(text_raw.len()) > i32::MAX as usize {
                                    return Ok(None);
                                }
                                views.push(pack_sv(text_raw, slab));
                            }
                            None if init => {
                                if text_raw.len() > i32::MAX as usize {
                                    return Ok(None);
                                }
                                let mut slab = Vec::new();
                                let sv = pack_sv(text_raw, &mut slab);
                                cols.push(OdsCol::Str {
                                    views: ods_vec1(sv),
                                    slab,
                                });
                            }
                            _ => return Ok(None),
                        }
                    }
                }
                OdsCellKind::Bool => {
                    let t = bool_a.trim_ascii();
                    if t.is_empty() || (hdr && row == 0) {
                        return Ok(None);
                    }
                    let b = u8::from(t == b"1" || t.eq_ignore_ascii_case(b"true"));
                    match cols.get_mut(ci_idx) {
                        None if init => cols.push(OdsCol::Bool(ods_vec1(b))),
                        Some(OdsCol::Bool(v)) => v.push(b),
                        _ => return Ok(None),
                    }
                }
                OdsCellKind::Float => {
                    let t = val_a.trim_ascii();
                    if t.is_empty() || (hdr && row == 0) {
                        return Ok(None);
                    }
                    let parse_f = |b: &[u8]| parse_f64_fast(b).filter(|x| x.is_finite());
                    match cols.get_mut(ci_idx) {
                        None if init => {
                            if let Some(x) = parse_i64_fast(t) {
                                cols.push(OdsCol::I64(ods_vec1(x)));
                            } else if let Some(x) = parse_f(t) {
                                cols.push(OdsCol::F64(ods_vec1(x)));
                            } else {
                                return Ok(None);
                            }
                        }
                        Some(OdsCol::I64(v)) => {
                            if let Some(x) = parse_i64_fast(t) {
                                v.push(x);
                            } else if batches.is_empty()
                                && let Some(x) = parse_f(t)
                            {
                                let mut fv = Vec::with_capacity(BATCH_SIZE);
                                fv.extend(v.iter().map(|&i| i as f64));
                                fv.push(x);
                                cols[ci_idx] = OdsCol::F64(fv);
                            } else {
                                return Ok(None);
                            }
                        }
                        Some(OdsCol::F64(v)) => {
                            let Some(x) = parse_f(t) else {
                                return Ok(None);
                            };
                            v.push(x);
                        }
                        _ => return Ok(None),
                    }
                }
                OdsCellKind::None => return Ok(None),
            }
            col += 1;
            s = after_cell;
        }
        let exp = [cols.len(), headers.len()][usize::from(hdr)];
        if col == 0 || (row > 0 && col as usize != exp) {
            return Ok(None);
        }
        if !(hdr && row == 0) {
            let dr = u64::from((row + 1).saturating_sub(u32::from(hdr)));
            if dr.saturating_mul(cols.len() as u64) > lim.max_dense_cells as u64 {
                return Err(SheetError::LimitExceeded(
                    "dense worksheet grid exceeds max_dense_cells budget",
                ));
            }
            len += 1;
            if len == BATCH_SIZE {
                flush_batch(&mut cols, &mut batches, &mut len, BATCH_SIZE);
            }
        }
        row += 1;
    }

    if len > 0 {
        flush_batch(&mut cols, &mut batches, &mut len, 0);
    }
    let columns = (0..cols.len().max(headers.len()))
        .map(|c| SheetColumn {
            name: headers
                .get(c)
                .filter(|h| !h.is_empty())
                .cloned()
                .unwrap_or_else(|| col_to_letters(c as u32)),
            logical_type: batches
                .first()
                .map_or(LogicalType::Null, |b| b.columns[c].logical_type.clone()),
        })
        .collect();
    Ok(Some((
        SheetSchema {
            sheet_name: sheet_name.to_string(),
            columns,
            has_header: hdr,
        },
        batches,
    )))
}

/// Reads an ODS sheet from already-decompressed `content.xml` directly into Arrow batches,
/// falling back to full DOM parsing on sparse/repeated/formula/complex cells.
pub(crate) fn read_ods_batches_bytes(
    xml_bytes: &[u8],
    sheet_idx: usize,
    sheet_name: &str,
    hdr: bool,
    lim: &SheetLimits,
) -> Result<(SheetSchema, Vec<OwnedBatch>), SheetError> {
    if let Some(res) = try_read_ods_batches_fast(xml_bytes, sheet_idx, sheet_name, hdr, lim)? {
        return Ok(res);
    }
    let sheet = parse_ods_content_xml(xml_bytes, Some(sheet_idx), lim)?
        .pop()
        .ok_or_else(|| SheetError::SheetNotFound(alloc::format!("index {sheet_idx}")))?;
    sheet_to_batches(&sheet, hdr, lim)
}

#[derive(Default)]
struct OdsCellBuf {
    is_covered: bool,
    repeat: u64,
    vtype: String,
    val_a: String,
    date_a: String,
    time_a: String,
    bool_a: String,
    formula: Option<String>,
    paragraphs: Vec<String>,
    cur_p: String,
}

impl OdsCellBuf {
    fn from_attrs(
        attrs: &[XmlAttr<'_>],
        repeat: u64,
        is_covered: bool,
    ) -> Result<Self, SheetError> {
        if is_covered {
            return Ok(Self {
                is_covered: true,
                repeat,
                ..Self::default()
            });
        }
        Ok(Self {
            repeat,
            vtype: attr_str(attrs, "value-type")?,
            val_a: attr_str(attrs, "value")?,
            date_a: attr_str(attrs, "date-value")?,
            time_a: attr_str(attrs, "time-value")?,
            bool_a: attr_str(attrs, "boolean-value")?,
            formula: attr_opt(attrs, "formula")?.map(|f| normalize_formula(&f)),
            ..Self::default()
        })
    }
}

/// Parses raw ODS `content.xml` bytes into one or all [`SheetData`] sheets.
pub(crate) fn parse_ods_content_xml(
    xml_bytes: &[u8],
    only_sheet_index: Option<usize>,
    limits: &SheetLimits,
) -> Result<Vec<SheetData>, SheetError> {
    let (mut sheets, mut sheet_counter) = (Vec::new(), 0usize);
    let (mut total_expanded, mut total_mat_bytes) = (0usize, 0usize);
    let (mut table_depth, mut table_active) = (0usize, false);
    let (mut cur_name, mut cur_cells) = (String::new(), BTreeMap::<CellCoord, CellData>::new());
    let (mut cur_max_row, mut cur_max_col, mut cur_row) = (0u32, 0u32, 0u32);
    let (mut row_depth, mut row_repeat, mut cur_col) = (0usize, 1u64, 0u32);
    let (mut row_cells, mut cell_depth, mut cell) = (Vec::new(), 0usize, OdsCellBuf::default());
    let (mut p_depth, mut ann_depth) = (0usize, 0usize);

    XmlScanner::scan(xml_bytes, limits.max_xml_depth, |ev, depth| {
        match ev {
            XmlEvent::Start {
                name,
                attrs,
                self_closing,
                ..
            } => {
                let loc = xml_local_name(name);
                if table_depth == 0 {
                    if loc == "table" {
                        let sname = attr_opt(&attrs, "name")?
                            .unwrap_or_else(|| alloc::format!("Sheet{}", sheet_counter + 1));
                        let active = only_sheet_index.is_none_or(|w| w == sheet_counter);
                        sheet_counter += 1;
                        if self_closing {
                            if active {
                                sheets.push(SheetData::new(sname));
                            }
                        } else {
                            (table_depth, table_active, cur_name) = (depth, active, sname);
                            cur_cells.clear();
                            (cur_max_row, cur_max_col, cur_row) = (0, 0, 0);
                        }
                    }
                    return Ok(());
                }
                if !table_active {
                    return Ok(());
                }
                if row_depth == 0 {
                    if loc == "table-row" {
                        let rep = parse_repeat_attr(&attrs, "number-rows-repeated")?;
                        if self_closing {
                            cur_row = advance_empty(cur_row, rep, limits.max_rows);
                        } else {
                            (row_depth, row_repeat, cur_col) = (depth, rep, 0);
                            row_cells.clear();
                        }
                    }
                    return Ok(());
                }
                if cell_depth == 0 {
                    if loc == "table-cell" || loc == "covered-table-cell" {
                        let rep = parse_repeat_attr(&attrs, "number-columns-repeated")?;
                        let cb = OdsCellBuf::from_attrs(&attrs, rep, loc == "covered-table-cell")?;
                        if self_closing {
                            finish_ods_cell(
                                &cb,
                                cb.formula.clone(),
                                &mut row_cells,
                                &mut cur_col,
                                &mut total_expanded,
                                &mut total_mat_bytes,
                                limits,
                            )?;
                        } else {
                            (cell_depth, cell) = (depth, cb);
                        }
                    }
                    return Ok(());
                }
                if cell.is_covered || ann_depth > 0 {
                    return Ok(());
                }
                if loc == "annotation" && !self_closing {
                    ann_depth = depth;
                } else if p_depth == 0 && loc == "p" {
                    if self_closing {
                        charge_ods_bytes(
                            &mut total_mat_bytes,
                            core::mem::size_of::<String>(),
                            limits.max_uncompressed_bytes,
                        )?;
                        cell.paragraphs.push(String::new());
                    } else {
                        p_depth = depth;
                        cell.cur_p.clear();
                    }
                } else if p_depth > 0 {
                    match loc {
                        "s" => {
                            let cnt =
                                (attr_u32(&attrs, "c").unwrap_or(1) as usize).min(MAX_SPACE_REPEAT);
                            charge_ods_bytes(
                                &mut total_mat_bytes,
                                cnt,
                                limits.max_uncompressed_bytes,
                            )?;
                            for _ in 0..cnt {
                                cell.cur_p.push(' ');
                            }
                        }
                        "tab" => {
                            charge_ods_bytes(
                                &mut total_mat_bytes,
                                1,
                                limits.max_uncompressed_bytes,
                            )?;
                            cell.cur_p.push('\t');
                        }
                        "line-break" => {
                            charge_ods_bytes(
                                &mut total_mat_bytes,
                                1,
                                limits.max_uncompressed_bytes,
                            )?;
                            cell.cur_p.push('\n');
                        }
                        _ => {}
                    }
                }
            }
            XmlEvent::Text { raw, is_cdata, .. }
                if cell_depth > 0 && !cell.is_covered && p_depth > 0 && ann_depth == 0 =>
            {
                let prev = cell.cur_p.len();
                append_xml_text(raw, is_cdata, &mut cell.cur_p)?;
                charge_ods_bytes(
                    &mut total_mat_bytes,
                    cell.cur_p.len().saturating_sub(prev),
                    limits.max_uncompressed_bytes,
                )?;
            }
            XmlEvent::End { .. } => {
                if ann_depth > 0 && depth < ann_depth {
                    ann_depth = 0;
                }
                if p_depth > 0 && depth < p_depth {
                    p_depth = 0;
                    charge_ods_bytes(
                        &mut total_mat_bytes,
                        core::mem::size_of::<String>(),
                        limits.max_uncompressed_bytes,
                    )?;
                    cell.paragraphs.push(core::mem::take(&mut cell.cur_p));
                }
                if cell_depth > 0 && depth < cell_depth {
                    cell_depth = 0;
                    let formula = cell.formula.take();
                    finish_ods_cell(
                        &cell,
                        formula,
                        &mut row_cells,
                        &mut cur_col,
                        &mut total_expanded,
                        &mut total_mat_bytes,
                        limits,
                    )?;
                }
                if row_depth > 0 && depth < row_depth {
                    row_depth = 0;
                    if row_cells.is_empty() {
                        cur_row = advance_empty(cur_row, row_repeat, limits.max_rows);
                    } else {
                        let rep_m1 =
                            usize::try_from(row_repeat.saturating_sub(1)).unwrap_or(usize::MAX);
                        let row_bytes: usize = row_cells
                            .iter()
                            .map(|(_, cd)| cell_mem_bytes(&cd.value, cd.formula.as_deref()))
                            .fold(0, usize::saturating_add);
                        let exp_cells = row_cells
                            .len()
                            .checked_mul(rep_m1)
                            .ok_or(SheetError::LimitExceeded("ODS repeated-row overflow"))?;
                        let (rep, end_row) = check_ods_repeat(
                            cur_row,
                            row_repeat,
                            limits.max_rows,
                            exp_cells,
                            row_bytes.checked_mul(rep_m1),
                            &mut total_expanded,
                            &mut total_mat_bytes,
                            limits,
                        )?;
                        for r_off in 0..rep {
                            let r = cur_row + r_off as u32;
                            for (c, cd) in &row_cells {
                                cur_max_row =
                                    cur_max_row.max(r.checked_add(1).ok_or(
                                        SheetError::LimitExceeded("ODS row index overflow"),
                                    )?);
                                cur_max_col = cur_max_col.max(c.checked_add(1).ok_or(
                                    SheetError::LimitExceeded("ODS column index overflow"),
                                )?);
                                cur_cells.insert(CellCoord::new(r, *c), cd.clone());
                            }
                        }
                        cur_row = end_row;
                    }
                }
                if table_depth > 0 && depth < table_depth {
                    table_depth = 0;
                    if table_active {
                        sheets.push(SheetData {
                            name: core::mem::take(&mut cur_name),
                            cells: core::mem::take(&mut cur_cells),
                            num_rows: cur_max_row,
                            num_cols: cur_max_col,
                        });
                    }
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    Ok(sheets)
}

fn parse_repeat_attr(attrs: &[XmlAttr<'_>], local: &str) -> Result<u64, SheetError> {
    let Some(a) = find_attr(attrs, local) else {
        return Ok(1);
    };
    let n = a
        .decode()?
        .trim()
        .parse::<u64>()
        .map_err(|_| SheetError::InvalidFormat("invalid ODS repeat count"))?;
    (n > 0)
        .then_some(n)
        .ok_or(SheetError::InvalidFormat("ODS repeat count must be >= 1"))
}

#[inline]
fn advance_empty(cur: u32, rep: u64, limit: usize) -> u32 {
    u64::from(cur).saturating_add(rep).min(limit as u64) as u32
}

#[allow(clippy::too_many_arguments)]
fn finish_ods_cell(
    cb: &OdsCellBuf,
    formula: Option<String>,
    row_cells: &mut Vec<(u32, CellData)>,
    cur_col: &mut u32,
    total_expanded: &mut usize,
    total_mat_bytes: &mut usize,
    limits: &SheetLimits,
) -> Result<(), SheetError> {
    if cb.is_covered {
        *cur_col = advance_empty(*cur_col, cb.repeat, limits.max_cols);
        return Ok(());
    }
    let val = decode_ods_cell_value(cb)?;
    if matches!(val, CellValue::Empty) && formula.is_none() {
        *cur_col = advance_empty(*cur_col, cb.repeat, limits.max_cols);
        return Ok(());
    }
    let rep_m1 = usize::try_from(cb.repeat.saturating_sub(1)).unwrap_or(usize::MAX);
    let extra_bytes = cell_mem_bytes(&val, formula.as_deref())
        .checked_mul(rep_m1)
        .and_then(|b| b.checked_add(CELL_OVERHEAD_BYTES));
    let (rep, end_col) = check_ods_repeat(
        *cur_col,
        cb.repeat,
        limits.max_cols,
        usize::try_from(cb.repeat).unwrap_or(usize::MAX),
        extra_bytes,
        total_expanded,
        total_mat_bytes,
        limits,
    )?;
    let cd = CellData {
        value: val,
        formula,
        style_id: None,
    };
    for off in 0..rep {
        row_cells.push((*cur_col + off as u32, cd.clone()));
    }
    *cur_col = end_col;
    Ok(())
}

fn decode_ods_cell_value(cb: &OdsCellBuf) -> Result<CellValue, SheetError> {
    let non_empty = |raw: &str, f: fn(&str) -> CellValue| {
        let t = raw.trim();
        if t.is_empty() { CellValue::Empty } else { f(t) }
    };
    match cb.vtype.as_str() {
        "float" | "percentage" | "currency" => {
            let t = cb.val_a.trim();
            if t.is_empty() {
                return Ok(CellValue::Empty);
            }
            if cb.vtype == "float"
                && !t.contains(['.', 'e', 'E'])
                && let Ok(iv) = t.parse::<i64>()
            {
                return Ok(CellValue::Int(iv));
            }
            let f = t
                .parse::<f64>()
                .map_err(|_| SheetError::InvalidFormat("invalid ODS numeric value"))?;
            Ok(if f.is_finite() {
                CellValue::Float(f)
            } else {
                CellValue::Error(String::from("#NUM!"))
            })
        }
        "boolean" => Ok(non_empty(&cb.bool_a, |t| {
            CellValue::Bool(t.eq_ignore_ascii_case("true") || t == "1")
        })),
        "date" => Ok(non_empty(&cb.date_a, |t| {
            parse_iso_date_or_datetime(t).unwrap_or_else(|| CellValue::Str(t.to_string()))
        })),
        "time" => Ok(non_empty(
            &cb.time_a,
            |t| match parse_ods_time_duration_days_checked(t) {
                OdsDuration::Days(d) => CellValue::Float(d),
                OdsDuration::Overflow => CellValue::Error(String::from("#NUM!")),
                OdsDuration::Invalid => CellValue::Str(t.to_string()),
            },
        )),
        "string" => Ok(CellValue::Str(cb.paragraphs.join("\n"))),
        _ if cb.paragraphs.is_empty() => Ok(CellValue::Empty),
        _ => Ok(CellValue::Str(cb.paragraphs.join("\n"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::ScalarValue;

    #[test]
    fn p0_6_comment_spoofed_office_spreadsheet_does_not_hijack_sheet_0() {
        let xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content>
<!-- <office:spreadsheet><table:table table:name="Fake"><table:table-row><table:table-cell office:value-type="string"><text:p>SPOOFED</text:p></table:table-cell></table:table-row></table:table></office:spreadsheet> -->
<office:body><office:spreadsheet><table:table table:name="Real"><table:table-row><table:table-cell office:value-type="string"><text:p>REAL</text:p></table:table-cell></table:table-row></table:table></office:spreadsheet></office:body>
</office:document-content>"#;
        let lim = SheetLimits::default();
        let (_, batches) = read_ods_batches_bytes(xml, 0, "Real", false, &lim).unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(
            batches[0].columns[0].slice_row_typed_scalar(0),
            ScalarValue::Utf8(String::from("REAL"))
        );
    }

    #[test]
    fn p0_6_ods_fast_path_enforces_max_xml_depth_and_utf8() {
        let deep_xml = br#"<office:document-content><w1><w2><w3><office:body><office:spreadsheet><table:table table:name="S"><table:table-row><table:table-cell office:value-type="string"><text:p>ok</text:p></table:table-cell></table:table-row></table:table></office:spreadsheet></office:body></w3></w2></w1></office:document-content>"#;
        let lim = SheetLimits {
            max_xml_depth: 8,
            ..SheetLimits::default()
        };
        let res = read_ods_batches_bytes(deep_xml, 0, "S", false, &lim);
        assert!(matches!(res, Err(SheetError::LimitExceeded(_))));

        let bad_utf8 = b"<office:spreadsheet>\xFF</office:spreadsheet>";
        let res2 = read_ods_batches_bytes(bad_utf8, 0, "S", false, &SheetLimits::default());
        assert!(matches!(res2, Err(SheetError::InvalidXml(_))));
    }

    #[test]
    fn p1_11_ods_open_tag_rejects_missing_ws_and_duplicate_attrs() {
        assert!(
            ods_open_tag(
                br#"<table:table-cell office:value-type="float"office:value="1">"#,
                b"<table:table-cell",
                |_, _| Some(())
            )
            .is_none()
        );
        assert!(
            ods_open_tag(
                br#"<table:table-cell office:value-type="float" office:value-type="string">"#,
                b"<table:table-cell",
                |_, _| Some(())
            )
            .is_none()
        );
        assert!(
            ods_open_tag(
                br#"<table:table-cell office:value-type="float" office:value="1">"#,
                b"<table:table-cell",
                |_, _| Some(())
            )
            .is_some()
        );
    }
}
