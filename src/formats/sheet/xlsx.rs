//! Streaming `.xlsx` / `.xlsm` (Office Open XML) workbook, styles, sharedStrings, and worksheet
//! reader.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::ops::ControlFlow;

use crate::io::zip::{METHOD_STORE, StreamOutcome, ZipArchive, ZipEntry};
use crate::model::columnar::parse_num::{parse_f64_fast, parse_i64_fast};
use crate::model::columnar::{
    BATCH_SIZE, BufferBacking, BufferBackingList, ColumnData, ColumnVector, LogicalType,
    OwnedBatch, StringView,
};

use super::dates::{
    excel_serial_to_date32, excel_serial_to_timestamp_us, parse_iso_date_or_datetime,
};
use super::formula::{normalize_formula, shift_formula_refs};
use super::xml::{
    XmlAttr, XmlEvent, XmlScanner, append_xml_text, attr_opt, attr_str, attr_u32,
    decode_ooxml_escapes, find_bytes, is_xml_ws, xml_local_name,
};
use super::{
    CellCoord, CellData, CellValue, SheetColumn, SheetData, SheetError, SheetFormat, SheetInfo,
    SheetLimits, SheetSchema, WorkbookData, col_to_letters, make_batch, pack_sv, parse_a1,
    sheet_to_batches,
};

/// Date/time format classification for an OOXML cell style (`xf`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum XlsxDateKind {
    None,
    Date,
    Time,
    DateTime,
    Elapsed,
}

/// Parsed date/time style table from `xl/styles.xml`.
#[derive(Debug, Clone, Default)]
pub(crate) struct XlsxStyles {
    pub xf_kinds: Vec<XlsxDateKind>,
}

impl XlsxStyles {
    #[inline]
    pub(crate) fn kind_for(&self, style_id: Option<u32>) -> XlsxDateKind {
        style_id
            .and_then(|id| self.xf_kinds.get(id as usize).copied())
            .unwrap_or(XlsxDateKind::None)
    }
}

const fn classify_builtin_numfmt(id: u32) -> XlsxDateKind {
    match id {
        14..=17 | 27..=36 | 50..=58 => XlsxDateKind::Date,
        18..=21 | 45 | 47 => XlsxDateKind::Time,
        22 => XlsxDateKind::DateTime,
        46 => XlsxDateKind::Elapsed,
        _ => XlsxDateKind::None,
    }
}

/// Classifies an OOXML custom `formatCode` string (first section before `;`) as Date/Time/DateTime.
pub(crate) fn classify_format_code(code: &str) -> XlsxDateKind {
    let (b, mut i) = (code.as_bytes(), 0usize);
    let (mut date, mut time, mut elapsed, mut mmm) = (false, false, false, false);
    while i < b.len() {
        match b[i] {
            b';' => break,
            b'"' => {
                i += 1
                    + b[i + 1..]
                        .iter()
                        .position(|&x| x == b'"')
                        .unwrap_or(b.len() - i - 1)
                    + 1;
                i = i.min(b.len());
                continue;
            }
            b'\\' | b'_' | b'*' => {
                i = (i + 2).min(b.len());
                continue;
            }
            b'[' => {
                let j = b[i + 1..]
                    .iter()
                    .position(|&x| x == b']')
                    .map_or(b.len(), |r| i + 1 + r);
                let inner = &b[i + 1..j];
                if !inner.is_empty()
                    && inner[0] != b'$'
                    && inner
                        .iter()
                        .all(|&x| matches!(x | 0x20, b'h' | b'm' | b's'))
                {
                    (time, elapsed) = (true, true);
                }
                i = (j + 1).min(b.len());
                continue;
            }
            c => match c | 0x20 {
                b'y' | b'd' => date = true,
                b'h' | b's' => time = true,
                b'm' => {
                    let run = b[i..].iter().take_while(|&&x| (x | 0x20) == b'm').count();
                    mmm |= run >= 3;
                    i += run;
                    continue;
                }
                b'a' => {
                    for pat in [b"am/pm".as_slice(), b"a/p".as_slice()] {
                        if b[i..]
                            .get(..pat.len())
                            .is_some_and(|s| s.eq_ignore_ascii_case(pat))
                        {
                            time = true;
                            i += pat.len() - 1;
                            break;
                        }
                    }
                }
                _ => {}
            },
        }
        i += 1;
    }
    match (date | mmm, time, elapsed) {
        (true, true, _) => XlsxDateKind::DateTime,
        (true, false, _) => XlsxDateKind::Date,
        (false, _, true) => XlsxDateKind::Elapsed,
        (false, true, false) => XlsxDateKind::Time,
        _ => XlsxDateKind::None,
    }
}

#[derive(Clone, Copy, Default)]
struct RawXf {
    num_fmt_id: Option<u32>,
    apply_num_fmt: Option<bool>,
    xf_id: Option<u32>,
}

fn parse_bool_xml(s: &str) -> bool {
    s == "1" || s.eq_ignore_ascii_case("true")
}

fn parse_xf_attrs(attrs: &[XmlAttr<'_>]) -> Result<RawXf, SheetError> {
    Ok(RawXf {
        num_fmt_id: attr_u32(attrs, "numFmtId"),
        apply_num_fmt: attr_opt(attrs, "applyNumberFormat")?.map(|s| parse_bool_xml(&s)),
        xf_id: attr_u32(attrs, "xfId"),
    })
}

/// Parses `xl/styles.xml` to determine which `<cellXfs>` indices represent date/time formats.
pub(crate) fn parse_styles_xml(
    xml_bytes: &[u8],
    max_depth: usize,
) -> Result<XlsxStyles, SheetError> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Sec {
        None,
        NumFmts,
        StyleXfs,
        CellXfs,
    }
    let (mut custom, mut style_xfs, mut cell_xfs) = (BTreeMap::new(), Vec::new(), Vec::new());
    let (mut sec, mut sec_d) = (Sec::None, 0usize);
    XmlScanner::scan(xml_bytes, max_depth, |ev, depth| {
        match ev {
            XmlEvent::Start {
                name,
                attrs,
                self_closing,
                ..
            } => {
                let loc = xml_local_name(name);
                if sec == Sec::None {
                    if !self_closing && depth == 2 {
                        sec = match loc {
                            "numFmts" => Sec::NumFmts,
                            "cellStyleXfs" => Sec::StyleXfs,
                            "cellXfs" => Sec::CellXfs,
                            _ => Sec::None,
                        };
                        sec_d = depth;
                    }
                    return Ok(());
                }
                if depth + usize::from(self_closing) != sec_d + 1 {
                    return Ok(());
                }
                if sec == Sec::NumFmts && loc == "numFmt" {
                    if let (Some(id), Some(code)) = (
                        attr_u32(&attrs, "numFmtId"),
                        attr_opt(&attrs, "formatCode")?,
                    ) {
                        if custom.len() >= 4096 && !custom.contains_key(&id) {
                            return Err(SheetError::LimitExceeded("too many numFmts"));
                        }
                        custom.insert(id, classify_format_code(&code));
                    }
                } else if matches!(sec, Sec::StyleXfs | Sec::CellXfs) && loc == "xf" {
                    let dst = if sec == Sec::StyleXfs {
                        &mut style_xfs
                    } else {
                        &mut cell_xfs
                    };
                    if dst.len() >= 65_536 {
                        return Err(SheetError::LimitExceeded("too many xf entries"));
                    }
                    dst.push(parse_xf_attrs(&attrs)?);
                }
            }
            XmlEvent::End { .. } if sec != Sec::None && depth < sec_d => sec = Sec::None,
            _ => {}
        }
        Ok(())
    })?;

    let xf_kinds = cell_xfs
        .into_iter()
        .map(|rx| {
            let mut eff = rx.num_fmt_id.unwrap_or(0);
            if let Some(base) = rx.xf_id.and_then(|id| style_xfs.get(id as usize).copied()) {
                let bf = base.num_fmt_id.unwrap_or(0);
                if rx.apply_num_fmt == Some(false)
                    || (rx.apply_num_fmt.is_none() && eff == 0 && bf != 0)
                {
                    eff = bf;
                }
            }
            if eff == 0 {
                XlsxDateKind::None
            } else {
                custom
                    .get(&eff)
                    .copied()
                    .unwrap_or_else(|| classify_builtin_numfmt(eff))
            }
        })
        .collect();
    Ok(XlsxStyles { xf_kinds })
}

/// Parses `xl/workbook.xml` and `xl/_rels/workbook.xml.rels`, returning `(date_1904, sheets)`.
pub(crate) fn parse_workbook_meta(
    archive: &ZipArchive<'_>,
    limits: &SheetLimits,
) -> Result<(bool, Vec<SheetInfo>), SheetError> {
    let wb_bytes = archive
        .read_entry_by_name_bounded("xl/workbook.xml", limits.max_uncompressed_bytes)?
        .ok_or(SheetError::InvalidFormat("missing xl/workbook.xml"))?;
    let rels_bytes = archive
        .read_entry_by_name_bounded("xl/_rels/workbook.xml.rels", limits.max_uncompressed_bytes)?;
    parse_workbook_meta_bytes(&wb_bytes, rels_bytes.as_deref(), limits)
}

/// Parses raw `xl/workbook.xml` and optional `xl/_rels/workbook.xml.rels` bytes.
pub(crate) fn parse_workbook_meta_bytes(
    wb_bytes: &[u8],
    rels_bytes: Option<&[u8]>,
    limits: &SheetLimits,
) -> Result<(bool, Vec<SheetInfo>), SheetError> {
    let mut rels_map = BTreeMap::new();
    if let Some(rels_bytes) = rels_bytes {
        XmlScanner::scan(rels_bytes, limits.max_xml_depth, |ev, _| {
            if let XmlEvent::Start { name, attrs, .. } = ev
                && xml_local_name(name) == "Relationship"
                && let (Some(id), Some(tgt)) =
                    (attr_opt(&attrs, "Id")?, attr_opt(&attrs, "Target")?)
            {
                rels_map.insert(id, resolve_xl_target(&tgt));
            }
            Ok(())
        })?;
    }
    let (mut date_1904, mut sheets) = (false, Vec::new());
    XmlScanner::scan(wb_bytes, limits.max_xml_depth, |ev, _| {
        if let XmlEvent::Start { name, attrs, .. } = ev {
            match xml_local_name(name) {
                "workbookPr" => {
                    if let Some(v) = attr_opt(&attrs, "date1904")? {
                        date_1904 = parse_bool_xml(&v);
                    }
                }
                "sheet" => {
                    let sname = attr_opt(&attrs, "name")?
                        .ok_or(SheetError::InvalidFormat("sheet missing name"))?;
                    let rid = attr_opt(&attrs, "r:id")?.or(attr_opt(&attrs, "id")?);
                    let hidden = attr_opt(&attrs, "state")?
                        .is_some_and(|st| st == "hidden" || st == "veryHidden");
                    let index = sheets.len();
                    let path = rid
                        .and_then(|id| rels_map.get(&id).cloned())
                        .unwrap_or_else(|| alloc::format!("xl/worksheets/sheet{}.xml", index + 1));
                    sheets.push(SheetInfo {
                        name: sname,
                        path,
                        index,
                        hidden,
                    });
                }
                _ => {}
            }
        }
        Ok(())
    })?;
    Ok((date_1904, sheets))
}

fn resolve_xl_target(target: &str) -> String {
    let t = target.trim();
    if let Some(stripped) = t.strip_prefix('/') {
        return stripped.to_string();
    }
    if t.starts_with("xl/") {
        return t.to_string();
    }
    let mut parts: Vec<&str> = alloc::vec!["xl"];
    for seg in t.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    parts.join("/")
}

/// Parses raw `xl/sharedStrings.xml` bytes.
pub(crate) fn parse_shared_strings_bytes(
    bytes: &[u8],
    limits: &SheetLimits,
) -> Result<Vec<String>, SheetError> {
    let (mut items, mut total_bytes, mut cur) = (Vec::new(), 0usize, String::new());
    let (mut si_d, mut t_d, mut rph_d) = (0usize, 0usize, 0usize);
    XmlScanner::scan(bytes, limits.max_xml_depth, |ev, depth| {
        match ev {
            XmlEvent::Start {
                name, self_closing, ..
            } => {
                let loc = xml_local_name(name);
                if si_d == 0 && loc == "si" {
                    if self_closing {
                        charge_xlsx_bytes(
                            &mut total_bytes,
                            core::mem::size_of::<String>(),
                            limits.max_uncompressed_bytes,
                        )?;
                        items.push(String::new());
                    } else {
                        si_d = depth;
                        cur.clear();
                    }
                } else if si_d > 0 && !self_closing && rph_d == 0 {
                    if loc == "rPh" {
                        rph_d = depth;
                    } else if loc == "t" {
                        t_d = depth;
                    }
                }
            }
            XmlEvent::Text { raw, is_cdata, .. } if si_d > 0 && t_d > 0 && rph_d == 0 => {
                append_xml_text(raw, is_cdata, &mut cur)?;
            }
            XmlEvent::End { .. } => {
                for dep in [&mut t_d, &mut rph_d] {
                    if *dep > 0 && depth < *dep {
                        *dep = 0;
                    }
                }
                if si_d > 0 && depth < si_d {
                    si_d = 0;
                    let decoded = decode_ooxml_escapes(&cur);
                    charge_xlsx_bytes(
                        &mut total_bytes,
                        core::mem::size_of::<String>().saturating_add(decoded.len()),
                        limits.max_uncompressed_bytes,
                    )?;
                    items.push(decoded);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    Ok(items)
}

/// Estimated per-cell `BTreeMap<CellCoord, CellData>` node memory overhead in bytes.
const XLSX_CELL_OVERHEAD_BYTES: usize = 112;

fn charge_xlsx_bytes(total: &mut usize, add: usize, limit: usize) -> Result<(), SheetError> {
    *total = total.saturating_add(add);
    (*total <= limit)
        .then_some(())
        .ok_or(SheetError::LimitExceeded("XLSX strings exceed budget"))
}

fn shift_shared_bounded(
    mc: CellCoord,
    mf: &str,
    dst: CellCoord,
    total: &mut usize,
    limit: usize,
) -> Result<String, SheetError> {
    charge_xlsx_bytes(total, mf.len(), limit)?;
    let shifted = shift_formula_refs(
        mf,
        i64::from(dst.row) - i64::from(mc.row),
        i64::from(dst.col) - i64::from(mc.col),
    );
    charge_xlsx_bytes(total, shifted.len().saturating_sub(mf.len()), limit)?;
    Ok(shifted)
}

/// Streams one XLSX worksheet XML payload into a [`SheetData`].
pub(crate) fn parse_worksheet_xml(
    xml_bytes: &[u8],
    sheet_name: &str,
    sst: &[String],
    styles: &XlsxStyles,
    date_1904: bool,
    limits: &SheetLimits,
    total_mat_bytes: &mut usize,
) -> Result<SheetData, SheetError> {
    let (mut cells, mut max_row, mut max_col) = (BTreeMap::new(), 0u32, 0u32);
    // Allow 2x `max_uncompressed_bytes` for per-cell `BTreeMap` structural overhead while keeping
    // 1x string/formula expansion bombs and multi-GiB `<c><v>1</v></c>` floods strictly bounded.
    let mat_limit = limits.max_uncompressed_bytes.saturating_mul(2);
    let (mut shared_formulas, mut pending_shared) = (BTreeMap::new(), Vec::new());
    let (mut sd_d, mut row_d, mut cell_d) = (0usize, 0usize, 0usize);
    let (mut cur_row, mut next_col) = (None::<u32>, 0u32);
    let (mut cell_coord, mut cell_type, mut cell_style) =
        (CellCoord::new(0, 0), String::new(), None::<u32>);
    let (mut v_d, mut f_d, mut is_d, mut is_t_d, mut is_rph_d) = (0, 0, 0, 0, 0);
    let (mut v_buf, mut f_buf, mut is_buf) = (String::new(), String::new(), String::new());
    let (mut f_has_tag, mut f_is_shared, mut f_si) = (false, false, None::<u32>);

    XmlScanner::scan(xml_bytes, limits.max_xml_depth, |ev, depth| {
        match ev {
            XmlEvent::Start {
                name,
                attrs,
                self_closing,
                ..
            } => {
                let loc = xml_local_name(name);
                if sd_d == 0 {
                    if loc == "sheetData" && !self_closing {
                        sd_d = depth;
                    }
                    return Ok(());
                }
                if row_d == 0 {
                    if loc == "row" {
                        let r0 = match attr_opt(&attrs, "r")? {
                            Some(rs) => rs
                                .trim()
                                .parse::<u32>()
                                .map_err(|_| SheetError::InvalidFormat("invalid row r"))?
                                .checked_sub(1)
                                .ok_or(SheetError::InvalidFormat("row index r=0 is invalid"))?,
                            None => cur_row.map_or(0, |prev| prev.saturating_add(1)),
                        };
                        if (r0 as usize) >= limits.max_rows {
                            return Err(SheetError::LimitExceeded("worksheet row limit exceeded"));
                        }
                        (cur_row, next_col) = (Some(r0), 0);
                        if !self_closing {
                            row_d = depth;
                        }
                    }
                    return Ok(());
                }
                if cell_d == 0 {
                    if loc == "c" {
                        let coord = match attr_opt(&attrs, "r")? {
                            Some(ref_s) => {
                                let p = parse_a1(&ref_s)
                                    .ok_or(SheetError::InvalidFormat("invalid cell r"))?;
                                next_col = p.col.saturating_add(1);
                                p
                            }
                            None => {
                                let c = next_col;
                                next_col = next_col.saturating_add(1);
                                CellCoord::new(cur_row.unwrap_or(0), c)
                            }
                        };
                        if (coord.row as usize) >= limits.max_rows
                            || (coord.col as usize) >= limits.max_cols
                        {
                            return Err(SheetError::LimitExceeded(
                                "cell coordinate exceeds limits",
                            ));
                        }
                        let (st, ty) = (attr_u32(&attrs, "s"), attr_str(&attrs, "t")?);
                        if !self_closing {
                            (cell_d, cell_coord, cell_type, cell_style) = (depth, coord, ty, st);
                            v_buf.clear();
                            f_buf.clear();
                            is_buf.clear();
                            (f_has_tag, f_is_shared, f_si) = (false, false, None);
                        }
                    }
                    return Ok(());
                }
                if is_d > 0 {
                    if !self_closing && is_rph_d == 0 {
                        if loc == "rPh" {
                            is_rph_d = depth;
                        } else if loc == "t" {
                            is_t_d = depth;
                        }
                    }
                } else {
                    match loc {
                        "v" if !self_closing => {
                            v_d = depth;
                            v_buf.clear();
                        }
                        "f" => {
                            f_buf.clear();
                            (f_has_tag, f_is_shared, f_si) = (
                                true,
                                attr_opt(&attrs, "t")?.as_deref() == Some("shared"),
                                attr_u32(&attrs, "si"),
                            );
                            if !self_closing {
                                f_d = depth;
                            }
                        }
                        "is" if !self_closing => {
                            is_d = depth;
                            is_buf.clear();
                        }
                        _ => {}
                    }
                }
            }
            XmlEvent::Text { raw, is_cdata, .. } => {
                if v_d > 0 {
                    append_xml_text(raw, is_cdata, &mut v_buf)?;
                } else if f_d > 0 {
                    append_xml_text(raw, is_cdata, &mut f_buf)?;
                } else if is_d > 0 && is_t_d > 0 && is_rph_d == 0 {
                    append_xml_text(raw, is_cdata, &mut is_buf)?;
                }
            }
            XmlEvent::End { .. } => {
                for dep in [&mut v_d, &mut f_d, &mut is_t_d, &mut is_rph_d, &mut is_d] {
                    if *dep > 0 && depth < *dep {
                        *dep = 0;
                    }
                }
                if cell_d > 0 && depth < cell_d {
                    cell_d = 0;
                    let formula = if !f_has_tag {
                        None
                    } else if !f_buf.trim().is_empty() {
                        let norm = normalize_formula(&f_buf);
                        charge_xlsx_bytes(total_mat_bytes, norm.len(), mat_limit)?;
                        if f_is_shared && let Some(si) = f_si {
                            shared_formulas.insert(si, (cell_coord, norm.clone()));
                        }
                        Some(norm)
                    } else if f_is_shared && let Some(si) = f_si {
                        if let Some((mc, mf)) = shared_formulas.get(&si) {
                            Some(shift_shared_bounded(
                                *mc,
                                mf,
                                cell_coord,
                                total_mat_bytes,
                                mat_limit,
                            )?)
                        } else {
                            charge_xlsx_bytes(total_mat_bytes, 24, mat_limit)?;
                            pending_shared.push((cell_coord, si, cell_style));
                            None
                        }
                    } else {
                        None
                    };
                    let val = decode_xlsx_cell_value(
                        &cell_type,
                        &v_buf,
                        &is_buf,
                        sst,
                        styles.kind_for(cell_style),
                        date_1904,
                        total_mat_bytes,
                        mat_limit,
                    )?;
                    if !matches!(val, CellValue::Empty) || formula.is_some() {
                        charge_xlsx_bytes(total_mat_bytes, XLSX_CELL_OVERHEAD_BYTES, mat_limit)?;
                        max_row = max_row.max(
                            cell_coord
                                .row
                                .checked_add(1)
                                .ok_or(SheetError::LimitExceeded("worksheet row overflow"))?,
                        );
                        max_col = max_col.max(
                            cell_coord
                                .col
                                .checked_add(1)
                                .ok_or(SheetError::LimitExceeded("worksheet col overflow"))?,
                        );
                        cells.insert(
                            cell_coord,
                            CellData {
                                value: val,
                                formula,
                                style_id: cell_style,
                            },
                        );
                    }
                }
                for dep in [&mut row_d, &mut sd_d] {
                    if *dep > 0 && depth < *dep {
                        *dep = 0;
                    }
                }
            }
            XmlEvent::Eof => {}
        }
        Ok(())
    })?;

    for (coord, si, style) in pending_shared {
        if let Some((mc, mf)) = shared_formulas.get(&si) {
            let shifted = shift_shared_bounded(*mc, mf, coord, total_mat_bytes, mat_limit)?;
            if !cells.contains_key(&coord) {
                charge_xlsx_bytes(total_mat_bytes, XLSX_CELL_OVERHEAD_BYTES, mat_limit)?;
            }
            max_row = max_row.max(
                coord
                    .row
                    .checked_add(1)
                    .ok_or(SheetError::LimitExceeded("worksheet row overflow"))?,
            );
            max_col = max_col.max(
                coord
                    .col
                    .checked_add(1)
                    .ok_or(SheetError::LimitExceeded("worksheet col overflow"))?,
            );
            cells
                .entry(coord)
                .or_insert(CellData {
                    value: CellValue::Empty,
                    formula: None,
                    style_id: style,
                })
                .formula = Some(shifted);
        }
    }

    Ok(SheetData {
        name: sheet_name.to_string(),
        cells,
        num_rows: max_row,
        num_cols: max_col,
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_xlsx_cell_value(
    cell_type: &str,
    v_buf: &str,
    is_buf: &str,
    sst: &[String],
    date_kind: XlsxDateKind,
    date_1904: bool,
    total_mat_bytes: &mut usize,
    max_mat_bytes: usize,
) -> Result<CellValue, SheetError> {
    let t = v_buf.trim();
    let str_val = |s: String, tot: &mut usize| -> Result<CellValue, SheetError> {
        charge_xlsx_bytes(tot, s.len(), max_mat_bytes)?;
        Ok(CellValue::Str(s))
    };
    match cell_type {
        "inlineStr" => str_val(decode_ooxml_escapes(is_buf), total_mat_bytes),
        "str" => str_val(decode_ooxml_escapes(v_buf), total_mat_bytes),
        "s" | "b" | "e" | "d" | "" | "n" if t.is_empty() => Ok(CellValue::Empty),
        "s" => {
            let idx = t
                .parse::<usize>()
                .map_err(|_| SheetError::InvalidFormat("invalid shared string index"))?;
            let s = sst.get(idx).ok_or(SheetError::InvalidFormat(
                "shared string index out of bounds",
            ))?;
            str_val(s.clone(), total_mat_bytes)
        }
        "b" => Ok(CellValue::Bool(parse_bool_xml(t))),
        "e" => {
            charge_xlsx_bytes(total_mat_bytes, t.len(), max_mat_bytes)?;
            Ok(CellValue::Error(t.to_string()))
        }
        "d" => parse_iso_date_or_datetime(t)
            .map_or_else(|| str_val(t.to_string(), total_mat_bytes), Ok),
        "" | "n" => {
            let f: f64 = t
                .parse()
                .map_err(|_| SheetError::InvalidFormat("invalid numeric cell value"))?;
            if !f.is_finite() {
                return Ok(CellValue::Error(String::from("#NUM!")));
            }
            match date_kind {
                XlsxDateKind::Date if libm::trunc(f) == f => {
                    if let Some(d) = excel_serial_to_date32(f, date_1904) {
                        return Ok(CellValue::Date(d));
                    }
                }
                XlsxDateKind::Date | XlsxDateKind::DateTime => {
                    if let Some(us) = excel_serial_to_timestamp_us(f, date_1904) {
                        return Ok(CellValue::Timestamp(us));
                    }
                }
                XlsxDateKind::Time => {
                    let frac = f - libm::floor(f);
                    let total_secs = (libm::round(frac * 86_400.0) as u64) % 86_400;
                    let h = total_secs / 3600;
                    let m = (total_secs % 3600) / 60;
                    let s = total_secs % 60;
                    return str_val(alloc::format!("{h:02}:{m:02}:{s:02}"), total_mat_bytes);
                }
                XlsxDateKind::Elapsed => {
                    let neg = f < 0.0;
                    let total_secs = libm::round(libm::fabs(f) * 86_400.0) as u64;
                    let h = total_secs / 3600;
                    let m = (total_secs % 3600) / 60;
                    let s = total_secs % 60;
                    let sign = if neg { "-" } else { "" };
                    return str_val(
                        alloc::format!("{sign}{h:02}:{m:02}:{s:02}"),
                        total_mat_bytes,
                    );
                }
                XlsxDateKind::None => {}
            }
            if !t.contains(['.', 'e', 'E'])
                && let Ok(iv) = t.parse::<i64>()
            {
                return Ok(CellValue::Int(iv));
            }
            Ok(CellValue::Float(f))
        }
        _ => str_val(v_buf.to_string(), total_mat_bytes),
    }
}

fn load_styles_and_sst(
    archive: &ZipArchive<'_>,
    limits: &SheetLimits,
) -> Result<(XlsxStyles, Vec<String>), SheetError> {
    let rd = |p| archive.read_entry_by_name_bounded(p, limits.max_uncompressed_bytes);
    let styles = rd("xl/styles.xml")?.map_or_else(
        || Ok(XlsxStyles::default()),
        |b| parse_styles_xml(&b, limits.max_xml_depth),
    )?;
    let sst = rd("xl/sharedStrings.xml")?.map_or_else(
        || Ok(Vec::new()),
        |b| parse_shared_strings_bytes(&b, limits),
    )?;
    Ok((styles, sst))
}

fn read_xlsx_sheet_entry(
    archive: &ZipArchive<'_>,
    info: &SheetInfo,
    sst: &[String],
    styles: &XlsxStyles,
    date_1904: bool,
    limits: &SheetLimits,
    total_mat_bytes: &mut usize,
) -> Result<SheetData, SheetError> {
    let ws_bytes = archive
        .read_entry_by_name_bounded(&info.path, limits.max_uncompressed_bytes)?
        .ok_or(SheetError::InvalidFormat("missing worksheet XML entry"))?;
    parse_worksheet_xml(
        &ws_bytes,
        &info.name,
        sst,
        styles,
        date_1904,
        limits,
        total_mat_bytes,
    )
}

/// Reads an entire `.xlsx` / `.xlsm` archive into a [`WorkbookData`].
pub(crate) fn read_xlsx_workbook(
    archive: &ZipArchive<'_>,
    date_1904_override: Option<bool>,
    limits: &SheetLimits,
) -> Result<WorkbookData, SheetError> {
    let (wb_date_1904, infos) = parse_workbook_meta(archive, limits)?;
    let date_1904 = date_1904_override.unwrap_or(wb_date_1904);
    let (styles, sst) = load_styles_and_sst(archive, limits)?;
    let (mut sheets, mut total_mat_bytes) = (Vec::with_capacity(infos.len()), 0usize);
    for info in &infos {
        sheets.push(read_xlsx_sheet_entry(
            archive,
            info,
            &sst,
            &styles,
            date_1904,
            limits,
            &mut total_mat_bytes,
        )?);
    }
    Ok(WorkbookData {
        format: SheetFormat::Xlsx,
        date_1904,
        sheets,
    })
}

/// Reads a single selected sheet from an `.xlsx` / `.xlsm` archive.
pub(crate) fn read_xlsx_single_sheet(
    archive: &ZipArchive<'_>,
    info: &SheetInfo,
    date_1904: bool,
    limits: &SheetLimits,
) -> Result<SheetData, SheetError> {
    let (styles, sst) = load_styles_and_sst(archive, limits)?;
    let mut total_mat_bytes = 0usize;
    read_xlsx_sheet_entry(
        archive,
        info,
        &sst,
        &styles,
        date_1904,
        limits,
        &mut total_mat_bytes,
    )
}

enum SCol {
    Bool(Vec<u8>),
    I64(Vec<i64>),
    F64(Vec<f64>),
    Str {
        views: Vec<StringView>,
        slab: Vec<u8>,
        has_sst: bool,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CellKind {
    Num,
    Sst,
    Bool,
    InlineStr,
    Str,
}

fn vec1<T>(x: T) -> Vec<T> {
    let mut v = Vec::with_capacity(BATCH_SIZE);
    v.push(x);
    v
}

#[inline(always)]
fn u32_b(b: &[u8]) -> Option<u32> {
    (!b.is_empty()).then_some(())?;
    b.iter().try_fold(0u32, |n, &c| {
        c.is_ascii_digit()
            .then(|| n.checked_mul(10)?.checked_add(u32::from(c - b'0')))
            .flatten()
    })
}

#[inline(always)]
fn trim_xml_ws_start(mut b: &[u8]) -> &[u8] {
    while let Some(&c) = b.first() {
        if !is_xml_ws(c) {
            break;
        }
        b = &b[1..];
    }
    b
}

#[inline(always)]
fn trim_xml_ws_end(mut b: &[u8]) -> &[u8] {
    while let Some(&c) = b.last() {
        if !is_xml_ws(c) {
            break;
        }
        b = &b[..b.len() - 1];
    }
    b
}

#[inline(always)]
fn trim_xml_ws(b: &[u8]) -> &[u8] {
    trim_xml_ws_end(trim_xml_ws_start(b))
}

#[inline(always)]
fn open_tag<'a>(
    s: &'a [u8],
    tag: &[u8],
    allow_colon: bool,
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
        a = trim_xml_ws_start(a);
        !a.is_empty()
    } {
        let eq = memchr::memchr(b'=', a)?;
        let (an, r) = (trim_xml_ws_end(&a[..eq]), trim_xml_ws_start(&a[eq + 1..]));
        let q = *r.first().filter(|&&b| b == b'"' || b == b'\'')?;
        let ve = memchr::memchr(q, &r[1..])?;
        let val = &r[1..1 + ve];
        if an.is_empty()
            || an.iter().any(|&c| {
                matches!(
                    c,
                    b' ' | b'\t' | b'\r' | b'\n' | b'\x0C' | b'/' | b'<' | b'"' | b'\''
                ) || (!allow_colon && c == b':')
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

fn xml_ok(a: &[u8], b: &[u8], depth: usize) -> bool {
    let buf = [a, b].concat();
    XmlScanner::new(&buf, depth).is_ok_and(|mut sc| {
        while let Ok(ev) = sc.next_event() {
            if matches!(ev, XmlEvent::Eof) {
                return true;
            }
        }
        false
    })
}

struct Streamer<'a> {
    sst: &'a [StringView],
    bk: Option<&'a BufferBacking<'static>>,
    styles: &'a XlsxStyles,
    lim: &'a SheetLimits,
    hdr: bool,
    headers: Vec<String>,
    cols: Vec<SCol>,
    batches: Vec<OwnedBatch>,
    row: u32,
    len: usize,
    mat: usize,
    phase: u8,
}

fn swap_v<T>(v: &mut Vec<T>, cap: usize) -> Vec<T> {
    core::mem::replace(v, Vec::with_capacity(cap))
}

#[inline]
fn has_ooxml_escape(b: &[u8]) -> bool {
    memchr::memchr(b'_', b).is_some() && find_bytes(b, b"_x").is_some()
}

impl Streamer<'_> {
    fn check_bounds(&self, r: u32, c: u32, cols: usize) -> Result<(), SheetError> {
        let dr = u64::from((r + 1).saturating_sub(u32::from(self.hdr)));
        if r as usize >= self.lim.max_rows
            || c as usize >= self.lim.max_cols
            || dr.saturating_mul(cols as u64) > self.lim.max_dense_cells as u64
        {
            return Err(SheetError::LimitExceeded("worksheet exceeds limits"));
        }
        Ok(())
    }

    fn flush(&mut self, cap: usize) {
        let columns = self
            .cols
            .iter_mut()
            .map(|c| match c {
                SCol::Bool(v) => {
                    ColumnVector::new(LogicalType::Bool, ColumnData::FlatBool(swap_v(v, cap)))
                }
                SCol::I64(v) => {
                    ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(swap_v(v, cap)))
                }
                SCol::F64(v) => {
                    ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(swap_v(v, cap)))
                }
                SCol::Str {
                    views,
                    slab,
                    has_sst,
                } => {
                    let slab_vec = core::mem::take(slab);
                    let used_sst = core::mem::take(has_sst);
                    let buffers = match (used_sst, self.bk, slab_vec.is_empty()) {
                        (true, Some(sb), true) => BufferBackingList::One(sb.clone()),
                        (false, _, false) => {
                            BufferBackingList::One(BufferBacking::from_vec(slab_vec))
                        }
                        _ => BufferBackingList::Empty,
                    };
                    ColumnVector::new(
                        LogicalType::Utf8,
                        ColumnData::StringView {
                            views: swap_v(views, cap),
                            buffers,
                        },
                    )
                }
            })
            .collect();
        let (len, seq) = (core::mem::take(&mut self.len), self.batches.len() as u64);
        self.batches.push(make_batch(columns, len, seq, None));
    }

    #[inline]
    fn push_cell(
        &mut self,
        ci: usize,
        kind: CellKind,
        style: Option<u32>,
        raw: &[u8],
    ) -> Result<bool, SheetError> {
        let init = self.len == 0 && self.batches.is_empty();
        match kind {
            CellKind::Sst => {
                let t = raw.trim_ascii();
                let Some(&sv) = u32_b(t).and_then(|i| self.sst.get(i as usize)) else {
                    return Ok(false);
                };
                charge_xlsx_bytes(&mut self.mat, sv.len(), self.lim.max_uncompressed_bytes)?;
                if self.hdr && self.row == 0 {
                    let bs = sv.as_bytes(self.bk.map(core::slice::from_ref).unwrap_or(&[]));
                    self.headers
                        .push(core::str::from_utf8(bs).unwrap_or("").into());
                } else if let Some(SCol::Str {
                    views,
                    slab,
                    has_sst,
                }) = self.cols.get_mut(ci)
                {
                    if !sv.is_inline() && !slab.is_empty() {
                        return Ok(false);
                    }
                    *has_sst |= !sv.is_inline();
                    views.push(sv);
                } else if init {
                    self.cols.push(SCol::Str {
                        views: vec1(sv),
                        slab: Vec::new(),
                        has_sst: !sv.is_inline(),
                    });
                } else {
                    return Ok(false);
                }
                Ok(true)
            }
            CellKind::InlineStr | CellKind::Str => {
                if has_ooxml_escape(raw) {
                    return Ok(false);
                }
                charge_xlsx_bytes(&mut self.mat, raw.len(), self.lim.max_uncompressed_bytes)?;
                if self.hdr && self.row == 0 {
                    self.headers
                        .push(core::str::from_utf8(raw).unwrap_or("").into());
                    return Ok(true);
                }
                match self.cols.get_mut(ci) {
                    Some(SCol::Str {
                        views,
                        slab,
                        has_sst,
                    }) => {
                        if raw.len() > 12
                            && (*has_sst
                                || slab.len().saturating_add(raw.len()) > i32::MAX as usize)
                        {
                            return Ok(false);
                        }
                        views.push(pack_sv(raw, slab));
                        Ok(true)
                    }
                    None if init => {
                        let mut slab = Vec::new();
                        if raw.len() > i32::MAX as usize {
                            return Ok(false);
                        }
                        let sv = pack_sv(raw, &mut slab);
                        self.cols.push(SCol::Str {
                            views: vec1(sv),
                            slab,
                            has_sst: false,
                        });
                        Ok(true)
                    }
                    _ => Ok(false),
                }
            }
            CellKind::Bool => {
                let t = raw.trim_ascii();
                if t.is_empty() || (self.hdr && self.row == 0) {
                    return Ok(false);
                }
                let b = u8::from(t == b"1" || t.eq_ignore_ascii_case(b"true"));
                Ok(match self.cols.get_mut(ci) {
                    None if init => {
                        self.cols.push(SCol::Bool(vec1(b)));
                        true
                    }
                    Some(SCol::Bool(v)) => {
                        v.push(b);
                        true
                    }
                    _ => false,
                })
            }
            CellKind::Num => {
                let t = raw.trim_ascii();
                if t.is_empty()
                    || (self.hdr && self.row == 0)
                    || self.styles.kind_for(style) != XlsxDateKind::None
                {
                    return Ok(false);
                }
                let num = |b: &[u8]| {
                    parse_f64_fast(b).filter(|x| x.is_finite()).map(|x| {
                        if x.to_bits() == (-0.0f64).to_bits()
                            && !b.iter().any(|&c| matches!(c, b'.' | b'e' | b'E'))
                        {
                            0.0
                        } else {
                            x
                        }
                    })
                };
                match self.cols.get_mut(ci) {
                    None if init => Ok(parse_i64_fast(t)
                        .map(|x| SCol::I64(vec1(x)))
                        .or_else(|| num(t).map(|x| SCol::F64(vec1(x))))
                        .map(|c| self.cols.push(c))
                        .is_some()),
                    Some(SCol::I64(v)) => {
                        if let Some(x) = parse_i64_fast(t) {
                            v.push(x);
                            return Ok(true);
                        }
                        if self.batches.is_empty()
                            && let Some(x) = num(t)
                        {
                            let mut fv = Vec::with_capacity(BATCH_SIZE);
                            fv.extend(v.iter().map(|&i| i as f64));
                            fv.push(x);
                            self.cols[ci] = SCol::F64(fv);
                            return Ok(true);
                        }
                        Ok(false)
                    }
                    Some(SCol::F64(v)) => Ok(num(t).map(|x| v.push(x)).is_some()),
                    _ => Ok(false),
                }
            }
        }
    }

    fn parse_rows(&mut self, mut s: &[u8]) -> Result<bool, SheetError> {
        while {
            s = trim_xml_ws_start(s);
            !s.is_empty()
        } {
            let mut r0 = self.row;
            let Some(after) = open_tag(s, b"<row", false, |k, v| {
                if k == b"r" {
                    r0 = u32_b(v)?.checked_sub(1)?;
                }
                Some(())
            }) else {
                return Ok(false);
            };
            if r0 != self.row || r0 as usize >= self.lim.max_rows {
                return Ok(false);
            }
            s = after;
            let mut col = 0u32;
            loop {
                s = trim_xml_ws_start(s);
                if let Some(a) = s.strip_prefix(b"</row>") {
                    s = a;
                    break;
                }
                let (mut c, mut kind, mut style) = (CellCoord::new(r0, col), CellKind::Num, None);
                let Some(ci) = open_tag(s, b"<c", false, |k, v| {
                    match k {
                        b"r" if col < 26
                            && v.first() == Some(&(b'A' + col as u8))
                            && u32_b(&v[1..]) == Some(r0 + 1) => {}
                        b"r" => c = parse_a1(core::str::from_utf8(v).ok()?)?,
                        b"t" => {
                            kind = match v {
                                b"" | b"n" => CellKind::Num,
                                b"s" => CellKind::Sst,
                                b"b" => CellKind::Bool,
                                b"inlineStr" => CellKind::InlineStr,
                                b"str" => CellKind::Str,
                                _ => return None,
                            };
                        }
                        b"s" => style = Some(u32_b(v)?),
                        _ => {}
                    }
                    Some(())
                }) else {
                    return Ok(false);
                };
                if c != CellCoord::new(r0, col) || col as usize >= self.lim.max_cols {
                    return Ok(false);
                }
                let Some((val, a)) = (if kind == CellKind::InlineStr {
                    if self.lim.max_xml_depth < 6 {
                        return Ok(false);
                    }
                    ci.strip_prefix(b"<is>").and_then(|is_body| {
                        let t_body = open_tag(is_body, b"<t", true, |_, _| Some(()))?;
                        let e = memchr::memchr2(b'<', b'&', t_body)?;
                        Some((&t_body[..e], t_body[e..].strip_prefix(b"</t></is></c>")?))
                    })
                } else {
                    ci.strip_prefix(b"<v>").and_then(|v| {
                        let e = memchr::memchr2(b'<', b'&', v)?;
                        Some((&v[..e], v[e..].strip_prefix(b"</v></c>")?))
                    })
                }) else {
                    return Ok(false);
                };
                if !self.push_cell(col as usize, kind, style, val)? {
                    return Ok(false);
                }
                (col, s) = (col + 1, a);
            }
            let exp = [self.cols.len(), self.headers.len()][usize::from(self.hdr)];
            if col == 0 || (self.row > 0 && col as usize != exp) {
                return Ok(false);
            }
            if !(self.hdr && self.row == 0) {
                self.check_bounds(self.row, col - 1, self.cols.len())?;
                self.len += 1;
                if self.len == BATCH_SIZE {
                    self.flush(BATCH_SIZE);
                }
            }
            self.row += 1;
        }
        Ok(true)
    }

    fn feed_step(&mut self, buf: &[u8], eof: bool) -> Result<Option<usize>, SheetError> {
        if core::str::from_utf8(buf).is_err_and(|e| e.error_len().is_some() || eof) {
            return Err(SheetError::InvalidXml("XML payload is not valid UTF-8"));
        }
        let mut p = 0;
        if self.phase == 0 {
            let Some(sd) = find_bytes(buf, b"<sheetData>") else {
                return Ok((!eof).then_some(0));
            };
            if find_bytes(&buf[..sd], b"sheetData").is_some()
                || !xml_ok(&buf[..sd], b"</worksheet>", self.lim.max_xml_depth)
            {
                return Ok(None);
            }
            (p, self.phase) = (sd + 11, 1);
        }
        if self.phase == 1 {
            let (slice, mut rpos) = (&buf[p..], buf.len() - p);
            while let Some(i) = memchr::memrchr(b'>', &slice[..rpos]) {
                if i >= 5 && &slice[i - 5..=i] == b"</row>" {
                    if !self.parse_rows(&slice[..=i])? {
                        return Ok(None);
                    }
                    p += i + 1;
                    break;
                }
                rpos = i;
            }
            if let Some(rel) = find_bytes(&buf[p..], b"</sheetData>") {
                if !self.parse_rows(&buf[p..p + rel])? {
                    return Ok(None);
                }
                (p, self.phase) = (p + rel + 12, 2);
            } else {
                return Ok((!eof).then_some(p));
            }
        }
        if self.phase == 2 && eof {
            let tail = trim_xml_ws(&buf[p..]);
            let ok = tail == b"</worksheet>"
                || (find_bytes(tail, b"sheetData").is_none()
                    && xml_ok(b"<worksheet>", tail, self.lim.max_xml_depth));
            return Ok(ok.then_some(buf.len()));
        }
        Ok(Some(p))
    }
}

const MAX_STREAM_CARRY: usize = 4 * 1024 * 1024;

enum StreamBatch {
    Done(SheetSchema, Vec<OwnedBatch>),
    Fallback {
        store_ok: bool,
        inflated: Option<Vec<u8>>,
    },
}

fn try_stream_xlsx_batches(
    archive: &ZipArchive<'_>,
    ws: &ZipEntry,
    info: &SheetInfo,
    styles: &XlsxStyles,
    raw_sst: &[String],
    hdr: bool,
    lim: &SheetLimits,
) -> Result<StreamBatch, SheetError> {
    let (mut sst, mut out) = (Vec::with_capacity(raw_sst.len()), Vec::new());
    for b in raw_sst.iter().map(String::as_bytes) {
        if out.len().saturating_add(b.len()) > i32::MAX as usize {
            return Ok(StreamBatch::Fallback {
                store_ok: false,
                inflated: None,
            });
        }
        sst.push(pack_sv(b, &mut out));
    }
    let bk = (!out.is_empty()).then(|| BufferBacking::from_vec(out));
    let mut st = Streamer {
        sst: &sst,
        bk: bk.as_ref(),
        styles,
        lim,
        hdr,
        headers: Vec::new(),
        cols: Vec::new(),
        batches: Vec::new(),
        row: 0,
        len: 0,
        mat: 0,
        phase: 0,
    };
    let outcome = archive.stream_entry_with_carry::<SheetError, _>(
        ws,
        lim.max_uncompressed_bytes,
        MAX_STREAM_CARRY,
        |b, eof| {
            Ok(match st.feed_step(b, eof)? {
                Some(used) => ControlFlow::Continue(used),
                None => ControlFlow::Break(()),
            })
        },
    )?;
    if let StreamOutcome::Aborted(inflated) = outcome {
        return Ok(StreamBatch::Fallback {
            store_ok: ws.method == METHOD_STORE,
            inflated,
        });
    }
    if st.len > 0 {
        st.flush(0);
    }
    let columns = (0..st.cols.len().max(st.headers.len()))
        .map(|c| SheetColumn {
            name: st
                .headers
                .get(c)
                .filter(|h| !h.is_empty())
                .cloned()
                .unwrap_or_else(|| col_to_letters(c as u32)),
            logical_type: st
                .batches
                .first()
                .map_or(LogicalType::Null, |b| b.columns[c].logical_type.clone()),
        })
        .collect();
    Ok(StreamBatch::Done(
        SheetSchema {
            sheet_name: info.name.clone(),
            columns,
            has_header: hdr,
        },
        st.batches,
    ))
}

/// Streams a dense rectangular XLSX worksheet directly into [`SheetSchema`] + [`OwnedBatch`]es,
/// falling back to [`parse_worksheet_xml`] without double-inflating styles or shared strings.
pub(crate) fn read_xlsx_batches(
    archive: &ZipArchive<'_>,
    info: &SheetInfo,
    date_1904: bool,
    hdr: bool,
    lim: &SheetLimits,
) -> Result<(SheetSchema, Vec<OwnedBatch>), SheetError> {
    let (styles, raw_sst) = load_styles_and_sst(archive, lim)?;
    let ws = archive
        .find_entry(&info.path)
        .ok_or(SheetError::InvalidFormat("missing worksheet XML entry"))?;
    let (mut store_ok, mut inflated) = (false, None);
    if lim.max_xml_depth >= 5 {
        match try_stream_xlsx_batches(archive, ws, info, &styles, &raw_sst, hdr, lim)? {
            StreamBatch::Done(schema, batches) => return Ok((schema, batches)),
            StreamBatch::Fallback {
                store_ok: s,
                inflated: b,
            } => {
                store_ok = s;
                inflated = b;
            }
        }
    }
    let owned;
    let ws_bytes: &[u8] = if let Some(ref buf) = inflated {
        buf
    } else if store_ok {
        archive.raw_entry_bytes(ws)
    } else {
        owned = archive.read_entry_bounded(ws, lim.max_uncompressed_bytes)?;
        &owned
    };
    let mut total_mat_bytes = 0usize;
    let sheet = parse_worksheet_xml(
        ws_bytes,
        &info.name,
        &raw_sst,
        &styles,
        date_1904,
        lim,
        &mut total_mat_bytes,
    )?;
    sheet_to_batches(&sheet, hdr, lim)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p1_11_xlsx_open_tag_rejects_missing_ws_and_duplicate_attrs() {
        assert!(open_tag(br#"<c r="A1"t="s">"#, b"<c", false, |_, _| Some(())).is_none());
        assert!(open_tag(br#"<c t="s" t="n">"#, b"<c", false, |_, _| Some(())).is_none());
        assert!(open_tag(br#"<c r="A1" t="s">"#, b"<c", false, |_, _| Some(())).is_some());
    }
}
