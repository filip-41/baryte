//! Streaming `.xlsx` / `.xlsm` (Office Open XML) workbook, styles, sharedStrings, and worksheet
//! reader.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use super::dates::{
    excel_serial_to_date32, excel_serial_to_timestamp_us, f64_trunc, parse_iso_date_or_datetime,
};
use super::formula::{normalize_formula, shift_formula_refs};
use super::xml::{
    XmlAttr, XmlEvent, XmlScanner, decode_ooxml_escapes, find_attr, unescape_xml_append,
    xml_local_name,
};
use super::zip::ZipArchive;
use super::{
    CellCoord, CellData, CellValue, SheetData, SheetError, SheetFormat, SheetInfo, SheetLimits,
    WorkbookData, parse_a1,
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
    let b = code.as_bytes();
    let mut has_date = false;
    let mut has_time = false;
    let mut has_elapsed = false;
    let mut has_mmm = false;
    let mut i = 0usize;
    while i < b.len() {
        let c = b[i];
        if c == b';' {
            break;
        }
        if c == b'"' {
            i += 1;
            while i < b.len() && b[i] != b'"' {
                i += 1;
            }
            if i < b.len() {
                i += 1;
            }
            continue;
        }
        if c == b'\\' || c == b'_' || c == b'*' {
            i = (i + 2).min(b.len());
            continue;
        }
        if c == b'[' {
            let mut j = i + 1;
            while j < b.len() && b[j] != b']' {
                j += 1;
            }
            let inner = &b[i + 1..j];
            if !inner.is_empty() && inner[0] != b'$' {
                let all_t = inner
                    .iter()
                    .all(|&x| matches!(x | 0x20, b'h' | b'm' | b's'));
                if all_t {
                    has_time = true;
                    has_elapsed = true;
                }
            }
            i = if j < b.len() { j + 1 } else { b.len() };
            continue;
        }
        match c | 0x20 {
            b'y' | b'd' => has_date = true,
            b'h' | b's' => has_time = true,
            b'm' => {
                let mut run = 0usize;
                while i + run < b.len() && (b[i + run] | 0x20) == b'm' {
                    run += 1;
                }
                if run >= 3 {
                    has_mmm = true;
                }
                i += run;
                continue;
            }
            b'a' => {
                if i + 4 < b.len()
                    && (b[i + 1] | 0x20) == b'm'
                    && b[i + 2] == b'/'
                    && (b[i + 3] | 0x20) == b'p'
                    && (b[i + 4] | 0x20) == b'm'
                {
                    has_time = true;
                    i += 5;
                    continue;
                }
                if i + 2 < b.len() && b[i + 1] == b'/' && (b[i + 2] | 0x20) == b'p' {
                    has_time = true;
                    i += 3;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }
    if has_mmm && !has_date {
        has_date = true;
    }
    if has_date && has_time {
        XlsxDateKind::DateTime
    } else if has_date {
        XlsxDateKind::Date
    } else if has_elapsed {
        XlsxDateKind::Elapsed
    } else if has_time {
        XlsxDateKind::Time
    } else {
        XlsxDateKind::None
    }
}

#[derive(Clone, Copy, Default)]
struct RawXf {
    num_fmt_id: u32,
    has_num_fmt_id: bool,
    apply_num_fmt: bool,
    has_apply_num_fmt: bool,
    xf_id: u32,
    has_xf_id: bool,
}

fn parse_xf_attrs(attrs: &[XmlAttr<'_>]) -> Result<RawXf, SheetError> {
    let mut rx = RawXf::default();
    if let Some(a) = find_attr(attrs, "numFmtId")
        && let Ok(v) = a.decode()?.trim().parse::<u32>()
    {
        rx.num_fmt_id = v;
        rx.has_num_fmt_id = true;
    }
    if let Some(a) = find_attr(attrs, "applyNumberFormat") {
        let s = a.decode()?;
        rx.has_apply_num_fmt = true;
        rx.apply_num_fmt = s == "1" || s.eq_ignore_ascii_case("true");
    }
    if let Some(a) = find_attr(attrs, "xfId")
        && let Ok(v) = a.decode()?.trim().parse::<u32>()
    {
        rx.xf_id = v;
        rx.has_xf_id = true;
    }
    Ok(rx)
}

/// Parses `xl/styles.xml` to determine which `<cellXfs>` indices represent date/time formats.
pub(crate) fn parse_styles_xml(
    xml_bytes: &[u8],
    max_depth: usize,
) -> Result<XlsxStyles, SheetError> {
    let mut scanner = XmlScanner::new(xml_bytes, max_depth)?;
    let mut custom: BTreeMap<u32, XlsxDateKind> = BTreeMap::new();
    let mut style_xfs: Vec<RawXf> = Vec::new();
    let mut cell_xfs: Vec<RawXf> = Vec::new();

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        None,
        NumFmts,
        StyleXfs,
        CellXfs,
    }
    let mut section = Section::None;
    let mut sec_depth = 0usize;

    loop {
        match scanner.next_event()? {
            XmlEvent::Eof => break,
            XmlEvent::Start {
                name,
                attrs,
                self_closing,
                ..
            } => {
                let loc = xml_local_name(name);
                let cur_depth = scanner.depth() + usize::from(self_closing);
                if section == Section::None {
                    if !self_closing && scanner.depth() == 2 {
                        section = match loc {
                            "numFmts" => Section::NumFmts,
                            "cellStyleXfs" => Section::StyleXfs,
                            "cellXfs" => Section::CellXfs,
                            _ => Section::None,
                        };
                        if section != Section::None {
                            sec_depth = scanner.depth();
                        }
                    }
                    continue;
                }
                if cur_depth != sec_depth + 1 {
                    continue;
                }
                match section {
                    Section::NumFmts if loc == "numFmt" => {
                        if let (Some(id_a), Some(code_a)) = (
                            find_attr(&attrs, "numFmtId"),
                            find_attr(&attrs, "formatCode"),
                        ) && let Ok(id) = id_a.decode()?.trim().parse::<u32>()
                        {
                            if custom.len() >= 4096 && !custom.contains_key(&id) {
                                return Err(SheetError::LimitExceeded(
                                    "too many custom numFmt definitions in styles.xml",
                                ));
                            }
                            let code = code_a.decode()?;
                            custom.insert(id, classify_format_code(&code));
                        }
                    }
                    Section::StyleXfs if loc == "xf" => {
                        if style_xfs.len() >= 65_536 {
                            return Err(SheetError::LimitExceeded("too many cellStyleXfs entries"));
                        }
                        style_xfs.push(parse_xf_attrs(&attrs)?);
                    }
                    Section::CellXfs if loc == "xf" => {
                        if cell_xfs.len() >= 65_536 {
                            return Err(SheetError::LimitExceeded("too many cellXfs entries"));
                        }
                        cell_xfs.push(parse_xf_attrs(&attrs)?);
                    }
                    _ => {}
                }
            }
            XmlEvent::End { .. } => {
                if section != Section::None && scanner.depth() < sec_depth {
                    section = Section::None;
                }
            }
            XmlEvent::Text { .. } => {}
        }
    }

    let mut xf_kinds = Vec::with_capacity(cell_xfs.len());
    for rx in cell_xfs {
        let mut eff_fmt = rx.num_fmt_id;
        if rx.has_xf_id
            && let Some(&base) = style_xfs.get(rx.xf_id as usize)
        {
            if rx.has_apply_num_fmt {
                if !rx.apply_num_fmt {
                    eff_fmt = if base.has_num_fmt_id {
                        base.num_fmt_id
                    } else {
                        0
                    };
                }
            } else if (!rx.has_num_fmt_id || rx.num_fmt_id == 0)
                && base.has_num_fmt_id
                && base.num_fmt_id != 0
            {
                eff_fmt = base.num_fmt_id;
            }
        }
        let kind = if eff_fmt == 0 {
            XlsxDateKind::None
        } else if let Some(&ck) = custom.get(&eff_fmt) {
            ck
        } else {
            classify_builtin_numfmt(eff_fmt)
        };
        xf_kinds.push(kind);
    }
    Ok(XlsxStyles { xf_kinds })
}

/// Parses `xl/workbook.xml` and `xl/_rels/workbook.xml.rels`, returning `(date_1904, sheets)`.
pub(crate) fn parse_workbook_meta(
    archive: &ZipArchive<'_>,
    limits: &SheetLimits,
) -> Result<(bool, Vec<SheetInfo>), SheetError> {
    let wb_bytes = archive
        .read_entry_by_name("xl/workbook.xml")?
        .ok_or(SheetError::InvalidFormat("missing xl/workbook.xml"))?;

    let mut rels_map: BTreeMap<String, String> = BTreeMap::new();
    if let Some(rels_bytes) = archive.read_entry_by_name("xl/_rels/workbook.xml.rels")? {
        let mut rscan = XmlScanner::new(&rels_bytes, limits.max_xml_depth)?;
        loop {
            match rscan.next_event()? {
                XmlEvent::Eof => break,
                XmlEvent::Start { name, attrs, .. } if xml_local_name(name) == "Relationship" => {
                    if let (Some(id_a), Some(tgt_a)) =
                        (find_attr(&attrs, "Id"), find_attr(&attrs, "Target"))
                    {
                        let id = id_a.decode()?;
                        let tgt = tgt_a.decode()?;
                        rels_map.insert(id, resolve_xl_target(&tgt));
                    }
                }
                _ => {}
            }
        }
    }

    let mut date_1904 = false;
    let mut sheets = Vec::new();
    let mut scanner = XmlScanner::new(&wb_bytes, limits.max_xml_depth)?;
    loop {
        match scanner.next_event()? {
            XmlEvent::Eof => break,
            XmlEvent::Start { name, attrs, .. } => match xml_local_name(name) {
                "workbookPr" => {
                    if let Some(a) = find_attr(&attrs, "date1904") {
                        let v = a.decode()?;
                        date_1904 = v == "1" || v.eq_ignore_ascii_case("true");
                    }
                }
                "sheet" => {
                    let sname = find_attr(&attrs, "name")
                        .ok_or(SheetError::InvalidFormat("sheet missing name attribute"))?
                        .decode()?;
                    let rid = find_attr(&attrs, "r:id")
                        .or_else(|| find_attr(&attrs, "id"))
                        .map(|a| a.decode())
                        .transpose()?;
                    let hidden = find_attr(&attrs, "state")
                        .and_then(|a| a.decode().ok())
                        .is_some_and(|st| st == "hidden" || st == "veryHidden");
                    let idx = sheets.len();
                    let path = rid
                        .and_then(|id| rels_map.get(&id).cloned())
                        .unwrap_or_else(|| alloc::format!("xl/worksheets/sheet{}.xml", idx + 1));
                    sheets.push(SheetInfo {
                        name: sname,
                        path,
                        index: idx,
                        hidden,
                    });
                }
                _ => {}
            },
            _ => {}
        }
    }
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
    // Normalize relative path like `../worksheets/sheet1.xml` or `worksheets/sheet1.xml` from `xl/`.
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

/// Streams and indexes `xl/sharedStrings.xml` (if present in `archive`).
pub(crate) fn parse_shared_strings(
    archive: &ZipArchive<'_>,
    limits: &SheetLimits,
) -> Result<Vec<String>, SheetError> {
    let Some(bytes) = archive.read_entry_by_name("xl/sharedStrings.xml")? else {
        return Ok(Vec::new());
    };
    let mut scanner = XmlScanner::new(&bytes, limits.max_xml_depth)?;
    let mut items = Vec::new();
    let mut total_bytes = 0usize;
    let mut in_si = false;
    let mut si_depth = 0usize;
    let mut in_t = false;
    let mut t_depth = 0usize;
    let mut in_rph = false;
    let mut rph_depth = 0usize;
    let mut cur = String::new();

    loop {
        match scanner.next_event()? {
            XmlEvent::Eof => break,
            XmlEvent::Start {
                name, self_closing, ..
            } => {
                let loc = xml_local_name(name);
                if !in_si && loc == "si" {
                    if self_closing {
                        items.push(String::new());
                    } else {
                        in_si = true;
                        si_depth = scanner.depth();
                        cur.clear();
                    }
                } else if in_si {
                    if !in_rph && loc == "rPh" {
                        if !self_closing {
                            in_rph = true;
                            rph_depth = scanner.depth();
                        }
                    } else if !in_rph && loc == "t" && !self_closing {
                        in_t = true;
                        t_depth = scanner.depth();
                    }
                }
            }
            XmlEvent::Text { raw, is_cdata, .. } => {
                if in_si && in_t && !in_rph {
                    if is_cdata {
                        cur.push_str(raw);
                    } else {
                        unescape_xml_append(raw, &mut cur)?;
                    }
                }
            }
            XmlEvent::End { .. } => {
                if in_t && scanner.depth() < t_depth {
                    in_t = false;
                }
                if in_rph && scanner.depth() < rph_depth {
                    in_rph = false;
                }
                if in_si && scanner.depth() < si_depth {
                    in_si = false;
                    let decoded = decode_ooxml_escapes(&cur);
                    total_bytes = total_bytes.saturating_add(decoded.len());
                    if total_bytes > limits.max_uncompressed_bytes {
                        return Err(SheetError::LimitExceeded(
                            "sharedStrings.xml decoded text exceeds memory budget",
                        ));
                    }
                    items.push(decoded);
                }
            }
        }
    }
    Ok(items)
}

/// Streams one XLSX worksheet XML payload into a [`SheetData`].
pub(crate) fn parse_worksheet_xml(
    xml_bytes: &[u8],
    sheet_name: &str,
    sst: &[String],
    styles: &XlsxStyles,
    date_1904: bool,
    limits: &SheetLimits,
) -> Result<SheetData, SheetError> {
    let mut scanner = XmlScanner::new(xml_bytes, limits.max_xml_depth)?;
    let mut cells: BTreeMap<CellCoord, CellData> = BTreeMap::new();
    let mut max_row = 0u32;
    let mut max_col = 0u32;

    // Shared formula masters keyed by `si`.
    let mut shared_formulas: BTreeMap<u32, (CellCoord, String)> = BTreeMap::new();

    let mut in_sheet_data = false;
    let mut sd_depth = 0usize;
    let mut in_row = false;
    let mut row_depth = 0usize;
    let mut cur_row: Option<u32> = None;
    let mut next_col: u32 = 0;

    let mut in_cell = false;
    let mut cell_depth = 0usize;
    let mut cell_coord = CellCoord { row: 0, col: 0 };
    let mut cell_type = String::new();
    let mut cell_style: Option<u32> = None;

    let mut in_v = false;
    let mut v_depth = 0usize;
    let mut v_buf = String::new();

    let mut in_f = false;
    let mut f_depth = 0usize;
    let mut f_buf = String::new();
    let mut f_has_tag = false;
    let mut f_is_shared = false;
    let mut f_si: Option<u32> = None;

    let mut in_is = false;
    let mut is_depth = 0usize;
    let mut in_is_t = false;
    let mut is_t_depth = 0usize;
    let mut in_is_rph = false;
    let mut is_rph_depth = 0usize;
    let mut is_buf = String::new();

    loop {
        match scanner.next_event()? {
            XmlEvent::Eof => break,
            XmlEvent::Start {
                name,
                attrs,
                self_closing,
                ..
            } => {
                let loc = xml_local_name(name);
                if !in_sheet_data {
                    if loc == "sheetData" && !self_closing {
                        in_sheet_data = true;
                        sd_depth = scanner.depth();
                    }
                    continue;
                }
                if !in_row {
                    if loc == "row" {
                        let r0 = if let Some(ra) = find_attr(&attrs, "r") {
                            let r1 = ra.decode()?.trim().parse::<u32>().map_err(|_| {
                                SheetError::InvalidFormat("invalid row r attribute")
                            })?;
                            if r1 == 0 {
                                return Err(SheetError::InvalidFormat("row index r=0 is invalid"));
                            }
                            r1 - 1
                        } else {
                            cur_row.map_or(0, |prev| prev.saturating_add(1))
                        };
                        if (r0 as usize) >= limits.max_rows {
                            return Err(SheetError::LimitExceeded("worksheet row limit exceeded"));
                        }
                        cur_row = Some(r0);
                        next_col = 0;
                        if !self_closing {
                            in_row = true;
                            row_depth = scanner.depth();
                        }
                    }
                    continue;
                }
                if !in_cell {
                    if loc == "c" {
                        let row_idx = cur_row.unwrap_or(0);
                        let coord = if let Some(ra) = find_attr(&attrs, "r") {
                            let ref_s = ra.decode()?;
                            let parsed = parse_a1(&ref_s)
                                .ok_or(SheetError::InvalidFormat("invalid cell r reference"))?;
                            next_col = parsed.col.saturating_add(1);
                            parsed
                        } else {
                            let c = next_col;
                            next_col = next_col.saturating_add(1);
                            CellCoord {
                                row: row_idx,
                                col: c,
                            }
                        };
                        if (coord.row as usize) >= limits.max_rows
                            || (coord.col as usize) >= limits.max_cols
                        {
                            return Err(SheetError::LimitExceeded(
                                "worksheet cell coordinate exceeds limits",
                            ));
                        }
                        let st = find_attr(&attrs, "s")
                            .and_then(|a| a.decode().ok())
                            .and_then(|s| s.trim().parse::<u32>().ok());
                        let ty = find_attr(&attrs, "t")
                            .map(|a| a.decode())
                            .transpose()?
                            .unwrap_or_default();
                        if !self_closing {
                            in_cell = true;
                            cell_depth = scanner.depth();
                            cell_coord = coord;
                            cell_type = ty;
                            cell_style = st;
                            v_buf.clear();
                            f_buf.clear();
                            is_buf.clear();
                            f_has_tag = false;
                            f_is_shared = false;
                            f_si = None;
                        }
                    }
                    continue;
                }
                // Inside `<c>`
                if in_is {
                    if !in_is_rph && loc == "rPh" && !self_closing {
                        in_is_rph = true;
                        is_rph_depth = scanner.depth();
                    } else if !in_is_rph && loc == "t" && !self_closing {
                        in_is_t = true;
                        is_t_depth = scanner.depth();
                    }
                } else {
                    match loc {
                        "v" if !self_closing => {
                            in_v = true;
                            v_depth = scanner.depth();
                            v_buf.clear();
                        }
                        "f" => {
                            f_has_tag = true;
                            f_buf.clear();
                            f_is_shared = find_attr(&attrs, "t")
                                .and_then(|a| a.decode().ok())
                                .is_some_and(|t| t == "shared");
                            f_si = find_attr(&attrs, "si")
                                .and_then(|a| a.decode().ok())
                                .and_then(|s| s.trim().parse::<u32>().ok());
                            if !self_closing {
                                in_f = true;
                                f_depth = scanner.depth();
                            }
                        }
                        "is" if !self_closing => {
                            in_is = true;
                            is_depth = scanner.depth();
                            is_buf.clear();
                        }
                        _ => {}
                    }
                }
            }
            XmlEvent::Text { raw, is_cdata, .. } => {
                if in_v {
                    if is_cdata {
                        v_buf.push_str(raw);
                    } else {
                        unescape_xml_append(raw, &mut v_buf)?;
                    }
                } else if in_f {
                    if is_cdata {
                        f_buf.push_str(raw);
                    } else {
                        unescape_xml_append(raw, &mut f_buf)?;
                    }
                } else if in_is && in_is_t && !in_is_rph {
                    if is_cdata {
                        is_buf.push_str(raw);
                    } else {
                        unescape_xml_append(raw, &mut is_buf)?;
                    }
                }
            }
            XmlEvent::End { .. } => {
                if in_v && scanner.depth() < v_depth {
                    in_v = false;
                }
                if in_f && scanner.depth() < f_depth {
                    in_f = false;
                }
                if in_is_t && scanner.depth() < is_t_depth {
                    in_is_t = false;
                }
                if in_is_rph && scanner.depth() < is_rph_depth {
                    in_is_rph = false;
                }
                if in_is && scanner.depth() < is_depth {
                    in_is = false;
                }
                if in_cell && scanner.depth() < cell_depth {
                    in_cell = false;
                    let resolved_formula = if f_has_tag {
                        if !f_buf.trim().is_empty() {
                            let norm = normalize_formula(&f_buf);
                            if f_is_shared && let Some(si) = f_si {
                                shared_formulas.insert(si, (cell_coord, norm.clone()));
                            }
                            Some(norm)
                        } else if f_is_shared
                            && let Some(si) = f_si
                            && let Some((master_coord, master_f)) = shared_formulas.get(&si)
                        {
                            let drow = i64::from(cell_coord.row) - i64::from(master_coord.row);
                            let dcol = i64::from(cell_coord.col) - i64::from(master_coord.col);
                            Some(shift_formula_refs(master_f, drow, dcol))
                        } else {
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
                    )?;
                    if !matches!(val, CellValue::Empty) || resolved_formula.is_some() {
                        max_row = max_row.max(cell_coord.row + 1);
                        max_col = max_col.max(cell_coord.col + 1);
                        cells.insert(
                            cell_coord,
                            CellData {
                                value: val,
                                formula: resolved_formula,
                                style_id: cell_style,
                            },
                        );
                    }
                }
                if in_row && scanner.depth() < row_depth {
                    in_row = false;
                }
                if in_sheet_data && scanner.depth() < sd_depth {
                    in_sheet_data = false;
                }
            }
        }
    }

    Ok(SheetData {
        name: sheet_name.to_string(),
        cells,
        num_rows: max_row,
        num_cols: max_col,
    })
}

fn decode_xlsx_cell_value(
    cell_type: &str,
    v_buf: &str,
    is_buf: &str,
    sst: &[String],
    date_kind: XlsxDateKind,
    date_1904: bool,
) -> Result<CellValue, SheetError> {
    match cell_type {
        "s" => {
            if v_buf.trim().is_empty() {
                return Ok(CellValue::Empty);
            }
            let idx = v_buf
                .trim()
                .parse::<usize>()
                .map_err(|_| SheetError::InvalidFormat("invalid shared string index"))?;
            let s = sst.get(idx).ok_or(SheetError::InvalidFormat(
                "shared string index out of bounds",
            ))?;
            Ok(CellValue::Str(s.clone()))
        }
        "inlineStr" => Ok(CellValue::Str(decode_ooxml_escapes(is_buf))),
        "str" => Ok(CellValue::Str(decode_ooxml_escapes(v_buf))),
        "b" => {
            let t = v_buf.trim();
            if t.is_empty() {
                Ok(CellValue::Empty)
            } else {
                Ok(CellValue::Bool(t == "1" || t.eq_ignore_ascii_case("true")))
            }
        }
        "e" => {
            let t = v_buf.trim();
            if t.is_empty() {
                Ok(CellValue::Empty)
            } else {
                Ok(CellValue::Error(t.to_string()))
            }
        }
        "d" => {
            let t = v_buf.trim();
            if t.is_empty() {
                Ok(CellValue::Empty)
            } else if let Some(cv) = parse_iso_date_or_datetime(t) {
                Ok(cv)
            } else {
                Ok(CellValue::Str(t.to_string()))
            }
        }
        "" | "n" => {
            let t = v_buf.trim();
            if t.is_empty() {
                return Ok(CellValue::Empty);
            }
            let f: f64 = t
                .parse()
                .map_err(|_| SheetError::InvalidFormat("invalid numeric cell value"))?;
            match date_kind {
                XlsxDateKind::Date => {
                    if f64_trunc(f) == f {
                        if let Some(d) = excel_serial_to_date32(f, date_1904) {
                            return Ok(CellValue::Date(d));
                        }
                    } else if let Some(us) = excel_serial_to_timestamp_us(f, date_1904) {
                        return Ok(CellValue::Timestamp(us));
                    }
                }
                XlsxDateKind::DateTime => {
                    if let Some(us) = excel_serial_to_timestamp_us(f, date_1904) {
                        return Ok(CellValue::Timestamp(us));
                    }
                }
                XlsxDateKind::None | XlsxDateKind::Time | XlsxDateKind::Elapsed => {}
            }
            if !t.contains(['.', 'e', 'E'])
                && let Ok(iv) = t.parse::<i64>()
            {
                return Ok(CellValue::Int(iv));
            }
            Ok(CellValue::Float(f))
        }
        _ => Ok(CellValue::Str(v_buf.to_string())),
    }
}

/// Reads an entire `.xlsx` / `.xlsm` archive into a [`WorkbookData`].
pub(crate) fn read_xlsx_workbook(
    archive: &ZipArchive<'_>,
    date_1904_override: Option<bool>,
    limits: &SheetLimits,
) -> Result<WorkbookData, SheetError> {
    let (wb_date_1904, infos) = parse_workbook_meta(archive, limits)?;
    let date_1904 = date_1904_override.unwrap_or(wb_date_1904);
    let styles = match archive.read_entry_by_name("xl/styles.xml")? {
        Some(sb) => parse_styles_xml(&sb, limits.max_xml_depth)?,
        None => XlsxStyles::default(),
    };
    let sst = parse_shared_strings(archive, limits)?;

    let mut sheets = Vec::with_capacity(infos.len());
    for info in &infos {
        let ws_bytes = archive
            .read_entry_by_name(&info.path)?
            .ok_or(SheetError::InvalidFormat("missing worksheet XML entry"))?;
        sheets.push(parse_worksheet_xml(
            &ws_bytes, &info.name, &sst, &styles, date_1904, limits,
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
    let styles = match archive.read_entry_by_name("xl/styles.xml")? {
        Some(sb) => parse_styles_xml(&sb, limits.max_xml_depth)?,
        None => XlsxStyles::default(),
    };
    let sst = parse_shared_strings(archive, limits)?;
    let ws_bytes = archive
        .read_entry_by_name(&info.path)?
        .ok_or(SheetError::InvalidFormat("missing worksheet XML entry"))?;
    parse_worksheet_xml(&ws_bytes, &info.name, &sst, &styles, date_1904, limits)
}
