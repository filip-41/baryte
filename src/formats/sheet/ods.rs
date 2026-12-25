//! Streaming OpenDocument Spreadsheet (`.ods`) `content.xml` reader with strict repeated-cell
//! expansion budget enforcement.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use super::dates::{parse_iso_date_or_datetime, parse_ods_time_duration_days};
use super::formula::normalize_formula;
use super::xml::{XmlEvent, XmlScanner, find_attr, unescape_xml_append, xml_local_name};
use super::zip::ZipArchive;
use super::{
    CellCoord, CellData, CellValue, SheetData, SheetError, SheetFormat, SheetInfo, SheetLimits,
    WorkbookData,
};

/// Maximum space expansion allowed in a single `<text:s text:c="N"/>` tag.
const MAX_SPACE_REPEAT: usize = 4096;

/// Lists all `<table:table>` worksheets declared in an ODS archive's `content.xml`.
pub(crate) fn list_ods_sheets(
    archive: &ZipArchive<'_>,
    limits: &SheetLimits,
) -> Result<Vec<SheetInfo>, SheetError> {
    let bytes = archive
        .read_entry_by_name("content.xml")?
        .ok_or(SheetError::InvalidFormat("ODS archive missing content.xml"))?;
    let mut scanner = XmlScanner::new(&bytes, limits.max_xml_depth)?;
    let mut sheets = Vec::new();
    let mut table_depth = 0usize;
    loop {
        match scanner.next_event()? {
            XmlEvent::Eof => break,
            XmlEvent::Start {
                name,
                attrs,
                self_closing,
                ..
            } => {
                if xml_local_name(name) == "table" && table_depth == 0 {
                    let sname = find_attr(&attrs, "table:name")
                        .or_else(|| find_attr(&attrs, "name"))
                        .map(|a| a.decode())
                        .transpose()?
                        .unwrap_or_else(|| alloc::format!("Sheet{}", sheets.len() + 1));
                    let idx = sheets.len();
                    sheets.push(SheetInfo {
                        name: sname,
                        path: String::from("content.xml"),
                        index: idx,
                        hidden: false,
                    });
                    if !self_closing {
                        table_depth = scanner.depth();
                    }
                }
            }
            XmlEvent::End { .. } => {
                if table_depth > 0 && scanner.depth() < table_depth {
                    table_depth = 0;
                }
            }
            XmlEvent::Text { .. } => {}
        }
    }
    Ok(sheets)
}

/// Streams `content.xml` from an ODS archive, parsing either all sheets (`only_sheet_index == None`)
/// or a single sheet (`only_sheet_index == Some(idx)`), strictly bounding repeated-cell expansion.
pub(crate) fn read_ods_workbook(
    archive: &ZipArchive<'_>,
    only_sheet_index: Option<usize>,
    limits: &SheetLimits,
) -> Result<WorkbookData, SheetError> {
    let bytes = archive
        .read_entry_by_name("content.xml")?
        .ok_or(SheetError::InvalidFormat("ODS archive missing content.xml"))?;
    let sheets = parse_ods_content_xml(&bytes, only_sheet_index, limits)?;
    Ok(WorkbookData {
        format: SheetFormat::Ods,
        date_1904: false,
        sheets,
    })
}

/// Parses raw ODS `content.xml` bytes into one or all [`SheetData`] sheets.
pub(crate) fn parse_ods_content_xml(
    xml_bytes: &[u8],
    only_sheet_index: Option<usize>,
    limits: &SheetLimits,
) -> Result<Vec<SheetData>, SheetError> {
    let mut scanner = XmlScanner::new(xml_bytes, limits.max_xml_depth)?;
    let mut sheets = Vec::new();
    let mut sheet_counter = 0usize;
    let mut total_expanded_non_empty = 0usize;

    let mut in_table = false;
    let mut table_depth = 0usize;
    let mut table_active = false;
    let mut cur_sheet_name = String::new();
    let mut cur_cells: BTreeMap<CellCoord, CellData> = BTreeMap::new();
    let mut cur_max_row = 0u32;
    let mut cur_max_col = 0u32;
    let mut cur_row = 0u32;

    let mut in_row = false;
    let mut row_depth = 0usize;
    let mut row_repeat: u64 = 1;
    let mut row_cells: Vec<(u32, CellData)> = Vec::new();
    let mut cur_col = 0u32;

    let mut in_cell = false;
    let mut cell_depth = 0usize;
    let mut cell_repeat: u64 = 1;
    let mut cell_vtype = String::new();
    let mut cell_value_attr = String::new();
    let mut cell_date_attr = String::new();
    let mut cell_time_attr = String::new();
    let mut cell_bool_attr = String::new();
    let mut cell_formula_attr: Option<String> = None;

    let mut in_p = false;
    let mut p_depth = 0usize;
    let mut in_annotation = false;
    let mut ann_depth = 0usize;
    let mut text_paragraphs: Vec<String> = Vec::new();
    let mut cur_p = String::new();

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
                if !in_table {
                    if loc == "table" {
                        let sname = find_attr(&attrs, "table:name")
                            .or_else(|| find_attr(&attrs, "name"))
                            .map(|a| a.decode())
                            .transpose()?
                            .unwrap_or_else(|| alloc::format!("Sheet{}", sheet_counter + 1));
                        let active = only_sheet_index.is_none_or(|want| want == sheet_counter);
                        sheet_counter += 1;
                        if self_closing {
                            if active {
                                sheets.push(SheetData {
                                    name: sname,
                                    cells: BTreeMap::new(),
                                    num_rows: 0,
                                    num_cols: 0,
                                });
                            }
                        } else {
                            in_table = true;
                            table_depth = scanner.depth();
                            table_active = active;
                            cur_sheet_name = sname;
                            cur_cells.clear();
                            cur_max_row = 0;
                            cur_max_col = 0;
                            cur_row = 0;
                        }
                    }
                    continue;
                }
                if !table_active {
                    continue;
                }
                if !in_row {
                    if loc == "table-row" {
                        let rep = parse_repeat_attr(&attrs, "table:number-rows-repeated")?;
                        if self_closing {
                            // Empty self-closing repeated row: advance cursor without allocating.
                            cur_row = advance_empty_cursor(cur_row, rep, limits.max_rows);
                        } else {
                            in_row = true;
                            row_depth = scanner.depth();
                            row_repeat = rep;
                            row_cells.clear();
                            cur_col = 0;
                        }
                    }
                    continue;
                }
                if !in_cell {
                    if loc == "table-cell" || loc == "covered-table-cell" {
                        let rep = parse_repeat_attr(&attrs, "table:number-columns-repeated")?;
                        let is_covered = loc == "covered-table-cell";
                        let vtype = if is_covered {
                            String::new()
                        } else {
                            find_attr(&attrs, "office:value-type")
                                .or_else(|| find_attr(&attrs, "value-type"))
                                .map(|a| a.decode())
                                .transpose()?
                                .unwrap_or_default()
                        };
                        let val_a = find_attr(&attrs, "office:value")
                            .or_else(|| find_attr(&attrs, "value"))
                            .map(|a| a.decode())
                            .transpose()?
                            .unwrap_or_default();
                        let date_a = find_attr(&attrs, "office:date-value")
                            .or_else(|| find_attr(&attrs, "date-value"))
                            .map(|a| a.decode())
                            .transpose()?
                            .unwrap_or_default();
                        let time_a = find_attr(&attrs, "office:time-value")
                            .or_else(|| find_attr(&attrs, "time-value"))
                            .map(|a| a.decode())
                            .transpose()?
                            .unwrap_or_default();
                        let bool_a = find_attr(&attrs, "office:boolean-value")
                            .or_else(|| find_attr(&attrs, "boolean-value"))
                            .map(|a| a.decode())
                            .transpose()?
                            .unwrap_or_default();
                        let form_a = if is_covered {
                            None
                        } else {
                            find_attr(&attrs, "table:formula")
                                .or_else(|| find_attr(&attrs, "formula"))
                                .map(|a| a.decode())
                                .transpose()?
                                .map(|f| normalize_formula(&f))
                        };

                        if self_closing {
                            let val = decode_ods_cell_value(
                                &vtype,
                                &val_a,
                                &date_a,
                                &time_a,
                                &bool_a,
                                &[],
                            )?;
                            push_ods_cell_run(
                                &mut row_cells,
                                &mut cur_col,
                                rep,
                                val,
                                form_a,
                                &mut total_expanded_non_empty,
                                limits,
                            )?;
                        } else {
                            in_cell = true;
                            cell_depth = scanner.depth();
                            cell_repeat = rep;
                            cell_vtype = vtype;
                            cell_value_attr = val_a;
                            cell_date_attr = date_a;
                            cell_time_attr = time_a;
                            cell_bool_attr = bool_a;
                            cell_formula_attr = form_a;
                            text_paragraphs.clear();
                            cur_p.clear();
                        }
                    }
                    continue;
                }

                // Inside `<table:table-cell>`
                if !in_annotation && loc == "annotation" {
                    if !self_closing {
                        in_annotation = true;
                        ann_depth = scanner.depth();
                    }
                    continue;
                }
                if in_annotation {
                    continue;
                }
                if !in_p && loc == "p" {
                    if self_closing {
                        text_paragraphs.push(String::new());
                    } else {
                        in_p = true;
                        p_depth = scanner.depth();
                        cur_p.clear();
                    }
                } else if in_p {
                    match loc {
                        "s" => {
                            let cnt = find_attr(&attrs, "text:c")
                                .or_else(|| find_attr(&attrs, "c"))
                                .and_then(|a| a.decode().ok())
                                .and_then(|s| s.trim().parse::<usize>().ok())
                                .unwrap_or(1)
                                .min(MAX_SPACE_REPEAT);
                            for _ in 0..cnt {
                                cur_p.push(' ');
                            }
                        }
                        "tab" => cur_p.push('\t'),
                        "line-break" => cur_p.push('\n'),
                        _ => {}
                    }
                }
            }
            XmlEvent::Text { raw, is_cdata, .. } => {
                if in_cell && in_p && !in_annotation {
                    if is_cdata {
                        cur_p.push_str(raw);
                    } else {
                        unescape_xml_append(raw, &mut cur_p)?;
                    }
                }
            }
            XmlEvent::End { .. } => {
                if in_annotation && scanner.depth() < ann_depth {
                    in_annotation = false;
                }
                if in_p && scanner.depth() < p_depth {
                    in_p = false;
                    text_paragraphs.push(core::mem::take(&mut cur_p));
                }
                if in_cell && scanner.depth() < cell_depth {
                    in_cell = false;
                    let val = decode_ods_cell_value(
                        &cell_vtype,
                        &cell_value_attr,
                        &cell_date_attr,
                        &cell_time_attr,
                        &cell_bool_attr,
                        &text_paragraphs,
                    )?;
                    push_ods_cell_run(
                        &mut row_cells,
                        &mut cur_col,
                        cell_repeat,
                        val,
                        cell_formula_attr.take(),
                        &mut total_expanded_non_empty,
                        limits,
                    )?;
                }
                if in_row && scanner.depth() < row_depth {
                    in_row = false;
                    if row_cells.is_empty() {
                        // Trailing/empty repeated rows never materialize cells!
                        cur_row = advance_empty_cursor(cur_row, row_repeat, limits.max_rows);
                    } else {
                        let rep_usize = usize::try_from(row_repeat)
                            .map_err(|_| SheetError::LimitExceeded("ODS row repeat overflow"))?;
                        let end_row = (cur_row as usize)
                            .checked_add(rep_usize)
                            .ok_or(SheetError::LimitExceeded("ODS row index overflow"))?;
                        if end_row > limits.max_rows {
                            return Err(SheetError::LimitExceeded(
                                "ODS non-empty repeated rows exceed max_rows limit",
                            ));
                        }
                        if rep_usize > 1 {
                            let extra_cells = row_cells.len().checked_mul(rep_usize - 1).ok_or(
                                SheetError::LimitExceeded(
                                    "ODS repeated-row cell expansion overflow",
                                ),
                            )?;
                            total_expanded_non_empty =
                                total_expanded_non_empty.saturating_add(extra_cells);
                            if total_expanded_non_empty > limits.max_repeat_cells {
                                return Err(SheetError::LimitExceeded(
                                    "ODS repeated-row expansion exceeds max_repeat_cells budget",
                                ));
                            }
                        }
                        for r_off in 0..rep_usize {
                            let r = cur_row + r_off as u32;
                            for (c, cd) in &row_cells {
                                cur_max_row = cur_max_row.max(r + 1);
                                cur_max_col = cur_max_col.max(*c + 1);
                                cur_cells.insert(CellCoord { row: r, col: *c }, cd.clone());
                            }
                        }
                        cur_row = end_row as u32;
                    }
                }
                if in_table && scanner.depth() < table_depth {
                    in_table = false;
                    if table_active {
                        sheets.push(SheetData {
                            name: core::mem::take(&mut cur_sheet_name),
                            cells: core::mem::take(&mut cur_cells),
                            num_rows: cur_max_row,
                            num_cols: cur_max_col,
                        });
                    }
                }
            }
        }
    }

    Ok(sheets)
}

fn parse_repeat_attr(attrs: &[super::xml::XmlAttr<'_>], exact: &str) -> Result<u64, SheetError> {
    let local = xml_local_name(exact);
    let Some(a) = find_attr(attrs, exact).or_else(|| find_attr(attrs, local)) else {
        return Ok(1);
    };
    let s = a.decode()?;
    let n = s
        .trim()
        .parse::<u64>()
        .map_err(|_| SheetError::InvalidFormat("invalid ODS repeat count"))?;
    if n == 0 {
        return Err(SheetError::InvalidFormat("ODS repeat count must be >= 1"));
    }
    Ok(n)
}

#[inline]
fn advance_empty_cursor(cur: u32, rep: u64, limit: usize) -> u32 {
    let next = u64::from(cur).saturating_add(rep);
    next.min(limit as u64) as u32
}

fn push_ods_cell_run(
    row_cells: &mut Vec<(u32, CellData)>,
    cur_col: &mut u32,
    rep: u64,
    val: CellValue,
    formula: Option<String>,
    total_expanded_non_empty: &mut usize,
    limits: &SheetLimits,
) -> Result<(), SheetError> {
    if matches!(val, CellValue::Empty) && formula.is_none() {
        // Empty repeated cells (e.g. LibreOffice's 1,048,576 / 16,384 trailing empty columns)
        // never materialize memory — just advance column cursor safely.
        *cur_col = advance_empty_cursor(*cur_col, rep, limits.max_cols);
        return Ok(());
    }
    let rep_usize = usize::try_from(rep)
        .map_err(|_| SheetError::LimitExceeded("ODS column repeat overflow"))?;
    let end_col = (*cur_col as usize)
        .checked_add(rep_usize)
        .ok_or(SheetError::LimitExceeded("ODS column index overflow"))?;
    if end_col > limits.max_cols {
        return Err(SheetError::LimitExceeded(
            "ODS non-empty cell column exceeds max_cols limit",
        ));
    }
    if rep_usize > 1 {
        *total_expanded_non_empty = total_expanded_non_empty.saturating_add(rep_usize);
        if *total_expanded_non_empty > limits.max_repeat_cells {
            return Err(SheetError::LimitExceeded(
                "ODS repeated-cell expansion exceeds max_repeat_cells budget",
            ));
        }
    }
    let cd = CellData {
        value: val,
        formula,
        style_id: None,
    };
    for off in 0..rep_usize {
        row_cells.push((*cur_col + off as u32, cd.clone()));
    }
    *cur_col = end_col as u32;
    Ok(())
}

fn decode_ods_cell_value(
    vtype: &str,
    val_a: &str,
    date_a: &str,
    time_a: &str,
    bool_a: &str,
    paragraphs: &[String],
) -> Result<CellValue, SheetError> {
    match vtype {
        "float" | "percentage" | "currency" => {
            let t = val_a.trim();
            if t.is_empty() {
                return Ok(CellValue::Empty);
            }
            if vtype == "float"
                && !t.contains(['.', 'e', 'E'])
                && let Ok(iv) = t.parse::<i64>()
            {
                return Ok(CellValue::Int(iv));
            }
            let f: f64 = t
                .parse()
                .map_err(|_| SheetError::InvalidFormat("invalid ODS numeric value"))?;
            Ok(CellValue::Float(f))
        }
        "boolean" => {
            let t = bool_a.trim();
            if t.is_empty() {
                Ok(CellValue::Empty)
            } else {
                Ok(CellValue::Bool(t.eq_ignore_ascii_case("true") || t == "1"))
            }
        }
        "date" => {
            let t = date_a.trim();
            if t.is_empty() {
                Ok(CellValue::Empty)
            } else if let Some(cv) = parse_iso_date_or_datetime(t) {
                Ok(cv)
            } else {
                Ok(CellValue::Str(t.to_string()))
            }
        }
        "time" => {
            let t = time_a.trim();
            if t.is_empty() {
                Ok(CellValue::Empty)
            } else if let Some(days) = parse_ods_time_duration_days(t) {
                Ok(CellValue::Float(days))
            } else {
                Ok(CellValue::Str(t.to_string()))
            }
        }
        "string" => {
            if paragraphs.is_empty() {
                Ok(CellValue::Str(String::new()))
            } else {
                Ok(CellValue::Str(paragraphs.join("\n")))
            }
        }
        "" => {
            if paragraphs.is_empty() {
                Ok(CellValue::Empty)
            } else {
                Ok(CellValue::Str(paragraphs.join("\n")))
            }
        }
        _ => {
            if !paragraphs.is_empty() {
                Ok(CellValue::Str(paragraphs.join("\n")))
            } else {
                Ok(CellValue::Empty)
            }
        }
    }
}
