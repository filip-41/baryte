//! Streaming OpenDocument Spreadsheet (`.ods`) `content.xml` reader with strict repeated-cell
//! expansion budget enforcement.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use super::dates::{parse_iso_date_or_datetime, parse_ods_time_duration_days};
use super::formula::normalize_formula;
use super::xml::{
    XmlAttr, XmlEvent, XmlScanner, append_xml_text, attr_opt, attr_str, attr_u32, find_attr,
    xml_local_name,
};
use super::zip::ZipArchive;
use super::{
    CellCoord, CellData, CellValue, SheetData, SheetError, SheetFormat, SheetInfo, SheetLimits,
    WorkbookData,
};

const MAX_SPACE_REPEAT: usize = 4096;
fn charge_ods_bytes(total: &mut usize, add: usize, limit: usize) -> Result<(), SheetError> {
    *total = total.saturating_add(add);
    if *total > limit {
        Err(SheetError::LimitExceeded(
            "ODS materialized cell expansion exceeds memory budget",
        ))
    } else {
        Ok(())
    }
}

const CELL_OVERHEAD_BYTES: usize = 64;

fn cell_mem_bytes(val: &CellValue, formula: Option<&str>) -> usize {
    let vb = match val {
        CellValue::Str(s) | CellValue::Error(s) => s.len(),
        _ => 0,
    };
    CELL_OVERHEAD_BYTES
        .saturating_add(vb)
        .saturating_add(formula.map_or(0, str::len))
}

/// Lists all `<table:table>` worksheets declared in an ODS archive's `content.xml`.
pub(crate) fn list_ods_sheets(
    archive: &ZipArchive<'_>,
    limits: &SheetLimits,
) -> Result<Vec<SheetInfo>, SheetError> {
    let bytes = archive
        .read_entry_by_name_bounded("content.xml", limits.max_uncompressed_bytes)?
        .ok_or(SheetError::InvalidFormat("ODS archive missing content.xml"))?;
    let mut scanner = XmlScanner::new(&bytes, limits.max_xml_depth)?;
    let (mut sheets, mut table_depth) = (Vec::new(), 0usize);
    loop {
        match scanner.next_event()? {
            XmlEvent::Eof => break,
            XmlEvent::Start {
                name,
                attrs,
                self_closing,
                ..
            } if xml_local_name(name) == "table" && table_depth == 0 => {
                let idx = sheets.len();
                let sname =
                    attr_opt(&attrs, "name")?.unwrap_or_else(|| alloc::format!("Sheet{}", idx + 1));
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
            XmlEvent::End { .. } if table_depth > 0 && scanner.depth() < table_depth => {
                table_depth = 0;
            }
            _ => {}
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
        .read_entry_by_name_bounded("content.xml", limits.max_uncompressed_bytes)?
        .ok_or(SheetError::InvalidFormat("ODS archive missing content.xml"))?;
    Ok(WorkbookData {
        format: SheetFormat::Ods,
        date_1904: false,
        sheets: parse_ods_content_xml(&bytes, only_sheet_index, limits)?,
    })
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
    fn from_attrs(attrs: &[XmlAttr<'_>], rep: u64, is_covered: bool) -> Result<Self, SheetError> {
        if is_covered {
            return Ok(Self {
                is_covered: true,
                repeat: rep,
                ..Self::default()
            });
        }
        Ok(Self {
            is_covered: false,
            repeat: rep,
            vtype: attr_str(attrs, "value-type")?,
            val_a: attr_str(attrs, "value")?,
            date_a: attr_str(attrs, "date-value")?,
            time_a: attr_str(attrs, "time-value")?,
            bool_a: attr_str(attrs, "boolean-value")?,
            formula: attr_opt(attrs, "formula")?.map(|f| normalize_formula(&f)),
            paragraphs: Vec::new(),
            cur_p: String::new(),
        })
    }
}

/// Parses raw ODS `content.xml` bytes into one or all [`SheetData`] sheets.
pub(crate) fn parse_ods_content_xml(
    xml_bytes: &[u8],
    only_sheet_index: Option<usize>,
    limits: &SheetLimits,
) -> Result<Vec<SheetData>, SheetError> {
    let mut scanner = XmlScanner::new(xml_bytes, limits.max_xml_depth)?;
    let (mut sheets, mut sheet_counter) = (Vec::new(), 0usize);
    let (mut total_expanded, mut total_mat_bytes) = (0usize, 0usize);

    let (mut table_depth, mut table_active) = (0usize, false);
    let (mut cur_name, mut cur_cells) = (String::new(), BTreeMap::<CellCoord, CellData>::new());
    let (mut cur_max_row, mut cur_max_col, mut cur_row) = (0u32, 0u32, 0u32);

    let (mut row_depth, mut row_repeat, mut cur_col) = (0usize, 1u64, 0u32);
    let mut row_cells: Vec<(u32, CellData)> = Vec::new();

    let (mut cell_depth, mut cell) = (0usize, OdsCellBuf::default());
    let (mut p_depth, mut ann_depth) = (0usize, 0usize);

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
                            table_depth = scanner.depth();
                            table_active = active;
                            cur_name = sname;
                            cur_cells.clear();
                            (cur_max_row, cur_max_col, cur_row) = (0, 0, 0);
                        }
                    }
                    continue;
                }
                if !table_active {
                    continue;
                }
                if row_depth == 0 {
                    if loc == "table-row" {
                        let rep = parse_repeat_attr(&attrs, "number-rows-repeated")?;
                        if self_closing {
                            cur_row = advance_empty_cursor(cur_row, rep, limits.max_rows);
                        } else {
                            row_depth = scanner.depth();
                            row_repeat = rep;
                            row_cells.clear();
                            cur_col = 0;
                        }
                    }
                    continue;
                }
                if cell_depth == 0 {
                    if loc == "table-cell" || loc == "covered-table-cell" {
                        let rep = parse_repeat_attr(&attrs, "number-columns-repeated")?;
                        let is_cov = loc == "covered-table-cell";
                        let cb = OdsCellBuf::from_attrs(&attrs, rep, is_cov)?;
                        if self_closing {
                            if is_cov {
                                cur_col = advance_empty_cursor(cur_col, rep, limits.max_cols);
                            } else {
                                let val = decode_ods_cell_value(&cb)?;
                                push_ods_cell_run(
                                    &mut row_cells,
                                    &mut cur_col,
                                    rep,
                                    val,
                                    cb.formula,
                                    &mut total_expanded,
                                    &mut total_mat_bytes,
                                    limits,
                                )?;
                            }
                        } else {
                            cell_depth = scanner.depth();
                            cell = cb;
                        }
                    }
                    continue;
                }
                if cell.is_covered || ann_depth > 0 {
                    continue;
                }
                if loc == "annotation" {
                    if !self_closing {
                        ann_depth = scanner.depth();
                    }
                } else if p_depth == 0 && loc == "p" {
                    if self_closing {
                        cell.paragraphs.push(String::new());
                    } else {
                        p_depth = scanner.depth();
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
                        "tab" => cell.cur_p.push('\t'),
                        "line-break" => cell.cur_p.push('\n'),
                        _ => {}
                    }
                }
            }
            XmlEvent::Text { raw, is_cdata, .. } => {
                if cell_depth > 0 && !cell.is_covered && p_depth > 0 && ann_depth == 0 {
                    let prev = cell.cur_p.len();
                    append_xml_text(raw, is_cdata, &mut cell.cur_p)?;
                    charge_ods_bytes(
                        &mut total_mat_bytes,
                        cell.cur_p.len().saturating_sub(prev),
                        limits.max_uncompressed_bytes,
                    )?;
                }
            }
            XmlEvent::End { .. } => {
                let d = scanner.depth();
                if ann_depth > 0 && d < ann_depth {
                    ann_depth = 0;
                }
                if p_depth > 0 && d < p_depth {
                    p_depth = 0;
                    cell.paragraphs.push(core::mem::take(&mut cell.cur_p));
                }
                if cell_depth > 0 && d < cell_depth {
                    cell_depth = 0;
                    if cell.is_covered {
                        cur_col = advance_empty_cursor(cur_col, cell.repeat, limits.max_cols);
                    } else {
                        let val = decode_ods_cell_value(&cell)?;
                        push_ods_cell_run(
                            &mut row_cells,
                            &mut cur_col,
                            cell.repeat,
                            val,
                            cell.formula.take(),
                            &mut total_expanded,
                            &mut total_mat_bytes,
                            limits,
                        )?;
                    }
                }
                if row_depth > 0 && d < row_depth {
                    row_depth = 0;
                    if row_cells.is_empty() {
                        cur_row = advance_empty_cursor(cur_row, row_repeat, limits.max_rows);
                    } else {
                        let rep = usize::try_from(row_repeat)
                            .map_err(|_| SheetError::LimitExceeded("ODS row repeat overflow"))?;
                        let end_row = (cur_row as usize)
                            .checked_add(rep)
                            .filter(|&e| e <= limits.max_rows)
                            .ok_or(SheetError::LimitExceeded(
                                "ODS non-empty repeated rows exceed max_rows limit",
                            ))?;
                        if rep > 1 {
                            let extra_cells = row_cells.len().checked_mul(rep - 1).ok_or(
                                SheetError::LimitExceeded("ODS repeated-row expansion overflow"),
                            )?;
                            total_expanded = total_expanded.saturating_add(extra_cells);
                            if total_expanded > limits.max_repeat_cells {
                                return Err(SheetError::LimitExceeded(
                                    "ODS repeated-row expansion exceeds max_repeat_cells budget",
                                ));
                            }
                            let row_bytes: usize = row_cells
                                .iter()
                                .map(|(_, cd)| cell_mem_bytes(&cd.value, cd.formula.as_deref()))
                                .fold(0, usize::saturating_add);
                            let extra_bytes =
                                row_bytes
                                    .checked_mul(rep - 1)
                                    .ok_or(SheetError::LimitExceeded(
                                        "ODS repeated-row memory expansion exceeds budget",
                                    ))?;
                            charge_ods_bytes(
                                &mut total_mat_bytes,
                                extra_bytes,
                                limits.max_uncompressed_bytes,
                            )?;
                        }
                        for r_off in 0..rep {
                            let r = cur_row + r_off as u32;
                            for (c, cd) in &row_cells {
                                cur_max_row = cur_max_row.max(r + 1);
                                cur_max_col = cur_max_col.max(*c + 1);
                                cur_cells.insert(CellCoord::new(r, *c), cd.clone());
                            }
                        }
                        cur_row = end_row as u32;
                    }
                }
                if table_depth > 0 && d < table_depth {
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
        }
    }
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
    if n == 0 {
        return Err(SheetError::InvalidFormat("ODS repeat count must be >= 1"));
    }
    Ok(n)
}

#[inline]
fn advance_empty_cursor(cur: u32, rep: u64, limit: usize) -> u32 {
    u64::from(cur).saturating_add(rep).min(limit as u64) as u32
}

#[allow(clippy::too_many_arguments)]
fn push_ods_cell_run(
    row_cells: &mut Vec<(u32, CellData)>,
    cur_col: &mut u32,
    rep: u64,
    val: CellValue,
    formula: Option<String>,
    total_expanded: &mut usize,
    total_mat_bytes: &mut usize,
    limits: &SheetLimits,
) -> Result<(), SheetError> {
    if matches!(val, CellValue::Empty) && formula.is_none() {
        *cur_col = advance_empty_cursor(*cur_col, rep, limits.max_cols);
        return Ok(());
    }
    let rep_usize = usize::try_from(rep)
        .map_err(|_| SheetError::LimitExceeded("ODS column repeat overflow"))?;
    let end_col = (*cur_col as usize)
        .checked_add(rep_usize)
        .filter(|&e| e <= limits.max_cols)
        .ok_or(SheetError::LimitExceeded(
            "ODS non-empty cell column exceeds max_cols limit",
        ))?;
    if rep_usize > 1 {
        *total_expanded = total_expanded.saturating_add(rep_usize);
        if *total_expanded > limits.max_repeat_cells {
            return Err(SheetError::LimitExceeded(
                "ODS repeated-cell expansion exceeds max_repeat_cells budget",
            ));
        }
    }
    let per_cell = cell_mem_bytes(&val, formula.as_deref());
    let add_bytes = per_cell
        .checked_mul(rep_usize - 1)
        .and_then(|b| b.checked_add(CELL_OVERHEAD_BYTES))
        .ok_or(SheetError::LimitExceeded(
            "ODS cell expansion exceeds memory budget",
        ))?;
    charge_ods_bytes(total_mat_bytes, add_bytes, limits.max_uncompressed_bytes)?;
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

fn decode_ods_cell_value(cb: &OdsCellBuf) -> Result<CellValue, SheetError> {
    let parse_non_empty = |raw: &str, f: fn(&str) -> CellValue| {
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
            if !f.is_finite() {
                return Ok(CellValue::Error(String::from("#NUM!")));
            }
            Ok(CellValue::Float(f))
        }
        "boolean" => Ok(parse_non_empty(&cb.bool_a, |t| {
            CellValue::Bool(t.eq_ignore_ascii_case("true") || t == "1")
        })),
        "date" => Ok(parse_non_empty(&cb.date_a, |t| {
            parse_iso_date_or_datetime(t).unwrap_or_else(|| CellValue::Str(t.to_string()))
        })),
        "time" => Ok(parse_non_empty(&cb.time_a, |t| {
            parse_ods_time_duration_days(t)
                .map_or_else(|| CellValue::Str(t.to_string()), CellValue::Float)
        })),
        "string" => Ok(CellValue::Str(cb.paragraphs.join("\n"))),
        _ if cb.paragraphs.is_empty() => Ok(CellValue::Empty),
        _ => Ok(CellValue::Str(cb.paragraphs.join("\n"))),
    }
}
