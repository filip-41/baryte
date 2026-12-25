//! Streaming OpenDocument Spreadsheet (`.ods`) `content.xml` reader with strict repeated-cell
//! expansion budget enforcement.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::io::zip::ZipArchive;

use super::dates::{OdsDuration, parse_iso_date_or_datetime, parse_ods_time_duration_days_checked};
use super::formula::normalize_formula;
use super::xml::{
    XmlAttr, XmlEvent, XmlScanner, append_xml_text, attr_opt, attr_str, attr_u32, find_attr,
    xml_local_name,
};
use super::{
    CellCoord, CellData, CellValue, SheetData, SheetError, SheetFormat, SheetInfo, SheetLimits,
    WorkbookData,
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

/// Lists all `<table:table>` worksheets declared in an ODS archive's `content.xml`.
pub(crate) fn list_ods_sheets(
    archive: &ZipArchive<'_>,
    limits: &SheetLimits,
) -> Result<Vec<SheetInfo>, SheetError> {
    let bytes = read_content_xml(archive, limits)?;
    let (mut sheets, mut table_depth) = (Vec::new(), 0usize);
    XmlScanner::scan(&bytes, limits.max_xml_depth, |ev, depth| {
        match ev {
            XmlEvent::Start {
                name,
                attrs,
                self_closing,
                ..
            } if xml_local_name(name) == "table" && table_depth == 0 => {
                let index = sheets.len();
                let name = attr_opt(&attrs, "name")?
                    .unwrap_or_else(|| alloc::format!("Sheet{}", index + 1));
                sheets.push(SheetInfo {
                    name,
                    path: String::from("content.xml"),
                    index,
                    hidden: false,
                });
                if !self_closing {
                    table_depth = depth;
                }
            }
            XmlEvent::End { .. } if table_depth > 0 && depth < table_depth => table_depth = 0,
            _ => {}
        }
        Ok(())
    })?;
    Ok(sheets)
}

/// Streams `content.xml` from an ODS archive, parsing either all sheets (`None`) or one sheet.
pub(crate) fn read_ods_workbook(
    archive: &ZipArchive<'_>,
    only_sheet_index: Option<usize>,
    limits: &SheetLimits,
) -> Result<WorkbookData, SheetError> {
    let bytes = read_content_xml(archive, limits)?;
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
