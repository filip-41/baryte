//! Surgical OOXML (`.xlsx`/`.xlsm`) and OpenDocument (`.ods`) writeback plus fresh workbook
//! writers.
//!
//! Surgical writeback modifies ONLY touched worksheets / tables, appends new shared strings
//! without re-indexing existing entries, removes/sanitizes stale `xl/calcChain.xml` references,
//! recalculates dirty formula dependents, and copies all untouched ZIP entries byte-for-byte.

#![forbid(unsafe_code)]

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::model::columnar::{ColumnData, ColumnVector, LogicalType, OwnedBatch, TimeUnit};

use super::dates::{
    date32_to_excel_serial, format_date32_iso, format_timestamp_us_iso,
    timestamp_us_to_excel_serial,
};
use super::formula::{normalize_formula, recalculate_workbook};
use super::ods::read_ods_workbook;
use super::xlsx::{
    XlsxDateKind, XlsxStyles, parse_styles_xml, parse_workbook_meta, read_xlsx_workbook,
};
use super::xml::{
    XmlEvent, XmlScanner, find_attr, needs_xml_space_preserve, push_xml_attr_escaped,
    push_xml_text_escaped, unescape_xml_append, xml_local_name,
};
use super::zip::{ZipArchive, ZipWriter};
use super::{
    CellCoord, CellData, CellValue, SheetData, SheetError, SheetFormat, SheetLimits, SheetSchema,
    WorkbookData, detect_format, format_a1, parse_a1,
};

const XML_DECL_STANDALONE: &str = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>"#;
const XML_DECL_PLAIN: &str = r#"<?xml version="1.0" encoding="UTF-8"?>"#;
const ODS_MIMETYPE: &[u8] = b"application/vnd.oasis.opendocument.spreadsheet";

/// Identifies a target worksheet for a [`CellEdit`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SheetTarget {
    /// Zero-based worksheet index.
    Index(usize),
    /// Worksheet name (matched case-insensitively like Excel).
    Name(String),
}

/// Cell-level edit operation for surgical OOXML / ODS writeback.
#[derive(Debug, Clone, PartialEq)]
pub enum CellEdit {
    /// Sets a cell's literal value (clearing any previous formula on that cell).
    SetValue {
        /// Target worksheet.
        sheet: SheetTarget,
        /// Zero-based `(row, col)` cell coordinate.
        coord: CellCoord,
        /// New cell value.
        value: CellValue,
    },
    /// Sets a cell's formula (recalculating its cached value if [`PatchOptions::recalculate`] is
    /// enabled).
    SetFormula {
        /// Target worksheet.
        sheet: SheetTarget,
        /// Zero-based `(row, col)` cell coordinate.
        coord: CellCoord,
        /// Formula text (with or without leading `=`).
        formula: String,
    },
    /// Removes a cell's value and formula.
    ClearCell {
        /// Target worksheet.
        sheet: SheetTarget,
        /// Zero-based `(row, col)` cell coordinate.
        coord: CellCoord,
    },
}

/// Options governing surgical workbook patching.
#[derive(Debug, Clone)]
pub struct PatchOptions {
    /// Recalculate dirty formula cells and their transitive dependents before writing cached
    /// values (default: `true`).
    pub recalculate: bool,
    /// Safety limits enforced while reading the original archive and evaluating formulas.
    pub limits: SheetLimits,
}

impl Default for PatchOptions {
    fn default() -> Self {
        Self {
            recalculate: true,
            limits: SheetLimits::default(),
        }
    }
}

/// Surgically patches an existing `.xlsx`, `.xlsm`, or `.ods` archive in memory, auto-detecting
/// the format.
pub fn patch_workbook(
    src_bytes: &[u8],
    edits: &[CellEdit],
    opts: &PatchOptions,
) -> Result<Vec<u8>, SheetError> {
    match detect_format(src_bytes, &opts.limits)? {
        SheetFormat::Xlsx => patch_xlsx(src_bytes, edits, opts),
        SheetFormat::Ods => patch_ods(src_bytes, edits, opts),
    }
}

fn resolve_sheet_target(wb: &WorkbookData, target: &SheetTarget) -> Result<usize, SheetError> {
    match target {
        SheetTarget::Index(i) => {
            if *i < wb.sheets.len() {
                Ok(*i)
            } else {
                Err(SheetError::SheetNotFound(format!("sheet index {i}")))
            }
        }
        SheetTarget::Name(name) => wb
            .sheets
            .iter()
            .position(|s| s.name.eq_ignore_ascii_case(name))
            .ok_or_else(|| SheetError::SheetNotFound(name.clone())),
    }
}

fn apply_edits_and_recalc(
    wb: &mut WorkbookData,
    edits: &[CellEdit],
    opts: &PatchOptions,
) -> Result<(BTreeMap<usize, BTreeSet<CellCoord>>, bool), SheetError> {
    let mut dirty_seeds: Vec<(usize, CellCoord)> = Vec::new();
    let mut touched: BTreeMap<usize, BTreeSet<CellCoord>> = BTreeMap::new();
    let mut formula_changed = false;

    for edit in edits {
        match edit {
            CellEdit::SetValue {
                sheet,
                coord,
                value,
            } => {
                let si = resolve_sheet_target(wb, sheet)?;
                let sh = &mut wb.sheets[si];
                let prev_style = sh.cells.get(coord).and_then(|c| c.style_id);
                let had_formula = sh.cells.get(coord).is_some_and(|c| c.formula.is_some());
                if had_formula {
                    formula_changed = true;
                }
                if matches!(value, CellValue::Empty) {
                    sh.cells.remove(coord);
                } else {
                    sh.num_rows = sh.num_rows.max(coord.row + 1);
                    sh.num_cols = sh.num_cols.max(coord.col + 1);
                    sh.cells.insert(
                        *coord,
                        CellData {
                            value: value.clone(),
                            formula: None,
                            style_id: prev_style,
                        },
                    );
                }
                dirty_seeds.push((si, *coord));
                touched.entry(si).or_default().insert(*coord);
            }
            CellEdit::SetFormula {
                sheet,
                coord,
                formula,
            } => {
                let si = resolve_sheet_target(wb, sheet)?;
                let sh = &mut wb.sheets[si];
                let prev_style = sh.cells.get(coord).and_then(|c| c.style_id);
                sh.num_rows = sh.num_rows.max(coord.row + 1);
                sh.num_cols = sh.num_cols.max(coord.col + 1);
                sh.cells.insert(
                    *coord,
                    CellData {
                        value: CellValue::Empty,
                        formula: Some(normalize_formula(formula)),
                        style_id: prev_style,
                    },
                );
                formula_changed = true;
                dirty_seeds.push((si, *coord));
                touched.entry(si).or_default().insert(*coord);
            }
            CellEdit::ClearCell { sheet, coord } => {
                let si = resolve_sheet_target(wb, sheet)?;
                let sh = &mut wb.sheets[si];
                if sh.cells.remove(coord).is_some_and(|c| c.formula.is_some()) {
                    formula_changed = true;
                }
                dirty_seeds.push((si, *coord));
                touched.entry(si).or_default().insert(*coord);
            }
        }
    }

    if opts.recalculate && !dirty_seeds.is_empty() {
        let report = recalculate_workbook(wb, Some(&dirty_seeds), &opts.limits)?;
        for (si, coord) in report.updated {
            touched.entry(si).or_default().insert(coord);
        }
    }

    Ok((touched, formula_changed))
}

/// Surgically patches an `.xlsx` or `.xlsm` archive in memory:
/// - patches ONLY touched worksheet XMLs,
/// - appends new strings to `xl/sharedStrings.xml` without re-indexing existing entries,
/// - removes stale `xl/calcChain.xml` (and cleans `[Content_Types].xml` / `workbook.xml.rels`),
/// - updates `<calcPr fullCalcOnLoad="1"/>` when formulas or `calcChain` changed,
/// - copies every untouched ZIP entry (`styles.xml`, drawings, charts, `vbaProject.bin`, etc.)
///   byte-for-byte.
pub fn patch_xlsx(
    src_bytes: &[u8],
    edits: &[CellEdit],
    opts: &PatchOptions,
) -> Result<Vec<u8>, SheetError> {
    let archive = ZipArchive::open(src_bytes, &opts.limits)?;
    let (date_1904, sheet_infos) = parse_workbook_meta(&archive, &opts.limits)?;
    let styles = match archive.read_entry_by_name("xl/styles.xml")? {
        Some(sb) => parse_styles_xml(&sb, opts.limits.max_xml_depth)?,
        None => XlsxStyles::default(),
    };
    let mut wb = read_xlsx_workbook(&archive, None, &opts.limits)?;
    let (touched_by_sheet, formula_changed) = apply_edits_and_recalc(&mut wb, edits, opts)?;

    // Prepare append-only sharedStrings patcher if `xl/sharedStrings.xml` exists in source archive.
    let orig_sst_bytes = archive.read_entry_by_name("xl/sharedStrings.xml")?;
    let mut sst_patcher = match orig_sst_bytes.as_deref() {
        Some(bytes) => Some(SharedStringsPatcher::parse(
            bytes,
            opts.limits.max_xml_depth,
        )?),
        None => None,
    };

    // Determine date / datetime style indices if present in styles.xml.
    let date_style_idx = styles
        .xf_kinds
        .iter()
        .position(|&k| k == XlsxDateKind::Date)
        .map(|i| i as u32);
    let dt_style_idx = styles
        .xf_kinds
        .iter()
        .position(|&k| k == XlsxDateKind::DateTime)
        .map(|i| i as u32)
        .or(date_style_idx);

    // Patch ONLY modified worksheet XMLs.
    let mut patched_entries: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for (&si, coords) in &touched_by_sheet {
        let info = &sheet_infos[si];
        let orig_ws = archive
            .read_entry_by_name(&info.path)?
            .ok_or(SheetError::InvalidFormat("missing worksheet entry"))?;
        let patched_ws = patch_worksheet_xml(
            &orig_ws,
            &wb.sheets[si],
            coords,
            sst_patcher.as_mut(),
            date_1904,
            date_style_idx,
            dt_style_idx,
            opts.limits.max_xml_depth,
        )?;
        patched_entries.insert(info.path.clone(), patched_ws);
    }

    if let Some(ref patcher) = sst_patcher
        && patcher.has_additions()
    {
        patched_entries.insert(String::from("xl/sharedStrings.xml"), patcher.finish());
    }

    // Sanitize/remove stale `xl/calcChain.xml` whenever present and any edit occurred.
    let had_calc_chain = archive.find_entry("xl/calcChain.xml").is_some();
    let drop_calc_chain = had_calc_chain && !edits.is_empty();
    if drop_calc_chain {
        if let Some(ct_bytes) = archive.read_entry_by_name("[Content_Types].xml")? {
            let cleaned = strip_calc_chain_content_type(&ct_bytes, opts.limits.max_xml_depth)?;
            patched_entries.insert(String::from("[Content_Types].xml"), cleaned);
        }
        if let Some(rels_bytes) = archive.read_entry_by_name("xl/_rels/workbook.xml.rels")? {
            let cleaned = strip_calc_chain_rel(&rels_bytes, opts.limits.max_xml_depth)?;
            patched_entries.insert(String::from("xl/_rels/workbook.xml.rels"), cleaned);
        }
    }
    if (drop_calc_chain || formula_changed)
        && let Some(wb_bytes) = archive.read_entry_by_name("xl/workbook.xml")?
    {
        let cleaned = ensure_full_calc_on_load(&wb_bytes, opts.limits.max_xml_depth)?;
        patched_entries.insert(String::from("xl/workbook.xml"), cleaned);
    }

    // Reassemble ZIP archive: patched entries re-deflated, untouched entries copied verbatim!
    let mut writer = ZipWriter::with_capacity(src_bytes.len() + 4096);
    for entry in archive.entries() {
        if drop_calc_chain && entry.name.eq_ignore_ascii_case("xl/calcChain.xml") {
            continue;
        }
        if let Some((_, new_bytes)) = patched_entries
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(&entry.name))
        {
            writer.add_deflated(&entry.name, new_bytes)?;
        } else {
            writer.copy_raw_entry(&archive, entry)?;
        }
    }
    writer.finish()
}

struct SharedStringsPatcher<'a> {
    src: &'a [u8],
    orig_si_count: usize,
    orig_count_attr: usize,
    count_span: Option<(usize, usize)>,
    unique_span: Option<(usize, usize)>,
    sst_self_closing: bool,
    sst_open_end: usize,
    sst_close_start: usize,
    plain_map: BTreeMap<String, usize>,
    new_strings: Vec<String>,
    added_refs: usize,
}

impl<'a> SharedStringsPatcher<'a> {
    fn parse(src: &'a [u8], max_depth: usize) -> Result<Self, SheetError> {
        let mut scanner = XmlScanner::new(src, max_depth)?;
        let mut orig_si_count = 0usize;
        let mut orig_count_attr = 0usize;
        let mut count_span = None;
        let mut unique_span = None;
        let mut sst_self_closing = false;
        let mut sst_open_end = 0usize;
        let mut sst_close_start = src.len();
        let mut plain_map = BTreeMap::new();

        let mut saw_sst = false;
        let mut in_si = false;
        let mut si_depth = 0usize;
        let mut in_t = false;
        let mut t_depth = 0usize;
        let mut is_plain = true;
        let mut t_count = 0usize;
        let mut cur_t = String::new();

        loop {
            match scanner.next_event()? {
                XmlEvent::Eof => break,
                XmlEvent::Start {
                    name,
                    attrs,
                    self_closing,
                    end,
                    ..
                } => {
                    let loc = xml_local_name(name);
                    if !saw_sst && loc == "sst" {
                        saw_sst = true;
                        sst_self_closing = self_closing;
                        sst_open_end = end;
                        for a in &attrs {
                            if a.local_name() == "count" {
                                count_span = Some((a.val_start, a.val_end));
                                if let Ok(v) = a.decode()?.trim().parse::<usize>() {
                                    orig_count_attr = v;
                                }
                            } else if a.local_name() == "uniqueCount" {
                                unique_span = Some((a.val_start, a.val_end));
                            }
                        }
                    } else if !in_si && loc == "si" {
                        if self_closing {
                            let idx = orig_si_count;
                            orig_si_count += 1;
                            plain_map.entry(String::new()).or_insert(idx);
                        } else {
                            in_si = true;
                            si_depth = scanner.depth();
                            is_plain = true;
                            t_count = 0;
                            cur_t.clear();
                        }
                    } else if in_si {
                        if loc == "t" && scanner.depth() + usize::from(self_closing) == si_depth + 1
                        {
                            t_count += 1;
                            if t_count > 1 {
                                is_plain = false;
                            }
                            if !self_closing {
                                in_t = true;
                                t_depth = scanner.depth();
                            }
                        } else {
                            is_plain = false;
                        }
                    }
                }
                XmlEvent::Text { raw, is_cdata, .. } => {
                    if in_si && in_t && is_plain {
                        if is_cdata {
                            cur_t.push_str(raw);
                        } else {
                            unescape_xml_append(raw, &mut cur_t)?;
                        }
                    }
                }
                XmlEvent::End { name, start, .. } => {
                    if in_t && scanner.depth() < t_depth {
                        in_t = false;
                    }
                    if in_si && scanner.depth() < si_depth {
                        in_si = false;
                        let idx = orig_si_count;
                        orig_si_count += 1;
                        if is_plain {
                            plain_map.entry(core::mem::take(&mut cur_t)).or_insert(idx);
                        }
                    } else if saw_sst && xml_local_name(name) == "sst" && scanner.depth() == 0 {
                        sst_close_start = start;
                    }
                }
            }
        }
        if !saw_sst {
            return Err(SheetError::InvalidFormat(
                "sharedStrings.xml missing <sst> root element",
            ));
        }
        Ok(Self {
            src,
            orig_si_count,
            orig_count_attr: orig_count_attr.max(orig_si_count),
            count_span,
            unique_span,
            sst_self_closing,
            sst_open_end,
            sst_close_start,
            plain_map,
            new_strings: Vec::new(),
            added_refs: 0,
        })
    }

    fn intern(&mut self, s: &str) -> usize {
        self.added_refs += 1;
        if let Some(&idx) = self.plain_map.get(s) {
            return idx;
        }
        let idx = self.orig_si_count + self.new_strings.len();
        self.plain_map.insert(s.to_string(), idx);
        self.new_strings.push(s.to_string());
        idx
    }

    fn has_additions(&self) -> bool {
        !self.new_strings.is_empty()
    }

    fn finish(&self) -> Vec<u8> {
        let new_unique = self.orig_si_count + self.new_strings.len();
        let new_count = self.orig_count_attr.saturating_add(self.added_refs);
        let mut splices: Vec<(usize, usize, Vec<u8>)> = Vec::new();
        if let Some((lo, hi)) = self.count_span {
            splices.push((lo, hi, new_count.to_string().into_bytes()));
        }
        if let Some((lo, hi)) = self.unique_span {
            splices.push((lo, hi, new_unique.to_string().into_bytes()));
        }
        let mut appended = Vec::new();
        for s in &self.new_strings {
            append_si_elem(&mut appended, s);
        }
        if self.sst_self_closing {
            // Turn `<sst .../>` into `<sst ...><si>...</si></sst>`
            let slash_pos = self.sst_open_end.saturating_sub(2);
            let mut repl = Vec::with_capacity(appended.len() + 8);
            repl.push(b'>');
            repl.extend_from_slice(&appended);
            repl.extend_from_slice(b"</sst>");
            splices.push((slash_pos, self.sst_open_end, repl));
        } else {
            splices.push((self.sst_close_start, self.sst_close_start, appended));
        }
        apply_byte_splices(self.src, splices)
    }
}

fn append_si_elem(dst: &mut Vec<u8>, s: &str) {
    if needs_xml_space_preserve(s) {
        dst.extend_from_slice(br#"<si><t xml:space="preserve">"#);
    } else {
        dst.extend_from_slice(b"<si><t>");
    }
    push_xml_text_escaped(dst, s);
    dst.extend_from_slice(b"</t></si>");
}

fn apply_byte_splices(src: &[u8], mut splices: Vec<(usize, usize, Vec<u8>)>) -> Vec<u8> {
    splices.sort_by_key(|(lo, hi, _)| (*lo, *hi));
    let mut out = Vec::with_capacity(src.len() + 256);
    let mut cursor = 0usize;
    for (lo, hi, repl) in splices {
        if lo >= cursor && hi <= src.len() {
            out.extend_from_slice(&src[cursor..lo]);
            out.extend_from_slice(&repl);
            cursor = hi;
        }
    }
    out.extend_from_slice(&src[cursor..]);
    out
}

#[allow(clippy::too_many_arguments)]
fn patch_worksheet_xml(
    orig_ws: &[u8],
    sheet: &SheetData,
    touched_coords: &BTreeSet<CellCoord>,
    mut sst: Option<&mut SharedStringsPatcher<'_>>,
    date_1904: bool,
    date_style: Option<u32>,
    dt_style: Option<u32>,
    max_depth: usize,
) -> Result<Vec<u8>, SheetError> {
    // Group touched cells by row.
    let mut edits_by_row: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for &c in touched_coords {
        edits_by_row.entry(c.row).or_default().push(c.col);
    }

    struct ExistingCell {
        col: u32,
        start: usize,
        end: usize,
        orig_style: Option<u32>,
    }
    struct ExistingRow {
        row: u32,
        start: usize,
        open_end: usize,
        close_start: usize,
        end: usize,
        self_closing: bool,
        cells: Vec<ExistingCell>,
    }

    let mut scanner = XmlScanner::new(orig_ws, max_depth)?;
    let mut sd_found = false;
    let mut sd_self_closing = false;
    let mut sd_open_end = 0usize;
    let mut sd_close_start = orig_ws.len();
    let mut sd_depth = 0usize;

    let mut rows: Vec<ExistingRow> = Vec::new();
    let mut cur_row_idx: Option<u32> = None;
    let mut in_row = false;
    let mut row_depth = 0usize;
    let mut next_col = 0u32;

    let mut in_cell = false;
    let mut cell_depth = 0usize;

    loop {
        match scanner.next_event()? {
            XmlEvent::Eof => break,
            XmlEvent::Start {
                name,
                attrs,
                self_closing,
                start,
                end,
            } => {
                let loc = xml_local_name(name);
                if !sd_found {
                    if loc == "sheetData" {
                        sd_found = true;
                        sd_self_closing = self_closing;
                        sd_open_end = end;
                        if !self_closing {
                            sd_depth = scanner.depth();
                        }
                    }
                    continue;
                }
                if sd_self_closing {
                    continue;
                }
                if !in_row {
                    if loc == "row" && scanner.depth() + usize::from(self_closing) == sd_depth + 1 {
                        let r0 = if let Some(ra) = find_attr(&attrs, "r") {
                            ra.decode()?
                                .trim()
                                .parse::<u32>()
                                .map_err(|_| SheetError::InvalidFormat("invalid row r"))?
                                .saturating_sub(1)
                        } else {
                            cur_row_idx.map_or(0, |p| p + 1)
                        };
                        cur_row_idx = Some(r0);
                        next_col = 0;
                        rows.push(ExistingRow {
                            row: r0,
                            start,
                            open_end: end,
                            close_start: start,
                            end,
                            self_closing,
                            cells: Vec::new(),
                        });
                        if !self_closing {
                            in_row = true;
                            row_depth = scanner.depth();
                        }
                    }
                } else if !in_cell
                    && loc == "c"
                    && scanner.depth() + usize::from(self_closing) == row_depth + 1
                {
                    let col = if let Some(ra) = find_attr(&attrs, "r") {
                        let parsed = parse_a1(&ra.decode()?)
                            .ok_or(SheetError::InvalidFormat("invalid cell r"))?;
                        next_col = parsed.col + 1;
                        parsed.col
                    } else {
                        let c = next_col;
                        next_col += 1;
                        c
                    };
                    let orig_style = find_attr(&attrs, "s")
                        .and_then(|a| a.decode().ok())
                        .and_then(|s| s.trim().parse::<u32>().ok());
                    if let Some(last_row) = rows.last_mut() {
                        last_row.cells.push(ExistingCell {
                            col,
                            start,
                            end,
                            orig_style,
                        });
                    }
                    if !self_closing {
                        in_cell = true;
                        cell_depth = scanner.depth();
                    }
                }
            }
            XmlEvent::End {
                name, start, end, ..
            } => {
                if in_cell && scanner.depth() < cell_depth {
                    in_cell = false;
                    if let Some(last_row) = rows.last_mut()
                        && let Some(last_cell) = last_row.cells.last_mut()
                    {
                        last_cell.end = end;
                    }
                } else if in_row && scanner.depth() < row_depth {
                    in_row = false;
                    if let Some(last_row) = rows.last_mut() {
                        last_row.close_start = start;
                        last_row.end = end;
                    }
                } else if sd_found
                    && !sd_self_closing
                    && xml_local_name(name) == "sheetData"
                    && scanner.depth() < sd_depth
                {
                    sd_close_start = start;
                    break;
                }
            }
            XmlEvent::Text { .. } => {}
        }
    }

    if !sd_found {
        return Err(SheetError::InvalidFormat(
            "worksheet XML missing <sheetData>",
        ));
    }

    // Build spliced `<sheetData>` body.
    let mut new_sd_inner = Vec::with_capacity(orig_ws.len());
    let existing_row_nums: BTreeSet<u32> = rows.iter().map(|r| r.row).collect();
    let new_rows: Vec<u32> = edits_by_row
        .keys()
        .copied()
        .filter(|r| !existing_row_nums.contains(r))
        .collect();
    let mut new_row_cursor = 0usize;

    let emit_new_row =
        |dst: &mut Vec<u8>,
         r: u32,
         cols: &[u32],
         sst_opt: &mut Option<&mut SharedStringsPatcher<'_>>| {
            let mut cell_buf = Vec::new();
            for &col in cols {
                let coord = CellCoord { row: r, col };
                if let Some(cd) = sheet.cells.get(&coord) {
                    emit_xlsx_cell_patched(
                        &mut cell_buf,
                        coord,
                        cd,
                        cd.style_id,
                        sst_opt.as_deref_mut(),
                        date_1904,
                        date_style,
                        dt_style,
                    );
                }
            }
            if !cell_buf.is_empty() {
                dst.extend_from_slice(format!(r#"<row r="{}">"#, r + 1).as_bytes());
                dst.extend_from_slice(&cell_buf);
                dst.extend_from_slice(b"</row>");
            }
        };

    for er in &rows {
        while new_row_cursor < new_rows.len() && new_rows[new_row_cursor] < er.row {
            let nr = new_rows[new_row_cursor];
            emit_new_row(&mut new_sd_inner, nr, &edits_by_row[&nr], &mut sst);
            new_row_cursor += 1;
        }
        if let Some(edited_cols) = edits_by_row.get(&er.row) {
            // Patch this row: preserve `<row ...>` open tag and untouched `<c>` bytes!
            if er.self_closing {
                let slash = er.end.saturating_sub(2);
                new_sd_inner.extend_from_slice(&orig_ws[er.start..slash]);
                new_sd_inner.push(b'>');
            } else {
                new_sd_inner.extend_from_slice(&orig_ws[er.start..er.open_end]);
            }
            let edited_set: BTreeSet<u32> = edited_cols.iter().copied().collect();
            let existing_cols: BTreeSet<u32> = er.cells.iter().map(|c| c.col).collect();
            let insert_cols: Vec<u32> = edited_cols
                .iter()
                .copied()
                .filter(|c| !existing_cols.contains(c))
                .collect();
            let mut ins_idx = 0usize;

            for ec in &er.cells {
                while ins_idx < insert_cols.len() && insert_cols[ins_idx] < ec.col {
                    let coord = CellCoord {
                        row: er.row,
                        col: insert_cols[ins_idx],
                    };
                    if let Some(cd) = sheet.cells.get(&coord) {
                        emit_xlsx_cell_patched(
                            &mut new_sd_inner,
                            coord,
                            cd,
                            cd.style_id,
                            sst.as_deref_mut(),
                            date_1904,
                            date_style,
                            dt_style,
                        );
                    }
                    ins_idx += 1;
                }
                if edited_set.contains(&ec.col) {
                    let coord = CellCoord {
                        row: er.row,
                        col: ec.col,
                    };
                    if let Some(cd) = sheet.cells.get(&coord) {
                        emit_xlsx_cell_patched(
                            &mut new_sd_inner,
                            coord,
                            cd,
                            ec.orig_style.or(cd.style_id),
                            sst.as_deref_mut(),
                            date_1904,
                            date_style,
                            dt_style,
                        );
                    }
                    // else: cleared -> omit `<c>`
                } else {
                    new_sd_inner.extend_from_slice(&orig_ws[ec.start..ec.end]);
                }
            }
            while ins_idx < insert_cols.len() {
                let coord = CellCoord {
                    row: er.row,
                    col: insert_cols[ins_idx],
                };
                if let Some(cd) = sheet.cells.get(&coord) {
                    emit_xlsx_cell_patched(
                        &mut new_sd_inner,
                        coord,
                        cd,
                        cd.style_id,
                        sst.as_deref_mut(),
                        date_1904,
                        date_style,
                        dt_style,
                    );
                }
                ins_idx += 1;
            }
            new_sd_inner.extend_from_slice(b"</row>");
        } else {
            // Untouched row: copy verbatim!
            new_sd_inner.extend_from_slice(&orig_ws[er.start..er.end]);
        }
    }
    while new_row_cursor < new_rows.len() {
        let nr = new_rows[new_row_cursor];
        emit_new_row(&mut new_sd_inner, nr, &edits_by_row[&nr], &mut sst);
        new_row_cursor += 1;
    }

    let mut out = Vec::with_capacity(orig_ws.len() + new_sd_inner.len());
    if sd_self_closing {
        let slash = sd_open_end.saturating_sub(2);
        out.extend_from_slice(&orig_ws[..slash]);
        out.push(b'>');
        out.extend_from_slice(&new_sd_inner);
        out.extend_from_slice(b"</sheetData>");
        out.extend_from_slice(&orig_ws[sd_open_end..]);
    } else {
        out.extend_from_slice(&orig_ws[..sd_open_end]);
        out.extend_from_slice(&new_sd_inner);
        out.extend_from_slice(&orig_ws[sd_close_start..]);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn emit_xlsx_cell_patched(
    dst: &mut Vec<u8>,
    coord: CellCoord,
    cd: &CellData,
    style_id: Option<u32>,
    sst: Option<&mut SharedStringsPatcher<'_>>,
    date_1904: bool,
    date_style: Option<u32>,
    dt_style: Option<u32>,
) {
    let a1 = format_a1(coord);
    let eff_style = match cd.value {
        CellValue::Date(_) => date_style.or(style_id),
        CellValue::Timestamp(_) => dt_style.or(style_id),
        _ => style_id,
    };

    if let Some(ref formula) = cd.formula {
        dst.extend_from_slice(format!(r#"<c r="{a1}""#).as_bytes());
        if let Some(s) = eff_style {
            dst.extend_from_slice(format!(r#" s="{s}""#).as_bytes());
        }
        match &cd.value {
            CellValue::Str(_) => dst.extend_from_slice(br#" t="str""#),
            CellValue::Bool(_) => dst.extend_from_slice(br#" t="b""#),
            CellValue::Error(_) => dst.extend_from_slice(br#" t="e""#),
            _ => {}
        }
        dst.extend_from_slice(b"><f>");
        push_xml_text_escaped(dst, formula);
        dst.extend_from_slice(b"</f>");
        match &cd.value {
            CellValue::Empty => {}
            CellValue::Bool(b) => {
                dst.extend_from_slice(if *b { b"<v>1</v>" } else { b"<v>0</v>" });
            }
            CellValue::Int(i) => dst.extend_from_slice(format!("<v>{i}</v>").as_bytes()),
            CellValue::Float(f) => dst.extend_from_slice(format!("<v>{f}</v>").as_bytes()),
            CellValue::Date(d) => {
                let ser = date32_to_excel_serial(*d, date_1904);
                dst.extend_from_slice(format!("<v>{ser}</v>").as_bytes());
            }
            CellValue::Timestamp(us) => {
                let ser = timestamp_us_to_excel_serial(*us, date_1904);
                dst.extend_from_slice(format!("<v>{ser}</v>").as_bytes());
            }
            CellValue::Str(s) | CellValue::Error(s) => {
                dst.extend_from_slice(b"<v>");
                push_xml_text_escaped(dst, s);
                dst.extend_from_slice(b"</v>");
            }
        }
        dst.extend_from_slice(b"</c>");
        return;
    }

    match &cd.value {
        CellValue::Empty => {}
        CellValue::Bool(b) => {
            dst.extend_from_slice(format!(r#"<c r="{a1}""#).as_bytes());
            if let Some(s) = eff_style {
                dst.extend_from_slice(format!(r#" s="{s}""#).as_bytes());
            }
            dst.extend_from_slice(if *b {
                br#" t="b"><v>1</v></c>"#
            } else {
                br#" t="b"><v>0</v></c>"#
            });
        }
        CellValue::Int(i) => {
            dst.extend_from_slice(format!(r#"<c r="{a1}""#).as_bytes());
            if let Some(s) = eff_style {
                dst.extend_from_slice(format!(r#" s="{s}""#).as_bytes());
            }
            dst.extend_from_slice(format!("><v>{i}</v></c>").as_bytes());
        }
        CellValue::Float(f) => {
            dst.extend_from_slice(format!(r#"<c r="{a1}""#).as_bytes());
            if let Some(s) = eff_style {
                dst.extend_from_slice(format!(r#" s="{s}""#).as_bytes());
            }
            dst.extend_from_slice(format!("><v>{f}</v></c>").as_bytes());
        }
        CellValue::Date(d) => {
            let ser = date32_to_excel_serial(*d, date_1904);
            dst.extend_from_slice(format!(r#"<c r="{a1}""#).as_bytes());
            if let Some(s) = eff_style {
                dst.extend_from_slice(format!(r#" s="{s}""#).as_bytes());
            }
            dst.extend_from_slice(format!("><v>{ser}</v></c>").as_bytes());
        }
        CellValue::Timestamp(us) => {
            let ser = timestamp_us_to_excel_serial(*us, date_1904);
            dst.extend_from_slice(format!(r#"<c r="{a1}""#).as_bytes());
            if let Some(s) = eff_style {
                dst.extend_from_slice(format!(r#" s="{s}""#).as_bytes());
            }
            dst.extend_from_slice(format!("><v>{ser}</v></c>").as_bytes());
        }
        CellValue::Error(e) => {
            dst.extend_from_slice(format!(r#"<c r="{a1}""#).as_bytes());
            if let Some(s) = eff_style {
                dst.extend_from_slice(format!(r#" s="{s}""#).as_bytes());
            }
            dst.extend_from_slice(br#" t="e"><v>"#);
            push_xml_text_escaped(dst, e);
            dst.extend_from_slice(b"</v></c>");
        }
        CellValue::Str(s) => {
            dst.extend_from_slice(format!(r#"<c r="{a1}""#).as_bytes());
            if let Some(st) = eff_style {
                dst.extend_from_slice(format!(r#" s="{st}""#).as_bytes());
            }
            if let Some(patcher) = sst {
                let idx = patcher.intern(s);
                dst.extend_from_slice(format!(r#" t="s"><v>{idx}</v></c>"#).as_bytes());
            } else if needs_xml_space_preserve(s) {
                dst.extend_from_slice(br#" t="inlineStr"><is><t xml:space="preserve">"#);
                push_xml_text_escaped(dst, s);
                dst.extend_from_slice(b"</t></is></c>");
            } else {
                dst.extend_from_slice(br#" t="inlineStr"><is><t>"#);
                push_xml_text_escaped(dst, s);
                dst.extend_from_slice(b"</t></is></c>");
            }
        }
    }
}

fn strip_calc_chain_content_type(src: &[u8], max_depth: usize) -> Result<Vec<u8>, SheetError> {
    let mut scanner = XmlScanner::new(src, max_depth)?;
    let mut splices = Vec::new();
    let mut skip_depth: Option<(usize, usize)> = None;
    loop {
        match scanner.next_event()? {
            XmlEvent::Eof => break,
            XmlEvent::Start {
                name,
                attrs,
                self_closing,
                start,
                end,
            } => {
                if xml_local_name(name) == "Override"
                    && find_attr(&attrs, "PartName")
                        .and_then(|a| a.decode().ok())
                        .is_some_and(|p| p.eq_ignore_ascii_case("/xl/calcChain.xml"))
                {
                    if self_closing {
                        splices.push((start, end, Vec::new()));
                    } else {
                        skip_depth = Some((scanner.depth(), start));
                    }
                }
            }
            XmlEvent::End { end, .. } => {
                if let Some((d, st)) = skip_depth
                    && scanner.depth() < d
                {
                    splices.push((st, end, Vec::new()));
                    skip_depth = None;
                }
            }
            XmlEvent::Text { .. } => {}
        }
    }
    Ok(apply_byte_splices(src, splices))
}

fn strip_calc_chain_rel(src: &[u8], max_depth: usize) -> Result<Vec<u8>, SheetError> {
    let mut scanner = XmlScanner::new(src, max_depth)?;
    let mut splices = Vec::new();
    let mut skip_depth: Option<(usize, usize)> = None;
    loop {
        match scanner.next_event()? {
            XmlEvent::Eof => break,
            XmlEvent::Start {
                name,
                attrs,
                self_closing,
                start,
                end,
            } => {
                if xml_local_name(name) == "Relationship" {
                    let is_cc_type = find_attr(&attrs, "Type")
                        .and_then(|a| a.decode().ok())
                        .is_some_and(|t| t.ends_with("/calcChain"));
                    let is_cc_target = find_attr(&attrs, "Target")
                        .and_then(|a| a.decode().ok())
                        .is_some_and(|t| {
                            t.trim_start_matches('/')
                                .eq_ignore_ascii_case("calcChain.xml")
                                || t.trim_start_matches('/')
                                    .eq_ignore_ascii_case("xl/calcChain.xml")
                        });
                    if is_cc_type || is_cc_target {
                        if self_closing {
                            splices.push((start, end, Vec::new()));
                        } else {
                            skip_depth = Some((scanner.depth(), start));
                        }
                    }
                }
            }
            XmlEvent::End { end, .. } => {
                if let Some((d, st)) = skip_depth
                    && scanner.depth() < d
                {
                    splices.push((st, end, Vec::new()));
                    skip_depth = None;
                }
            }
            XmlEvent::Text { .. } => {}
        }
    }
    Ok(apply_byte_splices(src, splices))
}

fn ensure_full_calc_on_load(src: &[u8], max_depth: usize) -> Result<Vec<u8>, SheetError> {
    let mut scanner = XmlScanner::new(src, max_depth)?;
    let mut calc_pr_span: Option<(usize, usize, bool)> = None;
    let mut full_calc_val_span: Option<(usize, usize)> = None;
    let mut wb_close_start = src.len();
    loop {
        match scanner.next_event()? {
            XmlEvent::Eof => break,
            XmlEvent::Start {
                name,
                attrs,
                self_closing,
                start,
                end,
            } => {
                if xml_local_name(name) == "calcPr" {
                    calc_pr_span = Some((start, end, self_closing));
                    if let Some(a) = find_attr(&attrs, "fullCalcOnLoad") {
                        full_calc_val_span = Some((a.val_start, a.val_end));
                    }
                }
            }
            XmlEvent::End { name, start, .. } => {
                if xml_local_name(name) == "workbook" && scanner.depth() == 0 {
                    wb_close_start = start;
                }
            }
            XmlEvent::Text { .. } => {}
        }
    }
    if let Some((lo, hi)) = full_calc_val_span {
        return Ok(apply_byte_splices(src, vec![(lo, hi, b"1".to_vec())]));
    }
    if let Some((_, end, self_closing)) = calc_pr_span {
        let ins_pos = if self_closing {
            end.saturating_sub(2)
        } else {
            end.saturating_sub(1)
        };
        return Ok(apply_byte_splices(
            src,
            vec![(ins_pos, ins_pos, br#" fullCalcOnLoad="1""#.to_vec())],
        ));
    }
    Ok(apply_byte_splices(
        src,
        vec![(
            wb_close_start,
            wb_close_start,
            br#"<calcPr fullCalcOnLoad="1"/>"#.to_vec(),
        )],
    ))
}

/// Surgically patches an existing `.ods` archive in memory, updating ONLY touched `<table:table>`
/// elements inside `content.xml` and copying every untouched ZIP entry byte-for-byte.
pub fn patch_ods(
    src_bytes: &[u8],
    edits: &[CellEdit],
    opts: &PatchOptions,
) -> Result<Vec<u8>, SheetError> {
    let archive = ZipArchive::open(src_bytes, &opts.limits)?;
    let mut wb = read_ods_workbook(&archive, None, &opts.limits)?;
    let (touched_by_sheet, _) = apply_edits_and_recalc(&mut wb, edits, opts)?;

    let orig_content = archive
        .read_entry_by_name("content.xml")?
        .ok_or(SheetError::InvalidFormat("ODS archive missing content.xml"))?;

    // Locate each top-level `<table:table>` span inside `content.xml`.
    let mut scanner = XmlScanner::new(&orig_content, opts.limits.max_xml_depth)?;
    let mut table_spans: Vec<(usize, usize)> = Vec::new();
    let mut table_depth = 0usize;
    let mut cur_start = 0usize;
    loop {
        match scanner.next_event()? {
            XmlEvent::Eof => break,
            XmlEvent::Start {
                name,
                self_closing,
                start,
                end,
                ..
            } => {
                if xml_local_name(name) == "table" && table_depth == 0 {
                    if self_closing {
                        table_spans.push((start, end));
                    } else {
                        table_depth = scanner.depth();
                        cur_start = start;
                    }
                }
            }
            XmlEvent::End { end, .. } => {
                if table_depth > 0 && scanner.depth() < table_depth {
                    table_spans.push((cur_start, end));
                    table_depth = 0;
                }
            }
            XmlEvent::Text { .. } => {}
        }
    }

    let mut splices = Vec::new();
    for &si in touched_by_sheet.keys() {
        let Some(&(lo, hi)) = table_spans.get(si) else {
            return Err(SheetError::SheetNotFound(format!("ODS table index {si}")));
        };
        let mut rendered = Vec::new();
        encode_ods_table(&mut rendered, &wb.sheets[si]);
        splices.push((lo, hi, rendered));
    }
    let patched_content = apply_byte_splices(&orig_content, splices);

    let mut writer = ZipWriter::with_capacity(src_bytes.len() + 2048);
    // Ensure `mimetype` is written first as STORED uncompressed (ODF 1.2 §3.3).
    if let Some(mt) = archive.find_entry("mimetype") {
        writer.copy_raw_entry(&archive, mt)?;
    } else {
        writer.add_stored("mimetype", ODS_MIMETYPE)?;
    }
    for entry in archive.entries() {
        if entry.name == "mimetype" {
            continue;
        }
        if entry.name == "content.xml" {
            writer.add_deflated("content.xml", &patched_content)?;
        } else {
            writer.copy_raw_entry(&archive, entry)?;
        }
    }
    writer.finish()
}

/// Writes a fresh valid minimal `.xlsx` workbook from `wb`.
pub fn write_xlsx_workbook(wb: &WorkbookData) -> Result<Vec<u8>, SheetError> {
    let mut sst_items: Vec<String> = Vec::new();
    let mut sst_index: BTreeMap<String, usize> = BTreeMap::new();
    let mut sst_refs = 0usize;

    let intern_str = |s: &str,
                      items: &mut Vec<String>,
                      idx: &mut BTreeMap<String, usize>,
                      refs: &mut usize|
     -> usize {
        *refs += 1;
        if let Some(&existing) = idx.get(s) {
            return existing;
        }
        let id = items.len();
        items.push(s.to_string());
        idx.insert(s.to_string(), id);
        id
    };

    let sheets_slice: &[SheetData] = &wb.sheets;
    let fallback_sheet;
    let sheets: &[SheetData] = if sheets_slice.is_empty() {
        fallback_sheet = [SheetData {
            name: String::from("Sheet1"),
            cells: BTreeMap::new(),
            num_rows: 0,
            num_cols: 0,
        }];
        &fallback_sheet
    } else {
        sheets_slice
    };

    // Encode each worksheet XML first so sharedStrings table is complete.
    let mut sheet_xmls: Vec<Vec<u8>> = Vec::with_capacity(sheets.len());
    for sh in sheets {
        let mut ws = Vec::with_capacity(512);
        ws.extend_from_slice(XML_DECL_STANDALONE.as_bytes());
        ws.extend_from_slice(
            br#"<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">"#,
        );
        if sh.num_rows > 0 && sh.num_cols > 0 {
            let end_ref = format_a1(CellCoord {
                row: sh.num_rows - 1,
                col: sh.num_cols - 1,
            });
            ws.extend_from_slice(format!(r#"<dimension ref="A1:{end_ref}"/>"#).as_bytes());
        }
        ws.extend_from_slice(b"<sheetData>");

        // Group sparse cells by row (BTreeMap is already ordered by (row, col)!).
        let mut open_row: Option<u32> = None;
        for (&coord, cd) in &sh.cells {
            if matches!(cd.value, CellValue::Empty) && cd.formula.is_none() {
                continue;
            }
            if open_row != Some(coord.row) {
                if open_row.is_some() {
                    ws.extend_from_slice(b"</row>");
                }
                ws.extend_from_slice(format!(r#"<row r="{}">"#, coord.row + 1).as_bytes());
                open_row = Some(coord.row);
            }
            let a1 = format_a1(coord);
            // Style 0 = General, Style 1 = Date (numFmtId 14), Style 2 = DateTime (numFmtId 22).
            let style = match cd.value {
                CellValue::Date(_) => Some(1u32),
                CellValue::Timestamp(_) => Some(2u32),
                _ => None,
            };
            if let Some(ref formula) = cd.formula {
                ws.extend_from_slice(format!(r#"<c r="{a1}""#).as_bytes());
                if let Some(st) = style {
                    ws.extend_from_slice(format!(r#" s="{st}""#).as_bytes());
                }
                match &cd.value {
                    CellValue::Str(_) => ws.extend_from_slice(br#" t="str""#),
                    CellValue::Bool(_) => ws.extend_from_slice(br#" t="b""#),
                    CellValue::Error(_) => ws.extend_from_slice(br#" t="e""#),
                    _ => {}
                }
                ws.extend_from_slice(b"><f>");
                push_xml_text_escaped(&mut ws, formula);
                ws.extend_from_slice(b"</f>");
                write_xlsx_value_tag(&mut ws, &cd.value, wb.date_1904);
                ws.extend_from_slice(b"</c>");
            } else {
                match &cd.value {
                    CellValue::Empty => {}
                    CellValue::Str(s) => {
                        let idx = intern_str(s, &mut sst_items, &mut sst_index, &mut sst_refs);
                        ws.extend_from_slice(
                            format!(r#"<c r="{a1}" t="s"><v>{idx}</v></c>"#).as_bytes(),
                        );
                    }
                    CellValue::Bool(b) => {
                        ws.extend_from_slice(
                            format!(r#"<c r="{a1}" t="b"><v>{}</v></c>"#, u8::from(*b)).as_bytes(),
                        );
                    }
                    CellValue::Int(i) => {
                        ws.extend_from_slice(format!(r#"<c r="{a1}"><v>{i}</v></c>"#).as_bytes());
                    }
                    CellValue::Float(f) => {
                        ws.extend_from_slice(format!(r#"<c r="{a1}"><v>{f}</v></c>"#).as_bytes());
                    }
                    CellValue::Date(d) => {
                        let ser = date32_to_excel_serial(*d, wb.date_1904);
                        ws.extend_from_slice(
                            format!(r#"<c r="{a1}" s="1"><v>{ser}</v></c>"#).as_bytes(),
                        );
                    }
                    CellValue::Timestamp(us) => {
                        let ser = timestamp_us_to_excel_serial(*us, wb.date_1904);
                        ws.extend_from_slice(
                            format!(r#"<c r="{a1}" s="2"><v>{ser}</v></c>"#).as_bytes(),
                        );
                    }
                    CellValue::Error(e) => {
                        ws.extend_from_slice(format!(r#"<c r="{a1}" t="e"><v>"#).as_bytes());
                        push_xml_text_escaped(&mut ws, e);
                        ws.extend_from_slice(b"</v></c>");
                    }
                }
            }
        }
        if open_row.is_some() {
            ws.extend_from_slice(b"</row>");
        }
        ws.extend_from_slice(b"</sheetData></worksheet>");
        sheet_xmls.push(ws);
    }

    // Build `[Content_Types].xml`, `_rels/.rels`, `xl/workbook.xml`, `xl/_rels/workbook.xml.rels`,
    // `xl/styles.xml`, and optional `xl/sharedStrings.xml`.
    let has_sst = !sst_items.is_empty();
    let mut ct = Vec::new();
    ct.extend_from_slice(XML_DECL_STANDALONE.as_bytes());
    ct.extend_from_slice(
        br#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>"#,
    );
    if has_sst {
        ct.extend_from_slice(
            br#"<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>"#,
        );
    }
    for i in 0..sheets.len() {
        ct.extend_from_slice(
            format!(
                r#"<Override PartName="/xl/worksheets/sheet{}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>"#,
                i + 1
            )
            .as_bytes(),
        );
    }
    ct.extend_from_slice(b"</Types>");

    let root_rels = format!(
        r#"{XML_DECL_STANDALONE}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>"#
    );

    let mut wb_xml = Vec::new();
    wb_xml.extend_from_slice(XML_DECL_STANDALONE.as_bytes());
    wb_xml.extend_from_slice(
        br#"<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">"#,
    );
    if wb.date_1904 {
        wb_xml.extend_from_slice(br#"<workbookPr date1904="1"/>"#);
    }
    wb_xml.extend_from_slice(b"<sheets>");
    for (i, sh) in sheets.iter().enumerate() {
        wb_xml.extend_from_slice(br#"<sheet name=""#);
        push_xml_attr_escaped(&mut wb_xml, &sh.name);
        wb_xml.extend_from_slice(
            format!(r#"" sheetId="{}" r:id="rId{}"/>"#, i + 1, i + 1).as_bytes(),
        );
    }
    wb_xml.extend_from_slice(b"</sheets></workbook>");

    let mut wb_rels = Vec::new();
    wb_rels.extend_from_slice(XML_DECL_STANDALONE.as_bytes());
    wb_rels.extend_from_slice(
        br#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">"#,
    );
    for i in 0..sheets.len() {
        wb_rels.extend_from_slice(
            format!(
                r#"<Relationship Id="rId{}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{}.xml"/>"#,
                i + 1,
                i + 1
            )
            .as_bytes(),
        );
    }
    let styles_rid = sheets.len() + 1;
    wb_rels.extend_from_slice(
        format!(
            r#"<Relationship Id="rId{styles_rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>"#
        )
        .as_bytes(),
    );
    if has_sst {
        let sst_rid = styles_rid + 1;
        wb_rels.extend_from_slice(
            format!(
                r#"<Relationship Id="rId{sst_rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>"#
            )
            .as_bytes(),
        );
    }
    wb_rels.extend_from_slice(b"</Relationships>");

    let styles_xml = format!(
        r#"{XML_DECL_STANDALONE}<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><fonts count="1"><font/></fonts><fills count="1"><fill><patternFill patternType="none"/></fill></fills><borders count="1"><border/></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="3"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/><xf numFmtId="14" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/><xf numFmtId="22" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/></cellXfs></styleSheet>"#
    );

    let mut writer = ZipWriter::new();
    writer.add_deflated("[Content_Types].xml", &ct)?;
    writer.add_deflated("_rels/.rels", root_rels.as_bytes())?;
    writer.add_deflated("xl/workbook.xml", &wb_xml)?;
    writer.add_deflated("xl/_rels/workbook.xml.rels", &wb_rels)?;
    writer.add_deflated("xl/styles.xml", styles_xml.as_bytes())?;
    if has_sst {
        let mut sst_xml = Vec::new();
        sst_xml.extend_from_slice(XML_DECL_STANDALONE.as_bytes());
        sst_xml.extend_from_slice(
            format!(
                r#"<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="{sst_refs}" uniqueCount="{}">"#,
                sst_items.len()
            )
            .as_bytes(),
        );
        for s in &sst_items {
            append_si_elem(&mut sst_xml, s);
        }
        sst_xml.extend_from_slice(b"</sst>");
        writer.add_deflated("xl/sharedStrings.xml", &sst_xml)?;
    }
    for (i, ws) in sheet_xmls.iter().enumerate() {
        writer.add_deflated(&format!("xl/worksheets/sheet{}.xml", i + 1), ws)?;
    }
    writer.finish()
}

fn write_xlsx_value_tag(dst: &mut Vec<u8>, v: &CellValue, date_1904: bool) {
    match v {
        CellValue::Empty => {}
        CellValue::Bool(b) => dst.extend_from_slice(if *b { b"<v>1</v>" } else { b"<v>0</v>" }),
        CellValue::Int(i) => dst.extend_from_slice(format!("<v>{i}</v>").as_bytes()),
        CellValue::Float(f) => dst.extend_from_slice(format!("<v>{f}</v>").as_bytes()),
        CellValue::Date(d) => {
            let ser = date32_to_excel_serial(*d, date_1904);
            dst.extend_from_slice(format!("<v>{ser}</v>").as_bytes());
        }
        CellValue::Timestamp(us) => {
            let ser = timestamp_us_to_excel_serial(*us, date_1904);
            dst.extend_from_slice(format!("<v>{ser}</v>").as_bytes());
        }
        CellValue::Str(s) | CellValue::Error(s) => {
            dst.extend_from_slice(b"<v>");
            push_xml_text_escaped(dst, s);
            dst.extend_from_slice(b"</v>");
        }
    }
}

/// Writes a fresh valid minimal `.ods` workbook from `wb`.
pub fn write_ods_workbook(wb: &WorkbookData) -> Result<Vec<u8>, SheetError> {
    let mut content = Vec::with_capacity(1024);
    content.extend_from_slice(XML_DECL_PLAIN.as_bytes());
    content.extend_from_slice(
        br#"<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:of="urn:oasis:names:tc:opendocument:xmlns:of:1.2" office:version="1.2"><office:body><office:spreadsheet>"#,
    );
    if wb.sheets.is_empty() {
        let empty = SheetData {
            name: String::from("Sheet1"),
            cells: BTreeMap::new(),
            num_rows: 0,
            num_cols: 0,
        };
        encode_ods_table(&mut content, &empty);
    } else {
        for sh in &wb.sheets {
            encode_ods_table(&mut content, sh);
        }
    }
    content.extend_from_slice(b"</office:spreadsheet></office:body></office:document-content>");

    let manifest = format!(
        r#"{XML_DECL_PLAIN}<manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0" manifest:version="1.2"><manifest:file-entry manifest:full-path="/" manifest:version="1.2" manifest:media-type="application/vnd.oasis.opendocument.spreadsheet"/><manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/></manifest:manifest>"#
    );

    let mut writer = ZipWriter::new();
    // ODF 1.2 §3.3: `mimetype` MUST be entry 0 and STORED uncompressed.
    writer.add_stored("mimetype", ODS_MIMETYPE)?;
    writer.add_deflated("META-INF/manifest.xml", manifest.as_bytes())?;
    writer.add_deflated("content.xml", &content)?;
    writer.finish()
}

fn encode_ods_table(dst: &mut Vec<u8>, sh: &SheetData) {
    dst.extend_from_slice(br#"<table:table table:name=""#);
    push_xml_attr_escaped(dst, &sh.name);
    dst.extend_from_slice(br#"">"#);

    let mut rows: BTreeMap<u32, Vec<(u32, &CellData)>> = BTreeMap::new();
    for (&coord, cd) in &sh.cells {
        if matches!(cd.value, CellValue::Empty) && cd.formula.is_none() {
            continue;
        }
        rows.entry(coord.row).or_default().push((coord.col, cd));
    }

    let mut prev_row = 0u32;
    for (r, cells) in rows {
        if r > prev_row {
            let gap = r - prev_row;
            if gap == 1 {
                dst.extend_from_slice(b"<table:table-row><table:table-cell/></table:table-row>");
            } else {
                dst.extend_from_slice(
                    format!(
                        r#"<table:table-row table:number-rows-repeated="{gap}"><table:table-cell/></table:table-row>"#
                    )
                    .as_bytes(),
                );
            }
        }
        dst.extend_from_slice(b"<table:table-row>");
        let mut prev_col = 0u32;
        for (c, cd) in cells {
            if c > prev_col {
                let gap = c - prev_col;
                if gap == 1 {
                    dst.extend_from_slice(b"<table:table-cell/>");
                } else {
                    dst.extend_from_slice(
                        format!(r#"<table:table-cell table:number-columns-repeated="{gap}"/>"#)
                            .as_bytes(),
                    );
                }
            }
            encode_ods_cell(dst, cd);
            prev_col = c + 1;
        }
        dst.extend_from_slice(b"</table:table-row>");
        prev_row = r + 1;
    }

    dst.extend_from_slice(b"</table:table>");
}

fn encode_ods_cell(dst: &mut Vec<u8>, cd: &CellData) {
    dst.extend_from_slice(b"<table:table-cell");
    if let Some(ref f) = cd.formula {
        dst.extend_from_slice(br#" table:formula="of:="#);
        push_xml_attr_escaped(dst, f);
        dst.push(b'"');
    }
    match &cd.value {
        CellValue::Empty => {
            dst.extend_from_slice(b"/>");
        }
        CellValue::Bool(b) => {
            let s = if *b { "true" } else { "false" };
            dst.extend_from_slice(
                format!(
                    r#" office:value-type="boolean" office:boolean-value="{s}"><text:p>{}</text:p></table:table-cell>"#,
                    if *b { "TRUE" } else { "FALSE" }
                )
                .as_bytes(),
            );
        }
        CellValue::Int(i) => {
            dst.extend_from_slice(
                format!(
                    r#" office:value-type="float" office:value="{i}"><text:p>{i}</text:p></table:table-cell>"#
                )
                .as_bytes(),
            );
        }
        CellValue::Float(f) => {
            dst.extend_from_slice(
                format!(
                    r#" office:value-type="float" office:value="{f}"><text:p>{f}</text:p></table:table-cell>"#
                )
                .as_bytes(),
            );
        }
        CellValue::Date(d) => {
            let iso = format_date32_iso(*d);
            dst.extend_from_slice(
                format!(
                    r#" office:value-type="date" office:date-value="{iso}"><text:p>{iso}</text:p></table:table-cell>"#
                )
                .as_bytes(),
            );
        }
        CellValue::Timestamp(us) => {
            let iso = format_timestamp_us_iso(*us);
            dst.extend_from_slice(
                format!(
                    r#" office:value-type="date" office:date-value="{iso}"><text:p>{iso}</text:p></table:table-cell>"#
                )
                .as_bytes(),
            );
        }
        CellValue::Str(s) | CellValue::Error(s) => {
            dst.extend_from_slice(br#" office:value-type="string">"#);
            for line in s.split('\n') {
                dst.extend_from_slice(b"<text:p>");
                push_ods_text_line(dst, line);
                dst.extend_from_slice(b"</text:p>");
            }
            dst.extend_from_slice(b"</table:table-cell>");
        }
    }
}

fn push_ods_text_line(dst: &mut Vec<u8>, line: &str) {
    let b = line.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == b'\t' {
            dst.extend_from_slice(b"<text:tab/>");
            i += 1;
            continue;
        }
        if b[i] == b' ' {
            let start = i;
            while i < b.len() && b[i] == b' ' {
                i += 1;
            }
            let mut run = i - start;
            if start > 0 && i < b.len() && b[start - 1] != b'\t' && b[i] != b'\t' {
                dst.push(b' ');
                run -= 1;
            }
            if run == 1 {
                dst.extend_from_slice(b"<text:s/>");
            } else if run > 1 {
                dst.extend_from_slice(format!(r#"<text:s text:c="{run}"/>"#).as_bytes());
            }
            continue;
        }
        let start = i;
        while i < b.len() && b[i] != b'\t' && b[i] != b' ' {
            i += 1;
        }
        push_xml_text_escaped(dst, &line[start..i]);
    }
}

/// Builds a single-sheet [`WorkbookData`] from columnar [`OwnedBatch`]es and a [`SheetSchema`].
#[must_use]
pub fn batches_to_workbook(
    format: SheetFormat,
    sheet_name: &str,
    schema: &SheetSchema,
    batches: &[OwnedBatch],
) -> WorkbookData {
    let mut cells = BTreeMap::new();
    let mut row_cursor = 0u32;
    let ncols = schema.columns.len() as u32;

    if schema.has_header {
        for (ci, col) in schema.columns.iter().enumerate() {
            cells.insert(
                CellCoord {
                    row: 0,
                    col: ci as u32,
                },
                CellData {
                    value: CellValue::Str(col.name.clone()),
                    formula: None,
                    style_id: None,
                },
            );
        }
        row_cursor = 1;
    }

    for batch in batches {
        let len = batch.len();
        for logical_r in 0..len {
            let phys_r = batch
                .sel
                .as_ref()
                .map_or(logical_r, |s| s[logical_r] as usize);
            for (ci, col) in batch.columns.iter().enumerate() {
                let cv = column_cell_at(col, phys_r);
                if !matches!(cv, CellValue::Empty) {
                    cells.insert(
                        CellCoord {
                            row: row_cursor,
                            col: ci as u32,
                        },
                        CellData {
                            value: cv,
                            formula: None,
                            style_id: None,
                        },
                    );
                }
            }
            row_cursor += 1;
        }
    }

    WorkbookData {
        format,
        date_1904: false,
        sheets: vec![SheetData {
            name: sheet_name.to_string(),
            cells,
            num_rows: row_cursor,
            num_cols: ncols,
        }],
    }
}

fn column_cell_at(col: &ColumnVector<'_>, row: usize) -> CellValue {
    if !col.is_valid(row) {
        return CellValue::Empty;
    }
    match &col.data {
        ColumnData::FlatBool(v) => CellValue::Bool(v[row] != 0),
        ColumnData::FlatI32(v) => match col.logical_type {
            LogicalType::Date32 => CellValue::Date(v[row]),
            _ => CellValue::Int(i64::from(v[row])),
        },
        ColumnData::FlatI64(v) => match col.logical_type {
            LogicalType::Timestamp64 { unit, .. } => {
                let us = match unit {
                    TimeUnit::Second => v[row].saturating_mul(1_000_000),
                    TimeUnit::Millisecond => v[row].saturating_mul(1_000),
                    TimeUnit::Microsecond => v[row],
                    TimeUnit::Nanosecond => v[row].div_euclid(1_000),
                };
                CellValue::Timestamp(us)
            }
            _ => CellValue::Int(v[row]),
        },
        ColumnData::FlatU64(v) => {
            if let Ok(i) = i64::try_from(v[row]) {
                CellValue::Int(i)
            } else {
                CellValue::Float(v[row] as f64)
            }
        }
        ColumnData::FlatF64(v) => CellValue::Float(v[row]),
        ColumnData::FlatI128(v) => CellValue::Float(v[row] as f64),
        ColumnData::StringView { views, buffers } => {
            let bytes = views[row].as_bytes(buffers.as_slice());
            CellValue::Str(String::from_utf8_lossy(bytes).into_owned())
        }
        ColumnData::Dictionary { keys, values } => column_cell_at(values, keys.get(row)),
        ColumnData::Constant { value, .. } => match value {
            crate::model::columnar::ScalarValue::Bool(b) => CellValue::Bool(*b),
            crate::model::columnar::ScalarValue::Int32(i) => CellValue::Int(i64::from(*i)),
            crate::model::columnar::ScalarValue::Int64(i) => CellValue::Int(*i),
            crate::model::columnar::ScalarValue::Float64(f) => CellValue::Float(*f),
            crate::model::columnar::ScalarValue::Date32(d) => CellValue::Date(*d),
            crate::model::columnar::ScalarValue::Timestamp64 { ticks, unit, .. } => {
                let us = match unit {
                    TimeUnit::Second => ticks.saturating_mul(1_000_000),
                    TimeUnit::Millisecond => ticks.saturating_mul(1_000),
                    TimeUnit::Microsecond => *ticks,
                    TimeUnit::Nanosecond => ticks.div_euclid(1_000),
                };
                CellValue::Timestamp(us)
            }
            crate::model::columnar::ScalarValue::Utf8(s) => CellValue::Str(s.clone()),
            _ => CellValue::Empty,
        },
        _ => CellValue::Empty,
    }
}

/// Writes tabular Arrow [`OwnedBatch`]es into a fresh `.xlsx` workbook.
pub fn write_xlsx_batches(
    sheet_name: &str,
    schema: &SheetSchema,
    batches: &[OwnedBatch],
) -> Result<Vec<u8>, SheetError> {
    let wb = batches_to_workbook(SheetFormat::Xlsx, sheet_name, schema, batches);
    write_xlsx_workbook(&wb)
}

/// Writes tabular Arrow [`OwnedBatch`]es into a fresh `.ods` workbook.
pub fn write_ods_batches(
    sheet_name: &str,
    schema: &SheetSchema,
    batches: &[OwnedBatch],
) -> Result<Vec<u8>, SheetError> {
    let wb = batches_to_workbook(SheetFormat::Ods, sheet_name, schema, batches);
    write_ods_workbook(&wb)
}
