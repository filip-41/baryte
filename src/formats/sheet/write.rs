//! Surgical OOXML (`.xlsx`/`.xlsm`) and OpenDocument (`.ods`) writeback plus fresh workbook
//! writers.
//!
//! Surgical writeback modifies ONLY touched worksheets / table rows, appends new shared strings
//! without re-indexing existing entries, removes/sanitizes stale `xl/calcChain.xml` references,
//! recalculates dirty formula dependents, and copies all untouched ZIP entries byte-for-byte.

#![forbid(unsafe_code)]

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::model::columnar::{
    ColumnData, ColumnVector, LogicalType, OwnedBatch, ScalarValue, TimeUnit,
};

use super::dates::{
    date32_to_excel_serial, format_date32_iso, format_timestamp_us_iso,
    timestamp_us_to_excel_serial,
};
use super::formula::{excel_to_openformula, normalize_formula, recalculate_workbook};
use super::ods::parse_ods_content_xml;
use super::xlsx::{
    XlsxDateKind, XlsxStyles, parse_shared_strings_bytes, parse_styles_xml,
    parse_workbook_meta_bytes, parse_worksheet_xml,
};
use super::xml::{
    XmlAttr, XmlEvent, XmlScanner, append_xml_text, attr_opt, attr_u32, find_attr,
    needs_xml_space_preserve, push_xml_attr_escaped, push_xml_text_escaped, xml_local_name,
    xml_prefix,
};
use super::zip::{ZipArchive, ZipWriter};
use super::{
    CellCoord, CellData, CellValue, SheetData, SheetError, SheetFormat, SheetLimits, SheetSchema,
    WorkbookData, detect_format, format_a1, parse_a1,
};

const XML_DECL_STANDALONE: &str = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>"#;
const XML_DECL_PLAIN: &str = r#"<?xml version="1.0" encoding="UTF-8"?>"#;
const ODS_MIMETYPE: &[u8] = b"application/vnd.oasis.opendocument.spreadsheet";
const NS_MAIN: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
const NS_REL: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const NS_PKG_REL: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
const NS_CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
const CT_SS: &str = "application/vnd.openxmlformats-officedocument.spreadsheetml";

struct ByteFmt<'a>(&'a mut Vec<u8>);
impl core::fmt::Write for ByteFmt<'_> {
    #[inline]
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        self.0.extend_from_slice(s.as_bytes());
        Ok(())
    }
}

macro_rules! wf {
    ($dst:expr, $($arg:tt)*) => {{
        let _ = write!(ByteFmt($dst), $($arg)*);
    }};
}

trait StringInterner {
    fn intern(&mut self, s: &str) -> usize;
}

#[derive(Default)]
struct FreshSst {
    items: Vec<String>,
    index: BTreeMap<String, usize>,
    refs: usize,
}

impl StringInterner for FreshSst {
    fn intern(&mut self, s: &str) -> usize {
        self.refs += 1;
        if let Some(&id) = self.index.get(s) {
            return id;
        }
        let id = self.items.len();
        self.items.push(s.to_string());
        self.index.insert(s.to_string(), id);
        id
    }
}

#[derive(Clone, Copy)]
struct XlsxCellCtx<'a> {
    p: &'a str,
    date_1904: bool,
    date_style: Option<u32>,
    dt_style: Option<u32>,
}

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
        SheetTarget::Index(i) => (*i < wb.sheets.len())
            .then_some(*i)
            .ok_or_else(|| SheetError::SheetNotFound(format!("sheet index {i}"))),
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
    let mut dirty_seeds = Vec::new();
    let mut touched: BTreeMap<usize, BTreeSet<CellCoord>> = BTreeMap::new();
    let mut formula_changed = false;

    for edit in edits {
        let (sheet, coord) = match edit {
            CellEdit::SetValue { sheet, coord, .. }
            | CellEdit::SetFormula { sheet, coord, .. }
            | CellEdit::ClearCell { sheet, coord } => (sheet, *coord),
        };
        if (coord.row as usize) >= opts.limits.max_rows
            || (coord.col as usize) >= opts.limits.max_cols
        {
            return Err(SheetError::LimitExceeded(
                "edit cell coordinate exceeds worksheet limits",
            ));
        }
        let si = resolve_sheet_target(wb, sheet)?;
        let sh = &mut wb.sheets[si];
        let prev = sh.cells.get(&coord);
        let prev_style = prev.and_then(|c| c.style_id);
        let had_formula = prev.is_some_and(|c| c.formula.is_some());
        let next_cell = match edit {
            CellEdit::SetValue { value, .. } => {
                formula_changed |= had_formula;
                (!matches!(value, CellValue::Empty)).then(|| CellData {
                    value: value.clone(),
                    formula: None,
                    style_id: prev_style,
                })
            }
            CellEdit::SetFormula { formula, .. } => {
                formula_changed = true;
                Some(CellData {
                    value: CellValue::Empty,
                    formula: Some(normalize_formula(formula)),
                    style_id: prev_style,
                })
            }
            CellEdit::ClearCell { .. } => {
                formula_changed |= had_formula;
                None
            }
        };
        if let Some(cd) = next_cell {
            sh.set(coord.row, coord.col, cd);
        } else {
            sh.cells.remove(&coord);
        }
        dirty_seeds.push((si, coord));
        touched.entry(si).or_default().insert(coord);
    }

    if opts.recalculate && !dirty_seeds.is_empty() {
        for (si, coord) in recalculate_workbook(wb, Some(&dirty_seeds), &opts.limits)?.updated {
            touched.entry(si).or_default().insert(coord);
        }
    }
    Ok((touched, formula_changed))
}

/// Surgically patches an `.xlsx` or `.xlsm` archive in memory:
/// - decompresses each needed entry at most once,
/// - patches ONLY touched worksheet XMLs (preserving shared formula groups, namespace prefixes,
///   and unaddressed `<c>`/`<row>` coordinates),
/// - appends new strings to `xl/sharedStrings.xml` without re-indexing existing entries,
/// - removes stale `xl/calcChain.xml` (and cleans `[Content_Types].xml` / `workbook.xml.rels`),
/// - updates `<calcPr fullCalcOnLoad="1"/>` when formulas or `calcChain` changed,
/// - copies every untouched ZIP entry byte-for-byte.
pub fn patch_xlsx(
    src_bytes: &[u8],
    edits: &[CellEdit],
    opts: &PatchOptions,
) -> Result<Vec<u8>, SheetError> {
    let archive = ZipArchive::open(src_bytes, &opts.limits)?;
    let budget = opts.limits.max_uncompressed_bytes;

    let wb_bytes = archive
        .read_entry_by_name_bounded("xl/workbook.xml", budget)?
        .ok_or(SheetError::InvalidFormat("missing xl/workbook.xml"))?;
    let rels_bytes = archive.read_entry_by_name_bounded("xl/_rels/workbook.xml.rels", budget)?;
    let (date_1904, sheet_infos) =
        parse_workbook_meta_bytes(&wb_bytes, rels_bytes.as_deref(), &opts.limits)?;
    let styles = match archive.read_entry_by_name_bounded("xl/styles.xml", budget)? {
        Some(sb) => parse_styles_xml(&sb, opts.limits.max_xml_depth)?,
        None => XlsxStyles::default(),
    };
    let orig_sst_bytes = archive.read_entry_by_name_bounded("xl/sharedStrings.xml", budget)?;
    let sst_vec = match orig_sst_bytes.as_deref() {
        Some(bytes) => parse_shared_strings_bytes(bytes, &opts.limits)?,
        None => Vec::new(),
    };

    let mut raw_sheets = Vec::with_capacity(sheet_infos.len());
    let mut sheets = Vec::with_capacity(sheet_infos.len());
    let mut total_mat_bytes = 0usize;
    for info in &sheet_infos {
        let ws_bytes = archive
            .read_entry_by_name_bounded(&info.path, budget)?
            .ok_or(SheetError::InvalidFormat("missing worksheet entry"))?;
        sheets.push(parse_worksheet_xml(
            &ws_bytes,
            &info.name,
            &sst_vec,
            &styles,
            date_1904,
            &opts.limits,
            &mut total_mat_bytes,
        )?);
        raw_sheets.push(ws_bytes);
    }

    let mut wb = WorkbookData {
        format: SheetFormat::Xlsx,
        date_1904,
        sheets,
    };
    let (touched_by_sheet, formula_changed) = apply_edits_and_recalc(&mut wb, edits, opts)?;
    let mut sst_patcher = orig_sst_bytes
        .as_deref()
        .map(|b| SharedStringsPatcher::parse(b, opts.limits.max_xml_depth))
        .transpose()?;

    let find_style = |kind| {
        styles
            .xf_kinds
            .iter()
            .position(|&k| k == kind)
            .map(|i| i as u32)
    };
    let date_style = find_style(XlsxDateKind::Date);
    let dt_style = find_style(XlsxDateKind::DateTime).or(date_style);

    let mut patched_entries: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for (&si, coords) in &touched_by_sheet {
        let patched_ws = patch_worksheet_xml(
            &raw_sheets[si],
            &wb.sheets[si],
            coords,
            sst_patcher.as_mut(),
            date_1904,
            date_style,
            dt_style,
            opts.limits.max_xml_depth,
        )?;
        patched_entries.insert(sheet_infos[si].path.clone(), patched_ws);
    }
    if let Some(ref patcher) = sst_patcher
        && patcher.has_additions()
    {
        patched_entries.insert(String::from("xl/sharedStrings.xml"), patcher.finish());
    }

    let drop_calc_chain = archive.find_entry("xl/calcChain.xml").is_some() && !edits.is_empty();
    let attr_match = |attrs: &[XmlAttr<'_>], k: &str, f: fn(&str) -> bool| {
        find_attr(attrs, k)
            .and_then(|a| a.decode().ok())
            .is_some_and(|v| f(&v))
    };
    if drop_calc_chain {
        if let Some(ct_bytes) = archive.read_entry_by_name_bounded("[Content_Types].xml", budget)? {
            let cleaned =
                strip_matching_elements(&ct_bytes, opts.limits.max_xml_depth, |loc, a| {
                    loc == "Override"
                        && attr_match(a, "PartName", |p| {
                            p.eq_ignore_ascii_case("/xl/calcChain.xml")
                        })
                })?;
            patched_entries.insert(String::from("[Content_Types].xml"), cleaned);
        }
        if let Some(ref rels) = rels_bytes {
            let cleaned = strip_matching_elements(rels, opts.limits.max_xml_depth, |loc, a| {
                loc == "Relationship"
                    && (attr_match(a, "Type", |t| t.ends_with("/calcChain"))
                        || attr_match(a, "Target", |t| {
                            let t = t.trim_start_matches('/');
                            t.eq_ignore_ascii_case("calcChain.xml")
                                || t.eq_ignore_ascii_case("xl/calcChain.xml")
                        }))
            })?;
            patched_entries.insert(String::from("xl/_rels/workbook.xml.rels"), cleaned);
        }
    }
    if drop_calc_chain || formula_changed {
        patched_entries.insert(
            String::from("xl/workbook.xml"),
            ensure_full_calc_on_load(&wb_bytes, opts.limits.max_xml_depth)?,
        );
    }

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
    sst_prefix: String,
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
        let (mut sst_prefix, mut plain_map, mut cur_t) =
            (String::new(), BTreeMap::new(), String::new());
        let (mut orig_si_count, mut orig_count_attr, mut sst_open_end, mut sst_close_start) =
            (0, 0, 0, src.len());
        let (mut count_span, mut unique_span) = (None, None);
        let (mut saw_sst, mut sst_self_closing, mut is_plain) = (false, false, true);
        let (mut si_depth, mut t_depth, mut t_count) = (0usize, 0usize, 0usize);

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
                        sst_prefix = xml_prefix(name).to_string();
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
                    } else if si_depth == 0 && loc == "si" {
                        if self_closing {
                            plain_map.entry(String::new()).or_insert(orig_si_count);
                            orig_si_count += 1;
                        } else {
                            si_depth = scanner.depth();
                            is_plain = true;
                            t_count = 0;
                            cur_t.clear();
                        }
                    } else if si_depth > 0 {
                        if loc == "t" && scanner.depth() + usize::from(self_closing) == si_depth + 1
                        {
                            t_count += 1;
                            is_plain &= t_count == 1;
                            if !self_closing {
                                t_depth = scanner.depth();
                            }
                        } else {
                            is_plain = false;
                        }
                    }
                }
                XmlEvent::Text { raw, is_cdata, .. } if si_depth > 0 && t_depth > 0 && is_plain => {
                    append_xml_text(raw, is_cdata, &mut cur_t)?;
                }
                XmlEvent::End { name, start, .. } => {
                    if t_depth > 0 && scanner.depth() < t_depth {
                        t_depth = 0;
                    }
                    if si_depth > 0 && scanner.depth() < si_depth {
                        si_depth = 0;
                        if is_plain {
                            plain_map
                                .entry(core::mem::take(&mut cur_t))
                                .or_insert(orig_si_count);
                        }
                        orig_si_count += 1;
                    } else if saw_sst && xml_local_name(name) == "sst" && scanner.depth() == 0 {
                        sst_close_start = start;
                    }
                }
                XmlEvent::Text { .. } => {}
            }
        }
        if !saw_sst {
            return Err(SheetError::InvalidFormat(
                "sharedStrings.xml missing <sst> root element",
            ));
        }
        Ok(Self {
            src,
            sst_prefix,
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

    fn has_additions(&self) -> bool {
        !self.new_strings.is_empty()
    }

    fn finish(&self) -> Vec<u8> {
        let mut splices = Vec::new();
        if let Some((lo, hi)) = self.count_span {
            let n = self.orig_count_attr.saturating_add(self.added_refs);
            splices.push((lo, hi, n.to_string().into_bytes()));
        }
        if let Some((lo, hi)) = self.unique_span {
            let u = self.orig_si_count + self.new_strings.len();
            splices.push((lo, hi, u.to_string().into_bytes()));
        }
        let mut appended = Vec::new();
        for s in &self.new_strings {
            append_si_elem(&mut appended, &self.sst_prefix, s);
        }
        if self.sst_self_closing {
            let mut repl = Vec::with_capacity(appended.len() + self.sst_prefix.len() + 8);
            repl.push(b'>');
            repl.extend_from_slice(&appended);
            wf!(&mut repl, "</{}sst>", self.sst_prefix);
            splices.push((self.sst_open_end.saturating_sub(2), self.sst_open_end, repl));
        } else {
            splices.push((self.sst_close_start, self.sst_close_start, appended));
        }
        apply_byte_splices(self.src, splices)
    }
}

impl StringInterner for SharedStringsPatcher<'_> {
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
}

fn append_si_elem(dst: &mut Vec<u8>, p: &str, s: &str) {
    let sp = if needs_xml_space_preserve(s) {
        r#" xml:space="preserve""#
    } else {
        ""
    };
    wf!(dst, "<{p}si><{p}t{sp}>");
    push_xml_text_escaped(dst, s);
    wf!(dst, "</{p}t></{p}si>");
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

fn copy_tag_with_r(dst: &mut Vec<u8>, raw: &[u8], r_val: &str) {
    let mut pos = 1usize;
    while pos < raw.len() && !raw[pos].is_ascii_whitespace() && raw[pos] != b'>' && raw[pos] != b'/'
    {
        pos += 1;
    }
    dst.extend_from_slice(&raw[..pos]);
    wf!(dst, r#" r="{r_val}""#);
    dst.extend_from_slice(&raw[pos..]);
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
    struct ExistingCell {
        col: u32,
        start: usize,
        end: usize,
        orig_style: Option<u32>,
        has_r: bool,
    }
    struct ExistingRow {
        row: u32,
        tag_name: String,
        has_r: bool,
        start: usize,
        open_end: usize,
        end: usize,
        self_closing: bool,
        cells: Vec<ExistingCell>,
    }

    let mut scanner = XmlScanner::new(orig_ws, max_depth)?;
    let (mut sd_found, mut sd_self_closing) = (false, false);
    let (mut sd_prefix, mut sd_open_end, mut sd_close_start, mut sd_depth) =
        (String::new(), 0, orig_ws.len(), 0usize);
    let mut rows: Vec<ExistingRow> = Vec::new();
    let (mut cur_row_idx, mut row_depth, mut cell_depth, mut f_depth, mut next_col) =
        (None::<u32>, 0usize, 0usize, 0usize, 0u32);
    let mut cur_cell_coord = CellCoord::new(0, 0);
    let (mut shared_masters, mut shared_followers) = (
        BTreeMap::<u32, CellCoord>::new(),
        BTreeMap::<u32, Vec<CellCoord>>::new(),
    );
    let (mut f_is_shared, mut f_si, mut f_has_ref, mut f_has_body) =
        (false, None::<u32>, false, false);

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
                        sd_prefix = xml_prefix(name).to_string();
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
                let d_eff = scanner.depth() + usize::from(self_closing);
                if row_depth == 0 {
                    if loc == "row" && d_eff == sd_depth + 1 {
                        let (r0, has_r) = match find_attr(&attrs, "r") {
                            Some(ra) => (
                                ra.decode()?
                                    .trim()
                                    .parse::<u32>()
                                    .map_err(|_| SheetError::InvalidFormat("invalid row r"))?
                                    .saturating_sub(1),
                                true,
                            ),
                            None => (cur_row_idx.map_or(0, |p| p.saturating_add(1)), false),
                        };
                        cur_row_idx = Some(r0);
                        next_col = 0;
                        rows.push(ExistingRow {
                            row: r0,
                            tag_name: name.to_string(),
                            has_r,
                            start,
                            open_end: end,
                            end,
                            self_closing,
                            cells: Vec::new(),
                        });
                        if !self_closing {
                            row_depth = scanner.depth();
                        }
                    }
                } else if cell_depth == 0 && loc == "c" && d_eff == row_depth + 1 {
                    let (col, has_r) = match find_attr(&attrs, "r") {
                        Some(ra) => {
                            let parsed = parse_a1(&ra.decode()?)
                                .ok_or(SheetError::InvalidFormat("invalid cell r"))?;
                            next_col = parsed.col.saturating_add(1);
                            (parsed.col, true)
                        }
                        None => {
                            let c = next_col;
                            next_col = next_col.saturating_add(1);
                            (c, false)
                        }
                    };
                    cur_cell_coord = CellCoord::new(cur_row_idx.unwrap_or(0), col);
                    if let Some(last_row) = rows.last_mut() {
                        last_row.cells.push(ExistingCell {
                            col,
                            start,
                            end,
                            orig_style: attr_u32(&attrs, "s"),
                            has_r,
                        });
                    }
                    if !self_closing {
                        cell_depth = scanner.depth();
                    }
                } else if cell_depth > 0 && loc == "f" {
                    let is_sh = attr_opt(&attrs, "t")?.as_deref() == Some("shared");
                    let si = attr_u32(&attrs, "si");
                    if self_closing {
                        if is_sh && let Some(si_id) = si {
                            shared_followers
                                .entry(si_id)
                                .or_default()
                                .push(cur_cell_coord);
                        }
                    } else {
                        f_depth = scanner.depth();
                        f_is_shared = is_sh;
                        f_si = si;
                        f_has_ref = find_attr(&attrs, "ref").is_some();
                        f_has_body = false;
                    }
                }
            }
            XmlEvent::Text { raw, .. } if f_depth > 0 && !raw.trim().is_empty() => {
                f_has_body = true;
            }
            XmlEvent::Text { .. } => {}
            XmlEvent::End { name, start, end } => {
                let d = scanner.depth();
                if f_depth > 0 && d < f_depth {
                    f_depth = 0;
                    if f_is_shared && let Some(si_id) = f_si {
                        if f_has_body || f_has_ref {
                            shared_masters.insert(si_id, cur_cell_coord);
                        } else {
                            shared_followers
                                .entry(si_id)
                                .or_default()
                                .push(cur_cell_coord);
                        }
                    }
                } else if cell_depth > 0 && d < cell_depth {
                    cell_depth = 0;
                    if let Some(c) = rows.last_mut().and_then(|r| r.cells.last_mut()) {
                        c.end = end;
                    }
                } else if row_depth > 0 && d < row_depth {
                    row_depth = 0;
                    if let Some(r) = rows.last_mut() {
                        r.end = end;
                    }
                } else if sd_depth > 0 && xml_local_name(name) == "sheetData" && d < sd_depth {
                    sd_close_start = start;
                    break;
                }
            }
        }
    }
    if !sd_found {
        return Err(SheetError::InvalidFormat(
            "worksheet XML missing <sheetData>",
        ));
    }

    // Materialize remaining followers whenever a shared-formula master is touched.
    let mut effective_touched = touched_coords.clone();
    for (&si_id, &master_coord) in &shared_masters {
        if touched_coords.contains(&master_coord)
            && let Some(followers) = shared_followers.get(&si_id)
        {
            effective_touched.extend(followers.iter().copied());
        }
    }

    let mut edits_by_row: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for &c in &effective_touched {
        edits_by_row.entry(c.row).or_default().push(c.col);
    }

    let existing_row_nums: BTreeSet<u32> = rows.iter().map(|r| r.row).collect();
    let new_rows: Vec<u32> = edits_by_row
        .keys()
        .copied()
        .filter(|r| !existing_row_nums.contains(r))
        .collect();
    let (mut new_sd_inner, mut new_row_cursor, mut row_order_changed) =
        (Vec::with_capacity(orig_ws.len()), 0, false);
    let cctx = XlsxCellCtx {
        p: &sd_prefix,
        date_1904,
        date_style,
        dt_style,
    };
    let emit_at = |dst: &mut Vec<u8>,
                   coord: CellCoord,
                   st: Option<u32>,
                   sst_opt: &mut Option<&mut SharedStringsPatcher<'_>>| {
        if let Some(cd) = sheet.cells.get(&coord) {
            let s = sst_opt.as_deref_mut().map(|p| p as &mut dyn StringInterner);
            emit_xlsx_cell(dst, cctx, coord, cd, st.or(cd.style_id), s);
        }
    };
    let emit_new_row = |dst: &mut Vec<u8>,
                        r: u32,
                        cols: &[u32],
                        sst_opt: &mut Option<&mut SharedStringsPatcher<'_>>|
     -> bool {
        let mut buf = Vec::new();
        for &col in cols {
            emit_at(&mut buf, CellCoord::new(r, col), None, sst_opt);
        }
        if buf.is_empty() {
            return false;
        }
        wf!(dst, r#"<{sd_prefix}row r="{}">"#, u64::from(r) + 1);
        dst.extend_from_slice(&buf);
        wf!(dst, "</{sd_prefix}row>");
        true
    };

    for er in &rows {
        while new_row_cursor < new_rows.len() && new_rows[new_row_cursor] < er.row {
            let nr = new_rows[new_row_cursor];
            row_order_changed |= emit_new_row(&mut new_sd_inner, nr, &edits_by_row[&nr], &mut sst);
            new_row_cursor += 1;
        }
        let r_str = (u64::from(er.row) + 1).to_string();
        if let Some(edited_cols) = edits_by_row.get(&er.row) {
            let open = &orig_ws[er.start..if er.self_closing {
                er.end.saturating_sub(2)
            } else {
                er.open_end
            }];
            if !er.has_r && row_order_changed {
                copy_tag_with_r(&mut new_sd_inner, open, &r_str);
            } else {
                new_sd_inner.extend_from_slice(open);
            }
            if er.self_closing {
                new_sd_inner.push(b'>');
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
                    emit_at(
                        &mut new_sd_inner,
                        CellCoord::new(er.row, insert_cols[ins_idx]),
                        None,
                        &mut sst,
                    );
                    ins_idx += 1;
                }
                let coord = CellCoord::new(er.row, ec.col);
                if edited_set.contains(&ec.col) {
                    emit_at(&mut new_sd_inner, coord, ec.orig_style, &mut sst);
                } else if !ec.has_r {
                    copy_tag_with_r(
                        &mut new_sd_inner,
                        &orig_ws[ec.start..ec.end],
                        &format_a1(coord),
                    );
                } else {
                    new_sd_inner.extend_from_slice(&orig_ws[ec.start..ec.end]);
                }
            }
            for &ic in &insert_cols[ins_idx..] {
                emit_at(
                    &mut new_sd_inner,
                    CellCoord::new(er.row, ic),
                    None,
                    &mut sst,
                );
            }
            wf!(&mut new_sd_inner, "</{}>", er.tag_name);
        } else if !er.has_r && row_order_changed {
            copy_tag_with_r(&mut new_sd_inner, &orig_ws[er.start..er.end], &r_str);
        } else {
            new_sd_inner.extend_from_slice(&orig_ws[er.start..er.end]);
        }
    }
    for &nr in &new_rows[new_row_cursor..] {
        let _ = emit_new_row(&mut new_sd_inner, nr, &edits_by_row[&nr], &mut sst);
    }

    let mut out = Vec::with_capacity(orig_ws.len() + new_sd_inner.len());
    if sd_self_closing {
        out.extend_from_slice(&orig_ws[..sd_open_end.saturating_sub(2)]);
        out.push(b'>');
        out.extend_from_slice(&new_sd_inner);
        wf!(&mut out, "</{sd_prefix}sheetData>");
        out.extend_from_slice(&orig_ws[sd_open_end..]);
    } else {
        out.extend_from_slice(&orig_ws[..sd_open_end]);
        out.extend_from_slice(&new_sd_inner);
        out.extend_from_slice(&orig_ws[sd_close_start..]);
    }
    Ok(out)
}

/// Unified OOXML `<c>` serializer shared by both surgical patching and fresh workbook writing.
fn emit_xlsx_cell(
    dst: &mut Vec<u8>,
    ctx: XlsxCellCtx<'_>,
    coord: CellCoord,
    cd: &CellData,
    style_id: Option<u32>,
    intern: Option<&mut dyn StringInterner>,
) {
    if cd.formula.is_none() && matches!(cd.value, CellValue::Empty) {
        return;
    }
    let p = ctx.p;
    let eff_style = match cd.value {
        CellValue::Date(_) => ctx.date_style.or(style_id),
        CellValue::Timestamp(_) => ctx.dt_style.or(style_id),
        _ => style_id,
    };
    wf!(dst, r#"<{p}c r="{}""#, format_a1(coord));
    if let Some(st) = eff_style {
        wf!(dst, r#" s="{st}""#);
    }

    let t_attr = match &cd.value {
        CellValue::Str(_) if cd.formula.is_some() => r#" t="str""#,
        CellValue::Bool(_) => r#" t="b""#,
        CellValue::Error(_) => r#" t="e""#,
        CellValue::Float(f) if !f.is_finite() => r#" t="e""#,
        _ => "",
    };
    if let Some(ref formula) = cd.formula {
        wf!(dst, "{t_attr}><{p}f>");
        push_xml_text_escaped(dst, formula);
        wf!(dst, "</{p}f>");
        emit_xlsx_value_tag(dst, p, &cd.value, ctx.date_1904);
        wf!(dst, "</{p}c>");
    } else if let CellValue::Str(s) = &cd.value {
        if let Some(sst) = intern {
            wf!(dst, r#" t="s"><{p}v>{}</{p}v></{p}c>"#, sst.intern(s));
        } else {
            let sp = if needs_xml_space_preserve(s) {
                r#" xml:space="preserve""#
            } else {
                ""
            };
            wf!(dst, r#" t="inlineStr"><{p}is><{p}t{sp}>"#);
            push_xml_text_escaped(dst, s);
            wf!(dst, "</{p}t></{p}is></{p}c>");
        }
    } else {
        wf!(dst, "{t_attr}>");
        emit_xlsx_value_tag(dst, p, &cd.value, ctx.date_1904);
        wf!(dst, "</{p}c>");
    }
}

fn emit_xlsx_value_tag(dst: &mut Vec<u8>, p: &str, v: &CellValue, date_1904: bool) {
    match v {
        CellValue::Empty => {}
        CellValue::Bool(b) => wf!(dst, "<{p}v>{}</{p}v>", u8::from(*b)),
        CellValue::Int(i) => wf!(dst, "<{p}v>{i}</{p}v>"),
        CellValue::Float(f) if f.is_finite() => wf!(dst, "<{p}v>{f}</{p}v>"),
        CellValue::Float(_) => wf!(dst, "<{p}v>#NUM!</{p}v>"),
        CellValue::Date(d) => wf!(
            dst,
            "<{p}v>{}</{p}v>",
            date32_to_excel_serial(*d, date_1904)
        ),
        CellValue::Timestamp(us) => {
            wf!(
                dst,
                "<{p}v>{}</{p}v>",
                timestamp_us_to_excel_serial(*us, date_1904)
            );
        }
        CellValue::Str(s) | CellValue::Error(s) => {
            wf!(dst, "<{p}v>");
            push_xml_text_escaped(dst, s);
            wf!(dst, "</{p}v>");
        }
    }
}

fn strip_matching_elements(
    src: &[u8],
    max_depth: usize,
    pred: impl Fn(&str, &[XmlAttr<'_>]) -> bool,
) -> Result<Vec<u8>, SheetError> {
    let mut scanner = XmlScanner::new(src, max_depth)?;
    let (mut splices, mut skip_depth) = (Vec::new(), None::<(usize, usize)>);
    loop {
        match scanner.next_event()? {
            XmlEvent::Eof => break,
            XmlEvent::Start {
                name,
                attrs,
                self_closing,
                start,
                end,
            } if skip_depth.is_none() && pred(xml_local_name(name), &attrs) => {
                if self_closing {
                    splices.push((start, end, Vec::new()));
                } else {
                    skip_depth = Some((scanner.depth(), start));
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
            _ => {}
        }
    }
    Ok(apply_byte_splices(src, splices))
}

fn ensure_full_calc_on_load(src: &[u8], max_depth: usize) -> Result<Vec<u8>, SheetError> {
    let mut scanner = XmlScanner::new(src, max_depth)?;
    let (mut calc_pr_span, mut full_calc_val_span) = (None, None);
    let (mut wb_prefix, mut wb_close_start) = (String::new(), src.len());
    loop {
        match scanner.next_event()? {
            XmlEvent::Eof => break,
            XmlEvent::Start {
                name,
                attrs,
                self_closing,
                start,
                end,
            } => match xml_local_name(name) {
                "workbook" => wb_prefix = xml_prefix(name).to_string(),
                "calcPr" => {
                    calc_pr_span = Some((start, end, self_closing));
                    if let Some(a) = find_attr(&attrs, "fullCalcOnLoad") {
                        full_calc_val_span = Some((a.val_start, a.val_end));
                    }
                }
                _ => {}
            },
            XmlEvent::End { name, start, .. }
                if xml_local_name(name) == "workbook" && scanner.depth() == 0 =>
            {
                wb_close_start = start;
            }
            _ => {}
        }
    }
    if let Some((lo, hi)) = full_calc_val_span {
        return Ok(apply_byte_splices(src, vec![(lo, hi, b"1".to_vec())]));
    }
    if let Some((_, end, self_closing)) = calc_pr_span {
        let p = end.saturating_sub(if self_closing { 2 } else { 1 });
        return Ok(apply_byte_splices(
            src,
            vec![(p, p, br#" fullCalcOnLoad="1""#.to_vec())],
        ));
    }
    Ok(apply_byte_splices(
        src,
        vec![(
            wb_close_start,
            wb_close_start,
            format!(r#"<{wb_prefix}calcPr fullCalcOnLoad="1"/>"#).into_bytes(),
        )],
    ))
}

/// Surgically patches an existing `.ods` archive in memory, decompressing `content.xml` once,
/// preserving untouched `<table:table>` elements and untouched rows/columns within touched tables,
/// and copying every untouched ZIP entry byte-for-byte.
pub fn patch_ods(
    src_bytes: &[u8],
    edits: &[CellEdit],
    opts: &PatchOptions,
) -> Result<Vec<u8>, SheetError> {
    let archive = ZipArchive::open(src_bytes, &opts.limits)?;
    let orig_content = archive
        .read_entry_by_name_bounded("content.xml", opts.limits.max_uncompressed_bytes)?
        .ok_or(SheetError::InvalidFormat("ODS archive missing content.xml"))?;

    let mut wb = WorkbookData {
        format: SheetFormat::Ods,
        date_1904: false,
        sheets: parse_ods_content_xml(&orig_content, None, &opts.limits)?,
    };
    let (touched_by_sheet, _) = apply_edits_and_recalc(&mut wb, edits, opts)?;

    let mut scanner = XmlScanner::new(&orig_content, opts.limits.max_xml_depth)?;
    let (mut table_spans, mut table_depth, mut cur_start) = (Vec::new(), 0usize, 0usize);
    loop {
        match scanner.next_event()? {
            XmlEvent::Eof => break,
            XmlEvent::Start {
                name,
                self_closing,
                start,
                end,
                ..
            } if xml_local_name(name) == "table" && table_depth == 0 => {
                if self_closing {
                    table_spans.push((start, end));
                } else {
                    table_depth = scanner.depth();
                    cur_start = start;
                }
            }
            XmlEvent::End { end, .. } if table_depth > 0 && scanner.depth() < table_depth => {
                table_spans.push((cur_start, end));
                table_depth = 0;
            }
            _ => {}
        }
    }

    let mut splices = Vec::new();
    for (&si, coords) in &touched_by_sheet {
        let &(lo, hi) = table_spans
            .get(si)
            .ok_or_else(|| SheetError::SheetNotFound(format!("ODS table index {si}")))?;
        let touched_rows: BTreeSet<u32> = coords.iter().map(|c| c.row).collect();
        splices.push((
            lo,
            hi,
            patch_ods_table_xml(
                &orig_content[lo..hi],
                &wb.sheets[si],
                &touched_rows,
                opts.limits.max_xml_depth,
            )?,
        ));
    }
    let patched_content = apply_byte_splices(&orig_content, splices);

    let mut writer = ZipWriter::with_capacity(src_bytes.len() + 2048);
    if let Some(mt) = archive.find_entry("mimetype") {
        writer.copy_raw_entry(&archive, mt)?;
    } else {
        writer.add_stored("mimetype", ODS_MIMETYPE)?;
    }
    for entry in archive.entries() {
        if entry.name.eq_ignore_ascii_case("mimetype") {
            continue;
        }
        if entry.name.eq_ignore_ascii_case("content.xml") {
            writer.add_deflated(&entry.name, &patched_content)?;
        } else {
            writer.copy_raw_entry(&archive, entry)?;
        }
    }
    writer.finish()
}

fn patch_ods_table_xml(
    table_xml: &[u8],
    sh: &SheetData,
    touched_rows: &BTreeSet<u32>,
    max_depth: usize,
) -> Result<Vec<u8>, SheetError> {
    struct OdsRowSpan {
        r_start: u64,
        rep: u64,
        start: usize,
        end: usize,
        rep_val: Option<(usize, usize)>,
    }

    let mut scanner = XmlScanner::new(table_xml, max_depth)?;
    let (mut row_spans, mut table_tag) = (Vec::<OdsRowSpan>::new(), String::from("table:table"));
    let (mut table_self_closing, mut table_close_start, mut cur_row, mut row_depth) =
        (false, table_xml.len(), 0u64, 0usize);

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
                if scanner.depth() + usize::from(self_closing) == 1 && loc == "table" {
                    table_tag = name.to_string();
                    table_self_closing = self_closing;
                } else if row_depth == 0 && loc == "table-row" {
                    let (rep, rep_val) = match find_attr(&attrs, "number-rows-repeated") {
                        Some(a) => (
                            a.decode()?.trim().parse::<u64>().unwrap_or(1).max(1),
                            Some((a.val_start, a.val_end)),
                        ),
                        None => (1, None),
                    };
                    row_spans.push(OdsRowSpan {
                        r_start: cur_row,
                        rep,
                        start,
                        end,
                        rep_val,
                    });
                    cur_row = cur_row.saturating_add(rep);
                    if !self_closing {
                        row_depth = scanner.depth();
                    }
                }
            }
            XmlEvent::End { name, start, end } => {
                if row_depth > 0 && scanner.depth() < row_depth {
                    row_depth = 0;
                    if let Some(last) = row_spans.last_mut() {
                        last.end = end;
                    }
                } else if scanner.depth() == 0 && xml_local_name(name) == "table" {
                    table_close_start = start;
                }
            }
            XmlEvent::Text { .. } => {}
        }
    }
    if table_self_closing {
        let mut out = Vec::new();
        encode_ods_table(&mut out, sh);
        return Ok(out);
    }

    let mut cells_by_row: BTreeMap<u32, Vec<(u32, &CellData)>> = BTreeMap::new();
    for (&coord, cd) in &sh.cells {
        if !matches!(cd.value, CellValue::Empty) || cd.formula.is_some() {
            cells_by_row
                .entry(coord.row)
                .or_default()
                .push((coord.col, cd));
        }
    }

    let mut out = Vec::with_capacity(table_xml.len() + 256);
    let mut cursor = 0usize;
    let copy_rep = |dst: &mut Vec<u8>, rs: &OdsRowSpan, new_rep: u64| {
        if let Some((vlo, vhi)) = rs.rep_val {
            dst.extend_from_slice(&table_xml[rs.start..vlo]);
            wf!(dst, "{new_rep}");
            dst.extend_from_slice(&table_xml[vhi..rs.end]);
        } else {
            dst.extend_from_slice(&table_xml[rs.start..rs.end]);
        }
    };
    let emit_row = |dst: &mut Vec<u8>, r: u32| {
        encode_ods_row(dst, cells_by_row.get(&r).map(Vec::as_slice));
    };

    let mut emitted_rows = 0u64;
    for rs in &row_spans {
        out.extend_from_slice(&table_xml[cursor..rs.start]);
        let r_end = rs.r_start.saturating_add(rs.rep);
        let mut seg = rs.r_start;
        for &r in touched_rows {
            let hit = u64::from(r);
            if hit >= rs.r_start && hit < r_end {
                if hit > seg {
                    copy_rep(&mut out, rs, hit - seg);
                }
                emit_row(&mut out, r);
                seg = hit + 1;
            }
        }
        if seg == rs.r_start {
            out.extend_from_slice(&table_xml[rs.start..rs.end]);
        } else if seg < r_end {
            copy_rep(&mut out, rs, r_end - seg);
        }
        cursor = rs.end;
        emitted_rows = r_end;
    }
    out.extend_from_slice(&table_xml[cursor..table_close_start]);
    for &r in touched_rows {
        let ru = u64::from(r);
        if ru >= emitted_rows {
            encode_ods_empty_rows(&mut out, ru - emitted_rows);
            emit_row(&mut out, r);
            emitted_rows = ru + 1;
        }
    }
    wf!(&mut out, "</{table_tag}>");
    Ok(out)
}

/// Writes a fresh valid minimal `.xlsx` workbook from `wb`.
pub fn write_xlsx_workbook(wb: &WorkbookData) -> Result<Vec<u8>, SheetError> {
    let mut sst = FreshSst::default();
    let fallback;
    let sheets: &[SheetData] = if wb.sheets.is_empty() {
        fallback = [SheetData::new("Sheet1")];
        &fallback
    } else {
        &wb.sheets
    };
    let cctx = XlsxCellCtx {
        p: "",
        date_1904: wb.date_1904,
        date_style: Some(1),
        dt_style: Some(2),
    };

    let mut sheet_xmls = Vec::with_capacity(sheets.len());
    for sh in sheets {
        let mut ws = Vec::with_capacity(512);
        wf!(
            &mut ws,
            r#"{XML_DECL_STANDALONE}<worksheet xmlns="{NS_MAIN}" xmlns:r="{NS_REL}">"#
        );
        if sh.num_rows > 0 && sh.num_cols > 0 {
            let br = format_a1(CellCoord::new(sh.num_rows - 1, sh.num_cols - 1));
            wf!(&mut ws, r#"<dimension ref="A1:{br}"/>"#);
        }
        ws.extend_from_slice(b"<sheetData>");
        let mut open_row: Option<u32> = None;
        for (&coord, cd) in &sh.cells {
            if matches!(cd.value, CellValue::Empty) && cd.formula.is_none() {
                continue;
            }
            if open_row != Some(coord.row) {
                if open_row.is_some() {
                    ws.extend_from_slice(b"</row>");
                }
                wf!(&mut ws, r#"<row r="{}">"#, u64::from(coord.row) + 1);
                open_row = Some(coord.row);
            }
            emit_xlsx_cell(&mut ws, cctx, coord, cd, None, Some(&mut sst));
        }
        if open_row.is_some() {
            ws.extend_from_slice(b"</row>");
        }
        ws.extend_from_slice(b"</sheetData></worksheet>");
        sheet_xmls.push(ws);
    }

    let has_sst = !sst.items.is_empty();
    let mut ct = Vec::new();
    wf!(
        &mut ct,
        r#"{XML_DECL_STANDALONE}<Types xmlns="{NS_CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="{CT_SS}.sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="{CT_SS}.styles+xml"/>"#
    );
    if has_sst {
        wf!(
            &mut ct,
            r#"<Override PartName="/xl/sharedStrings.xml" ContentType="{CT_SS}.sharedStrings+xml"/>"#
        );
    }
    for i in 1..=sheets.len() {
        wf!(
            &mut ct,
            r#"<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="{CT_SS}.worksheet+xml"/>"#
        );
    }
    ct.extend_from_slice(b"</Types>");

    let root_rels = format!(
        r#"{XML_DECL_STANDALONE}<Relationships xmlns="{NS_PKG_REL}"><Relationship Id="rId1" Type="{NS_REL}/officeDocument" Target="xl/workbook.xml"/></Relationships>"#
    );
    let mut wb_xml = Vec::new();
    let pr = if wb.date_1904 {
        r#"<workbookPr date1904="1"/>"#
    } else {
        ""
    };
    wf!(
        &mut wb_xml,
        r#"{XML_DECL_STANDALONE}<workbook xmlns="{NS_MAIN}" xmlns:r="{NS_REL}">{pr}<sheets>"#
    );
    for (i, sh) in sheets.iter().enumerate() {
        wb_xml.extend_from_slice(br#"<sheet name=""#);
        push_xml_attr_escaped(&mut wb_xml, &sh.name);
        wf!(
            &mut wb_xml,
            r#"" sheetId="{}" r:id="rId{}"/>"#,
            i + 1,
            i + 1
        );
    }
    wb_xml.extend_from_slice(b"</sheets></workbook>");

    let mut wb_rels = Vec::new();
    wf!(
        &mut wb_rels,
        r#"{XML_DECL_STANDALONE}<Relationships xmlns="{NS_PKG_REL}">"#
    );
    for i in 1..=sheets.len() {
        wf!(
            &mut wb_rels,
            r#"<Relationship Id="rId{i}" Type="{NS_REL}/worksheet" Target="worksheets/sheet{i}.xml"/>"#
        );
    }
    let styles_rid = sheets.len() + 1;
    wf!(
        &mut wb_rels,
        r#"<Relationship Id="rId{styles_rid}" Type="{NS_REL}/styles" Target="styles.xml"/>"#
    );
    if has_sst {
        let rid = styles_rid + 1;
        wf!(
            &mut wb_rels,
            r#"<Relationship Id="rId{rid}" Type="{NS_REL}/sharedStrings" Target="sharedStrings.xml"/>"#
        );
    }
    wb_rels.extend_from_slice(b"</Relationships>");

    let styles_xml = format!(
        r#"{XML_DECL_STANDALONE}<styleSheet xmlns="{NS_MAIN}"><fonts count="1"><font/></fonts><fills count="1"><fill><patternFill patternType="none"/></fill></fills><borders count="1"><border/></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="3"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/><xf numFmtId="14" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/><xf numFmtId="22" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/></cellXfs></styleSheet>"#
    );

    let mut writer = ZipWriter::new();
    writer.add_deflated("[Content_Types].xml", &ct)?;
    writer.add_deflated("_rels/.rels", root_rels.as_bytes())?;
    writer.add_deflated("xl/workbook.xml", &wb_xml)?;
    writer.add_deflated("xl/_rels/workbook.xml.rels", &wb_rels)?;
    writer.add_deflated("xl/styles.xml", styles_xml.as_bytes())?;
    if has_sst {
        let mut sst_xml = Vec::new();
        wf!(
            &mut sst_xml,
            r#"{XML_DECL_STANDALONE}<sst xmlns="{NS_MAIN}" count="{}" uniqueCount="{}">"#,
            sst.refs,
            sst.items.len()
        );
        for s in &sst.items {
            append_si_elem(&mut sst_xml, "", s);
        }
        sst_xml.extend_from_slice(b"</sst>");
        writer.add_deflated("xl/sharedStrings.xml", &sst_xml)?;
    }
    for (i, ws) in sheet_xmls.iter().enumerate() {
        writer.add_deflated(&format!("xl/worksheets/sheet{}.xml", i + 1), ws)?;
    }
    writer.finish()
}

/// Writes a fresh valid minimal `.ods` workbook from `wb`.
pub fn write_ods_workbook(wb: &WorkbookData) -> Result<Vec<u8>, SheetError> {
    let mut content = Vec::with_capacity(1024);
    wf!(
        &mut content,
        r#"{XML_DECL_PLAIN}<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:of="urn:oasis:names:tc:opendocument:xmlns:of:1.2" office:version="1.2"><office:body><office:spreadsheet>"#
    );
    if wb.sheets.is_empty() {
        encode_ods_table(&mut content, &SheetData::new("Sheet1"));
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
    writer.add_stored("mimetype", ODS_MIMETYPE)?;
    writer.add_deflated("META-INF/manifest.xml", manifest.as_bytes())?;
    writer.add_deflated("content.xml", &content)?;
    writer.finish()
}

fn encode_ods_empty_rows(dst: &mut Vec<u8>, gap: u64) {
    if gap == 1 {
        dst.extend_from_slice(b"<table:table-row><table:table-cell/></table:table-row>");
    } else if gap > 1 {
        wf!(
            dst,
            r#"<table:table-row table:number-rows-repeated="{gap}"><table:table-cell/></table:table-row>"#
        );
    }
}

fn encode_ods_row(dst: &mut Vec<u8>, cells: Option<&[(u32, &CellData)]>) {
    dst.extend_from_slice(b"<table:table-row>");
    let list = cells.unwrap_or(&[]);
    if list.is_empty() {
        dst.extend_from_slice(b"<table:table-cell/>");
    } else {
        let mut prev_col = 0u32;
        for &(c, cd) in list {
            match c.saturating_sub(prev_col) {
                0 => {}
                1 => dst.extend_from_slice(b"<table:table-cell/>"),
                g => wf!(
                    dst,
                    r#"<table:table-cell table:number-columns-repeated="{g}"/>"#
                ),
            }
            encode_ods_cell(dst, cd);
            prev_col = c.saturating_add(1);
        }
    }
    dst.extend_from_slice(b"</table:table-row>");
}

fn encode_ods_table(dst: &mut Vec<u8>, sh: &SheetData) {
    dst.extend_from_slice(br#"<table:table table:name=""#);
    push_xml_attr_escaped(dst, &sh.name);
    dst.extend_from_slice(br#"">"#);
    let mut rows: BTreeMap<u32, Vec<(u32, &CellData)>> = BTreeMap::new();
    for (&coord, cd) in &sh.cells {
        if !matches!(cd.value, CellValue::Empty) || cd.formula.is_some() {
            rows.entry(coord.row).or_default().push((coord.col, cd));
        }
    }
    let mut prev_row = 0u64;
    for (r, cells) in rows {
        let ru = u64::from(r);
        if ru > prev_row {
            encode_ods_empty_rows(dst, ru - prev_row);
        }
        encode_ods_row(dst, Some(&cells));
        prev_row = ru + 1;
    }
    dst.extend_from_slice(b"</table:table>");
}

fn encode_ods_cell(dst: &mut Vec<u8>, cd: &CellData) {
    dst.extend_from_slice(b"<table:table-cell");
    if let Some(ref f) = cd.formula {
        dst.extend_from_slice(br#" table:formula="of:="#);
        push_xml_attr_escaped(dst, &excel_to_openformula(f));
        dst.push(b'"');
    }
    match &cd.value {
        CellValue::Empty => dst.extend_from_slice(b"/>"),
        CellValue::Bool(b) => {
            let (s, p) = if *b {
                ("true", "TRUE")
            } else {
                ("false", "FALSE")
            };
            wf!(
                dst,
                r#" office:value-type="boolean" office:boolean-value="{s}"><text:p>{p}</text:p></table:table-cell>"#
            );
        }
        CellValue::Int(i) => wf!(
            dst,
            r#" office:value-type="float" office:value="{i}"><text:p>{i}</text:p></table:table-cell>"#
        ),
        CellValue::Float(f) if f.is_finite() => wf!(
            dst,
            r#" office:value-type="float" office:value="{f}"><text:p>{f}</text:p></table:table-cell>"#
        ),
        CellValue::Float(_) => dst.extend_from_slice(
            br#" office:value-type="string"><text:p>#NUM!</text:p></table:table-cell>"#,
        ),
        CellValue::Date(_) | CellValue::Timestamp(_) => {
            let iso = match cd.value {
                CellValue::Date(d) => format_date32_iso(d),
                CellValue::Timestamp(us) => format_timestamp_us_iso(us),
                _ => unreachable!(),
            };
            wf!(
                dst,
                r#" office:value-type="date" office:date-value="{iso}"><text:p>{iso}</text:p></table:table-cell>"#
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
                wf!(dst, r#"<text:s text:c="{run}"/>"#);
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
    if schema.has_header {
        for (ci, col) in schema.columns.iter().enumerate() {
            cells.insert(
                CellCoord::new(0, ci as u32),
                CellData::value(CellValue::Str(col.name.clone())),
            );
        }
        row_cursor = 1;
    }
    for batch in batches {
        for logical_r in 0..batch.len() {
            let phys_r = batch
                .sel
                .as_ref()
                .map_or(logical_r, |s| s[logical_r] as usize);
            for (ci, col) in batch.columns.iter().enumerate() {
                let cv = column_cell_at(col, phys_r);
                if !matches!(cv, CellValue::Empty) {
                    cells.insert(CellCoord::new(row_cursor, ci as u32), CellData::value(cv));
                }
            }
            row_cursor = row_cursor.saturating_add(1);
        }
    }
    WorkbookData {
        format,
        date_1904: false,
        sheets: vec![SheetData {
            name: sheet_name.to_string(),
            cells,
            num_rows: row_cursor,
            num_cols: schema.columns.len() as u32,
        }],
    }
}

fn ticks_to_micros(ticks: i64, unit: TimeUnit) -> i64 {
    match unit {
        TimeUnit::Second => ticks.saturating_mul(1_000_000),
        TimeUnit::Millisecond => ticks.saturating_mul(1_000),
        TimeUnit::Microsecond => ticks,
        TimeUnit::Nanosecond => ticks.div_euclid(1_000),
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
                CellValue::Timestamp(ticks_to_micros(v[row], unit))
            }
            _ => CellValue::Int(v[row]),
        },
        ColumnData::FlatU64(v) => i64::try_from(v[row])
            .map(CellValue::Int)
            .unwrap_or(CellValue::Float(v[row] as f64)),
        ColumnData::FlatF64(v) => CellValue::Float(v[row]),
        ColumnData::FlatI128(v) => CellValue::Float(v[row] as f64),
        ColumnData::StringView { views, buffers } => CellValue::Str(
            String::from_utf8_lossy(views[row].as_bytes(buffers.as_slice())).into_owned(),
        ),
        ColumnData::Dictionary { keys, values } => column_cell_at(values, keys.get(row)),
        ColumnData::Constant { value, .. } => match value {
            ScalarValue::Bool(b) => CellValue::Bool(*b),
            ScalarValue::Int32(i) => CellValue::Int(i64::from(*i)),
            ScalarValue::Int64(i) => CellValue::Int(*i),
            ScalarValue::Float64(f) => CellValue::Float(*f),
            ScalarValue::Date32(d) => CellValue::Date(*d),
            ScalarValue::Timestamp64 { ticks, unit, .. } => {
                CellValue::Timestamp(ticks_to_micros(*ticks, *unit))
            }
            ScalarValue::Utf8(s) => CellValue::Str(s.clone()),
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
    write_xlsx_workbook(&batches_to_workbook(
        SheetFormat::Xlsx,
        sheet_name,
        schema,
        batches,
    ))
}

/// Writes tabular Arrow [`OwnedBatch`]es into a fresh `.ods` workbook.
pub fn write_ods_batches(
    sheet_name: &str,
    schema: &SheetSchema,
    batches: &[OwnedBatch],
) -> Result<Vec<u8>, SheetError> {
    write_ods_workbook(&batches_to_workbook(
        SheetFormat::Ods,
        sheet_name,
        schema,
        batches,
    ))
}
