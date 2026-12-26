//! Surgical OOXML (`.xlsx`/`.xlsm`) and OpenDocument (`.ods`) writeback plus fresh workbook
//! writers and [`SheetBatchWriter`] (`FormatBatchWriter`).

#![forbid(unsafe_code)]

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::host::ByteWrite;
use crate::io::zip::{ZipArchive, ZipError, ZipStreamWriter, ZipWriter};
use crate::model::columnar::{
    ColumnData, ColumnVector, LogicalType, OwnedBatch, ScalarValue, TimeUnit, VectorBatch,
};
use crate::model::facts::FactMask;
use crate::model::format::FormatId;
use crate::model::write::{
    FormatBatchWriter, JsonSink, WriteError, WriteOptions, WriteReport, format_decimal128,
    write_scalar_json,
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
use super::{
    CellCoord, CellData, CellValue, SheetData, SheetError, SheetFormat, SheetLimits, SheetSchema,
    WorkbookData, detect_format, format_a1, parse_a1,
};

const XML_DECL_STANDALONE: &str = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>"#;
const ODS_MIMETYPE: &[u8] = b"application/vnd.oasis.opendocument.spreadsheet";
const NS_MAIN: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
const NS_REL: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const NS_PKG_REL: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
const CT_SS: &str = "application/vnd.openxmlformats-officedocument.spreadsheetml";
const CT_XLSX_HEAD: &[u8] = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>"#;
const ODS_CONTENT_HEAD: &[u8] = br#"<?xml version="1.0" encoding="UTF-8"?><office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:of="urn:oasis:names:tc:opendocument:xmlns:of:1.2" office:version="1.2"><office:body><office:spreadsheet>"#;
const ROOT_RELS_XML: &[u8] = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>"#;
const STYLES_XML: &[u8] = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?><styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><fonts count="1"><font/></fonts><fills count="1"><fill><patternFill patternType="none"/></fill></fills><borders count="1"><border/></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="3"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/><xf numFmtId="14" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/><xf numFmtId="22" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/></cellXfs></styleSheet>"#;
const ODS_MANIFEST_XML: &[u8] = br#"<?xml version="1.0" encoding="UTF-8"?><manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0" manifest:version="1.2"><manifest:file-entry manifest:full-path="/" manifest:version="1.2" manifest:media-type="application/vnd.oasis.opendocument.spreadsheet"/><manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/></manifest:manifest>"#;

struct ByteFmt<'a>(&'a mut Vec<u8>);
impl core::fmt::Write for ByteFmt<'_> {
    #[inline]
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        self.0.extend_from_slice(s.as_bytes());
        Ok(())
    }
}

macro_rules! wf {
    ($dst:expr, $($arg:tt)*) => {{ let _ = write!(ByteFmt($dst), $($arg)*); }};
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
    /// Sets a cell's formula (recalculating its cached value if [`PatchOptions::recalculate`] is enabled).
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
    /// Recalculate dirty formula cells and their transitive dependents before writing cached values.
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

/// Surgically patches an existing `.xlsx`, `.xlsm`, or `.ods` archive in memory.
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
    let not_found = |req: String| {
        if wb.sheets.is_empty() {
            SheetError::SheetNotFound(format!("{req} (workbook has no sheets)"))
        } else {
            let avail: Vec<&str> = wb.sheets.iter().map(|s| s.name.as_str()).collect();
            SheetError::SheetNotFound(format!("{req} (available: {})", avail.join(", ")))
        }
    };
    match target {
        SheetTarget::Index(i) => (*i < wb.sheets.len())
            .then_some(*i)
            .ok_or_else(|| not_found(format!("sheet index {i}"))),
        SheetTarget::Name(name) => wb
            .sheets
            .iter()
            .position(|s| s.name.eq_ignore_ascii_case(name))
            .ok_or_else(|| not_found(name.clone())),
    }
}

fn apply_edits_and_recalc(
    wb: &mut WorkbookData,
    edits: &[CellEdit],
    opts: &PatchOptions,
) -> Result<(BTreeMap<usize, BTreeSet<CellCoord>>, bool), SheetError> {
    let (mut dirty_seeds, mut touched, mut formula_changed) = (
        Vec::new(),
        BTreeMap::<usize, BTreeSet<CellCoord>>::new(),
        false,
    );

    for edit in edits {
        let (sheet, coord) = match edit {
            CellEdit::SetValue { sheet, coord, .. }
            | CellEdit::SetFormula { sheet, coord, .. }
            | CellEdit::ClearCell { sheet, coord } => (sheet, *coord),
        };
        if (coord.row as usize) >= opts.limits.max_rows
            || (coord.col as usize) >= opts.limits.max_cols
        {
            return Err(SheetError::LimitExceeded("edit coordinate exceeds limits"));
        }
        let si = resolve_sheet_target(wb, sheet)?;
        let sh = &mut wb.sheets[si];
        let (prev_style, had_formula) = sh
            .cells
            .get(&coord)
            .map_or((None, false), |c| (c.style_id, c.formula.is_some()));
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

/// Surgically patches an `.xlsx` or `.xlsm` archive in memory, decompressing each entry at most
/// once, preserving untouched ZIP entries byte-for-byte, and cleaning stale `xl/calcChain.xml`.
pub fn patch_xlsx(
    src_bytes: &[u8],
    edits: &[CellEdit],
    opts: &PatchOptions,
) -> Result<Vec<u8>, SheetError> {
    let archive = ZipArchive::open(src_bytes, opts.limits.zip_limits())?;
    let budget = opts.limits.max_uncompressed_bytes;
    let wb_bytes = archive
        .read_entry_by_name_bounded("xl/workbook.xml", budget)?
        .ok_or(SheetError::InvalidFormat("missing xl/workbook.xml"))?;
    let rels_bytes = archive.read_entry_by_name_bounded("xl/_rels/workbook.xml.rels", budget)?;
    let (date_1904, sheet_infos) =
        parse_workbook_meta_bytes(&wb_bytes, rels_bytes.as_deref(), &opts.limits)?;
    let styles = archive
        .read_entry_by_name_bounded("xl/styles.xml", budget)?
        .map_or_else(
            || Ok(XlsxStyles::default()),
            |sb| parse_styles_xml(&sb, opts.limits.max_xml_depth),
        )?;
    let orig_sst_bytes = archive.read_entry_by_name_bounded("xl/sharedStrings.xml", budget)?;
    let sst_vec = orig_sst_bytes.as_deref().map_or_else(
        || Ok(Vec::new()),
        |b| parse_shared_strings_bytes(b, &opts.limits),
    )?;

    let (mut raw_sheets, mut sheets, mut total_mat_bytes) = (
        Vec::with_capacity(sheet_infos.len()),
        Vec::with_capacity(sheet_infos.len()),
        0usize,
    );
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

    let mut patched_entries = BTreeMap::new();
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
        && !patcher.new_strings.is_empty()
    {
        patched_entries.insert(String::from("xl/sharedStrings.xml"), patcher.finish());
    }

    let drop_cc = archive.find_entry("xl/calcChain.xml").is_some() && !edits.is_empty();
    let has_attr = |attrs: &[XmlAttr<'_>], k: &str, f: fn(&str) -> bool| {
        find_attr(attrs, k)
            .and_then(|a| a.decode().ok())
            .is_some_and(|v| f(&v))
    };
    if drop_cc {
        if let Some(ct_bytes) = archive.read_entry_by_name_bounded("[Content_Types].xml", budget)? {
            let cleaned =
                strip_matching_elements(&ct_bytes, opts.limits.max_xml_depth, |loc, a| {
                    loc == "Override"
                        && has_attr(a, "PartName", |p| {
                            p.eq_ignore_ascii_case("/xl/calcChain.xml")
                        })
                })?;
            patched_entries.insert(String::from("[Content_Types].xml"), cleaned);
        }
        if let Some(ref rels) = rels_bytes {
            let cleaned = strip_matching_elements(rels, opts.limits.max_xml_depth, |loc, a| {
                loc == "Relationship"
                    && (has_attr(a, "Type", |t| t.ends_with("/calcChain"))
                        || has_attr(a, "Target", |t| {
                            let t = t.trim_start_matches('/');
                            t.eq_ignore_ascii_case("calcChain.xml")
                                || t.eq_ignore_ascii_case("xl/calcChain.xml")
                        }))
            })?;
            patched_entries.insert(String::from("xl/_rels/workbook.xml.rels"), cleaned);
        }
    }
    if drop_cc || formula_changed {
        patched_entries.insert(
            String::from("xl/workbook.xml"),
            ensure_full_calc_on_load(&wb_bytes, opts.limits.max_xml_depth)?,
        );
    }

    write_patched_zip(
        &archive,
        src_bytes.len() + 4096,
        &patched_entries,
        drop_cc.then_some("xl/calcChain.xml"),
        false,
    )
}

struct SharedStringsPatcher<'a> {
    src: &'a [u8],
    sst_prefix: String,
    orig_si_count: usize,
    orig_count_attr: usize,
    count_span: Option<(usize, usize)>,
    unique_span: Option<(usize, usize)>,
    insert_span: (usize, usize),
    plain_map: BTreeMap<String, usize>,
    new_strings: Vec<String>,
    added_refs: usize,
}

impl<'a> SharedStringsPatcher<'a> {
    fn parse(src: &'a [u8], max_depth: usize) -> Result<Self, SheetError> {
        let (mut sst_prefix, mut plain_map, mut cur_t) =
            (String::new(), BTreeMap::new(), String::new());
        let (mut orig_si_count, mut orig_count_attr, mut insert_span) =
            (0, 0, (src.len(), src.len()));
        let (mut count_span, mut unique_span, mut saw_sst, mut is_plain) =
            (None, None, false, true);
        let (mut si_d, mut t_d, mut t_count) = (0usize, 0usize, 0usize);

        XmlScanner::scan(src, max_depth, |ev, depth| {
            match ev {
                XmlEvent::Start {
                    name,
                    attrs,
                    self_closing,
                    end,
                    ..
                } => {
                    let loc = xml_local_name(name);
                    if !saw_sst && loc == "sst" {
                        (saw_sst, sst_prefix) = (true, xml_prefix(name).to_string());
                        if self_closing {
                            insert_span = (end.saturating_sub(2), end);
                        }
                        for a in &attrs {
                            match a.local_name() {
                                "count" => {
                                    count_span = Some((a.val_start, a.val_end));
                                    if let Ok(v) = a.decode()?.trim().parse::<usize>() {
                                        orig_count_attr = v;
                                    }
                                }
                                "uniqueCount" => unique_span = Some((a.val_start, a.val_end)),
                                _ => {}
                            }
                        }
                    } else if si_d == 0 && loc == "si" {
                        if self_closing {
                            plain_map.entry(String::new()).or_insert(orig_si_count);
                            orig_si_count += 1;
                        } else {
                            (si_d, is_plain, t_count) = (depth, true, 0);
                            cur_t.clear();
                        }
                    } else if si_d > 0 {
                        if loc == "t" && depth + usize::from(self_closing) == si_d + 1 {
                            t_count += 1;
                            is_plain &= t_count == 1;
                            if !self_closing {
                                t_d = depth;
                            }
                        } else {
                            is_plain = false;
                        }
                    }
                }
                XmlEvent::Text { raw, is_cdata } if si_d > 0 && t_d > 0 && is_plain => {
                    append_xml_text(raw, is_cdata, &mut cur_t)?;
                }
                XmlEvent::End { name, start, .. } => {
                    if t_d > 0 && depth < t_d {
                        t_d = 0;
                    }
                    if si_d > 0 && depth < si_d {
                        si_d = 0;
                        if is_plain {
                            plain_map
                                .entry(core::mem::take(&mut cur_t))
                                .or_insert(orig_si_count);
                        }
                        orig_si_count += 1;
                    } else if saw_sst && xml_local_name(name) == "sst" && depth == 0 {
                        insert_span = (start, start);
                    }
                }
                _ => {}
            }
            Ok(())
        })?;
        if !saw_sst {
            return Err(SheetError::InvalidFormat("sharedStrings.xml missing <sst>"));
        }
        Ok(Self {
            src,
            sst_prefix,
            orig_si_count,
            orig_count_attr: orig_count_attr.max(orig_si_count),
            count_span,
            unique_span,
            insert_span,
            plain_map,
            new_strings: Vec::new(),
            added_refs: 0,
        })
    }

    fn finish(&self) -> Vec<u8> {
        let mut splices = Vec::new();
        if let Some((lo, hi)) = self.count_span {
            splices.push((
                lo,
                hi,
                self.orig_count_attr
                    .saturating_add(self.added_refs)
                    .to_string()
                    .into_bytes(),
            ));
        }
        if let Some((lo, hi)) = self.unique_span {
            splices.push((
                lo,
                hi,
                (self.orig_si_count + self.new_strings.len())
                    .to_string()
                    .into_bytes(),
            ));
        }
        let (lo, hi) = self.insert_span;
        let mut repl = Vec::new();
        if lo < hi {
            repl.push(b'>');
        }
        for s in &self.new_strings {
            append_si_elem(&mut repl, &self.sst_prefix, s);
        }
        if lo < hi {
            wf!(&mut repl, "</{}sst>", self.sst_prefix);
        }
        splices.push((lo, hi, repl));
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
    let (mut out, mut cursor) = (Vec::with_capacity(src.len() + 256), 0usize);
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

fn write_patched_zip(
    archive: &ZipArchive<'_>,
    cap: usize,
    patched: &BTreeMap<String, Vec<u8>>,
    drop_entry: Option<&str>,
    ods_mimetype_first: bool,
) -> Result<Vec<u8>, SheetError> {
    let mut writer = ZipWriter::with_capacity(cap);
    if ods_mimetype_first {
        if let Some(mt) = archive.find_entry("mimetype") {
            writer.copy_raw_entry(archive, mt)?;
        } else {
            writer.add_stored("mimetype", ODS_MIMETYPE)?;
        }
    }
    for entry in archive.entries() {
        if (ods_mimetype_first && entry.name.eq_ignore_ascii_case("mimetype"))
            || drop_entry.is_some_and(|d| entry.name.eq_ignore_ascii_case(d))
        {
            continue;
        }
        if let Some((_, bytes)) = patched
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(&entry.name))
        {
            writer.add_deflated(&entry.name, bytes)?;
        } else {
            writer.copy_raw_entry(archive, entry)?;
        }
    }
    Ok(writer.finish()?)
}

fn copy_tag_with_r(dst: &mut Vec<u8>, raw: &[u8], r_val: &str) {
    let pos = raw[1..]
        .iter()
        .position(|&b| b.is_ascii_whitespace() || b == b'>' || b == b'/')
        .map_or(raw.len(), |i| i + 1);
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
    struct ExCell {
        col: u32,
        start: usize,
        end: usize,
        style: Option<u32>,
        has_r: bool,
    }
    struct ExRow {
        row: u32,
        tag: String,
        has_r: bool,
        start: usize,
        open_end: usize,
        end: usize,
        self_closing: bool,
        cells: Vec<ExCell>,
    }

    let (mut sd_found, mut sd_done, mut sd_sc) = (false, false, false);
    let (mut sd_prefix, mut sd_open_end, mut sd_close_start, mut sd_d) =
        (String::new(), 0, orig_ws.len(), 0usize);
    let mut rows = Vec::<ExRow>::new();
    let (mut cur_row, mut row_d, mut cell_d, mut f_d, mut next_col) = (None::<u32>, 0, 0, 0, 0u32);
    let mut cur_cc = CellCoord::new(0, 0);
    let (mut sh_masters, mut sh_followers) = (
        BTreeMap::<u32, CellCoord>::new(),
        BTreeMap::<u32, Vec<CellCoord>>::new(),
    );
    let (mut f_sh, mut f_si, mut f_ref, mut f_body) = (false, None::<u32>, false, false);

    XmlScanner::scan(orig_ws, max_depth, |ev, depth| {
        if sd_done {
            return Ok(());
        }
        match ev {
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
                        (sd_found, sd_prefix, sd_sc, sd_open_end) =
                            (true, xml_prefix(name).to_string(), self_closing, end);
                        if self_closing {
                            sd_done = true;
                        } else {
                            sd_d = depth;
                        }
                    }
                    return Ok(());
                }
                let d_eff = depth + usize::from(self_closing);
                if row_d == 0 && loc == "row" && d_eff == sd_d + 1 {
                    let (r0, has_r) = match attr_opt(&attrs, "r")? {
                        Some(s) => (
                            s.trim()
                                .parse::<u32>()
                                .map_err(|_| SheetError::InvalidFormat("invalid row r"))?
                                .saturating_sub(1),
                            true,
                        ),
                        None => (cur_row.map_or(0, |p| p.saturating_add(1)), false),
                    };
                    (cur_row, next_col) = (Some(r0), 0);
                    rows.push(ExRow {
                        row: r0,
                        tag: name.to_string(),
                        has_r,
                        start,
                        open_end: end,
                        end,
                        self_closing,
                        cells: Vec::new(),
                    });
                    if !self_closing {
                        row_d = depth;
                    }
                } else if row_d > 0 && cell_d == 0 && loc == "c" && d_eff == row_d + 1 {
                    let (col, has_r) = match attr_opt(&attrs, "r")? {
                        Some(s) => {
                            let p =
                                parse_a1(&s).ok_or(SheetError::InvalidFormat("invalid cell r"))?;
                            next_col = p.col.saturating_add(1);
                            (p.col, true)
                        }
                        None => {
                            let c = next_col;
                            next_col = next_col.saturating_add(1);
                            (c, false)
                        }
                    };
                    cur_cc = CellCoord::new(cur_row.unwrap_or(0), col);
                    if let Some(lr) = rows.last_mut() {
                        lr.cells.push(ExCell {
                            col,
                            start,
                            end,
                            style: attr_u32(&attrs, "s"),
                            has_r,
                        });
                    }
                    if !self_closing {
                        cell_d = depth;
                    }
                } else if cell_d > 0 && loc == "f" {
                    let (is_sh, si) = (
                        attr_opt(&attrs, "t")?.as_deref() == Some("shared"),
                        attr_u32(&attrs, "si"),
                    );
                    if self_closing {
                        if is_sh && let Some(id) = si {
                            sh_followers.entry(id).or_default().push(cur_cc);
                        }
                    } else {
                        (f_d, f_sh, f_si, f_ref, f_body) =
                            (depth, is_sh, si, find_attr(&attrs, "ref").is_some(), false);
                    }
                }
            }
            XmlEvent::Text { raw, .. } if f_d > 0 && !raw.trim().is_empty() => f_body = true,
            XmlEvent::End { name, start, end } => {
                if f_d > 0 && depth < f_d {
                    f_d = 0;
                    if f_sh && let Some(id) = f_si {
                        if f_body || f_ref {
                            sh_masters.insert(id, cur_cc);
                        } else {
                            sh_followers.entry(id).or_default().push(cur_cc);
                        }
                    }
                } else if cell_d > 0 && depth < cell_d {
                    cell_d = 0;
                    if let Some(c) = rows.last_mut().and_then(|r| r.cells.last_mut()) {
                        c.end = end;
                    }
                } else if row_d > 0 && depth < row_d {
                    row_d = 0;
                    if let Some(r) = rows.last_mut() {
                        r.end = end;
                    }
                } else if sd_d > 0 && xml_local_name(name) == "sheetData" && depth < sd_d {
                    (sd_close_start, sd_done) = (start, true);
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    if !sd_found {
        return Err(SheetError::InvalidFormat(
            "worksheet XML missing <sheetData>",
        ));
    }

    let mut eff = touched_coords.clone();
    for (&id, &mc) in &sh_masters {
        if touched_coords.contains(&mc)
            && let Some(fl) = sh_followers.get(&id)
        {
            eff.extend(fl.iter().copied());
        }
    }
    let mut by_row: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for &c in &eff {
        by_row.entry(c.row).or_default().push(c.col);
    }
    let ex_rows: BTreeSet<u32> = rows.iter().map(|r| r.row).collect();
    let new_rows: Vec<u32> = by_row
        .keys()
        .copied()
        .filter(|r| !ex_rows.contains(r))
        .collect();
    let (mut inner, mut nri, mut order_chg) = (Vec::with_capacity(orig_ws.len()), 0, false);
    let cctx = XlsxCellCtx {
        p: &sd_prefix,
        date_1904,
        date_style,
        dt_style,
    };
    let emit_cell = |dst: &mut Vec<u8>,
                     cc: CellCoord,
                     st: Option<u32>,
                     sp: &mut Option<&mut SharedStringsPatcher<'_>>| {
        if let Some(cd) = sheet.cells.get(&cc) {
            emit_xlsx_cell(
                dst,
                cctx,
                cc,
                cd,
                st.or(cd.style_id),
                sp.as_deref_mut().map(|p| p as _),
            );
        }
    };
    let emit_new_row = |dst: &mut Vec<u8>,
                        r: u32,
                        cols: &[u32],
                        sp: &mut Option<&mut SharedStringsPatcher<'_>>| {
        let mut buf = Vec::new();
        for &c in cols {
            emit_cell(&mut buf, CellCoord::new(r, c), None, sp);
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
        while nri < new_rows.len() && new_rows[nri] < er.row {
            order_chg |= emit_new_row(&mut inner, new_rows[nri], &by_row[&new_rows[nri]], &mut sst);
            nri += 1;
        }
        let r_str = (u64::from(er.row) + 1).to_string();
        if let Some(ed_cols) = by_row.get(&er.row) {
            let open = &orig_ws[er.start..if er.self_closing {
                er.end.saturating_sub(2)
            } else {
                er.open_end
            }];
            if !er.has_r && order_chg {
                copy_tag_with_r(&mut inner, open, &r_str);
            } else {
                inner.extend_from_slice(open);
            }
            if er.self_closing {
                inner.push(b'>');
            }
            let ex_cols: BTreeSet<u32> = er.cells.iter().map(|c| c.col).collect();
            let ins: Vec<u32> = ed_cols
                .iter()
                .copied()
                .filter(|c| !ex_cols.contains(c))
                .collect();
            let mut ii = 0usize;
            for ec in &er.cells {
                while ii < ins.len() && ins[ii] < ec.col {
                    emit_cell(&mut inner, CellCoord::new(er.row, ins[ii]), None, &mut sst);
                    ii += 1;
                }
                let cc = CellCoord::new(er.row, ec.col);
                if ed_cols.binary_search(&ec.col).is_ok() {
                    emit_cell(&mut inner, cc, ec.style, &mut sst);
                } else if !ec.has_r {
                    copy_tag_with_r(&mut inner, &orig_ws[ec.start..ec.end], &format_a1(cc));
                } else {
                    inner.extend_from_slice(&orig_ws[ec.start..ec.end]);
                }
            }
            for &ic in &ins[ii..] {
                emit_cell(&mut inner, CellCoord::new(er.row, ic), None, &mut sst);
            }
            wf!(&mut inner, "</{}>", er.tag);
        } else if !er.has_r && order_chg {
            copy_tag_with_r(&mut inner, &orig_ws[er.start..er.end], &r_str);
        } else {
            inner.extend_from_slice(&orig_ws[er.start..er.end]);
        }
    }
    for &nr in &new_rows[nri..] {
        let _ = emit_new_row(&mut inner, nr, &by_row[&nr], &mut sst);
    }

    let (lo, hi) = if sd_sc {
        let mut repl = Vec::with_capacity(inner.len() + sd_prefix.len() + 14);
        repl.push(b'>');
        repl.extend_from_slice(&inner);
        wf!(&mut repl, "</{sd_prefix}sheetData>");
        inner = repl;
        (sd_open_end.saturating_sub(2), sd_open_end)
    } else {
        (sd_open_end, sd_close_start)
    };
    Ok(apply_byte_splices(orig_ws, vec![(lo, hi, inner)]))
}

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
    if cd.formula.is_none()
        && let CellValue::Str(s) = &cd.value
    {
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
        return;
    }
    let t_attr = match &cd.value {
        CellValue::Str(_) => r#" t="str""#,
        CellValue::Bool(_) => r#" t="b""#,
        CellValue::Error(_) => r#" t="e""#,
        CellValue::Float(f) if !f.is_finite() => r#" t="e""#,
        _ => "",
    };
    wf!(dst, "{t_attr}>");
    if let Some(ref formula) = cd.formula {
        wf!(dst, "<{p}f>");
        push_xml_text_escaped(dst, formula);
        wf!(dst, "</{p}f>");
    }
    match &cd.value {
        CellValue::Empty => {}
        CellValue::Bool(b) => wf!(dst, "<{p}v>{}</{p}v>", u8::from(*b)),
        CellValue::Int(i) => wf!(dst, "<{p}v>{i}</{p}v>"),
        CellValue::Float(f) if f.is_finite() => wf!(dst, "<{p}v>{f}</{p}v>"),
        CellValue::Float(_) => wf!(dst, "<{p}v>#NUM!</{p}v>"),
        CellValue::Date(d) => wf!(
            dst,
            "<{p}v>{}</{p}v>",
            date32_to_excel_serial(*d, ctx.date_1904)
        ),
        CellValue::Timestamp(us) => {
            wf!(
                dst,
                "<{p}v>{}</{p}v>",
                timestamp_us_to_excel_serial(*us, ctx.date_1904)
            );
        }
        CellValue::Str(s) | CellValue::Error(s) => {
            wf!(dst, "<{p}v>");
            push_xml_text_escaped(dst, s);
            wf!(dst, "</{p}v>");
        }
    }
    wf!(dst, "</{p}c>");
}

fn strip_matching_elements(
    src: &[u8],
    max_depth: usize,
    pred: impl Fn(&str, &[XmlAttr<'_>]) -> bool,
) -> Result<Vec<u8>, SheetError> {
    let (mut splices, mut skip) = (Vec::new(), None::<(usize, usize)>);
    XmlScanner::scan(src, max_depth, |ev, depth| {
        match ev {
            XmlEvent::Start {
                name,
                attrs,
                self_closing,
                start,
                end,
            } if skip.is_none() && pred(xml_local_name(name), &attrs) => {
                if self_closing {
                    splices.push((start, end, Vec::new()));
                } else {
                    skip = Some((depth, start));
                }
            }
            XmlEvent::End { end, .. } => {
                if let Some((d, st)) = skip
                    && depth < d
                {
                    splices.push((st, end, Vec::new()));
                    skip = None;
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    Ok(apply_byte_splices(src, splices))
}

fn ensure_full_calc_on_load(src: &[u8], max_depth: usize) -> Result<Vec<u8>, SheetError> {
    let (mut calc_pr, mut full_calc) = (None, None);
    let (mut wb_prefix, mut wb_close) = (String::new(), src.len());
    XmlScanner::scan(src, max_depth, |ev, depth| {
        match ev {
            XmlEvent::Start {
                name,
                attrs,
                self_closing,
                start,
                end,
            } => match xml_local_name(name) {
                "workbook" => wb_prefix = xml_prefix(name).to_string(),
                "calcPr" => {
                    calc_pr = Some((start, end, self_closing));
                    if let Some(a) = find_attr(&attrs, "fullCalcOnLoad") {
                        full_calc = Some((a.val_start, a.val_end));
                    }
                }
                _ => {}
            },
            XmlEvent::End { name, start, .. }
                if xml_local_name(name) == "workbook" && depth == 0 =>
            {
                wb_close = start;
            }
            _ => {}
        }
        Ok(())
    })?;
    let splice = if let Some((lo, hi)) = full_calc {
        (lo, hi, b"1".to_vec())
    } else if let Some((_, end, sc)) = calc_pr {
        let p = end.saturating_sub(if sc { 2 } else { 1 });
        (p, p, br#" fullCalcOnLoad="1""#.to_vec())
    } else {
        (
            wb_close,
            wb_close,
            format!(r#"<{wb_prefix}calcPr fullCalcOnLoad="1"/>"#).into_bytes(),
        )
    };
    Ok(apply_byte_splices(src, vec![splice]))
}

/// Surgically patches an existing `.ods` archive in memory, preserving untouched tables, rows,
/// and ZIP entries byte-for-byte.
pub fn patch_ods(
    src_bytes: &[u8],
    edits: &[CellEdit],
    opts: &PatchOptions,
) -> Result<Vec<u8>, SheetError> {
    let archive = ZipArchive::open(src_bytes, opts.limits.zip_limits())?;
    let orig_content = archive
        .read_entry_by_name_bounded("content.xml", opts.limits.max_uncompressed_bytes)?
        .ok_or(SheetError::InvalidFormat("ODS archive missing content.xml"))?;

    let mut wb = WorkbookData {
        format: SheetFormat::Ods,
        date_1904: false,
        sheets: parse_ods_content_xml(&orig_content, None, &opts.limits)?,
    };
    let (touched_by_sheet, _) = apply_edits_and_recalc(&mut wb, edits, opts)?;

    let (mut table_spans, mut table_d, mut cur_start) = (Vec::new(), 0usize, 0usize);
    XmlScanner::scan(&orig_content, opts.limits.max_xml_depth, |ev, depth| {
        match ev {
            XmlEvent::Start {
                name,
                self_closing,
                start,
                end,
                ..
            } if xml_local_name(name) == "table" && table_d == 0 => {
                if self_closing {
                    table_spans.push((start, end));
                } else {
                    (table_d, cur_start) = (depth, start);
                }
            }
            XmlEvent::End { end, .. } if table_d > 0 && depth < table_d => {
                table_spans.push((cur_start, end));
                table_d = 0;
            }
            _ => {}
        }
        Ok(())
    })?;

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
    let mut patched = BTreeMap::new();
    patched.insert(
        String::from("content.xml"),
        apply_byte_splices(&orig_content, splices),
    );
    write_patched_zip(&archive, src_bytes.len() + 2048, &patched, None, true)
}

fn group_cells_by_row(sh: &SheetData) -> BTreeMap<u32, Vec<(u32, &CellData)>> {
    let mut rows: BTreeMap<u32, Vec<(u32, &CellData)>> = BTreeMap::new();
    for (&coord, cd) in &sh.cells {
        if !matches!(cd.value, CellValue::Empty) || cd.formula.is_some() {
            rows.entry(coord.row).or_default().push((coord.col, cd));
        }
    }
    rows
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

    let (mut row_spans, mut table_tag) = (Vec::<OdsRowSpan>::new(), String::from("table:table"));
    let (mut table_self_closing, mut table_close_start, mut cur_row, mut row_d) =
        (false, table_xml.len(), 0u64, 0usize);

    XmlScanner::scan(table_xml, max_depth, |ev, depth| {
        match ev {
            XmlEvent::Start {
                name,
                attrs,
                self_closing,
                start,
                end,
            } => {
                let loc = xml_local_name(name);
                if depth + usize::from(self_closing) == 1 && loc == "table" {
                    (table_tag, table_self_closing) = (name.to_string(), self_closing);
                } else if row_d == 0 && loc == "table-row" {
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
                        row_d = depth;
                    }
                }
            }
            XmlEvent::End { name, start, end } => {
                if row_d > 0 && depth < row_d {
                    row_d = 0;
                    if let Some(last) = row_spans.last_mut() {
                        last.end = end;
                    }
                } else if depth == 0 && xml_local_name(name) == "table" {
                    table_close_start = start;
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    if table_self_closing {
        let mut out = Vec::new();
        encode_ods_table(&mut out, sh);
        return Ok(out);
    }

    let cells_by_row = group_cells_by_row(sh);
    let (mut out, mut cursor, mut emitted_rows) =
        (Vec::with_capacity(table_xml.len() + 256), 0, 0u64);
    let copy_rep = |dst: &mut Vec<u8>, rs: &OdsRowSpan, new_rep: u64| {
        if let Some((vlo, vhi)) = rs.rep_val {
            dst.extend_from_slice(&table_xml[rs.start..vlo]);
            wf!(dst, "{new_rep}");
            dst.extend_from_slice(&table_xml[vhi..rs.end]);
        } else {
            dst.extend_from_slice(&table_xml[rs.start..rs.end]);
        }
    };

    for rs in &row_spans {
        out.extend_from_slice(&table_xml[cursor..rs.start]);
        let (r_end, mut seg) = (rs.r_start.saturating_add(rs.rep), rs.r_start);
        for &r in touched_rows {
            let hit = u64::from(r);
            if hit >= rs.r_start && hit < r_end {
                if hit > seg {
                    copy_rep(&mut out, rs, hit - seg);
                }
                encode_ods_row(&mut out, cells_by_row.get(&r).map(Vec::as_slice));
                seg = hit + 1;
            }
        }
        if seg == rs.r_start {
            out.extend_from_slice(&table_xml[rs.start..rs.end]);
        } else if seg < r_end {
            copy_rep(&mut out, rs, r_end - seg);
        }
        (cursor, emitted_rows) = (rs.end, r_end);
    }
    out.extend_from_slice(&table_xml[cursor..table_close_start]);
    for &r in touched_rows {
        let ru = u64::from(r);
        if ru >= emitted_rows {
            encode_ods_empty_rows(&mut out, ru - emitted_rows);
            encode_ods_row(&mut out, cells_by_row.get(&r).map(Vec::as_slice));
            emitted_rows = ru + 1;
        }
    }
    wf!(&mut out, "</{table_tag}>");
    Ok(out)
}

/// Writes a fresh valid minimal `.xlsx` workbook from `wb`.
pub fn write_xlsx_workbook(wb: &WorkbookData) -> Result<Vec<u8>, SheetError> {
    let (mut sst, fallback) = (FreshSst::default(), [SheetData::new("Sheet1")]);
    let sheets: &[SheetData] = if wb.sheets.is_empty() {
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
        for (r, cells) in group_cells_by_row(sh) {
            wf!(&mut ws, r#"<row r="{}">"#, u64::from(r) + 1);
            for (c, cd) in cells {
                emit_xlsx_cell(
                    &mut ws,
                    cctx,
                    CellCoord::new(r, c),
                    cd,
                    None,
                    Some(&mut sst),
                );
            }
            ws.extend_from_slice(b"</row>");
        }
        ws.extend_from_slice(b"</sheetData></worksheet>");
        sheet_xmls.push(ws);
    }

    let has_sst = !sst.items.is_empty();
    let (mut ct, mut wb_xml, mut wb_rels) = (CT_XLSX_HEAD.to_vec(), Vec::new(), Vec::new());
    if has_sst {
        wf!(
            &mut ct,
            r#"<Override PartName="/xl/sharedStrings.xml" ContentType="{CT_SS}.sharedStrings+xml"/>"#
        );
    }
    let pr = if wb.date_1904 {
        r#"<workbookPr date1904="1"/>"#
    } else {
        ""
    };
    wf!(
        &mut wb_xml,
        r#"{XML_DECL_STANDALONE}<workbook xmlns="{NS_MAIN}" xmlns:r="{NS_REL}">{pr}<sheets>"#
    );
    wf!(
        &mut wb_rels,
        r#"{XML_DECL_STANDALONE}<Relationships xmlns="{NS_PKG_REL}">"#
    );
    for (i, sh) in sheets.iter().enumerate() {
        let n = i + 1;
        wf!(
            &mut ct,
            r#"<Override PartName="/xl/worksheets/sheet{n}.xml" ContentType="{CT_SS}.worksheet+xml"/>"#
        );
        wb_xml.extend_from_slice(br#"<sheet name=""#);
        push_xml_attr_escaped(&mut wb_xml, &sh.name);
        wf!(&mut wb_xml, r#"" sheetId="{n}" r:id="rId{n}"/>"#);
        wf!(
            &mut wb_rels,
            r#"<Relationship Id="rId{n}" Type="{NS_REL}/worksheet" Target="worksheets/sheet{n}.xml"/>"#
        );
    }
    ct.extend_from_slice(b"</Types>");
    wb_xml.extend_from_slice(b"</sheets></workbook>");
    let styles_rid = sheets.len() + 1;
    wf!(
        &mut wb_rels,
        r#"<Relationship Id="rId{styles_rid}" Type="{NS_REL}/styles" Target="styles.xml"/>"#
    );
    if has_sst {
        wf!(
            &mut wb_rels,
            r#"<Relationship Id="rId{}" Type="{NS_REL}/sharedStrings" Target="sharedStrings.xml"/>"#,
            styles_rid + 1
        );
    }
    wb_rels.extend_from_slice(b"</Relationships>");

    let mut writer = ZipWriter::new();
    for (name, bytes) in [
        ("[Content_Types].xml", ct.as_slice()),
        ("_rels/.rels", ROOT_RELS_XML),
        ("xl/workbook.xml", wb_xml.as_slice()),
        ("xl/_rels/workbook.xml.rels", wb_rels.as_slice()),
        ("xl/styles.xml", STYLES_XML),
    ] {
        writer.add_deflated(name, bytes)?;
    }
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
    Ok(writer.finish()?)
}

/// Writes a fresh valid minimal `.ods` workbook from `wb`.
pub fn write_ods_workbook(wb: &WorkbookData) -> Result<Vec<u8>, SheetError> {
    let mut content = ODS_CONTENT_HEAD.to_vec();
    if wb.sheets.is_empty() {
        encode_ods_table(&mut content, &SheetData::new("Sheet1"));
    } else {
        for sh in &wb.sheets {
            encode_ods_table(&mut content, sh);
        }
    }
    content.extend_from_slice(b"</office:spreadsheet></office:body></office:document-content>");

    let mut writer = ZipWriter::new();
    writer.add_stored("mimetype", ODS_MIMETYPE)?;
    writer.add_deflated("META-INF/manifest.xml", ODS_MANIFEST_XML)?;
    writer.add_deflated("content.xml", &content)?;
    Ok(writer.finish()?)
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
    let mut prev_row = 0u64;
    for (r, cells) in group_cells_by_row(sh) {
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
    let mut emit_typed = |ty: &str, attr: &str, val: &str, text: &str| {
        wf!(
            dst,
            r#" office:value-type="{ty}" office:{attr}="{val}"><text:p>{text}</text:p></table:table-cell>"#
        );
    };
    match &cd.value {
        CellValue::Empty => dst.extend_from_slice(b"/>"),
        CellValue::Bool(true) => emit_typed("boolean", "boolean-value", "true", "TRUE"),
        CellValue::Bool(false) => emit_typed("boolean", "boolean-value", "false", "FALSE"),
        CellValue::Int(i) => {
            let s = i.to_string();
            emit_typed("float", "value", &s, &s);
        }
        CellValue::Float(f) if f.is_finite() => {
            let s = f.to_string();
            emit_typed("float", "value", &s, &s);
        }
        CellValue::Float(_) => dst.extend_from_slice(
            br#" office:value-type="string"><text:p>#NUM!</text:p></table:table-cell>"#,
        ),
        CellValue::Date(d) => {
            let iso = format_date32_iso(*d);
            emit_typed("date", "date-value", &iso, &iso);
        }
        CellValue::Timestamp(us) => {
            let iso = format_timestamp_us_iso(*us);
            emit_typed("date", "date-value", &iso, &iso);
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
    let (b, mut i) = (line.as_bytes(), 0usize);
    while i < b.len() {
        if b[i] == b'\t' {
            dst.extend_from_slice(b"<text:tab/>");
            i += 1;
        } else if b[i] == b' ' {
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
        } else {
            let start = i;
            while i < b.len() && b[i] != b'\t' && b[i] != b' ' {
                i += 1;
            }
            push_xml_text_escaped(dst, &line[start..i]);
        }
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

fn decimal_cell(value: i128, scale: i8) -> CellValue {
    if scale == 0 {
        return i64::try_from(value)
            .map(CellValue::Int)
            .unwrap_or(CellValue::Float(value as f64));
    }
    let mut s = String::new();
    format_decimal128(value, scale, &mut s);
    if scale < 0
        && let Ok(i) = s.parse::<i64>()
    {
        return CellValue::Int(i);
    }
    match s.parse::<f64>() {
        Ok(f) if f.is_finite() => CellValue::Float(f),
        _ => CellValue::Str(s),
    }
}

fn scalar_to_cell(value: &ScalarValue) -> CellValue {
    match value {
        ScalarValue::Null | ScalarValue::Absent => CellValue::Empty,
        ScalarValue::Bool(b) => CellValue::Bool(*b),
        ScalarValue::Int32(i) => CellValue::Int(i64::from(*i)),
        ScalarValue::Int64(i) => CellValue::Int(*i),
        ScalarValue::UInt64(u) => i64::try_from(*u)
            .map(CellValue::Int)
            .unwrap_or(CellValue::Float(*u as f64)),
        ScalarValue::Int128(v) => i64::try_from(*v)
            .map(CellValue::Int)
            .unwrap_or(CellValue::Float(*v as f64)),
        ScalarValue::Decimal128 { value, scale, .. } => decimal_cell(*value, *scale),
        ScalarValue::Float64(f) => CellValue::Float(*f),
        ScalarValue::Date32(d) => CellValue::Date(*d),
        ScalarValue::Timestamp64 { ticks, unit, .. } => {
            CellValue::Timestamp(ticks_to_micros(*ticks, *unit))
        }
        ScalarValue::Utf8(s) => CellValue::Str(s.clone()),
        other => {
            let mut buf = Vec::new();
            let opts = WriteOptions {
                compact: true,
                ..WriteOptions::default()
            };
            let mut sink = JsonSink::new(&mut buf, &opts, None, false);
            if write_scalar_json(other, 0, &mut sink).is_ok()
                && sink.flush_buf().is_ok()
                && let Ok(s) = String::from_utf8(buf)
            {
                CellValue::Str(s)
            } else {
                CellValue::Empty
            }
        }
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
            LogicalType::Decimal { scale, .. } => decimal_cell(i128::from(v[row]), scale),
            _ => CellValue::Int(i64::from(v[row])),
        },
        ColumnData::FlatI64(v) => match col.logical_type {
            LogicalType::Timestamp64 { unit, .. } => {
                CellValue::Timestamp(ticks_to_micros(v[row], unit))
            }
            LogicalType::Decimal { scale, .. } => decimal_cell(i128::from(v[row]), scale),
            _ => CellValue::Int(v[row]),
        },
        ColumnData::FlatU64(v) => i64::try_from(v[row])
            .map(CellValue::Int)
            .unwrap_or(CellValue::Float(v[row] as f64)),
        ColumnData::FlatF64(v) => CellValue::Float(v[row]),
        ColumnData::FlatI128(v) => match col.logical_type {
            LogicalType::Decimal { scale, .. } => decimal_cell(v[row], scale),
            _ => i64::try_from(v[row])
                .map(CellValue::Int)
                .unwrap_or(CellValue::Float(v[row] as f64)),
        },
        ColumnData::StringView { views, buffers } => CellValue::Str(
            String::from_utf8_lossy(views[row].as_bytes(buffers.as_slice())).into_owned(),
        ),
        ColumnData::Dictionary { keys, values } => column_cell_at(values, keys.get(row)),
        ColumnData::Constant { value, .. } => scalar_to_cell(value),
        _ => scalar_to_cell(&col.slice_row_typed_scalar(row)),
    }
}

fn write_sheet_batches(
    format: FormatId,
    sheet_name: &str,
    schema: &SheetSchema,
    batches: &[OwnedBatch],
) -> Result<Vec<u8>, SheetError> {
    let opts = WriteOptions {
        write_header: schema.has_header,
        ..WriteOptions::default()
    };
    let mut writer = SheetBatchWriter::new(format, opts)
        .map_err(|_| SheetError::InvalidFormat("invalid sheet format"))?;
    writer.sheet_name = sheet_name.to_string();
    let names: Vec<&str> = schema.columns.iter().map(|c| c.name.as_str()).collect();
    let types: Vec<LogicalType> = schema
        .columns
        .iter()
        .map(|c| c.logical_type.clone())
        .collect();
    let mut out = Vec::new();
    let map_err = |e: WriteError| match e {
        WriteError::OutOfMemory => SheetError::OutOfMemory,
        WriteError::Io(io) => SheetError::Io(io),
        _ => SheetError::InvalidFormat("spreadsheet batch write failed"),
    };
    writer.begin(&names, &types, &mut out).map_err(map_err)?;
    for batch in batches {
        writer.write_batch(batch, &mut out).map_err(map_err)?;
    }
    writer.finish(&mut out).map_err(map_err)?;
    Ok(out)
}

/// Writes tabular Arrow [`OwnedBatch`]es into a fresh `.xlsx` workbook via streaming ZIP DEFLATE.
pub fn write_xlsx_batches(
    sheet_name: &str,
    schema: &SheetSchema,
    batches: &[OwnedBatch],
) -> Result<Vec<u8>, SheetError> {
    write_sheet_batches(FormatId::Xlsx, sheet_name, schema, batches)
}

/// Writes tabular Arrow [`OwnedBatch`]es into a fresh `.ods` workbook via streaming ZIP DEFLATE.
pub fn write_ods_batches(
    sheet_name: &str,
    schema: &SheetSchema,
    batches: &[OwnedBatch],
) -> Result<Vec<u8>, SheetError> {
    write_sheet_batches(FormatId::Ods, sheet_name, schema, batches)
}

const STREAM_ROW_FLUSH_BYTES: usize = 32 * 1024;
const STREAM_XLSX_RELS: &[u8] = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>"#;

fn map_zip_write_err(e: ZipError) -> WriteError {
    match e {
        ZipError::OutOfMemory => WriteError::OutOfMemory,
        ZipError::Io(io) => WriteError::Io(io),
        _ => WriteError::UnsupportedValue("spreadsheet ZIP stream write failed"),
    }
}

/// Streaming columnar [`FormatBatchWriter`] serializing batches directly into `.xlsx` or `.ods`
/// `<row>` XML chunks via streaming ZIP (data-descriptor DEFLATE + incremental CRC-32)
/// in bounded `O(chunk)` RAM.
pub struct SheetBatchWriter {
    format: FormatId,
    sf: SheetFormat,
    sheet_name: String,
    write_header: bool,
    num_cols: usize,
    row_cursor: u32,
    zip: Option<ZipStreamWriter>,
    row_buf: Vec<u8>,
    begun: bool,
    finished: bool,
}

impl SheetBatchWriter {
    /// Creates a new [`SheetBatchWriter`] targeting [`FormatId::Xlsx`] or [`FormatId::Ods`].
    pub fn new(format: FormatId, opts: WriteOptions) -> Result<Self, WriteError> {
        let sf = match format {
            FormatId::Xlsx => SheetFormat::Xlsx,
            FormatId::Ods => SheetFormat::Ods,
            _ => {
                return Err(WriteError::BadOption(
                    "SheetBatchWriter supports xlsx or ods",
                ));
            }
        };
        Ok(Self {
            format,
            sf,
            sheet_name: String::from("Sheet1"),
            write_header: opts.write_header,
            num_cols: 0,
            row_cursor: 0,
            zip: None,
            row_buf: Vec::with_capacity(STREAM_ROW_FLUSH_BYTES + 4096),
            begun: false,
            finished: false,
        })
    }

    fn flush_row_buf(&mut self, out: &mut dyn ByteWrite) -> Result<(), WriteError> {
        if self.row_buf.is_empty() {
            return Ok(());
        }
        if let Some(zip) = self.zip.as_mut() {
            zip.write_chunk(&self.row_buf, out)
                .map_err(map_zip_write_err)?;
        }
        self.row_buf.clear();
        Ok(())
    }
}

impl FormatBatchWriter for SheetBatchWriter {
    #[inline]
    fn format(&self) -> FormatId {
        self.format
    }

    fn begin(
        &mut self,
        column_names: &[&str],
        schema: &[LogicalType],
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        if column_names.len() != schema.len() {
            return Err(WriteError::BadOption("column_names length mismatch"));
        }
        self.num_cols = column_names.len();
        self.row_cursor = 0;
        self.row_buf.clear();
        let mut zip = ZipStreamWriter::new();
        match self.sf {
            SheetFormat::Xlsx => {
                let mut ct = CT_XLSX_HEAD.to_vec();
                wf!(
                    &mut ct,
                    r#"<Override PartName="/xl/worksheets/sheet1.xml" ContentType="{CT_SS}.worksheet+xml"/></Types>"#
                );
                let mut wb = Vec::with_capacity(220);
                wf!(
                    &mut wb,
                    r#"{XML_DECL_STANDALONE}<workbook xmlns="{NS_MAIN}" xmlns:r="{NS_REL}"><sheets><sheet name=""#
                );
                push_xml_attr_escaped(&mut wb, &self.sheet_name);
                wb.extend_from_slice(br#"" sheetId="1" r:id="rId1"/></sheets></workbook>"#);
                for (name, bytes) in [
                    ("[Content_Types].xml", ct.as_slice()),
                    ("_rels/.rels", ROOT_RELS_XML),
                    ("xl/workbook.xml", wb.as_slice()),
                    ("xl/_rels/workbook.xml.rels", STREAM_XLSX_RELS),
                    ("xl/styles.xml", STYLES_XML),
                ] {
                    zip.add_deflated(name, bytes, out)
                        .map_err(map_zip_write_err)?;
                }
                zip.begin_deflated("xl/worksheets/sheet1.xml", out)
                    .map_err(map_zip_write_err)?;
                wf!(
                    &mut self.row_buf,
                    r#"{XML_DECL_STANDALONE}<worksheet xmlns="{NS_MAIN}" xmlns:r="{NS_REL}"><sheetData>"#
                );
                if self.write_header && !column_names.is_empty() {
                    let cctx = XlsxCellCtx {
                        p: "",
                        date_1904: false,
                        date_style: Some(1),
                        dt_style: Some(2),
                    };
                    self.row_buf.extend_from_slice(br#"<row r="1">"#);
                    for (ci, &name) in column_names.iter().enumerate() {
                        let cd = CellData::value(CellValue::Str(name.to_string()));
                        emit_xlsx_cell(
                            &mut self.row_buf,
                            cctx,
                            CellCoord::new(0, ci as u32),
                            &cd,
                            None,
                            None,
                        );
                    }
                    self.row_buf.extend_from_slice(b"</row>");
                    self.row_cursor = 1;
                }
            }
            SheetFormat::Ods => {
                zip.add_stored("mimetype", ODS_MIMETYPE, out)
                    .map_err(map_zip_write_err)?;
                zip.add_deflated("META-INF/manifest.xml", ODS_MANIFEST_XML, out)
                    .map_err(map_zip_write_err)?;
                zip.begin_deflated("content.xml", out)
                    .map_err(map_zip_write_err)?;
                self.row_buf.extend_from_slice(ODS_CONTENT_HEAD);
                self.row_buf
                    .extend_from_slice(br#"<table:table table:name=""#);
                push_xml_attr_escaped(&mut self.row_buf, &self.sheet_name);
                self.row_buf.extend_from_slice(br#"">"#);
                if self.write_header && !column_names.is_empty() {
                    let hdr_cells: Vec<(u32, CellData)> = column_names
                        .iter()
                        .enumerate()
                        .map(|(ci, &n)| (ci as u32, CellData::value(CellValue::Str(n.to_string()))))
                        .collect();
                    let refs: Vec<(u32, &CellData)> =
                        hdr_cells.iter().map(|(c, d)| (*c, d)).collect();
                    encode_ods_row(&mut self.row_buf, Some(&refs));
                    self.row_cursor = 1;
                }
            }
        }
        self.zip = Some(zip);
        self.flush_row_buf(out)?;
        self.begun = true;
        Ok(())
    }

    fn write_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        if !self.begun {
            return Err(WriteError::BadOption(
                "begin must be called before write_batch",
            ));
        }
        if batch.columns.len() != self.num_cols {
            return Err(WriteError::BadOption("batch column count mismatch"));
        }
        let cctx = XlsxCellCtx {
            p: "",
            date_1904: false,
            date_style: Some(1),
            dt_style: Some(2),
        };
        let mut ods_row = Vec::new();
        for logical_r in 0..batch.len() {
            let phys_r = batch
                .sel
                .as_ref()
                .map_or(logical_r, |s| s[logical_r] as usize);
            let r = self.row_cursor;
            self.row_cursor = self.row_cursor.saturating_add(1);
            match self.sf {
                SheetFormat::Xlsx => {
                    let row_start = self.row_buf.len();
                    wf!(&mut self.row_buf, r#"<row r="{}">"#, u64::from(r) + 1);
                    let mut any = false;
                    for (ci, col) in batch.columns.iter().enumerate() {
                        let cv = column_cell_at(col, phys_r);
                        if !matches!(cv, CellValue::Empty) {
                            any = true;
                            let cd = CellData::value(cv);
                            emit_xlsx_cell(
                                &mut self.row_buf,
                                cctx,
                                CellCoord::new(r, ci as u32),
                                &cd,
                                None,
                                None,
                            );
                        }
                    }
                    if any {
                        self.row_buf.extend_from_slice(b"</row>");
                    } else {
                        self.row_buf.truncate(row_start);
                    }
                }
                SheetFormat::Ods => {
                    ods_row.clear();
                    for (ci, col) in batch.columns.iter().enumerate() {
                        let cv = column_cell_at(col, phys_r);
                        if !matches!(cv, CellValue::Empty) {
                            ods_row.push((ci as u32, CellData::value(cv)));
                        }
                    }
                    let refs: Vec<(u32, &CellData)> =
                        ods_row.iter().map(|(c, d)| (*c, d)).collect();
                    encode_ods_row(&mut self.row_buf, Some(&refs));
                }
            }
            if self.row_buf.len() >= STREAM_ROW_FLUSH_BYTES {
                self.flush_row_buf(out)?;
            }
        }
        Ok(())
    }

    fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError> {
        if self.finished {
            return Ok(WriteReport::default());
        }
        self.finished = true;
        if !self.begun {
            self.begin(&[], &[], out)?;
        }
        match self.sf {
            SheetFormat::Xlsx => self.row_buf.extend_from_slice(b"</sheetData></worksheet>"),
            SheetFormat::Ods => self.row_buf.extend_from_slice(
                b"</table:table></office:spreadsheet></office:body></office:document-content>",
            ),
        }
        self.flush_row_buf(out)?;
        let Some(mut zip) = self.zip.take() else {
            return Ok(WriteReport::default());
        };
        zip.finish_entry(out).map_err(map_zip_write_err)?;
        let total = zip.finish(out).map_err(map_zip_write_err)?;
        out.flush()?;
        Ok(WriteReport {
            bytes_written: total,
            dropped_facts: FactMask::NONE,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::sheet::{SheetReadOptions, SheetReader, make_batch};
    use crate::model::columnar::{BufferBackingList, StringView, ValidityBitmap};

    #[test]
    fn sheet_batch_writer_roundtrips_xlsx_and_ods() {
        let schema = [LogicalType::Int64, LogicalType::Utf8, LogicalType::Bool];
        let mut val = ValidityBitmap::all_valid(3);
        val.set_null(1);
        let batch = make_batch(
            vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![10, 20, 30])),
                ColumnVector::with_validity(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views: vec![
                            StringView::try_new_inline(b"alpha").unwrap(),
                            StringView::EMPTY,
                            StringView::try_new_inline(b"gamma").unwrap(),
                        ],
                        buffers: BufferBackingList::Empty,
                    },
                    Some(val),
                ),
                ColumnVector::new(LogicalType::Bool, ColumnData::FlatBool(vec![1, 0, 1])),
            ],
            3,
            0,
            Some(vec![0, 2]),
        );

        for (fmt, hdr) in [(FormatId::Xlsx, true), (FormatId::Ods, false)] {
            let opts = WriteOptions {
                write_header: hdr,
                ..Default::default()
            };
            let mut w = SheetBatchWriter::new(fmt, opts).unwrap();
            let mut out = Vec::new();
            w.begin(&["id", "name", "ok"], &schema, &mut out).unwrap();
            w.write_batch(&batch, &mut out).unwrap();
            let rep = w.finish(&mut out).unwrap();
            assert_eq!(rep.bytes_written, out.len() as u64);
            assert_eq!(w.finish(&mut out).unwrap().bytes_written, 0);

            let reader = SheetReader::open(&out).unwrap();
            let (sh_schema, batches) = reader
                .read_batches(&SheetReadOptions {
                    has_header: hdr,
                    ..SheetReadOptions::default()
                })
                .unwrap();
            assert_eq!(sh_schema.columns.len(), 3);
            if hdr {
                assert_eq!(sh_schema.columns[0].name, "id");
                assert_eq!(sh_schema.columns[1].name, "name");
            }
            assert_eq!(batches.iter().map(VectorBatch::len).sum::<usize>(), 2);
        }

        assert!(SheetBatchWriter::new(FormatId::Csv, WriteOptions::default()).is_err());
        let mut w = SheetBatchWriter::new(FormatId::Xlsx, WriteOptions::default()).unwrap();
        let mut out = Vec::new();
        assert!(w.write_batch(&batch, &mut out).is_err());
    }

    #[test]
    fn sheet_not_found_lists_available_and_time_elapsed_formatting() {
        let mut wb = WorkbookData::new(SheetFormat::Xlsx);
        wb.sheets.push(SheetData::new("Sales"));
        wb.sheets.push(SheetData::new("Summary"));
        let bytes = write_xlsx_workbook(&wb).unwrap();
        let reader = SheetReader::open(&bytes).unwrap();
        let err = reader
            .read_batches(&SheetReadOptions {
                sheet: super::super::SheetSelector::Name(String::from("Missing")),
                ..Default::default()
            })
            .unwrap_err()
            .to_string();
        assert!(err.contains("Sales") && err.contains("Summary"), "{err}");

        // Verify XLSX Time (numFmtId=21 -> HH:MM:SS) and Elapsed ([h]:mm:ss) formatting.
        let mut zw = ZipWriter::new();
        zw.add_deflated("[Content_Types].xml", &{
            let mut ct = CT_XLSX_HEAD.to_vec();
            wf!(&mut ct, r#"<Override PartName="/xl/worksheets/sheet1.xml" ContentType="{CT_SS}.worksheet+xml"/></Types>"#);
            ct
        }).unwrap();
        zw.add_deflated("_rels/.rels", ROOT_RELS_XML).unwrap();
        zw.add_deflated(
            "xl/workbook.xml",
            br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="T" sheetId="1" r:id="rId1"/></sheets></workbook>"#,
        ).unwrap();
        zw.add_deflated("xl/_rels/workbook.xml.rels", STREAM_XLSX_RELS)
            .unwrap();
        zw.add_deflated(
            "xl/styles.xml",
            br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?><styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><numFmts count="1"><numFmt numFmtId="164" formatCode="[h]:mm:ss"/></numFmts><cellXfs count="3"><xf numFmtId="0"/><xf numFmtId="21" applyNumberFormat="1"/><xf numFmtId="164" applyNumberFormat="1"/></cellXfs></styleSheet>"#,
        ).unwrap();
        zw.add_deflated(
            "xl/worksheets/sheet1.xml",
            br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" s="1"><v>0.5</v></c><c r="B1" s="2"><v>1.5</v></c></row></sheetData></worksheet>"#,
        ).unwrap();
        let time_xlsx = zw.finish().unwrap();
        let tr = SheetReader::open(&time_xlsx).unwrap();
        let parsed = tr.read_workbook(&SheetReadOptions::default()).unwrap();
        assert_eq!(
            parsed.sheets[0]
                .cells
                .get(&CellCoord::new(0, 0))
                .map(|c| &c.value),
            Some(&CellValue::Str(String::from("12:00:00")))
        );
        assert_eq!(
            parsed.sheets[0]
                .cells
                .get(&CellCoord::new(0, 1))
                .map(|c| &c.value),
            Some(&CellValue::Str(String::from("36:00:00")))
        );
    }
}
