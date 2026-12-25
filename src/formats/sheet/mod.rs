//! Streaming `.xlsx`/`.xlsm` (OOXML) and `.ods` (OpenDocument) spreadsheet reader, formula
//! engine, and surgical archive writeback.
//!
//! Pure `no_std + alloc`, `#![forbid(unsafe_code)]`, with zero cross-format imports:
//! - [`crate::formats::sheet::zip`] — streaming ZIP / ZIP64 reader & writer with CRC-32
//!   verification, cumulative decompression-bomb budget, zip-slip protection, and verbatim
//!   raw-entry passthrough copy.
//! - [`crate::formats::sheet::SheetReader`] — streaming `.xlsx`/`.xlsm` and `.ods` reader emitting
//!   both Arrow [`crate::model::columnar::OwnedBatch`]es via
//!   [`crate::formats::sheet::SheetTableSource`] ([`crate::model::columnar::MorselSource`]) and
//!   flat preorder [`crate::model::TreeTape`]s.
//! - [`crate::formats::sheet::formula`] — Excel/ODS formula parser, dependency DAG builder, cycle
//!   detector, and topological dirty-cell recalculator.
//! - [`crate::formats::sheet::write`] — surgical OOXML/ODS writeback (preserving untouched ZIP
//!   entries verbatim and sanitizing stale `xl/calcChain.xml`) plus fresh `.xlsx`/`.ods` workbook
//!   writers.

#![forbid(unsafe_code)]

/// Proleptic Gregorian calendar, Excel 1900/1904 serial date conversion, and ISO-8601 parsing.
pub mod dates;
/// Excel/ODS formula parser, evaluator, dependency DAG, cycle detector, and recalculator.
pub mod formula;
mod ods;
/// Surgical OOXML/ODS writeback and fresh `.xlsx`/`.ods` workbook writers.
pub mod write;
mod xlsx;
mod xml;
/// Zero-dependency streaming ZIP / ZIP64 archive reader and writer.
pub mod zip;

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::host::{CancelToken, IoError};
use crate::io::compress::CompressError;
use crate::model::columnar::{
    BATCH_SIZE, BufferBacking, BufferBackingList, ColumnData, ColumnVector, LogicalType,
    MorselSource, OwnedBatch, ScanPredicate, StringView, TimeUnit, ValidityBitmap, VectorBatch,
    eval_column_predicate,
};
use crate::model::{
    DemandSink, NodeKind, NodeRole, ParseError, SinkAction, SourceError, SourceErrorKind, TapeSink,
    TreeTape,
};

use dates::{MICROS_PER_DAY, format_date32_iso, format_timestamp_us_iso};
use formula::recalculate_workbook;
use ods::{list_ods_sheets, read_ods_workbook};
use xlsx::{parse_workbook_meta, read_xlsx_single_sheet, read_xlsx_workbook};
use zip::ZipArchive;

pub use formula::{BinaryOp, CellRef, Expr, RecalcReport, UnaryOp, eval_expr, parse_formula};
pub use write::{
    CellEdit, PatchOptions, SheetTarget, batches_to_workbook, patch_ods, patch_workbook,
    patch_xlsx, write_ods_batches, write_ods_workbook, write_xlsx_batches, write_xlsx_workbook,
};

/// Default cumulative decompression budget (`256 MiB`).
pub const DEFAULT_MAX_UNCOMPRESSED_BYTES: usize = 256 * 1024 * 1024;
/// Default maximum ZIP archive entries (`4096`).
pub const DEFAULT_MAX_ENTRIES: usize = 4096;
/// Default maximum XML element nesting depth (`256`).
pub const DEFAULT_MAX_XML_DEPTH: usize = 256;
/// Default maximum worksheet rows (`1_048_576`, matching Excel's limit).
pub const DEFAULT_MAX_ROWS: usize = 1_048_576;
/// Default maximum worksheet columns (`16_384`, matching Excel's XFD limit).
pub const DEFAULT_MAX_COLS: usize = 16_384;
/// Default maximum non-empty repeated cell expansions in ODS (`65_536`).
pub const DEFAULT_MAX_REPEAT_CELLS: usize = 65_536;
/// Default maximum formula expression nesting depth (`64`).
pub const DEFAULT_MAX_FORMULA_DEPTH: usize = 64;

/// Error returned while reading, evaluating, patching, or writing `.xlsx`/`.xlsm`/`.ods` files.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SheetError {
    /// Underlying [`crate::host::IoError`].
    Io(IoError),
    /// Underlying [`crate::io::compress::CompressError`].
    Compress(CompressError),
    /// Underlying [`crate::model::ParseError`] while projecting to [`TreeTape`].
    Parse(ParseError),
    /// Malformed, truncated, checksum-failing, or unsafe ZIP / ZIP64 archive.
    InvalidZip(&'static str),
    /// Malformed XML payload inside the spreadsheet archive.
    InvalidXml(&'static str),
    /// Malformed OOXML or ODF spreadsheet structure or cell value.
    InvalidFormat(&'static str),
    /// Invalid or unsupported formula expression.
    Formula(&'static str),
    /// Requested worksheet name or index does not exist.
    SheetNotFound(String),
    /// Resource, nesting, row/column, or decompression-bomb safety limit exceeded.
    LimitExceeded(&'static str),
    /// Valid spreadsheet feature outside the supported subset (e.g. encrypted OLE2 `.xls`).
    Unsupported(&'static str),
    /// Heap allocation failed.
    OutOfMemory,
    /// Operation was cooperatively cancelled via [`CancelToken`].
    Cancelled,
}

impl fmt::Display for SheetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "spreadsheet I/O error: {e}"),
            Self::Compress(e) => write!(f, "spreadsheet compression error: {e}"),
            Self::Parse(e) => write!(f, "spreadsheet tape build error: {e}"),
            Self::InvalidZip(msg) => write!(f, "invalid spreadsheet ZIP archive: {msg}"),
            Self::InvalidXml(msg) => write!(f, "invalid spreadsheet XML: {msg}"),
            Self::InvalidFormat(msg) => write!(f, "invalid spreadsheet format: {msg}"),
            Self::Formula(msg) => write!(f, "spreadsheet formula error: {msg}"),
            Self::SheetNotFound(name) => write!(f, "worksheet not found: {name}"),
            Self::LimitExceeded(msg) => write!(f, "spreadsheet safety limit exceeded: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported spreadsheet feature: {msg}"),
            Self::OutOfMemory => f.write_str("spreadsheet allocation failed"),
            Self::Cancelled => f.write_str("spreadsheet scan cancelled"),
        }
    }
}

impl core::error::Error for SheetError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Compress(e) => Some(e),
            Self::Parse(e) => Some(e),
            _ => None,
        }
    }
}

impl From<IoError> for SheetError {
    #[inline]
    fn from(err: IoError) -> Self {
        match err {
            IoError::OutOfMemory => Self::OutOfMemory,
            other => Self::Io(other),
        }
    }
}

impl From<CompressError> for SheetError {
    #[inline]
    fn from(err: CompressError) -> Self {
        match err {
            CompressError::OutOfMemory => Self::OutOfMemory,
            other => Self::Compress(other),
        }
    }
}

impl From<ParseError> for SheetError {
    #[inline]
    fn from(err: ParseError) -> Self {
        Self::Parse(err)
    }
}

impl From<SheetError> for SourceError {
    fn from(err: SheetError) -> Self {
        let kind = match &err {
            SheetError::Cancelled => SourceErrorKind::Cancelled,
            SheetError::OutOfMemory | SheetError::LimitExceeded(_) => SourceErrorKind::OutOfMemory,
            SheetError::Io(e) => SourceErrorKind::Io(*e),
            SheetError::SheetNotFound(_) => SourceErrorKind::InvalidArgument,
            SheetError::Unsupported(_) => SourceErrorKind::Unsupported,
            SheetError::InvalidZip(_)
            | SheetError::InvalidXml(_)
            | SheetError::InvalidFormat(_)
            | SheetError::Formula(_)
            | SheetError::Compress(_)
            | SheetError::Parse(_) => SourceErrorKind::Corrupt,
        };
        Self::new("sheet", kind, format!("{err}"))
    }
}

/// Spreadsheet container format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SheetFormat {
    /// Office Open XML workbook (`.xlsx` or macro-enabled `.xlsm`).
    Xlsx,
    /// OpenDocument Spreadsheet (`.ods`).
    Ods,
}

/// Configurable DoS and memory safety limits enforced during archive and XML parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SheetLimits {
    /// Cumulative maximum uncompressed bytes allowed across all read ZIP entries.
    pub max_uncompressed_bytes: usize,
    /// Maximum number of entries allowed in a ZIP archive.
    pub max_entries: usize,
    /// Maximum XML element nesting depth.
    pub max_xml_depth: usize,
    /// Maximum zero-based row count.
    pub max_rows: usize,
    /// Maximum zero-based column count.
    pub max_cols: usize,
    /// Maximum non-empty repeated cells expanded from ODS repeat attributes.
    pub max_repeat_cells: usize,
    /// Maximum formula AST recursion depth.
    pub max_formula_depth: usize,
}

impl Default for SheetLimits {
    fn default() -> Self {
        Self {
            max_uncompressed_bytes: DEFAULT_MAX_UNCOMPRESSED_BYTES,
            max_entries: DEFAULT_MAX_ENTRIES,
            max_xml_depth: DEFAULT_MAX_XML_DEPTH,
            max_rows: DEFAULT_MAX_ROWS,
            max_cols: DEFAULT_MAX_COLS,
            max_repeat_cells: DEFAULT_MAX_REPEAT_CELLS,
            max_formula_depth: DEFAULT_MAX_FORMULA_DEPTH,
        }
    }
}

/// Selects which worksheet to read from a workbook.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum SheetSelector {
    /// First worksheet in workbook order (default).
    #[default]
    First,
    /// Zero-based worksheet index.
    Index(usize),
    /// Worksheet name (matched case-insensitively like Excel).
    Name(String),
}

/// Configuration options for reading sheets into columnar batches or [`TreeTape`].
#[derive(Debug, Clone)]
pub struct SheetReadOptions {
    /// Target worksheet for single-sheet tabular reads.
    pub sheet: SheetSelector,
    /// Treat row 0 as column header names (default: `true`).
    pub has_header: bool,
    /// Re-evaluate formulas through the dependency DAG instead of trusting cached XML values
    /// (default: `false`; set `true` to force formula evaluation on read).
    pub evaluate_formulas: bool,
    /// Optional override for XLSX 1904 date epoch (`None` uses `workbook.xml`'s `date1904`).
    pub date_1904_override: Option<bool>,
    /// Resource and anti-DoS safety limits.
    pub limits: SheetLimits,
}

impl Default for SheetReadOptions {
    fn default() -> Self {
        Self {
            sheet: SheetSelector::First,
            has_header: true,
            evaluate_formulas: false,
            date_1904_override: None,
            limits: SheetLimits::default(),
        }
    }
}

/// Zero-based `(row, col)` cell coordinate ordered in row-major order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CellCoord {
    /// Zero-based row index (`0` = Excel row `1`).
    pub row: u32,
    /// Zero-based column index (`0` = column `A`).
    pub col: u32,
}

impl CellCoord {
    /// Creates a new zero-based [`CellCoord`].
    #[inline]
    #[must_use]
    pub const fn new(row: u32, col: u32) -> Self {
        Self { row, col }
    }
}

/// Converts a zero-based column index (`0` -> `"A"`, `25` -> `"Z"`, `26` -> `"AA"`) to Excel
/// column letters.
#[must_use]
pub fn col_to_letters(mut col: u32) -> String {
    let mut buf = [0u8; 8];
    let mut len = 0usize;
    loop {
        buf[len] = b'A' + (col % 26) as u8;
        len += 1;
        if col < 26 {
            break;
        }
        col = col / 26 - 1;
    }
    buf[..len].reverse();
    String::from_utf8(buf[..len].to_vec()).unwrap_or_default()
}

/// Parses Excel column letters (`"A"` -> `0`, `"Z"` -> `25`, `"AA"` -> `26`, `"XFD"` -> `16383`).
#[must_use]
pub fn letters_to_col(letters: &str) -> Option<u32> {
    if letters.is_empty() || letters.len() > 3 {
        return None;
    }
    let mut acc = 0u32;
    for b in letters.bytes() {
        let up = b.to_ascii_uppercase();
        if !up.is_ascii_uppercase() {
            return None;
        }
        acc = acc.checked_mul(26)?.checked_add(u32::from(up - b'A') + 1)?;
    }
    acc.checked_sub(1)
}

/// Parses an Excel A1 reference (`"A1"`, `"$B$12"`, `"XFD1048576"`) into a zero-based [`CellCoord`].
#[must_use]
pub fn parse_a1(s: &str) -> Option<CellCoord> {
    let b = s.as_bytes();
    let mut i = 0usize;
    if i < b.len() && b[i] == b'$' {
        i += 1;
    }
    let col_start = i;
    while i < b.len() && b[i].is_ascii_alphabetic() {
        i += 1;
    }
    let col = letters_to_col(&s[col_start..i])?;
    if i < b.len() && b[i] == b'$' {
        i += 1;
    }
    let row_start = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i == row_start || i != b.len() {
        return None;
    }
    let row_1: u32 = s[row_start..].parse().ok()?;
    row_1.checked_sub(1).map(|row| CellCoord { row, col })
}

/// Formats a zero-based [`CellCoord`] as an Excel A1 reference (`(0, 0)` -> `"A1"`).
#[must_use]
pub fn format_a1(coord: CellCoord) -> String {
    let mut out = col_to_letters(coord.col);
    out.push_str(&(coord.row + 1).to_string());
    out
}

/// Typed value stored in a spreadsheet cell.
#[derive(Debug, Clone, PartialEq)]
pub enum CellValue {
    /// Empty / null cell.
    Empty,
    /// Boolean value (`TRUE` / `FALSE`).
    Bool(bool),
    /// Exact 64-bit signed integer.
    Int(i64),
    /// IEEE-754 64-bit floating-point number.
    Float(f64),
    /// UTF-8 text string.
    Str(String),
    /// Calendar date as days since `1970-01-01` (Arrow `Date32`).
    Date(i32),
    /// Timestamp as microseconds since `1970-01-01T00:00:00` (Arrow `Timestamp64(Microsecond, 0)`).
    Timestamp(i64),
    /// Spreadsheet error value (e.g. `#DIV/0!`, `#REF!`, `#CYCLE!`).
    Error(String),
}

/// Complete cell payload combining cached value, optional formula, and optional XLSX style ID.
#[derive(Debug, Clone, PartialEq)]
pub struct CellData {
    /// Cached or literal cell value.
    pub value: CellValue,
    /// Optional normalized formula body (without leading `=`).
    pub formula: Option<String>,
    /// Optional original XLSX `<cellXfs>` style index (`s="..."`).
    pub style_id: Option<u32>,
}

impl CellData {
    /// Creates a plain literal value cell with no formula or style.
    #[inline]
    #[must_use]
    pub const fn value(value: CellValue) -> Self {
        Self {
            value,
            formula: None,
            style_id: None,
        }
    }

    /// Creates a formula cell with an optional precomputed cached value.
    #[inline]
    #[must_use]
    pub fn formula(formula: impl Into<String>, cached: CellValue) -> Self {
        Self {
            value: cached,
            formula: Some(formula.into()),
            style_id: None,
        }
    }
}

/// Worksheet metadata discovered from `xl/workbook.xml` or ODS `content.xml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SheetInfo {
    /// Worksheet display name.
    pub name: String,
    /// Archive member path (e.g. `xl/worksheets/sheet1.xml` or `content.xml`).
    pub path: String,
    /// Zero-based worksheet index in workbook order.
    pub index: usize,
    /// Whether the worksheet is marked hidden or veryHidden.
    pub hidden: bool,
}

/// Sparse worksheet grid containing all non-empty or formula-bearing cells.
#[derive(Debug, Clone, PartialEq)]
pub struct SheetData {
    /// Worksheet display name.
    pub name: String,
    /// Non-empty / formula cells keyed by zero-based `(row, col)` coordinate.
    pub cells: BTreeMap<CellCoord, CellData>,
    /// Row count (`max_row + 1`, `0` if empty).
    pub num_rows: u32,
    /// Column count (`max_col + 1`, `0` if empty).
    pub num_cols: u32,
}

impl SheetData {
    /// Creates an empty worksheet named `name`.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            cells: BTreeMap::new(),
            num_rows: 0,
            num_cols: 0,
        }
    }

    /// Looks up cell data at zero-based `(row, col)`.
    #[inline]
    #[must_use]
    pub fn get(&self, row: u32, col: u32) -> Option<&CellData> {
        self.cells.get(&CellCoord { row, col })
    }

    /// Looks up cell value at zero-based `(row, col)`, returning [`CellValue::Empty`] when absent.
    #[inline]
    #[must_use]
    pub fn value_at(&self, row: u32, col: u32) -> &CellValue {
        self.get(row, col).map_or(&CellValue::Empty, |c| &c.value)
    }

    /// Inserts or replaces a cell at `(row, col)`, updating `num_rows` and `num_cols`.
    pub fn set(&mut self, row: u32, col: u32, cell: CellData) {
        self.num_rows = self.num_rows.max(row + 1);
        self.num_cols = self.num_cols.max(col + 1);
        self.cells.insert(CellCoord { row, col }, cell);
    }
}

/// In-memory workbook model shared across readers, formula recalculation, and fresh writers.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkbookData {
    /// Source or target format (`Xlsx` or `Ods`).
    pub format: SheetFormat,
    /// Whether XLSX 1904 serial date epoch is active.
    pub date_1904: bool,
    /// Ordered worksheets in the workbook.
    pub sheets: Vec<SheetData>,
}

impl WorkbookData {
    /// Creates an empty workbook for `format`.
    #[must_use]
    pub fn new(format: SheetFormat) -> Self {
        Self {
            format,
            date_1904: false,
            sheets: Vec::new(),
        }
    }

    /// Finds a worksheet by name (case-insensitive).
    #[must_use]
    pub fn sheet_by_name(&self, name: &str) -> Option<&SheetData> {
        self.sheets
            .iter()
            .find(|s| s.name.eq_ignore_ascii_case(name))
    }
}

/// Column header name and inferred Arrow [`LogicalType`] in a [`SheetSchema`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SheetColumn {
    /// Column name (from row 0 when `has_header` is true, or `A`, `B`, `C`, ... otherwise).
    pub name: String,
    /// Inferred columnar [`LogicalType`].
    pub logical_type: LogicalType,
}

/// Resolved tabular schema for a worksheet scan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SheetSchema {
    /// Source worksheet name.
    pub sheet_name: String,
    /// Ordered columns.
    pub columns: Vec<SheetColumn>,
    /// Whether row 0 was consumed as header names.
    pub has_header: bool,
}

/// Detects whether a ZIP byte slice is an `.xlsx`/`.xlsm` or `.ods` workbook.
pub fn detect_format(bytes: &[u8], limits: &SheetLimits) -> Result<SheetFormat, SheetError> {
    let archive = ZipArchive::open(bytes, limits)?;
    if archive.find_entry("xl/workbook.xml").is_some() {
        return Ok(SheetFormat::Xlsx);
    }
    if archive.find_entry("content.xml").is_some() {
        return Ok(SheetFormat::Ods);
    }
    Err(SheetError::InvalidFormat(
        "ZIP archive is neither XLSX (missing xl/workbook.xml) nor ODS (missing content.xml)",
    ))
}

/// Streaming reader for `.xlsx`, `.xlsm`, and `.ods` workbooks.
pub struct SheetReader<'a> {
    archive: ZipArchive<'a>,
    format: SheetFormat,
    date_1904: bool,
    sheets: Vec<SheetInfo>,
    limits: SheetLimits,
}

impl<'a> SheetReader<'a> {
    /// Opens an `.xlsx`, `.xlsm`, or `.ods` workbook with default [`SheetLimits`].
    pub fn open(bytes: &'a [u8]) -> Result<Self, SheetError> {
        Self::open_with_limits(bytes, SheetLimits::default())
    }

    /// Opens an `.xlsx`, `.xlsm`, or `.ods` workbook with explicit [`SheetLimits`].
    pub fn open_with_limits(bytes: &'a [u8], limits: SheetLimits) -> Result<Self, SheetError> {
        let archive = ZipArchive::open(bytes, &limits)?;
        if archive.find_entry("xl/workbook.xml").is_some() {
            let (date_1904, sheets) = parse_workbook_meta(&archive, &limits)?;
            Ok(Self {
                archive,
                format: SheetFormat::Xlsx,
                date_1904,
                sheets,
                limits,
            })
        } else if archive.find_entry("content.xml").is_some() {
            let sheets = list_ods_sheets(&archive, &limits)?;
            Ok(Self {
                archive,
                format: SheetFormat::Ods,
                date_1904: false,
                sheets,
                limits,
            })
        } else {
            Err(SheetError::InvalidFormat(
                "ZIP archive is neither XLSX nor ODS",
            ))
        }
    }

    /// Detected container format (`Xlsx` or `Ods`).
    #[inline]
    #[must_use]
    pub const fn format(&self) -> SheetFormat {
        self.format
    }

    /// Whether the workbook declares the Excel 1904 serial date epoch.
    #[inline]
    #[must_use]
    pub const fn date_1904(&self) -> bool {
        self.date_1904
    }

    /// Discovered worksheet metadata entries in workbook order.
    #[inline]
    #[must_use]
    pub fn sheets(&self) -> &[SheetInfo] {
        &self.sheets
    }

    /// Returns worksheet display names in workbook order.
    #[must_use]
    pub fn sheet_names(&self) -> Vec<&str> {
        self.sheets.iter().map(|s| s.name.as_str()).collect()
    }

    /// Resolves a [`SheetSelector`] to its zero-based worksheet index.
    pub fn resolve_sheet(&self, sel: &SheetSelector) -> Result<usize, SheetError> {
        match sel {
            SheetSelector::First => {
                if self.sheets.is_empty() {
                    Err(SheetError::SheetNotFound(String::from("first sheet")))
                } else {
                    Ok(0)
                }
            }
            SheetSelector::Index(i) => {
                if *i < self.sheets.len() {
                    Ok(*i)
                } else {
                    Err(SheetError::SheetNotFound(format!("index {i}")))
                }
            }
            SheetSelector::Name(name) => self
                .sheets
                .iter()
                .position(|s| s.name.eq_ignore_ascii_case(name))
                .ok_or_else(|| SheetError::SheetNotFound(name.clone())),
        }
    }

    /// Reads all worksheets in the workbook (optionally evaluating formulas).
    pub fn read_workbook(&self, opts: &SheetReadOptions) -> Result<WorkbookData, SheetError> {
        let mut wb = match self.format {
            SheetFormat::Xlsx => {
                read_xlsx_workbook(&self.archive, opts.date_1904_override, &opts.limits)?
            }
            SheetFormat::Ods => read_ods_workbook(&self.archive, None, &opts.limits)?,
        };
        if opts.evaluate_formulas {
            let _ = recalculate_workbook(&mut wb, None, &opts.limits)?;
        }
        Ok(wb)
    }

    /// Reads the single worksheet selected by `opts.sheet`.
    pub fn read_sheet(&self, opts: &SheetReadOptions) -> Result<SheetData, SheetError> {
        let idx = self.resolve_sheet(&opts.sheet)?;
        if opts.evaluate_formulas {
            let mut wb = self.read_workbook(opts)?;
            return Ok(wb.sheets.swap_remove(idx));
        }
        match self.format {
            SheetFormat::Xlsx => {
                let d1904 = opts.date_1904_override.unwrap_or(self.date_1904);
                read_xlsx_single_sheet(&self.archive, &self.sheets[idx], d1904, &opts.limits)
            }
            SheetFormat::Ods => {
                let mut wb = read_ods_workbook(&self.archive, Some(idx), &opts.limits)?;
                wb.sheets
                    .pop()
                    .ok_or_else(|| SheetError::SheetNotFound(format!("index {idx}")))
            }
        }
    }

    /// Reads the selected worksheet directly into inferred [`SheetSchema`] + Arrow [`OwnedBatch`]es.
    pub fn read_batches(
        &self,
        opts: &SheetReadOptions,
    ) -> Result<(SheetSchema, Vec<OwnedBatch>), SheetError> {
        let sheet = self.read_sheet(opts)?;
        Ok(sheet_to_batches(&sheet, opts.has_header))
    }

    /// Builds a [`SheetTableSource`] (implementing [`MorselSource`] / `DynMorselSource`) over the
    /// selected worksheet.
    pub fn to_table_source(&self, opts: &SheetReadOptions) -> Result<SheetTableSource, SheetError> {
        let (schema, batches) = self.read_batches(opts)?;
        Ok(SheetTableSource::new(schema, batches))
    }

    /// Projects the workbook into a flat preorder [`TreeTape`] (`{ "<sheet>": [ <rows...> ] }`).
    ///
    /// When `opts.has_header` is `true`, each row is projected as an `Object` keyed by header name
    /// (falling back to Excel column letters for empty headers); otherwise each row is projected
    /// as an `Array` of typed scalars (`Date32`, `Timestamp64`, `Int`, `Float`, `Bool`, `Null`,
    /// `String`).
    pub fn to_tree_tape(&self, opts: &SheetReadOptions) -> Result<TreeTape<'static>, SheetError> {
        let wb = self.read_workbook(opts)?;
        workbook_to_tree_tape(&wb, opts.has_header)
    }

    /// Returns the active [`SheetLimits`] attached to this reader.
    #[inline]
    #[must_use]
    pub const fn limits(&self) -> SheetLimits {
        self.limits
    }
}

/// Columnar [`MorselSource`] streaming typed Arrow [`OwnedBatch`]es read from a spreadsheet sheet.
pub struct SheetTableSource {
    schema: SheetSchema,
    logical_schema: Vec<LogicalType>,
    batches: Arc<[OwnedBatch]>,
    predicates: Vec<ScanPredicate>,
    row_count: usize,
    next_idx: AtomicUsize,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SheetTableSource>();
};

impl SheetTableSource {
    /// Constructs a [`SheetTableSource`] from a resolved [`SheetSchema`] and [`OwnedBatch`]es.
    #[must_use]
    pub fn new(schema: SheetSchema, batches: Vec<OwnedBatch>) -> Self {
        let logical_schema = schema
            .columns
            .iter()
            .map(|c| c.logical_type.clone())
            .collect();
        let row_count = batches.iter().map(VectorBatch::len).sum();
        Self {
            schema,
            logical_schema,
            batches: Arc::from(batches),
            predicates: Vec::new(),
            row_count,
            next_idx: AtomicUsize::new(0),
        }
    }

    /// Attaches pushed [`ScanPredicate`] filters evaluated per batch during [`MorselSource`] scans.
    #[must_use]
    pub fn with_predicates(mut self, predicates: Vec<ScanPredicate>) -> Self {
        self.predicates = predicates;
        self
    }

    /// Returns the resolved [`SheetSchema`] (column names and Arrow [`LogicalType`]s).
    #[inline]
    #[must_use]
    pub fn sheet_schema(&self) -> &SheetSchema {
        &self.schema
    }

    /// Returns the total row count across all batches.
    #[inline]
    #[must_use]
    pub const fn row_count(&self) -> usize {
        self.row_count
    }

    /// Returns all materialized [`OwnedBatch`]es.
    #[inline]
    #[must_use]
    pub fn batches(&self) -> &[OwnedBatch] {
        &self.batches
    }

    /// Returns a projected [`SheetTableSource`] retaining only the requested zero-based columns.
    pub fn project(&self, projection: &[usize]) -> Result<Self, SheetError> {
        let ncols = self.schema.columns.len();
        let mut cols = Vec::with_capacity(projection.len());
        for &idx in projection {
            let col = self
                .schema
                .columns
                .get(idx)
                .ok_or(SheetError::InvalidFormat(
                    "projection column index out of bounds",
                ))?;
            cols.push(col.clone());
        }
        let mut proj_batches = Vec::with_capacity(self.batches.len());
        for b in self.batches.iter() {
            let mut pcols = Vec::with_capacity(projection.len());
            for &idx in projection {
                if idx >= ncols {
                    return Err(SheetError::InvalidFormat(
                        "projection column index out of bounds",
                    ));
                }
                pcols.push(b.columns[idx].clone());
            }
            proj_batches.push(VectorBatch {
                columns: pcols,
                sel: b.sel.clone(),
                raw_len: b.raw_len,
                batch_seq: b.batch_seq,
                batch_sub_seq: b.batch_sub_seq,
                outlier_mask: None,
                outlier_rows: None,
            });
        }
        Ok(Self::new(
            SheetSchema {
                sheet_name: self.schema.sheet_name.clone(),
                columns: cols,
                has_header: self.schema.has_header,
            },
            proj_batches,
        ))
    }
}

impl MorselSource<'static> for SheetTableSource {
    type Morsel = Option<usize>;
    type WorkerState = ();

    #[inline]
    fn schema(&self) -> &[LogicalType] {
        &self.logical_schema
    }

    #[inline]
    fn suggested_parallelism(&self) -> usize {
        self.batches.len().max(1)
    }

    #[inline]
    fn claim_morsel(&self) -> Option<Self::Morsel> {
        let idx = self.next_idx.fetch_add(1, Ordering::Relaxed);
        (idx < self.batches.len()).then_some(Some(idx))
    }

    #[inline]
    fn new_worker_state(&self) -> Self::WorkerState {}

    fn next_batch(
        &self,
        morsel: &mut Self::Morsel,
        _state: &mut Self::WorkerState,
        out: &mut VectorBatch<'static>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, SourceError> {
        if cancel.is_cancelled() {
            return Err(SheetError::Cancelled.into());
        }
        let Some(idx) = morsel.take() else {
            return Ok(false);
        };
        let mut batch = self.batches[idx].clone();
        if !self.predicates.is_empty() && !batch.is_empty() {
            let mut sel_buf = Vec::new();
            for pred in &self.predicates {
                if let Some(col) = batch.columns.get(pred.col) {
                    eval_column_predicate(
                        col,
                        &pred.op,
                        batch.sel.as_deref(),
                        batch.raw_len,
                        &mut sel_buf,
                    );
                    if sel_buf.is_empty() {
                        batch.sel = Some(Vec::new());
                        break;
                    }
                    batch.sel = Some(core::mem::take(&mut sel_buf));
                }
            }
        }
        *out = batch;
        Ok(!out.is_empty())
    }
}

/// Converts a [`SheetData`] into an inferred [`SheetSchema`] and chunked Arrow [`OwnedBatch`]es.
#[must_use]
pub fn sheet_to_batches(sheet: &SheetData, has_header: bool) -> (SheetSchema, Vec<OwnedBatch>) {
    let ncols = sheet.num_cols as usize;
    let data_start_row = u32::from(has_header && sheet.num_rows > 0);
    let data_rows = sheet.num_rows.saturating_sub(data_start_row) as usize;

    let mut col_names = Vec::with_capacity(ncols);
    for c in 0..ncols {
        let name = if has_header && sheet.num_rows > 0 {
            let s = cell_value_as_header(sheet.value_at(0, c as u32));
            if s.is_empty() {
                col_to_letters(c as u32)
            } else {
                s
            }
        } else {
            col_to_letters(c as u32)
        };
        col_names.push(name);
    }

    // Infer column LogicalTypes across data rows.
    let mut col_types = vec![LogicalType::Null; ncols];
    for (&coord, cd) in &sheet.cells {
        if coord.row < data_start_row {
            continue;
        }
        let ci = coord.col as usize;
        if ci < ncols {
            col_types[ci] = merge_logical_type(&col_types[ci], &cd.value);
        }
    }

    let columns: Vec<SheetColumn> = col_names
        .into_iter()
        .zip(col_types.iter().cloned())
        .map(|(name, logical_type)| SheetColumn { name, logical_type })
        .collect();
    let schema = SheetSchema {
        sheet_name: sheet.name.clone(),
        columns,
        has_header,
    };

    if data_rows == 0 || ncols == 0 {
        return (schema, Vec::new());
    }

    let mut batches = Vec::new();
    let mut batch_seq = 0u64;
    let mut row_off = 0usize;
    while row_off < data_rows {
        let chunk_len = (data_rows - row_off).min(BATCH_SIZE);
        let mut vecs = Vec::with_capacity(ncols);
        for (ci, ty) in col_types.iter().enumerate() {
            vecs.push(build_column_vector(
                sheet,
                data_start_row + row_off as u32,
                chunk_len,
                ci as u32,
                ty,
            ));
        }
        batches.push(VectorBatch {
            columns: vecs,
            sel: None,
            raw_len: chunk_len,
            batch_seq,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        });
        batch_seq += 1;
        row_off += chunk_len;
    }

    (schema, batches)
}

fn cell_value_as_header(v: &CellValue) -> String {
    match v {
        CellValue::Empty => String::new(),
        CellValue::Bool(true) => String::from("true"),
        CellValue::Bool(false) => String::from("false"),
        CellValue::Int(i) => format!("{i}"),
        CellValue::Float(f) => format!("{f}"),
        CellValue::Str(s) | CellValue::Error(s) => s.clone(),
        CellValue::Date(d) => format_date32_iso(*d),
        CellValue::Timestamp(us) => format_timestamp_us_iso(*us),
    }
}

fn merge_logical_type(cur: &LogicalType, val: &CellValue) -> LogicalType {
    let incoming = match val {
        CellValue::Empty => return cur.clone(),
        CellValue::Bool(_) => LogicalType::Bool,
        CellValue::Int(_) => LogicalType::Int64,
        CellValue::Float(_) => LogicalType::Float64,
        CellValue::Date(_) => LogicalType::Date32,
        CellValue::Timestamp(_) => LogicalType::Timestamp64 {
            unit: TimeUnit::Microsecond,
            tz_id: 0,
        },
        CellValue::Str(_) | CellValue::Error(_) => LogicalType::Utf8,
    };
    if *cur == LogicalType::Null {
        return incoming;
    }
    if *cur == incoming {
        return cur.clone();
    }
    match (cur, &incoming) {
        (LogicalType::Int64, LogicalType::Float64) | (LogicalType::Float64, LogicalType::Int64) => {
            LogicalType::Float64
        }
        (LogicalType::Date32, LogicalType::Timestamp64 { .. })
        | (LogicalType::Timestamp64 { .. }, LogicalType::Date32) => LogicalType::Timestamp64 {
            unit: TimeUnit::Microsecond,
            tz_id: 0,
        },
        _ => LogicalType::Utf8,
    }
}

fn build_column_vector(
    sheet: &SheetData,
    start_row: u32,
    len: usize,
    col: u32,
    ty: &LogicalType,
) -> ColumnVector<'static> {
    let mut validity = ValidityBitmap::all_valid(len);
    let mut any_null = false;

    match ty {
        LogicalType::Null => ColumnVector::with_validity(
            LogicalType::Null,
            ColumnData::Constant {
                value: crate::model::columnar::ScalarValue::Null,
                len,
            },
            Some(ValidityBitmap::all_null(len)),
        ),
        LogicalType::Bool => {
            let mut data = Vec::with_capacity(len);
            for i in 0..len {
                match sheet.value_at(start_row + i as u32, col) {
                    CellValue::Bool(b) => data.push(u8::from(*b)),
                    _ => {
                        data.push(0);
                        validity.set_null(i);
                        any_null = true;
                    }
                }
            }
            ColumnVector::with_validity(
                LogicalType::Bool,
                ColumnData::FlatBool(data),
                any_null.then_some(validity),
            )
        }
        LogicalType::Int64 => {
            let mut data = Vec::with_capacity(len);
            for i in 0..len {
                match sheet.value_at(start_row + i as u32, col) {
                    CellValue::Int(v) => data.push(*v),
                    _ => {
                        data.push(0);
                        validity.set_null(i);
                        any_null = true;
                    }
                }
            }
            ColumnVector::with_validity(
                LogicalType::Int64,
                ColumnData::FlatI64(data),
                any_null.then_some(validity),
            )
        }
        LogicalType::Float64 => {
            let mut data = Vec::with_capacity(len);
            for i in 0..len {
                match sheet.value_at(start_row + i as u32, col) {
                    CellValue::Float(v) => data.push(*v),
                    CellValue::Int(v) => data.push(*v as f64),
                    _ => {
                        data.push(0.0);
                        validity.set_null(i);
                        any_null = true;
                    }
                }
            }
            ColumnVector::with_validity(
                LogicalType::Float64,
                ColumnData::FlatF64(data),
                any_null.then_some(validity),
            )
        }
        LogicalType::Date32 => {
            let mut data = Vec::with_capacity(len);
            for i in 0..len {
                match sheet.value_at(start_row + i as u32, col) {
                    CellValue::Date(d) => data.push(*d),
                    _ => {
                        data.push(0);
                        validity.set_null(i);
                        any_null = true;
                    }
                }
            }
            ColumnVector::with_validity(
                LogicalType::Date32,
                ColumnData::FlatI32(data),
                any_null.then_some(validity),
            )
        }
        LogicalType::Timestamp64 { .. } => {
            let mut data = Vec::with_capacity(len);
            for i in 0..len {
                match sheet.value_at(start_row + i as u32, col) {
                    CellValue::Timestamp(us) => data.push(*us),
                    CellValue::Date(d) => data.push(i64::from(*d) * MICROS_PER_DAY),
                    _ => {
                        data.push(0);
                        validity.set_null(i);
                        any_null = true;
                    }
                }
            }
            ColumnVector::with_validity(
                ty.clone(),
                ColumnData::FlatI64(data),
                any_null.then_some(validity),
            )
        }
        _ => {
            let mut views = Vec::with_capacity(len);
            let mut slab = Vec::new();
            for i in 0..len {
                let v = sheet.value_at(start_row + i as u32, col);
                if matches!(v, CellValue::Empty) {
                    views.push(StringView::EMPTY);
                    validity.set_null(i);
                    any_null = true;
                } else {
                    let s = cell_value_as_header(v);
                    let bytes = s.as_bytes();
                    if let Some(inline) = StringView::try_new_inline(bytes) {
                        views.push(inline);
                    } else {
                        let off = slab.len() as u32;
                        slab.extend_from_slice(bytes);
                        views.push(StringView::new_outline(bytes, 0, off));
                    }
                }
            }
            let mut buffers = BufferBackingList::Empty;
            if !slab.is_empty() {
                let _ = buffers.push(BufferBacking::from_vec(slab));
            }
            ColumnVector::with_validity(
                LogicalType::Utf8,
                ColumnData::StringView { views, buffers },
                any_null.then_some(validity),
            )
        }
    }
}

/// Projects a [`WorkbookData`] into a flat preorder [`TreeTape`] (`{ "<sheet>": [ <rows...> ] }`).
pub fn workbook_to_tree_tape(
    wb: &WorkbookData,
    has_header: bool,
) -> Result<TreeTape<'static>, SheetError> {
    let mut sink = TapeSink::new(&[]);
    let mut regs = sink.init_regs();
    let mut act;
    (regs, act) = sink.on_open(regs, 0, NodeKind::Object, NodeRole::Value);
    if act != SinkAction::Continue {
        sink.finish_regs(regs);
        return Err(SheetError::OutOfMemory);
    }

    for sh in &wb.sheets {
        (regs, act) =
            sink.on_scalar_bytes(regs, sh.name.as_bytes(), NodeKind::String, NodeRole::Key, 0);
        if act != SinkAction::Continue {
            sink.finish_regs(regs);
            return Err(SheetError::OutOfMemory);
        }
        (regs, act) = sink.on_open(regs, 0, NodeKind::Array, NodeRole::Value);
        if act != SinkAction::Continue {
            sink.finish_regs(regs);
            return Err(SheetError::OutOfMemory);
        }

        let ncols = sh.num_cols;
        let data_start = u32::from(has_header && sh.num_rows > 0);
        let headers: Vec<String> = if has_header && sh.num_rows > 0 {
            (0..ncols)
                .map(|c| {
                    let h = cell_value_as_header(sh.value_at(0, c));
                    if h.is_empty() { col_to_letters(c) } else { h }
                })
                .collect()
        } else {
            Vec::new()
        };

        for r in data_start..sh.num_rows {
            if has_header {
                (regs, act) = sink.on_open(regs, 0, NodeKind::Object, NodeRole::Value);
                if act != SinkAction::Continue {
                    sink.finish_regs(regs);
                    return Err(SheetError::OutOfMemory);
                }
                for c in 0..ncols {
                    let h = &headers[c as usize];
                    (regs, act) = sink.on_scalar_bytes(
                        regs,
                        h.as_bytes(),
                        NodeKind::String,
                        NodeRole::Key,
                        0,
                    );
                    if act != SinkAction::Continue {
                        sink.finish_regs(regs);
                        return Err(SheetError::OutOfMemory);
                    }
                    (regs, act) = emit_cell_to_tape(&mut sink, regs, sh.value_at(r, c));
                    if act != SinkAction::Continue {
                        sink.finish_regs(regs);
                        return Err(SheetError::OutOfMemory);
                    }
                }
                (regs, act) = sink.on_close(regs, 0, NodeKind::Object);
            } else {
                (regs, act) = sink.on_open(regs, 0, NodeKind::Array, NodeRole::Value);
                if act != SinkAction::Continue {
                    sink.finish_regs(regs);
                    return Err(SheetError::OutOfMemory);
                }
                for c in 0..ncols {
                    (regs, act) = emit_cell_to_tape(&mut sink, regs, sh.value_at(r, c));
                    if act != SinkAction::Continue {
                        sink.finish_regs(regs);
                        return Err(SheetError::OutOfMemory);
                    }
                }
                (regs, act) = sink.on_close(regs, 0, NodeKind::Array);
            }
            if act != SinkAction::Continue {
                sink.finish_regs(regs);
                return Err(SheetError::OutOfMemory);
            }
        }

        (regs, act) = sink.on_close(regs, 0, NodeKind::Array);
        if act != SinkAction::Continue {
            sink.finish_regs(regs);
            return Err(SheetError::OutOfMemory);
        }
    }

    (regs, act) = sink.on_close(regs, 0, NodeKind::Object);
    sink.finish_regs(regs);
    if act != SinkAction::Continue {
        return Err(SheetError::OutOfMemory);
    }
    Ok(sink.finish(0)?)
}

fn emit_cell_to_tape<'a>(
    sink: &mut TapeSink<'a>,
    regs: <TapeSink<'a> as DemandSink>::Regs,
    val: &CellValue,
) -> (<TapeSink<'a> as DemandSink>::Regs, SinkAction) {
    match val {
        CellValue::Empty => sink.on_typed_scalar(regs, 0, 0, NodeKind::Null, NodeRole::Value, 0),
        CellValue::Bool(true) => {
            sink.on_typed_scalar(regs, 0, 0, NodeKind::True, NodeRole::Value, 0)
        }
        CellValue::Bool(false) => {
            sink.on_typed_scalar(regs, 0, 0, NodeKind::False, NodeRole::Value, 0)
        }
        CellValue::Int(i) => {
            sink.on_typed_scalar(regs, *i as u64, 0, NodeKind::Int, NodeRole::Value, 0)
        }
        CellValue::Float(f) => {
            sink.on_typed_scalar(regs, f.to_bits(), 0, NodeKind::Float, NodeRole::Value, 0)
        }
        CellValue::Date(d) => sink.on_typed_scalar(
            regs,
            i64::from(*d) as u64,
            0,
            NodeKind::Date32,
            NodeRole::Value,
            0,
        ),
        CellValue::Timestamp(us) => sink.on_typed_scalar(
            regs,
            *us as u64,
            (TimeUnit::Microsecond as u32) << 16,
            NodeKind::Timestamp64,
            NodeRole::Value,
            0,
        ),
        CellValue::Str(s) | CellValue::Error(s) => {
            sink.on_scalar_bytes(regs, s.as_bytes(), NodeKind::String, NodeRole::Value, 0)
        }
    }
}
