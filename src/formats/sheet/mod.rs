//! Streaming `.xlsx`/`.xlsm` (OOXML) and `.ods` (OpenDocument) spreadsheet reader, formula
//! engine, and surgical archive writeback (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

/// Proleptic Gregorian calendar, Excel 1900/1904 serial date conversion, and ISO-8601 parsing.
#[doc(hidden)]
pub mod dates;
/// Excel/ODS formula parser, evaluator, dependency DAG, cycle detector, and recalculator.
pub mod formula;
mod ods;
/// Surgical OOXML/ODS writeback and fresh `.xlsx`/`.ods` workbook writers.
mod write;
mod xlsx;
mod xml;

/// Streaming ZIP / ZIP64 archive reader and writer backed by [`crate::io::zip`].
#[doc(hidden)]
pub mod zip {
    use alloc::vec::Vec;

    pub use crate::io::zip::{METHOD_DEFLATE, METHOD_STORE, ZipEntry, crc32_ieee};

    use super::{SheetError, SheetLimits};

    /// Validated zero-copy ZIP / ZIP64 archive reader with spreadsheet error mapping.
    pub struct ZipArchive<'a>(pub(crate) crate::io::zip::ZipArchive<'a>);

    impl<'a> core::ops::Deref for ZipArchive<'a> {
        type Target = crate::io::zip::ZipArchive<'a>;
        #[inline]
        fn deref(&self) -> &Self::Target {
            &self.0
        }
    }

    impl<'a> ZipArchive<'a> {
        /// Opens and validates a ZIP or ZIP64 archive in `src` under `limits`.
        pub fn open(src: &'a [u8], limits: &SheetLimits) -> Result<Self, SheetError> {
            Ok(Self(crate::io::zip::ZipArchive::open(
                src,
                limits.zip_limits(),
            )?))
        }
        /// Reads, decompresses, and CRC-32-verifies `entry` under the archive budget.
        pub fn read_entry(&self, entry: &ZipEntry) -> Result<Vec<u8>, SheetError> {
            Ok(self.0.read_entry(entry)?)
        }
        /// Reads an entry by path name, returning `Ok(None)` if absent.
        pub fn read_entry_by_name(&self, name: &str) -> Result<Option<Vec<u8>>, SheetError> {
            Ok(self.0.read_entry_by_name(name)?)
        }
    }

    /// Streaming ZIP / ZIP64 archive writer with spreadsheet error mapping.
    #[derive(Default)]
    pub struct ZipWriter(crate::io::zip::ZipWriter);

    impl ZipWriter {
        /// Creates a new empty [`ZipWriter`].
        #[must_use]
        pub fn new() -> Self {
            Self::default()
        }
        /// Creates a new [`ZipWriter`] with pre-allocated output capacity.
        #[must_use]
        pub fn with_capacity(cap: usize) -> Self {
            Self(crate::io::zip::ZipWriter::with_capacity(cap))
        }
        /// Appends an uncompressed (`STORED`) entry.
        pub fn add_stored(&mut self, name: &str, data: &[u8]) -> Result<(), SheetError> {
            Ok(self.0.add_stored(name, data)?)
        }
        /// Appends a raw-DEFLATE compressed entry.
        pub fn add_deflated(&mut self, name: &str, data: &[u8]) -> Result<(), SheetError> {
            Ok(self.0.add_deflated(name, data)?)
        }
        /// Copies an untouched entry from `archive` byte-for-byte.
        pub fn copy_raw_entry(
            &mut self,
            archive: &ZipArchive<'_>,
            e: &ZipEntry,
        ) -> Result<(), SheetError> {
            Ok(self.0.copy_raw_entry(&archive.0, e)?)
        }
        /// Finalizes the ZIP archive and returns the finished bytes.
        pub fn finish(self) -> Result<Vec<u8>, SheetError> {
            Ok(self.0.finish()?)
        }
    }
}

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
use crate::io::zip::{ZipArchive as IoZipArchive, ZipError, ZipLimits};
use crate::model::columnar::{
    BATCH_SIZE, BufferBacking, BufferBackingList, ColumnData, ColumnVector, LogicalType,
    MorselSource, OwnedBatch, ScalarValue, ScanPredicate, StringView, TimeUnit, ValidityBitmap,
    VectorBatch, eval_column_predicate,
};
use crate::model::{
    DemandSink, NodeKind, NodeRole, ParseError, SinkAction, SourceError, SourceErrorKind, TapeSink,
    TreeTape,
};

use dates::{MICROS_PER_DAY, format_date32_iso, format_timestamp_us_iso};
use formula::recalculate_workbook;
use ods::{open_ods_content, parse_ods_content_xml, read_ods_batches_bytes};
use xlsx::{parse_workbook_meta, read_xlsx_single_sheet, read_xlsx_workbook};

pub use formula::{BinaryOp, CellRef, Expr, RecalcReport, UnaryOp, eval_expr, parse_formula};
pub use write::{
    CellEdit, PatchOptions, SheetBatchWriter, SheetTarget, patch_ods, patch_workbook, patch_xlsx,
    write_ods_batches, write_ods_workbook, write_xlsx_batches, write_xlsx_workbook,
};

/// Default cumulative decompression budget (`256 MiB`).
const DEFAULT_MAX_UNCOMPRESSED_BYTES: usize = 256 * 1024 * 1024;
/// Default maximum ZIP archive entries (`4096`).
const DEFAULT_MAX_ENTRIES: usize = 4096;
/// Default maximum XML element nesting depth (`256`).
const DEFAULT_MAX_XML_DEPTH: usize = 256;
/// Default maximum worksheet rows (`1_048_576`, matching Excel's limit).
const DEFAULT_MAX_ROWS: usize = 1_048_576;
/// Default maximum worksheet columns (`16_384`, matching Excel's XFD limit).
const DEFAULT_MAX_COLS: usize = 16_384;
/// Default maximum non-empty repeated cell expansions in ODS (`65_536`).
const DEFAULT_MAX_REPEAT_CELLS: usize = 65_536;
/// Default maximum formula expression nesting depth (`64`).
const DEFAULT_MAX_FORMULA_DEPTH: usize = 64;
/// Default maximum dense cells materialized during batch / tree-tape projection (`16_777_216`).
const DEFAULT_MAX_DENSE_CELLS: usize = 16_777_216;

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
            Self::InvalidZip(m) => write!(f, "invalid spreadsheet ZIP archive: {m}"),
            Self::InvalidXml(m) => write!(f, "invalid spreadsheet XML: {m}"),
            Self::InvalidFormat(m) => write!(f, "invalid spreadsheet format: {m}"),
            Self::Formula(m) => write!(f, "spreadsheet formula error: {m}"),
            Self::SheetNotFound(n) => write!(f, "worksheet not found: {n}"),
            Self::LimitExceeded(m) => write!(f, "spreadsheet safety limit exceeded: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported spreadsheet feature: {m}"),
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

impl From<ZipError> for SheetError {
    #[inline]
    fn from(err: ZipError) -> Self {
        match err {
            ZipError::Invalid(m) => Self::InvalidZip(m),
            ZipError::LimitExceeded(m) => Self::LimitExceeded(m),
            ZipError::Unsupported(m) => Self::Unsupported(m),
            ZipError::OutOfMemory => Self::OutOfMemory,
            ZipError::Io(e) => Self::Io(e),
        }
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
            _ => SourceErrorKind::Corrupt,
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
    /// Maximum dense grid cells (`rows * cols`) materialized by batch or tree-tape projection.
    pub max_dense_cells: usize,
}

impl SheetLimits {
    #[inline]
    pub(crate) const fn zip_limits(&self) -> ZipLimits {
        ZipLimits {
            max_uncompressed_bytes: self.max_uncompressed_bytes,
            max_entries: self.max_entries,
        }
    }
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
            max_dense_cells: DEFAULT_MAX_DENSE_CELLS,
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
    /// Re-evaluate formulas through the dependency DAG instead of trusting cached XML values.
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

/// Converts a zero-based column index (`0` -> `"A"`, `26` -> `"AA"`) to Excel column letters.
#[must_use]
fn col_to_letters(mut col: u32) -> String {
    let (mut buf, mut len) = ([0u8; 8], 0usize);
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

/// Parses Excel column letters (`"A"` -> `0`, `"XFD"` -> `16383`).
#[doc(hidden)]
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

/// Parses an Excel A1 reference (`"A1"`, `"$B$12"`, `"XFD1048576"`) into a [`CellCoord`].
#[doc(hidden)]
#[must_use]
pub fn parse_a1(s: &str) -> Option<CellCoord> {
    formula::parse_cell_ref_token(s, None).map(|c| CellCoord::new(c.row, c.col))
}

/// Formats a zero-based [`CellCoord`] as an Excel A1 reference (`(0, 0)` -> `"A1"`).
#[doc(hidden)]
#[must_use]
pub fn format_a1(coord: CellCoord) -> String {
    let mut out = col_to_letters(coord.col);
    out.push_str(&(u64::from(coord.row) + 1).to_string());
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
        self.num_rows = self.num_rows.max(row.saturating_add(1));
        self.num_cols = self.num_cols.max(col.saturating_add(1));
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
fn detect_format(bytes: &[u8], limits: &SheetLimits) -> Result<SheetFormat, SheetError> {
    let archive = IoZipArchive::open(bytes, limits.zip_limits())?;
    if archive.find_entry("xl/workbook.xml").is_some() {
        Ok(SheetFormat::Xlsx)
    } else if archive.find_entry("content.xml").is_some() {
        Ok(SheetFormat::Ods)
    } else {
        Err(SheetError::InvalidFormat(
            "ZIP archive is neither XLSX (missing xl/workbook.xml) nor ODS (missing content.xml)",
        ))
    }
}

/// Streaming reader for `.xlsx`, `.xlsm`, and `.ods` workbooks.
pub struct SheetReader<'a> {
    archive: IoZipArchive<'a>,
    format: SheetFormat,
    date_1904: bool,
    sheets: Vec<SheetInfo>,
    ods_content: Option<Vec<u8>>,
    limits: SheetLimits,
}

impl<'a> SheetReader<'a> {
    /// Opens an `.xlsx`, `.xlsm`, or `.ods` workbook with default [`SheetLimits`].
    pub fn open(bytes: &'a [u8]) -> Result<Self, SheetError> {
        Self::open_with_limits(bytes, SheetLimits::default())
    }

    /// Opens an `.xlsx`, `.xlsm`, or `.ods` workbook with explicit [`SheetLimits`].
    pub fn open_with_limits(bytes: &'a [u8], limits: SheetLimits) -> Result<Self, SheetError> {
        let archive = IoZipArchive::open(bytes, limits.zip_limits())?;
        let (format, date_1904, sheets, ods_content) =
            if archive.find_entry("xl/workbook.xml").is_some() {
                let (d, s) = parse_workbook_meta(&archive, &limits)?;
                (SheetFormat::Xlsx, d, s, None)
            } else if archive.find_entry("content.xml").is_some() {
                let (content, s) = open_ods_content(&archive, &limits)?;
                (SheetFormat::Ods, false, s, Some(content))
            } else {
                return Err(SheetError::InvalidFormat(
                    "ZIP archive is neither XLSX nor ODS",
                ));
            };
        Ok(Self {
            archive,
            format,
            date_1904,
            sheets,
            ods_content,
            limits,
        })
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
        let not_found = |req: String| {
            let names = self.sheet_names();
            if names.is_empty() {
                SheetError::SheetNotFound(format!("{req} (workbook has no sheets)"))
            } else {
                SheetError::SheetNotFound(format!("{req} (available: {})", names.join(", ")))
            }
        };
        match sel {
            SheetSelector::First => (!self.sheets.is_empty())
                .then_some(0)
                .ok_or_else(|| not_found(String::from("first sheet"))),
            SheetSelector::Index(i) => (*i < self.sheets.len())
                .then_some(*i)
                .ok_or_else(|| not_found(format!("index {i}"))),
            SheetSelector::Name(name) => self
                .sheets
                .iter()
                .position(|s| s.name.eq_ignore_ascii_case(name))
                .ok_or_else(|| not_found(name.clone())),
        }
    }

    fn ods_content_checked(&self, limits: &SheetLimits) -> Result<&[u8], SheetError> {
        let bytes = self
            .ods_content
            .as_deref()
            .ok_or(SheetError::InvalidFormat("ODS archive missing content.xml"))?;
        if bytes.len() > limits.max_uncompressed_bytes {
            return Err(SheetError::LimitExceeded(
                "ODS content.xml exceeds decompression budget",
            ));
        }
        Ok(bytes)
    }

    /// Reads all worksheets in the workbook (optionally evaluating formulas).
    pub fn read_workbook(&self, opts: &SheetReadOptions) -> Result<WorkbookData, SheetError> {
        let mut wb = match self.format {
            SheetFormat::Xlsx => {
                read_xlsx_workbook(&self.archive, opts.date_1904_override, &opts.limits)?
            }
            SheetFormat::Ods => {
                let bytes = self.ods_content_checked(&opts.limits)?;
                WorkbookData {
                    format: SheetFormat::Ods,
                    date_1904: false,
                    sheets: parse_ods_content_xml(bytes, None, &opts.limits)?,
                }
            }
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
            return Ok(self.read_workbook(opts)?.sheets.swap_remove(idx));
        }
        match self.format {
            SheetFormat::Xlsx => read_xlsx_single_sheet(
                &self.archive,
                &self.sheets[idx],
                opts.date_1904_override.unwrap_or(self.date_1904),
                &opts.limits,
            ),
            SheetFormat::Ods => {
                let bytes = self.ods_content_checked(&opts.limits)?;
                parse_ods_content_xml(bytes, Some(idx), &opts.limits)?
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
        if !opts.evaluate_formulas {
            let idx = self.resolve_sheet(&opts.sheet)?;
            match self.format {
                SheetFormat::Xlsx => {
                    return xlsx::read_xlsx_batches(
                        &self.archive,
                        &self.sheets[idx],
                        opts.date_1904_override.unwrap_or(self.date_1904),
                        opts.has_header,
                        &opts.limits,
                    );
                }
                SheetFormat::Ods => {
                    let bytes = self.ods_content_checked(&opts.limits)?;
                    return read_ods_batches_bytes(
                        bytes,
                        idx,
                        &self.sheets[idx].name,
                        opts.has_header,
                        &opts.limits,
                    );
                }
            }
        }
        let sheet = self.read_sheet(opts)?;
        sheet_to_batches(&sheet, opts.has_header, &opts.limits)
    }

    /// Builds a [`SheetTableSource`] over the selected worksheet.
    pub fn to_table_source(&self, opts: &SheetReadOptions) -> Result<SheetTableSource, SheetError> {
        let (schema, batches) = self.read_batches(opts)?;
        Ok(SheetTableSource::new(schema, batches))
    }

    /// Projects the workbook (or the single worksheet selected by `opts.sheet` when not
    /// [`SheetSelector::First`]) into a flat preorder [`TreeTape`] (`{ "<sheet>": [ <rows...> ] }`).
    pub fn to_tree_tape(&self, opts: &SheetReadOptions) -> Result<TreeTape<'static>, SheetError> {
        let wb = match opts.sheet {
            SheetSelector::First => self.read_workbook(opts)?,
            SheetSelector::Index(_) | SheetSelector::Name(_) => WorkbookData {
                format: self.format,
                sheets: vec![self.read_sheet(opts)?],
                date_1904: self.date_1904,
            },
        };
        workbook_to_tree_tape(&wb, opts.has_header, &opts.limits)
    }

    /// Parses an optional worksheet specifier (preferring a matching sheet name, falling back to
    /// a zero-based numeric index) into a [`SheetSelector`].
    #[must_use]
    pub fn select_sheet(&self, spec: Option<&str>) -> SheetSelector {
        let Some(name) = spec else {
            return SheetSelector::First;
        };
        let by_name = SheetSelector::Name(String::from(name));
        if self.resolve_sheet(&by_name).is_ok() {
            by_name
        } else if let Ok(idx) = name.parse::<usize>() {
            SheetSelector::Index(idx)
        } else {
            by_name
        }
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

    /// Returns the resolved [`SheetSchema`].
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
        let columns: Vec<_> = projection
            .iter()
            .map(|&idx| {
                self.schema
                    .columns
                    .get(idx)
                    .cloned()
                    .ok_or(SheetError::InvalidFormat("projection column out of bounds"))
            })
            .collect::<Result<_, _>>()?;
        let proj_batches = self
            .batches
            .iter()
            .map(|b| {
                let cols = projection.iter().map(|&i| b.columns[i].clone()).collect();
                make_batch(cols, b.raw_len, b.batch_seq, b.sel.clone())
            })
            .collect();
        Ok(Self::new(
            SheetSchema {
                sheet_name: self.schema.sheet_name.clone(),
                columns,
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
pub fn sheet_to_batches(
    sheet: &SheetData,
    has_header: bool,
    limits: &SheetLimits,
) -> Result<(SheetSchema, Vec<OwnedBatch>), SheetError> {
    let ncols = sheet.num_cols as usize;
    let data_start_row = u32::from(has_header && sheet.num_rows > 0);
    let data_rows = sheet.num_rows.saturating_sub(data_start_row) as usize;
    if (data_rows as u64).saturating_mul(ncols as u64) > limits.max_dense_cells as u64 {
        return Err(SheetError::LimitExceeded(
            "dense worksheet grid exceeds max_dense_cells budget",
        ));
    }
    let mut col_types = vec![LogicalType::Null; ncols];
    for (&coord, cd) in &sheet.cells {
        if coord.row >= data_start_row && (coord.col as usize) < ncols {
            col_types[coord.col as usize] =
                merge_logical_type(&col_types[coord.col as usize], &cd.value);
        }
    }
    let columns = col_types
        .iter()
        .enumerate()
        .map(|(c, logical_type)| SheetColumn {
            name: if has_header && sheet.num_rows > 0 {
                header_name(sheet, c as u32)
            } else {
                col_to_letters(c as u32)
            },
            logical_type: logical_type.clone(),
        })
        .collect();
    let schema = SheetSchema {
        sheet_name: sheet.name.clone(),
        columns,
        has_header,
    };
    if data_rows == 0 || ncols == 0 {
        return Ok((schema, Vec::new()));
    }
    let (mut batches, mut row_off) = (Vec::new(), 0usize);
    while row_off < data_rows {
        let chunk_len = (data_rows - row_off).min(BATCH_SIZE);
        let vecs = col_types
            .iter()
            .enumerate()
            .map(|(ci, ty)| {
                build_column_vector(
                    sheet,
                    data_start_row + row_off as u32,
                    chunk_len,
                    ci as u32,
                    ty,
                )
            })
            .collect();
        batches.push(make_batch(vecs, chunk_len, batches.len() as u64, None));
        row_off += chunk_len;
    }
    Ok((schema, batches))
}

pub(crate) fn make_batch(
    columns: Vec<ColumnVector<'static>>,
    raw_len: usize,
    batch_seq: u64,
    sel: Option<Vec<u32>>,
) -> OwnedBatch {
    VectorBatch {
        columns,
        sel,
        raw_len,
        batch_seq,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    }
}

pub(crate) fn format_cell_value(v: &CellValue, upper_bool: bool) -> String {
    match v {
        CellValue::Empty => String::new(),
        CellValue::Bool(b) => String::from(match (*b, upper_bool) {
            (true, true) => "TRUE",
            (false, true) => "FALSE",
            (true, false) => "true",
            (false, false) => "false",
        }),
        CellValue::Int(i) => format!("{i}"),
        CellValue::Float(f) => format!("{f}"),
        CellValue::Str(s) | CellValue::Error(s) => s.clone(),
        CellValue::Date(d) => format_date32_iso(*d),
        CellValue::Timestamp(us) => format_timestamp_us_iso(*us),
    }
}

fn header_name(sheet: &SheetData, col: u32) -> String {
    let s = format_cell_value(sheet.value_at(0, col), false);
    if s.is_empty() { col_to_letters(col) } else { s }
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
    if *cur == LogicalType::Null || *cur == incoming {
        return incoming;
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

fn build_flat_vec<T: Copy>(
    s: (&SheetData, u32, usize, u32),
    default: T,
    ty: LogicalType,
    wrap: fn(Vec<T>) -> ColumnData<'static>,
    extract: impl Fn(&CellValue) -> Option<T>,
) -> ColumnVector<'static> {
    let (sheet, start_row, len, col) = s;
    let (mut data, mut validity) = (Vec::with_capacity(len), None);
    for i in 0..len {
        if let Some(v) = extract(sheet.value_at(start_row + i as u32, col)) {
            data.push(v);
        } else {
            data.push(default);
            validity
                .get_or_insert_with(|| ValidityBitmap::all_valid(len))
                .set_null(i);
        }
    }
    ColumnVector::with_validity(ty, wrap(data), validity)
}

fn build_column_vector(
    sheet: &SheetData,
    start_row: u32,
    len: usize,
    col: u32,
    ty: &LogicalType,
) -> ColumnVector<'static> {
    let s = (sheet, start_row, len, col);
    macro_rules! flat {
        ($def:expr, $t:expr, $wrap:expr, $f:expr) => {
            build_flat_vec(s, $def, $t, $wrap, $f)
        };
    }
    match ty {
        LogicalType::Null => ColumnVector::new(
            LogicalType::Null,
            ColumnData::Constant {
                value: ScalarValue::Null,
                len,
            },
        ),
        LogicalType::Bool => flat!(0u8, LogicalType::Bool, ColumnData::FlatBool, |c| match c {
            CellValue::Bool(b) => Some(u8::from(*b)),
            _ => None,
        }),
        LogicalType::Int64 => flat!(0i64, LogicalType::Int64, ColumnData::FlatI64, |c| match c {
            CellValue::Int(x) => Some(*x),
            _ => None,
        }),
        LogicalType::Float64 => flat!(
            0.0,
            LogicalType::Float64,
            ColumnData::FlatF64,
            |c| match c {
                CellValue::Float(x) => Some(*x),
                CellValue::Int(x) => Some(*x as f64),
                _ => None,
            }
        ),
        LogicalType::Date32 => flat!(
            0i32,
            LogicalType::Date32,
            ColumnData::FlatI32,
            |c| match c {
                CellValue::Date(x) => Some(*x),
                _ => None,
            }
        ),
        LogicalType::Timestamp64 { .. } => {
            flat!(0i64, ty.clone(), ColumnData::FlatI64, |c| match c {
                CellValue::Timestamp(us) => Some(*us),
                CellValue::Date(d) => Some(i64::from(*d) * MICROS_PER_DAY),
                _ => None,
            })
        }
        _ => {
            let (mut views, mut slab, mut validity) = (Vec::with_capacity(len), Vec::new(), None);
            for i in 0..len {
                let v = sheet.value_at(start_row + i as u32, col);
                if matches!(v, CellValue::Empty) {
                    views.push(StringView::EMPTY);
                    validity
                        .get_or_insert_with(|| ValidityBitmap::all_valid(len))
                        .set_null(i);
                } else {
                    views.push(pack_sv(format_cell_value(v, false).as_bytes(), &mut slab));
                }
            }
            let buffers = if slab.is_empty() {
                BufferBackingList::Empty
            } else {
                BufferBackingList::One(BufferBacking::from_vec(slab))
            };
            ColumnVector::with_validity(
                LogicalType::Utf8,
                ColumnData::StringView { views, buffers },
                validity,
            )
        }
    }
}

pub(crate) fn pack_sv(b: &[u8], slab: &mut Vec<u8>) -> StringView {
    StringView::try_new_inline(b).unwrap_or_else(|| {
        let off = slab.len() as u32;
        slab.extend_from_slice(b);
        StringView::new_outline(b, 0, off)
    })
}

/// Projects a [`WorkbookData`] into a flat preorder [`TreeTape`] (`{ "<sheet>": [ <rows...> ] }`).
pub fn workbook_to_tree_tape(
    wb: &WorkbookData,
    has_header: bool,
    limits: &SheetLimits,
) -> Result<TreeTape<'static>, SheetError> {
    let max_bytes = limits.max_uncompressed_bytes;
    let mut total_cells = 0u64;
    let mut est_bytes = 16usize; // root Object node
    let mut sheet_headers: Vec<Vec<String>> = Vec::with_capacity(wb.sheets.len());
    for sh in &wb.sheets {
        let data_start = u32::from(has_header && sh.num_rows > 0);
        let data_rows = sh.num_rows.saturating_sub(data_start);
        let cells = u64::from(data_rows).saturating_mul(u64::from(sh.num_cols));
        total_cells = total_cells.saturating_add(cells);
        if total_cells > limits.max_dense_cells as u64 {
            return Err(SheetError::LimitExceeded(
                "workbook dense grid exceeds max_dense_cells budget",
            ));
        }
        let headers: Vec<String> = if has_header && sh.num_rows > 0 {
            (0..sh.num_cols).map(|c| header_name(sh, c)).collect()
        } else {
            Vec::new()
        };
        let header_row_bytes: usize = headers
            .iter()
            .map(|h| 16usize.saturating_add(h.len()))
            .fold(0, usize::saturating_add);
        let row_overhead = 16usize
            .saturating_add(header_row_bytes)
            .saturating_add((sh.num_cols as usize).saturating_mul(16));
        let sheet_est = (data_rows as usize)
            .checked_mul(row_overhead)
            .and_then(|b| b.checked_add(32usize.saturating_add(sh.name.len())))
            .ok_or(SheetError::LimitExceeded(
                "workbook tree tape exceeds byte budget",
            ))?;
        est_bytes = est_bytes
            .checked_add(sheet_est)
            .filter(|&b| b <= max_bytes)
            .ok_or(SheetError::LimitExceeded(
                "workbook tree tape exceeds byte budget",
            ))?;
        sheet_headers.push(headers);
    }

    struct Em {
        sink: TapeSink<'static>,
        regs: <TapeSink<'static> as DemandSink>::Regs,
        emitted_bytes: usize,
        max_bytes: usize,
    }
    impl Em {
        fn charge(&mut self, bytes: usize) -> Result<(), SheetError> {
            let next = self.emitted_bytes.saturating_add(bytes);
            if next > self.max_bytes {
                self.sink.finish_regs(self.regs);
                return Err(SheetError::LimitExceeded(
                    "workbook tree tape exceeds byte budget",
                ));
            }
            self.emitted_bytes = next;
            Ok(())
        }
        fn ok(
            &mut self,
            r: (<TapeSink<'static> as DemandSink>::Regs, SinkAction),
        ) -> Result<(), SheetError> {
            self.regs = r.0;
            if r.1 == SinkAction::Continue {
                Ok(())
            } else {
                self.sink.finish_regs(self.regs);
                Err(SheetError::OutOfMemory)
            }
        }
        fn open(&mut self, k: NodeKind) -> Result<(), SheetError> {
            self.charge(16)?;
            let r = self.sink.on_open(self.regs, 0, k, NodeRole::Value);
            self.ok(r)
        }
        fn close(&mut self, k: NodeKind) -> Result<(), SheetError> {
            let r = self.sink.on_close(self.regs, 0, k);
            self.ok(r)
        }
        fn text(&mut self, s: &str, role: NodeRole) -> Result<(), SheetError> {
            self.charge(16usize.saturating_add(s.len()))?;
            let r = self
                .sink
                .on_scalar_bytes(self.regs, s.as_bytes(), NodeKind::String, role, 0);
            self.ok(r)
        }
        fn scalar(&mut self, d: u64, aux: u32, k: NodeKind) -> Result<(), SheetError> {
            self.charge(16)?;
            let r = self
                .sink
                .on_typed_scalar(self.regs, d, aux, k, NodeRole::Value, 0);
            self.ok(r)
        }
    }

    let mut sink = TapeSink::new(&[]);
    let regs = sink.init_regs();
    let mut em = Em {
        sink,
        regs,
        emitted_bytes: 0,
        max_bytes,
    };
    em.open(NodeKind::Object)?;
    for (sh, headers) in wb.sheets.iter().zip(sheet_headers.iter()) {
        em.text(&sh.name, NodeRole::Key)?;
        em.open(NodeKind::Array)?;
        let data_start = u32::from(has_header && sh.num_rows > 0);
        let row_kind = if has_header {
            NodeKind::Object
        } else {
            NodeKind::Array
        };
        for row in data_start..sh.num_rows {
            em.open(row_kind)?;
            for col in 0..sh.num_cols {
                if has_header {
                    em.text(&headers[col as usize], NodeRole::Key)?;
                }
                match sh.value_at(row, col) {
                    CellValue::Empty => em.scalar(0, 0, NodeKind::Null)?,
                    CellValue::Bool(b) => {
                        em.scalar(0, 0, if *b { NodeKind::True } else { NodeKind::False })?;
                    }
                    CellValue::Int(i) => em.scalar(*i as u64, 0, NodeKind::Int)?,
                    CellValue::Float(f) => em.scalar(f.to_bits(), 0, NodeKind::Float)?,
                    CellValue::Date(d) => em.scalar(i64::from(*d) as u64, 0, NodeKind::Date32)?,
                    CellValue::Timestamp(us) => em.scalar(
                        *us as u64,
                        (TimeUnit::Microsecond as u32) << 16,
                        NodeKind::Timestamp64,
                    )?,
                    CellValue::Str(s) | CellValue::Error(s) => em.text(s, NodeRole::Value)?,
                }
            }
            em.close(row_kind)?;
        }
        em.close(NodeKind::Array)?;
    }
    em.close(NodeKind::Object)?;
    em.sink.finish_regs(em.regs);
    Ok(em.sink.finish(0)?)
}
