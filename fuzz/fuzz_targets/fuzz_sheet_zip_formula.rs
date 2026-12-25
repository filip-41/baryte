#![no_main]

use arbitrary::{Arbitrary, Unstructured};
use libfuzzer_sys::fuzz_target;
use stury::formats::sheet::formula::{
    eval_expr, normalize_formula, parse_formula, recalculate_workbook,
};
use stury::formats::sheet::zip::ZipArchive;
use stury::formats::sheet::{
    CellCoord, CellData, CellEdit, CellValue, PatchOptions, SheetData, SheetFormat, SheetLimits,
    SheetReadOptions, SheetReader, SheetSelector, SheetTarget, WorkbookData, letters_to_col,
    parse_a1, patch_ods, patch_workbook, patch_xlsx, sheet_to_batches, workbook_to_tree_tape,
    write_ods_workbook, write_xlsx_workbook,
};

const MAX_FUZZ_INPUT: usize = 65_536;

fn truncate_utf8(s: &mut String, max_bytes: usize) {
    if s.len() > max_bytes {
        let mut end = max_bytes;
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        s.truncate(end);
    }
}

/// Tight DoS / memory limits so fuzz iterations stay fast and bounded without OOM.
const FUZZ_SHEET_LIMITS: SheetLimits = SheetLimits {
    max_uncompressed_bytes: 256 * 1024,
    max_entries: 64,
    max_xml_depth: 32,
    max_rows: 128,
    max_cols: 32,
    max_repeat_cells: 256,
    max_formula_depth: 24,
    max_dense_cells: 2_048,
};

#[derive(Debug, Arbitrary)]
enum FuzzCellVal {
    Empty,
    Bool(bool),
    Int(i32),
    Float(f64),
    Str(String),
    Date(i16),
    Timestamp(i32),
    Error(u8),
}

impl FuzzCellVal {
    fn into_cell_value(self) -> CellValue {
        match self {
            Self::Empty => CellValue::Empty,
            Self::Bool(b) => CellValue::Bool(b),
            Self::Int(n) => CellValue::Int(i64::from(n)),
            Self::Float(f) => CellValue::Float(if f.is_finite() { f } else { 0.0 }),
            Self::Str(mut s) => {
                truncate_utf8(&mut s, 48);
                CellValue::Str(s)
            }
            Self::Date(d) => CellValue::Date(i32::from(d)),
            Self::Timestamp(us) => CellValue::Timestamp(i64::from(us) * 1_000_000),
            Self::Error(k) => CellValue::Error(
                match k % 6 {
                    0 => "#DIV/0!",
                    1 => "#REF!",
                    2 => "#VALUE!",
                    3 => "#NAME?",
                    4 => "#N/A",
                    _ => "#CYCLE!",
                }
                .to_string(),
            ),
        }
    }
}

#[derive(Debug, Arbitrary)]
struct FuzzCellSpec {
    row: u8,
    col: u8,
    val: FuzzCellVal,
    formula: Option<String>,
}

#[derive(Debug, Arbitrary)]
struct FuzzEditSpec {
    sheet_idx: u8,
    use_name: bool,
    row: u8,
    col: u8,
    kind: u8,
    val: FuzzCellVal,
    formula: String,
}

impl FuzzEditSpec {
    fn into_cell_edit(self, sheet_names: &[&str]) -> CellEdit {
        let sheet = if self.use_name && !sheet_names.is_empty() {
            SheetTarget::Name(
                sheet_names[(self.sheet_idx as usize) % sheet_names.len()].to_string(),
            )
        } else {
            SheetTarget::Index(usize::from(self.sheet_idx % 4))
        };
        let coord = CellCoord::new(u32::from(self.row % 16), u32::from(self.col % 8));
        match self.kind % 3 {
            0 => CellEdit::SetValue {
                sheet,
                coord,
                value: self.val.into_cell_value(),
            },
            1 => {
                let mut f = self.formula;
                truncate_utf8(&mut f, 64);
                CellEdit::SetFormula {
                    sheet,
                    coord,
                    formula: f,
                }
            }
            _ => CellEdit::ClearCell { sheet, coord },
        }
    }
}

fn exercise_archive_bytes(bytes: &[u8], flags: u8, edits: &[CellEdit]) {
    // 1. Direct ZIP64 archive opening + bounded entry decompression.
    if let Ok(archive) = ZipArchive::open(bytes, &FUZZ_SHEET_LIMITS) {
        for entry in archive.entries().iter().take(8) {
            let _ = archive.read_entry(entry);
        }
    }

    // 2. SheetReader on arbitrary / mutated archive bytes.
    if let Ok(reader) = SheetReader::open_with_limits(bytes, FUZZ_SHEET_LIMITS) {
        let _ = reader.format();
        let _ = reader.date_1904();
        let names = reader.sheet_names();
        let sel = match (flags >> 1) & 3 {
            0 => SheetSelector::First,
            1 => SheetSelector::Index(usize::from(flags & 1)),
            2 if !names.is_empty() => SheetSelector::Name(names[0].to_string()),
            _ => SheetSelector::Name(String::from("MissingSheet")),
        };
        let opts = SheetReadOptions {
            sheet: sel,
            has_header: (flags & 1) != 0,
            evaluate_formulas: (flags & 8) != 0,
            date_1904_override: match (flags >> 4) & 3 {
                1 => Some(true),
                2 => Some(false),
                _ => None,
            },
            limits: FUZZ_SHEET_LIMITS,
        };
        if let Ok(mut wb) = reader.read_workbook(&opts) {
            let _ = workbook_to_tree_tape(&wb, opts.has_header, &FUZZ_SHEET_LIMITS);
            for sh in wb.sheets.iter().take(2) {
                let _ = sheet_to_batches(sh, opts.has_header, &FUZZ_SHEET_LIMITS);
            }
            let _ = recalculate_workbook(&mut wb, None, &FUZZ_SHEET_LIMITS);
        }
        let _ = reader.read_batches(&opts);
        let _ = reader.to_tree_tape(&opts);
    }

    // 3. Direct surgical patchers (`patch_xlsx`, `patch_ods`, `patch_workbook`) on arbitrary bytes.
    let patch_opts = PatchOptions {
        recalculate: (flags & 4) != 0,
        limits: FUZZ_SHEET_LIMITS,
    };
    if let Ok(patched) = patch_xlsx(bytes, edits, &patch_opts) {
        let _ = SheetReader::open_with_limits(&patched, FUZZ_SHEET_LIMITS);
    }
    if let Ok(patched) = patch_ods(bytes, edits, &patch_opts) {
        let _ = SheetReader::open_with_limits(&patched, FUZZ_SHEET_LIMITS);
    }
    let _ = patch_workbook(bytes, edits, &patch_opts);
}

fn build_synthetic_workbook(u: &mut Unstructured<'_>, fmt: SheetFormat) -> WorkbookData {
    let mut wb = WorkbookData::new(fmt);
    wb.date_1904 = bool::arbitrary(u).unwrap_or(false);
    let num_sheets = usize::from(u8::arbitrary(u).unwrap_or(1) % 2) + 1;
    for si in 0..num_sheets {
        let mut sh = SheetData::new(if si == 0 { "Sheet1" } else { "Data 2" });
        let ncells = usize::from(u8::arbitrary(u).unwrap_or(0) % 10);
        for _ in 0..ncells {
            let Ok(spec) = FuzzCellSpec::arbitrary(u) else {
                break;
            };
            let row = u32::from(spec.row % 12);
            let col = u32::from(spec.col % 6);
            let val = spec.val.into_cell_value();
            let cell = match spec.formula {
                Some(mut f) => {
                    truncate_utf8(&mut f, 64);
                    CellData::formula(f, val)
                }
                None => CellData::value(val),
            };
            sh.set(row, col, cell);
        }
        wb.sheets.push(sh);
    }
    wb
}

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > MAX_FUZZ_INPUT {
        return;
    }

    let flags = data[0];
    let default_edits = [
        CellEdit::SetValue {
            sheet: SheetTarget::Index(0),
            coord: CellCoord::new(0, 0),
            value: CellValue::Int(42),
        },
        CellEdit::SetFormula {
            sheet: SheetTarget::Index(0),
            coord: CellCoord::new(1, 0),
            formula: String::from("SUM(A1:B2)"),
        },
        CellEdit::ClearCell {
            sheet: SheetTarget::Index(0),
            coord: CellCoord::new(0, 1),
        },
    ];

    // Path A: Always exercise raw input as ZIP / XLSX / ODS archive + patchers.
    exercise_archive_bytes(data, flags, &default_edits);

    // Path B: Formula parser + A1 coordinate helpers on arbitrary UTF-8 / lossy text.
    let formula_slice = &data[..data.len().min(512)];
    let formula_cow = String::from_utf8_lossy(formula_slice);
    let normalized = normalize_formula(&formula_cow);
    let _ = parse_a1(&formula_cow);
    let _ = letters_to_col(&formula_cow);
    let parsed_raw_expr = parse_formula(&formula_cow, FUZZ_SHEET_LIMITS.max_formula_depth);
    let _ = parse_formula(&normalized, FUZZ_SHEET_LIMITS.max_formula_depth);

    // Path C: Structured workbook + formula evaluation + recalculation + round-trip XLSX/ODS
    // generation, mutation, reading, and surgical patching.
    let mut u = Unstructured::new(&data[1..]);
    let fmt = if (flags & 0x40) == 0 {
        SheetFormat::Xlsx
    } else {
        SheetFormat::Ods
    };
    let mut wb = build_synthetic_workbook(&mut u, fmt);

    if let Ok(ref expr) = parsed_raw_expr {
        let _ = eval_expr(expr, &wb, 0);
    }

    let _ = recalculate_workbook(&mut wb, None, &FUZZ_SHEET_LIMITS);
    let dirty = [
        (0usize, CellCoord::new(0, 0)),
        (0usize, CellCoord::new(1, 1)),
    ];
    let _ = recalculate_workbook(&mut wb, Some(&dirty), &FUZZ_SHEET_LIMITS);
    let _ = workbook_to_tree_tape(&wb, (flags & 1) != 0, &FUZZ_SHEET_LIMITS);
    if let Some(sh0) = wb.sheets.first() {
        let _ = sheet_to_batches(sh0, (flags & 1) != 0, &FUZZ_SHEET_LIMITS);
    }

    // Build structured edits for surgical patching.
    let sheet_names: Vec<&str> = wb.sheets.iter().map(|s| s.name.as_str()).collect();
    let mut edits = Vec::new();
    let nedits = usize::from(u8::arbitrary(&mut u).unwrap_or(1) % 4);
    for _ in 0..nedits {
        if let Ok(e) = FuzzEditSpec::arbitrary(&mut u) {
            edits.push(e.into_cell_edit(&sheet_names));
        }
    }

    // Emit valid XLSX or ODS bytes, optionally flip a few bytes to hit corrupt-archive corners,
    // and exercise SheetReader + patch_xlsx / patch_ods end-to-end.
    let generated = match fmt {
        SheetFormat::Xlsx => write_xlsx_workbook(&wb),
        SheetFormat::Ods => write_ods_workbook(&wb),
    };
    if let Ok(mut archive_bytes) = generated {
        if archive_bytes.len() <= MAX_FUZZ_INPUT {
            exercise_archive_bytes(&archive_bytes, flags, &edits);
            // Also fuzz a lightly mutated copy of the valid archive.
            if !archive_bytes.is_empty()
                && let Ok(mut_pos) = u16::arbitrary(&mut u)
                && let Ok(mut_xor) = u8::arbitrary(&mut u)
                && mut_xor != 0
            {
                let idx = (mut_pos as usize) % archive_bytes.len();
                archive_bytes[idx] ^= mut_xor;
                exercise_archive_bytes(&archive_bytes, flags ^ 4, &edits);
            }
        }
    }
});
