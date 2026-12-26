//! Aligned terminal table renderer (`--table` / `--to table`) with Unicode/ASCII borders,
//! zero-dep CJK/emoji display width, right-aligned numbers, dimmed `null`, `COLUMNS` width
//! clamping, and bounded 256-row width sampling with streaming tail.

#![forbid(unsafe_code)]

use std::env;
use std::fmt::Write as _;

use stury::host::{ByteWrite, IoError};
use stury::model::columnar::{OwnedBatch, ScalarValue};

use super::out::compact_json_scalar;

const SAMPLE_ROWS: usize = 256;
const DEFAULT_COLUMNS: usize = 120;
const MIN_COL_WIDTH: usize = 4;

#[derive(Clone, Copy)]
struct Borders {
    tl: &'static str,
    tm: &'static str,
    tr: &'static str,
    ml: &'static str,
    mm: &'static str,
    mr: &'static str,
    bl: &'static str,
    bm: &'static str,
    br: &'static str,
    h: &'static str,
    v: &'static str,
    ellip: &'static str,
}

const UNICODE_BORDERS: Borders = Borders {
    tl: "┌",
    tm: "┬",
    tr: "┐",
    ml: "├",
    mm: "┼",
    mr: "┤",
    bl: "└",
    bm: "┴",
    br: "┘",
    h: "─",
    v: "│",
    ellip: "…",
};

const ASCII_BORDERS: Borders = Borders {
    tl: "+",
    tm: "+",
    tr: "+",
    ml: "+",
    mm: "+",
    mr: "+",
    bl: "+",
    bm: "+",
    br: "+",
    h: "-",
    v: "|",
    ellip: "...",
};

fn use_unicode_borders() -> bool {
    for var in ["LC_ALL", "LC_CTYPE", "LANG"] {
        if let Ok(val) = env::var(var)
            && !val.is_empty()
        {
            let up = val.to_ascii_uppercase();
            return up.contains("UTF-8") || up.contains("UTF8");
        }
    }
    true
}

fn terminal_width() -> usize {
    env::var("COLUMNS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&w| w >= 20)
        .unwrap_or(DEFAULT_COLUMNS)
}

#[inline]
const fn char_width(ch: char) -> usize {
    let cp = ch as u32;
    if cp < 0x20 || cp == 0x7F {
        return 0;
    }
    if matches!(
        cp,
        0x0300..=0x036F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE20..=0xFE2F
            | 0x200B..=0x200F
            | 0xFE00..=0xFE0F
            | 0xFEFF
    ) {
        return 0;
    }
    if matches!(
        cp,
        0x1100..=0x115F
            | 0x2329..=0x232A
            | 0x2E80..=0x303E
            | 0x3040..=0xA4CF
            | 0xAC00..=0xD7A3
            | 0xF900..=0xFAFF
            | 0xFE10..=0xFE19
            | 0xFE30..=0xFE6F
            | 0xFF00..=0xFF60
            | 0xFFE0..=0xFFE6
            | 0x1F300..=0x1FAFF
            | 0x20000..=0x3FFFD
    ) {
        return 2;
    }
    1
}

pub(crate) fn display_width(s: &str) -> usize {
    s.chars().map(char_width).sum()
}

fn truncate_to_width(s: &str, max_w: usize, ellip: &str) -> String {
    if display_width(s) <= max_w {
        return s.to_owned();
    }
    let ew = display_width(ellip);
    if max_w <= ew {
        return ellip.chars().take(max_w).collect();
    }
    let target = max_w - ew;
    let mut out = String::new();
    let mut w = 0usize;
    for ch in s.chars() {
        let cw = char_width(ch);
        if w + cw > target {
            break;
        }
        out.push(ch);
        w += cw;
    }
    out.push_str(ellip);
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CellKind {
    Null,
    Number,
    Bool,
    Text,
}

struct Cell {
    text: String,
    kind: CellKind,
}

fn format_cell(v: &ScalarValue) -> Cell {
    match v {
        ScalarValue::Null | ScalarValue::Absent => Cell {
            text: "null".into(),
            kind: CellKind::Null,
        },
        ScalarValue::Bool(b) => Cell {
            text: if *b { "true" } else { "false" }.into(),
            kind: CellKind::Bool,
        },
        ScalarValue::Int32(n) => Cell {
            text: n.to_string(),
            kind: CellKind::Number,
        },
        ScalarValue::Int64(n) => Cell {
            text: n.to_string(),
            kind: CellKind::Number,
        },
        ScalarValue::UInt64(n) => Cell {
            text: n.to_string(),
            kind: CellKind::Number,
        },
        ScalarValue::Float64(f) => {
            if f.is_finite() {
                Cell {
                    text: format!("{f}"),
                    kind: CellKind::Number,
                }
            } else {
                Cell {
                    text: "null".into(),
                    kind: CellKind::Null,
                }
            }
        }
        ScalarValue::Decimal128 { value, scale, .. } => {
            let text = if *scale == 0 || *value == 0 {
                value.to_string()
            } else if *scale < 0 {
                let mut out = value.to_string();
                for _ in 0..(*scale).unsigned_abs() {
                    out.push('0');
                }
                out
            } else {
                let s = *scale as usize;
                let neg = *value < 0;
                let digits = value.unsigned_abs().to_string();
                let mut out = if neg {
                    String::from("-")
                } else {
                    String::new()
                };
                if digits.len() <= s {
                    out.push_str("0.");
                    for _ in 0..(s - digits.len()) {
                        out.push('0');
                    }
                    out.push_str(&digits);
                } else {
                    let split = digits.len() - s;
                    out.push_str(&digits[..split]);
                    out.push('.');
                    out.push_str(&digits[split..]);
                }
                out
            };
            Cell {
                text,
                kind: CellKind::Number,
            }
        }
        ScalarValue::Utf8(s) => Cell {
            text: s.replace('\n', "\\n").replace('\r', "\\r"),
            kind: CellKind::Text,
        },
        other => Cell {
            text: compact_json_scalar(other),
            kind: CellKind::Text,
        },
    }
}

/// Streaming aligned table writer: buffers up to 256 rows to measure column widths, then
/// flushes header + sampled rows and streams remaining rows in O(1) RAM.
pub(crate) struct TableRenderer {
    headers: Vec<String>,
    widths: Vec<usize>,
    sample: Vec<Vec<Cell>>,
    started: bool,
    total_rows: u64,
    color: bool,
    borders: Borders,
    max_width: usize,
}

impl TableRenderer {
    pub(crate) fn new(headers: Vec<String>, color: bool) -> Self {
        let widths = headers.iter().map(|h| display_width(h)).collect();
        Self {
            headers,
            widths,
            sample: Vec::new(),
            started: false,
            total_rows: 0,
            color,
            borders: if use_unicode_borders() {
                UNICODE_BORDERS
            } else {
                ASCII_BORDERS
            },
            max_width: terminal_width(),
        }
    }

    pub(crate) fn push_row(
        &mut self,
        values: &[ScalarValue],
        out: &mut dyn ByteWrite,
    ) -> Result<(), IoError> {
        let cells: Vec<Cell> = values.iter().map(format_cell).collect();
        self.total_rows += 1;
        if self.started {
            return self.write_data_row(&cells, out);
        }
        for (i, c) in cells.iter().enumerate() {
            if i >= self.widths.len() {
                self.headers.push(format!("col_{i}"));
                self.widths.push(display_width(&self.headers[i]));
            }
            self.widths[i] = self.widths[i].max(display_width(&c.text));
        }
        self.sample.push(cells);
        if self.sample.len() >= SAMPLE_ROWS {
            self.flush_header_and_sample(out)?;
        }
        Ok(())
    }

    pub(crate) fn push_batch(
        &mut self,
        batch: &OwnedBatch,
        out: &mut dyn ByteWrite,
    ) -> Result<(), IoError> {
        let mut row = Vec::with_capacity(batch.columns.len());
        for r in 0..batch.len() {
            let p = batch.sel.as_ref().map_or(r, |s| s[r] as usize);
            row.clear();
            for c in &batch.columns {
                row.push(c.slice_row_typed_scalar(p));
            }
            self.push_row(&row, out)?;
        }
        Ok(())
    }

    pub(crate) fn finish(mut self, out: &mut dyn ByteWrite) -> Result<(), IoError> {
        if self.headers.is_empty() && self.sample.is_empty() {
            return out.write_all(b"(0 rows)\n");
        }
        if !self.started {
            self.flush_header_and_sample(out)?;
        }
        self.write_rule(self.borders.bl, self.borders.bm, self.borders.br, out)?;
        let footer = if self.total_rows == 1 {
            "(1 row)\n".to_owned()
        } else {
            format!("({} rows)\n", self.total_rows)
        };
        if self.color {
            out.write_all(b"\x1b[2m")?;
            out.write_all(footer.as_bytes())?;
            out.write_all(b"\x1b[0m")
        } else {
            out.write_all(footer.as_bytes())
        }
    }

    fn clamp_widths(&mut self) {
        let ncols = self.widths.len();
        if ncols == 0 {
            return;
        }
        // Overhead: left/right border + per-col 2 padding + (ncols - 1) separators = 3*ncols + 1.
        let overhead = ncols * 3 + 1;
        let budget = self.max_width.saturating_sub(overhead);
        let min_w = if budget >= ncols * MIN_COL_WIDTH {
            MIN_COL_WIDTH
        } else {
            (budget / ncols).max(1)
        };
        let target = budget.max(ncols * min_w);
        let sum: usize = self.widths.iter().sum();
        if sum <= target {
            return;
        }
        let mut excess = sum - target;
        while excess > 0 {
            let Some((idx, &max_w)) = self.widths.iter().enumerate().max_by_key(|&(_, w)| *w)
            else {
                break;
            };
            if max_w <= min_w {
                break;
            }
            self.widths[idx] -= 1;
            excess -= 1;
        }
    }

    fn flush_header_and_sample(&mut self, out: &mut dyn ByteWrite) -> Result<(), IoError> {
        self.clamp_widths();
        self.started = true;
        self.write_rule(self.borders.tl, self.borders.tm, self.borders.tr, out)?;
        self.write_header_row(out)?;
        self.write_rule(self.borders.ml, self.borders.mm, self.borders.mr, out)?;
        let rows = std::mem::take(&mut self.sample);
        for row in &rows {
            self.write_data_row(row, out)?;
        }
        Ok(())
    }

    fn write_rule(
        &self,
        left: &str,
        mid: &str,
        right: &str,
        out: &mut dyn ByteWrite,
    ) -> Result<(), IoError> {
        let mut line = String::new();
        line.push_str(left);
        for (i, &w) in self.widths.iter().enumerate() {
            if i > 0 {
                line.push_str(mid);
            }
            for _ in 0..(w + 2) {
                line.push_str(self.borders.h);
            }
        }
        line.push_str(right);
        line.push('\n');
        out.write_all(line.as_bytes())
    }

    fn write_header_row(&self, out: &mut dyn ByteWrite) -> Result<(), IoError> {
        let mut line = String::new();
        line.push_str(self.borders.v);
        for (i, &w) in self.widths.iter().enumerate() {
            let h = self.headers.get(i).map_or("", String::as_str);
            let txt = truncate_to_width(h, w, self.borders.ellip);
            let pad = w.saturating_sub(display_width(&txt));
            line.push(' ');
            if self.color {
                let _ = write!(line, "\x1b[1;36m{txt}\x1b[0m");
            } else {
                line.push_str(&txt);
            }
            for _ in 0..pad {
                line.push(' ');
            }
            line.push(' ');
            line.push_str(self.borders.v);
        }
        line.push('\n');
        out.write_all(line.as_bytes())
    }

    fn write_data_row(&self, cells: &[Cell], out: &mut dyn ByteWrite) -> Result<(), IoError> {
        let mut line = String::new();
        line.push_str(self.borders.v);
        for (i, &w) in self.widths.iter().enumerate() {
            let (txt, kind) = match cells.get(i) {
                Some(c) => (truncate_to_width(&c.text, w, self.borders.ellip), c.kind),
                None => (
                    truncate_to_width("null", w, self.borders.ellip),
                    CellKind::Null,
                ),
            };
            let pad = w.saturating_sub(display_width(&txt));
            line.push(' ');
            if kind == CellKind::Number {
                for _ in 0..pad {
                    line.push(' ');
                }
                if self.color {
                    let _ = write!(line, "\x1b[33m{txt}\x1b[0m");
                } else {
                    line.push_str(&txt);
                }
            } else {
                match (self.color, kind) {
                    (true, CellKind::Null) => {
                        let _ = write!(line, "\x1b[2m{txt}\x1b[0m");
                    }
                    (true, CellKind::Bool) => {
                        let _ = write!(line, "\x1b[35m{txt}\x1b[0m");
                    }
                    _ => line.push_str(&txt),
                }
                for _ in 0..pad {
                    line.push(' ');
                }
            }
            line.push(' ');
            line.push_str(self.borders.v);
        }
        line.push('\n');
        out.write_all(line.as_bytes())
    }
}

/// Projects a slice of [`ScalarValue`] rows into `(column_names, dense_rows)`.
pub(crate) fn project_scalar_rows(
    rows: &[ScalarValue],
    sort_keys: bool,
    expand_lists: bool,
) -> (Vec<String>, Vec<Vec<ScalarValue>>) {
    let items: &[ScalarValue] = match rows {
        [ScalarValue::List(es)]
            if !es.is_empty() && es.iter().all(|v| matches!(v, ScalarValue::Struct(_))) =>
        {
            es.as_slice()
        }
        other => other,
    };
    if items.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let has_s = items.iter().any(|v| matches!(v, ScalarValue::Struct(_)));
    let mut names: Vec<String> = Vec::new();
    if has_s {
        for it in items {
            match it {
                ScalarValue::Struct(fs) => {
                    for (k, _) in fs {
                        if !names.iter().any(|n| n == k.as_ref()) {
                            names.push(k.as_ref().to_owned());
                        }
                    }
                }
                _ => {
                    if !names.iter().any(|n| n == "value") {
                        names.push("value".into());
                    }
                }
            }
        }
        if sort_keys {
            names.sort();
        }
    } else if expand_lists && items.iter().all(|v| matches!(v, ScalarValue::List(_))) {
        let max_c = items
            .iter()
            .map(|v| match v {
                ScalarValue::List(xs) => xs.len(),
                _ => 1,
            })
            .max()
            .unwrap_or(1);
        for i in 0..max_c {
            names.push(format!("col_{i}"));
        }
    }
    if names.is_empty() {
        names.push("value".into());
    }
    let list_mode = !has_s && expand_lists && names.first().is_some_and(|n| n == "col_0");
    let projected = items
        .iter()
        .map(|it| {
            if has_s {
                match it {
                    ScalarValue::Struct(fs) => names
                        .iter()
                        .map(|col| {
                            fs.iter()
                                .find(|(k, _)| k.as_ref() == col)
                                .map_or(ScalarValue::Null, |(_, v)| v.clone())
                        })
                        .collect(),
                    other => names
                        .iter()
                        .map(|col| {
                            if col == "value" {
                                other.clone()
                            } else {
                                ScalarValue::Null
                            }
                        })
                        .collect(),
                }
            } else if list_mode && let ScalarValue::List(xs) = it {
                (0..names.len())
                    .map(|i| xs.get(i).cloned().unwrap_or(ScalarValue::Null))
                    .collect()
            } else {
                vec![it.clone()]
            }
        })
        .collect();
    (names, projected)
}

/// Renders an arbitrary slice of [`ScalarValue`] rows (structs, lists, or scalars) as an aligned
/// terminal table.
pub(crate) fn write_scalars_as_display_table(
    rows: &[ScalarValue],
    sort_keys: bool,
    color: bool,
    out: &mut dyn ByteWrite,
) -> Result<(), IoError> {
    let (names, projected) = project_scalar_rows(rows, sort_keys, true);
    if projected.is_empty() {
        return out.write_all(b"(0 rows)\n");
    }
    let mut renderer = TableRenderer::new(names, color);
    for row in &projected {
        renderer.push_row(row, out)?;
    }
    renderer.finish(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_p2_edge_cases_decimal_nan_clamp_and_ragged() {
        let nan = format_cell(&ScalarValue::Float64(f64::NAN));
        assert_eq!(nan.text, "null");
        assert!(nan.kind == CellKind::Null);

        let dec_neg_scale = format_cell(&ScalarValue::Decimal128 {
            value: 5,
            precision: 10,
            scale: -2,
        });
        assert_eq!(dec_neg_scale.text, "500");

        let dec_zero = format_cell(&ScalarValue::Decimal128 {
            value: 0,
            precision: 10,
            scale: -2,
        });
        assert_eq!(dec_zero.text, "0");

        // Clamping when budget < ncols * MIN_COL_WIDTH still clamps overly wide columns.
        let mut r = TableRenderer::new((0..10).map(|i| format!("c{i}")).collect(), false);
        r.max_width = 40;
        r.widths = vec![50; 10];
        r.clamp_widths();
        assert!(r.widths.iter().all(|&w| w <= 2), "{:?}", r.widths);

        // Ragged short row truncates "null" cleanly to narrow column width.
        let mut r2 = TableRenderer::new(vec!["a".into(), "b".into()], false);
        r2.borders = ASCII_BORDERS;
        r2.widths = vec![1, 1];
        r2.started = true;
        let mut buf = Vec::new();
        r2.write_data_row(&[format_cell(&ScalarValue::Int64(1))], &mut buf)
            .unwrap();
        let line = String::from_utf8(buf).unwrap();
        assert_eq!(line, "| 1 | . |\n");
    }
}
