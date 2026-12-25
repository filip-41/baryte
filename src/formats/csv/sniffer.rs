//! Five-phase CSV/TSV schema and dialect sniffer.
//!
//! Samples at most `min(src.len(), 32 KiB)` (extending only if row 0 exceeds 32 KiB) so small-file
//! sniffing finishes in microseconds:
//! 1. Strip UTF-8 BOM (`0xEF 0xBB 0xBF`) and detect line endings (`\r\n` vs `\n`).
//! 2. Score candidate delimiters (`,`, `\t`, `;`, `|`) by consistent unquoted field counts.
//! 3. Detect quote usage (`quote` + doubled-quote escaping) and extract sample rows.
//! 4. Infer header row vs data row (or apply explicit override).
//! 5. Infer column [`LogicalType`]s along `Bool -> Int64 -> Float64 -> Date32 -> Utf8`.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::host::ReadAt;
use crate::model::columnar::LogicalType;

use super::{CsvColumn, CsvError, CsvOptions, CsvSchema};
use crate::model::columnar::parse_num::{
    parse_bool_word, parse_date32_ymd, parse_f64_fast, parse_i64_fast,
};

const SNIFF_SAMPLE_BYTES: usize = 32 * 1024;
const MAX_SNIFF_ROW0_BYTES: usize = 16 * 1024 * 1024;
const MAX_SNIFF_EXTEND_STEP: usize = 1024 * 1024;
const SNIFF_MAX_ROWS: usize = 128;
const CANDIDATE_DELIMS: [u8; 4] = *b",\t;|";
const UTF8_BOM: [u8; 3] = [0xEF, 0xBB, 0xBF];

#[derive(Clone, Copy)]
enum Row0State {
    FieldStart,
    InQuoted,
    InQuotedSawQuote,
    InUnquoted,
}

impl Row0State {
    fn advance(&mut self, bytes: &[u8], delim: u8, quote: u8) -> bool {
        for &b in bytes {
            *self = match *self {
                Self::FieldStart => {
                    if b == quote {
                        Self::InQuoted
                    } else if b == delim {
                        Self::FieldStart
                    } else if b == b'\n' {
                        return true;
                    } else {
                        Self::InUnquoted
                    }
                }
                Self::InQuoted => {
                    if b == quote {
                        Self::InQuotedSawQuote
                    } else {
                        Self::InQuoted
                    }
                }
                Self::InQuotedSawQuote => {
                    if b == quote {
                        Self::InQuoted
                    } else if b == delim {
                        Self::FieldStart
                    } else if b == b'\n' {
                        return true;
                    } else {
                        Self::InUnquoted
                    }
                }
                Self::InUnquoted => {
                    if b == delim {
                        Self::FieldStart
                    } else if b == b'\n' {
                        return true;
                    } else {
                        Self::InUnquoted
                    }
                }
            };
        }
        false
    }
}

#[derive(Debug, Clone)]
struct SampleField {
    bytes: Vec<u8>,
    offset: usize,
}

#[derive(Debug, Clone)]
struct SampleRow {
    fields: Vec<SampleField>,
    next_offset: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InferredType {
    Empty,
    Bool,
    Int64,
    Float64,
    Date32,
    Utf8,
}

impl InferredType {
    fn refine(self, cell: &[u8]) -> Self {
        if cell.is_empty() || self == Self::Utf8 {
            return self;
        }
        let is_bool = parse_bool_word(cell).is_some();
        let is_i64 = parse_i64_fast(cell).is_some();
        let is_f64 = parse_f64_fast(cell).is_some_and(f64::is_finite);
        let is_date = parse_date32_ymd(cell).is_some();
        match self {
            Self::Empty if is_bool => Self::Bool,
            Self::Empty if is_i64 => Self::Int64,
            Self::Empty if is_f64 => Self::Float64,
            Self::Empty if is_date => Self::Date32,
            Self::Bool if is_bool => Self::Bool,
            Self::Int64 if is_i64 => Self::Int64,
            Self::Int64 | Self::Float64 if is_f64 => Self::Float64,
            Self::Date32 if is_date => Self::Date32,
            _ => Self::Utf8,
        }
    }

    fn into_logical_type(self) -> LogicalType {
        match self {
            Self::Bool => LogicalType::Bool,
            Self::Int64 => LogicalType::Int64,
            Self::Float64 => LogicalType::Float64,
            Self::Date32 => LogicalType::Date32,
            Self::Empty | Self::Utf8 => LogicalType::Utf8,
        }
    }
}

fn count_fields_per_row(
    sample: &[u8],
    is_full_file: bool,
    delim: u8,
    quote: u8,
    max_rows: usize,
) -> Vec<usize> {
    let mut counts = Vec::with_capacity(max_rows.min(64));
    let (mut i, len) = (0usize, sample.len());
    while i < len && counts.len() < max_rows {
        let (mut fields, mut in_quote, mut found_nl) = (1usize, false, false);
        while i < len {
            let b = sample[i];
            if in_quote {
                if b == quote {
                    if i + 1 < len && sample[i + 1] == quote {
                        i += 2;
                        continue;
                    }
                    in_quote = false;
                }
                i += 1;
            } else if b == quote {
                in_quote = true;
                i += 1;
            } else if b == delim {
                fields += 1;
                i += 1;
            } else if b == b'\n' {
                i += 1;
                found_nl = true;
                break;
            } else {
                i += 1;
            }
        }
        if !found_nl && !is_full_file {
            break;
        }
        if !in_quote {
            counts.push(fields);
        }
    }
    counts
}

fn score_delimiter(counts: &[usize], tie_bonus: u64) -> u64 {
    if counts.is_empty() {
        return 0;
    }
    let (mut best_mode, mut best_freq) = (0usize, 0usize);
    for &c in counts {
        if c < 2 {
            continue;
        }
        let freq = counts.iter().filter(|&&x| x == c).count();
        if freq > best_freq || (freq == best_freq && c == counts[0]) {
            best_freq = freq;
            best_mode = c;
        }
    }
    if best_mode < 2 {
        return 0;
    }
    let total = counts.len();
    if best_freq == total {
        1_000_000_000u64 + (best_freq as u64) * 10_000 + (best_mode as u64) * 16 + tie_bonus
    } else if best_freq * 2 >= total {
        let ratio = ((best_freq as u64) * 1000) / (total as u64);
        ratio * 10_000 + (best_mode as u64) * 16 + tie_bonus
    } else {
        0
    }
}

fn detect_delimiter(sample: &[u8], is_full_file: bool, quote: u8) -> u8 {
    let mut best_delim = b',';
    let mut best_score = 0u64;
    for (idx, &delim) in CANDIDATE_DELIMS.iter().enumerate() {
        let counts = count_fields_per_row(sample, is_full_file, delim, quote, 64);
        let score = score_delimiter(&counts, (CANDIDATE_DELIMS.len() - idx) as u64);
        if score > best_score {
            best_score = score;
            best_delim = delim;
        }
    }
    best_delim
}

fn extract_sample_rows(
    src: &[u8],
    start: usize,
    delim: u8,
    quote: u8,
    reject_errors: bool,
    is_eof: bool,
) -> Result<Vec<SampleRow>, CsvError> {
    let sample_limit = src.len().min(start.saturating_add(SNIFF_SAMPLE_BYTES));
    let is_full_file = is_eof && sample_limit == src.len();
    let mut rows = Vec::new();
    let mut pos = start;

    while pos < src.len() && rows.len() < SNIFF_MAX_ROWS {
        if !rows.is_empty() && pos >= sample_limit {
            break;
        }
        let row_limit = if rows.is_empty() {
            src.len()
        } else {
            sample_limit
        };
        let mut fields = Vec::new();
        let mut i = pos;
        let mut row_closed = false;
        let mut unclosed_quote_at = None;

        loop {
            let field_start = i;
            let mut buf = Vec::new();
            if i < row_limit && src[i] == quote {
                i += 1;
                let mut closed = false;
                while i < row_limit {
                    let b = src[i];
                    if b == quote {
                        if i + 1 < row_limit && src[i + 1] == quote {
                            buf.push(quote);
                            i += 2;
                            continue;
                        }
                        i += 1;
                        closed = true;
                        break;
                    }
                    buf.push(b);
                    i += 1;
                }
                if !closed {
                    unclosed_quote_at = Some(field_start);
                    break;
                }
                // Consume trailing non-terminator chars (lenient mode) or normal `\r` before `\n`.
                let trail_start = i;
                while i < row_limit && src[i] != delim && src[i] != b'\n' {
                    i += 1;
                }
                let mut trail_end = i;
                if trail_end > trail_start && src[trail_end - 1] == b'\r' {
                    trail_end -= 1;
                }
                if trail_end > trail_start {
                    buf.extend_from_slice(&src[trail_start..trail_end]);
                }
            } else {
                while i < row_limit && src[i] != delim && src[i] != b'\n' {
                    i += 1;
                }
                let mut end_f = i;
                if end_f > field_start && src[end_f - 1] == b'\r' {
                    end_f -= 1;
                }
                buf.extend_from_slice(&src[field_start..end_f]);
            }

            fields.push(SampleField {
                bytes: buf,
                offset: field_start,
            });
            if i < row_limit && src[i] == delim {
                i += 1;
                continue;
            }
            if i < row_limit && src[i] == b'\n' {
                i += 1;
                row_closed = true;
            } else {
                row_closed = is_full_file || rows.is_empty();
            }
            break;
        }

        if let Some(q_off) = unclosed_quote_at {
            if rows.is_empty() && reject_errors {
                return Err(CsvError::UnclosedQuote { offset: q_off });
            }
            break;
        }
        if !row_closed {
            break;
        }
        rows.push(SampleRow {
            fields,
            next_offset: i,
        });
        pos = i;
    }
    Ok(rows)
}

fn skip_leading_blank_lines(src: &[u8], mut pos: usize) -> usize {
    while pos < src.len() {
        if src[pos] == b'\n' {
            pos += 1;
        } else if src[pos] == b'\r' && pos + 1 < src.len() && src[pos + 1] == b'\n' {
            pos += 2;
        } else {
            break;
        }
    }
    pos
}

fn looks_like_header_name(bytes: &[u8]) -> bool {
    if bytes.is_empty() || bytes.len() > 128 {
        return false;
    }
    let first = bytes[0];
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    let last = *bytes.last().unwrap();
    if last == b' ' || last == b'\t' {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b' ' | b'.' | b'/'))
}

fn infer_has_header(rows: &[SampleRow]) -> bool {
    let Some(row0) = rows.first() else {
        return false;
    };
    if rows.len() == 1 {
        return false;
    }
    let row0_all_text = !row0.fields.is_empty()
        && row0.fields.iter().all(|f| {
            !f.bytes.is_empty() && InferredType::Empty.refine(&f.bytes) == InferredType::Utf8
        });
    if !row0_all_text {
        return false;
    }

    let ncols = row0.fields.len();
    let mut data_types = vec![InferredType::Empty; ncols];
    for row in &rows[1..] {
        for (c, field) in row.fields.iter().enumerate().take(ncols) {
            data_types[c] = data_types[c].refine(&field.bytes);
        }
    }
    if data_types.iter().any(|t| {
        matches!(
            t,
            InferredType::Bool | InferredType::Int64 | InferredType::Float64 | InferredType::Date32
        )
    }) {
        return true;
    }

    let mut seen_names: Vec<&[u8]> = Vec::with_capacity(ncols);
    for f in &row0.fields {
        if !looks_like_header_name(&f.bytes) || seen_names.contains(&f.bytes.as_slice()) {
            return false;
        }
        seen_names.push(&f.bytes);
    }
    true
}

/// Sniffs dialect (BOM, delimiter, header) and column [`LogicalType`]s from `src`.
///
/// Samples at most 32 KiB of input (unless the header row itself exceeds 32 KiB) so small-file
/// latency stays sub-millisecond.
pub fn sniff_csv(src: &[u8], opts: &CsvOptions) -> Result<CsvSchema, CsvError> {
    sniff_csv_inner(src, opts, true)
}

/// Sniffs dialect (BOM, delimiter, header) and column [`LogicalType`]s from a [`ReadAt`] source.
///
/// Samples at most `32 KiB` after any UTF-8 BOM (extending in bounded chunks only until row 0
/// closes at an unquoted `\n` or EOF), matching [`sniff_csv`] while avoiding full-file reads.
pub fn sniff_csv_read_at(reader: &dyn ReadAt, opts: &CsvOptions) -> Result<CsvSchema, CsvError> {
    if let Some(slice) = reader.as_slice() {
        return sniff_csv(slice, opts);
    }
    let total_len = reader.len();
    let init_len = total_len.min((SNIFF_SAMPLE_BYTES + UTF8_BOM.len()) as u64) as usize;
    let mut buf = vec![0u8; init_len];
    if init_len > 0 {
        reader.read_exact_at(0, &mut buf)?;
    }

    let bom_end = if buf.starts_with(&UTF8_BOM) {
        UTF8_BOM.len()
    } else {
        0
    };
    let start = skip_leading_blank_lines(&buf, bom_end);
    if start < buf.len() && (buf.len() as u64) < total_len {
        let sample_end = buf.len().min(start.saturating_add(SNIFF_SAMPLE_BYTES));
        let delimiter = opts
            .delimiter
            .unwrap_or_else(|| detect_delimiter(&buf[start..sample_end], false, opts.quote));
        let mut row0 = Row0State::FieldStart;
        let mut terminated = row0.advance(&buf[start..], delimiter, opts.quote);
        let max_len = total_len.min(MAX_SNIFF_ROW0_BYTES as u64) as usize;
        let mut step = SNIFF_SAMPLE_BYTES;
        while !terminated && buf.len() < max_len {
            let old_len = buf.len();
            let add = step.min(max_len - old_len);
            buf.resize(old_len + add, 0);
            reader.read_exact_at(old_len as u64, &mut buf[old_len..])?;
            terminated = row0.advance(&buf[old_len..], delimiter, opts.quote);
            step = (step.saturating_mul(2)).min(MAX_SNIFF_EXTEND_STEP);
        }
    }

    sniff_csv_inner(&buf, opts, (buf.len() as u64) == total_len)
}

fn sniff_csv_inner(src: &[u8], opts: &CsvOptions, is_eof: bool) -> Result<CsvSchema, CsvError> {
    let bom_end = if src.starts_with(&UTF8_BOM) { 3 } else { 0 };
    let start = skip_leading_blank_lines(src, bom_end);
    if start >= src.len() {
        return Ok(CsvSchema {
            columns: Vec::new(),
            delimiter: opts.delimiter.unwrap_or(b','),
            quote: opts.quote,
            has_header: opts.has_header.unwrap_or(false),
            data_start: start,
        });
    }

    let sample_end = src.len().min(start.saturating_add(SNIFF_SAMPLE_BYTES));
    let delimiter = opts.delimiter.unwrap_or_else(|| {
        detect_delimiter(
            &src[start..sample_end],
            is_eof && sample_end == src.len(),
            opts.quote,
        )
    });

    let rows = extract_sample_rows(
        src,
        start,
        delimiter,
        opts.quote,
        opts.reject_errors,
        is_eof,
    )?;
    if rows.is_empty() {
        return Ok(CsvSchema {
            columns: Vec::new(),
            delimiter,
            quote: opts.quote,
            has_header: opts.has_header.unwrap_or(false),
            data_start: start,
        });
    }

    let has_header = opts.has_header.unwrap_or_else(|| infer_has_header(&rows));
    let ncols = rows[0].fields.len();
    let data_start = if has_header {
        rows[0].next_offset
    } else {
        start
    };

    let mut names = Vec::with_capacity(ncols);
    if has_header {
        for (idx, field) in rows[0].fields.iter().enumerate() {
            if field.bytes.is_empty() {
                names.push(format!("column{idx}"));
            } else {
                match core::str::from_utf8(&field.bytes) {
                    Ok(s) => names.push(String::from(s)),
                    Err(_) if opts.reject_errors => {
                        return Err(CsvError::InvalidUtf8 {
                            offset: field.offset,
                        });
                    }
                    Err(_) => names.push(String::from_utf8_lossy(&field.bytes).into_owned()),
                }
            }
        }
    } else {
        for idx in 0..ncols {
            names.push(format!("column{idx}"));
        }
    }

    let data_rows = if has_header { &rows[1..] } else { &rows[..] };
    let mut inferred = vec![InferredType::Empty; ncols];
    for row in data_rows {
        for (c, field) in row.fields.iter().enumerate().take(ncols) {
            if !field.bytes.is_empty() {
                inferred[c] = inferred[c].refine(&field.bytes);
            }
        }
    }

    let columns = names
        .into_iter()
        .zip(inferred)
        .map(|(name, ty)| CsvColumn {
            name,
            logical_type: ty.into_logical_type(),
        })
        .collect();

    Ok(CsvSchema {
        columns,
        delimiter,
        quote: opts.quote,
        has_header,
        data_start,
    })
}
