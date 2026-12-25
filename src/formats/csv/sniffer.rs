//! Five-phase CSV/TSV schema and dialect sniffer.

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
                Self::InQuoted => {
                    if b == quote {
                        Self::InQuotedSawQuote
                    } else {
                        Self::InQuoted
                    }
                }
                Self::FieldStart | Self::InQuotedSawQuote if b == quote => Self::InQuoted,
                Self::FieldStart | Self::InQuotedSawQuote | Self::InUnquoted if b == delim => {
                    Self::FieldStart
                }
                Self::FieldStart | Self::InQuotedSawQuote | Self::InUnquoted if b == b'\n' => {
                    return true;
                }
                _ => Self::InUnquoted,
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
            i += 1;
            if in_quote {
                if b == quote {
                    if i < len && sample[i] == quote {
                        i += 1;
                    } else {
                        in_quote = false;
                    }
                }
            } else if b == quote {
                in_quote = true;
            } else if b == delim {
                fields += 1;
            } else if b == b'\n' {
                found_nl = true;
                break;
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
    let (mut best_mode, mut best_freq) = (0usize, 0usize);
    for &c in counts {
        if c >= 2 {
            let freq = counts.iter().filter(|&&x| x == c).count();
            if freq > best_freq || (freq == best_freq && c == counts[0]) {
                (best_freq, best_mode) = (freq, c);
            }
        }
    }
    if best_mode < 2 {
        return 0;
    }
    let total = counts.len();
    if best_freq == total {
        1_000_000_000u64 + (best_freq as u64) * 10_000 + (best_mode as u64) * 16 + tie_bonus
    } else if best_freq * 2 >= total {
        (((best_freq as u64) * 1000) / (total as u64)) * 10_000
            + (best_mode as u64) * 16
            + tie_bonus
    } else {
        0
    }
}

fn detect_delimiter(sample: &[u8], is_full_file: bool, quote: u8) -> u8 {
    CANDIDATE_DELIMS
        .iter()
        .enumerate()
        .map(|(idx, &delim)| {
            let counts = count_fields_per_row(sample, is_full_file, delim, quote, 64);
            (
                score_delimiter(&counts, (CANDIDATE_DELIMS.len() - idx) as u64),
                delim,
            )
        })
        .fold(
            (0u64, b','),
            |best, cand| if cand.0 > best.0 { cand } else { best },
        )
        .1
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
    let (mut rows, mut pos) = (Vec::new(), start);

    while pos < src.len() && rows.len() < SNIFF_MAX_ROWS && (rows.is_empty() || pos < sample_limit)
    {
        let row_limit = if rows.is_empty() {
            src.len()
        } else {
            sample_limit
        };
        let (mut fields, mut i, mut row_closed, mut unclosed_quote_at) =
            (Vec::new(), pos, false, None);

        loop {
            let field_start = i;
            let mut buf = Vec::new();
            if i < row_limit && src[i] == quote {
                i += 1;
                let mut closed = false;
                while i < row_limit {
                    let b = src[i];
                    i += 1;
                    if b == quote {
                        if i < row_limit && src[i] == quote {
                            buf.push(quote);
                            i += 1;
                        } else {
                            closed = true;
                            break;
                        }
                    } else {
                        buf.push(b);
                    }
                }
                if !closed {
                    unclosed_quote_at = Some(field_start);
                    break;
                }
            }
            let seg_start = i;
            while i < row_limit && src[i] != delim && src[i] != b'\n' {
                i += 1;
            }
            let seg_end = i - usize::from(i > seg_start && src[i - 1] == b'\r');
            buf.extend_from_slice(&src[seg_start..seg_end]);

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
    !bytes.is_empty()
        && bytes.len() <= 128
        && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        && !matches!(*bytes.last().unwrap(), b' ' | b'\t')
        && bytes
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b' ' | b'.' | b'/'))
}

fn infer_has_header(rows: &[SampleRow]) -> bool {
    if rows.len() < 2 {
        return false;
    }
    let row0 = &rows[0];
    if row0.fields.is_empty()
        || !row0.fields.iter().all(|f| {
            !f.bytes.is_empty() && InferredType::Empty.refine(&f.bytes) == InferredType::Utf8
        })
    {
        return false;
    }
    let ncols = row0.fields.len();
    let mut data_types = vec![InferredType::Empty; ncols];
    for row in &rows[1..] {
        for (c, field) in row.fields.iter().enumerate().take(ncols) {
            data_types[c] = data_types[c].refine(&field.bytes);
        }
    }
    if data_types
        .iter()
        .any(|t| !matches!(t, InferredType::Empty | InferredType::Utf8))
    {
        return true;
    }
    let mut seen: Vec<&[u8]> = Vec::with_capacity(ncols);
    row0.fields.iter().all(|f| {
        if !looks_like_header_name(&f.bytes) || seen.contains(&f.bytes.as_slice()) {
            false
        } else {
            seen.push(&f.bytes);
            true
        }
    })
}

/// Sniffs dialect (BOM, delimiter, header) and column [`LogicalType`]s from `src`.
pub fn sniff_csv(src: &[u8], opts: &CsvOptions) -> Result<CsvSchema, CsvError> {
    sniff_csv_inner(src, opts, true)
}

/// Sniffs dialect (BOM, delimiter, header) and column [`LogicalType`]s from a [`ReadAt`] source.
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

    let start = skip_leading_blank_lines(&buf, if buf.starts_with(&UTF8_BOM) { 3 } else { 0 });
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
            step = step.saturating_mul(2).min(MAX_SNIFF_EXTEND_STEP);
        }
    }
    sniff_csv_inner(&buf, opts, (buf.len() as u64) == total_len)
}

fn sniff_csv_inner(src: &[u8], opts: &CsvOptions, is_eof: bool) -> Result<CsvSchema, CsvError> {
    let start = skip_leading_blank_lines(src, if src.starts_with(&UTF8_BOM) { 3 } else { 0 });
    let empty_schema = |delimiter| CsvSchema {
        columns: Vec::new(),
        delimiter,
        quote: opts.quote,
        has_header: opts.has_header.unwrap_or(false),
        data_start: start,
    };
    if start >= src.len() {
        return Ok(empty_schema(opts.delimiter.unwrap_or(b',')));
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
        return Ok(empty_schema(delimiter));
    }

    let has_header = opts.has_header.unwrap_or_else(|| infer_has_header(&rows));
    let ncols = rows[0].fields.len();
    let data_start = if has_header {
        rows[0].next_offset
    } else {
        start
    };
    let mut names = Vec::with_capacity(ncols);
    for idx in 0..ncols {
        let name = if has_header && !rows[0].fields[idx].bytes.is_empty() {
            let field = &rows[0].fields[idx];
            match core::str::from_utf8(&field.bytes) {
                Ok(s) => String::from(s),
                Err(_) if opts.reject_errors => {
                    return Err(CsvError::InvalidUtf8 {
                        offset: field.offset,
                    });
                }
                Err(_) => String::from_utf8_lossy(&field.bytes).into_owned(),
            }
        } else {
            format!("column{idx}")
        };
        names.push(name);
    }

    let data_rows = if has_header { &rows[1..] } else { &rows[..] };
    let mut inferred = vec![InferredType::Empty; ncols];
    for row in data_rows {
        for (c, field) in row.fields.iter().enumerate().take(ncols) {
            inferred[c] = inferred[c].refine(&field.bytes);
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
