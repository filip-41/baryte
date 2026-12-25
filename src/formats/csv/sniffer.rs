//! Five-phase CSV/TSV schema and dialect sniffer.

use alloc::collections::BTreeSet;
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

/// Scans `bytes` for the first unquoted `\n` (delimiter-independent quote parity),
/// returning the relative byte offset immediately AFTER `\n`.
fn find_row0_end_parity(bytes: &[u8], in_quote: &mut bool, quote: u8) -> Option<usize> {
    for (idx, &b) in bytes.iter().enumerate() {
        if b == quote {
            *in_quote = !*in_quote;
        } else if b == b'\n' && !*in_quote {
            return Some(idx + 1);
        }
    }
    None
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
        match self {
            Self::Empty if parse_bool_word(cell).is_some() => Self::Bool,
            Self::Empty if parse_i64_fast(cell).is_some() => Self::Int64,
            Self::Empty if parse_f64_fast(cell).is_some_and(f64::is_finite) => Self::Float64,
            Self::Empty if parse_date32_ymd(cell).is_some() => Self::Date32,
            Self::Bool if parse_bool_word(cell).is_some() => Self::Bool,
            Self::Int64 if parse_i64_fast(cell).is_some() => Self::Int64,
            Self::Int64 | Self::Float64 if parse_f64_fast(cell).is_some_and(f64::is_finite) => {
                Self::Float64
            }
            Self::Date32 if parse_date32_ymd(cell).is_some() => Self::Date32,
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

fn infer_column_types(rows: &[SampleRow], ncols: usize) -> Vec<InferredType> {
    let mut types = vec![InferredType::Empty; ncols];
    for row in rows {
        for (c, field) in row.fields.iter().enumerate().take(ncols) {
            types[c] = types[c].refine(&field.bytes);
        }
    }
    types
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
    for &c in counts.iter().filter(|&&c| c >= 2) {
        let freq = counts.iter().filter(|&&x| x == c).count();
        if freq > best_freq || (freq == best_freq && c == counts[0]) {
            (best_freq, best_mode) = (freq, c);
        }
    }
    let total = counts.len();
    if best_mode < 2 || best_freq * 2 < total {
        return 0;
    }
    let base = if best_freq == total {
        1_000_000_000u64 + (best_freq as u64) * 10_000
    } else {
        (((best_freq as u64) * 1000) / (total as u64)) * 10_000
    };
    base + (best_mode as u64) * 16 + tie_bonus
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
    base_offset: usize,
    delim: u8,
    quote: u8,
    reject_errors: bool,
    is_eof: bool,
) -> Result<Vec<SampleRow>, CsvError> {
    let mut sample_limit = src.len().min(start.saturating_add(SNIFF_SAMPLE_BYTES));
    let (mut rows, mut pos) = (Vec::new(), start);

    while pos < src.len() && rows.len() < SNIFF_MAX_ROWS && (rows.len() < 2 || pos < sample_limit) {
        let is_row0 = rows.is_empty();
        let row_limit = if rows.len() < 2 {
            src.len()
        } else {
            sample_limit
        };
        let (mut fields, mut i, mut row_closed, mut unclosed_quote_at) =
            (Vec::new(), pos, false, None);

        loop {
            let field_start = i;
            let mut buf = Vec::new();
            let mut was_quoted = false;
            if i < row_limit && src[i] == quote {
                was_quoted = true;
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
            let at_eol = (i < row_limit && src[i] == b'\n') || (i == src.len() && is_eof);
            let seg_end = i - usize::from(at_eol && i > seg_start && src[i - 1] == b'\r');
            if is_row0 && reject_errors {
                if was_quoted {
                    if seg_end > seg_start {
                        return Err(CsvError::MalformedQuote {
                            offset: base_offset + seg_start,
                        });
                    }
                } else if let Some(rel) = src[seg_start..seg_end].iter().position(|&b| b == quote) {
                    return Err(CsvError::MalformedQuote {
                        offset: base_offset + seg_start + rel,
                    });
                }
            }
            buf.extend_from_slice(&src[seg_start..seg_end]);

            fields.push(SampleField {
                bytes: buf,
                offset: base_offset + field_start,
            });
            if i < row_limit && src[i] == delim {
                i += 1;
                continue;
            }
            if i < row_limit && src[i] == b'\n' {
                i += 1;
                row_closed = true;
            } else {
                row_closed = (is_eof && i == src.len()) || is_row0;
            }
            break;
        }

        if let Some(q_off) = unclosed_quote_at {
            if is_row0 && reject_errors {
                return Err(CsvError::UnclosedQuote {
                    offset: base_offset + q_off,
                });
            }
            break;
        }
        if !row_closed {
            break;
        }
        if is_row0 {
            sample_limit = src.len().min(i.saturating_add(SNIFF_SAMPLE_BYTES));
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
    let Some((row0, data_rows)) = rows.split_first() else {
        return false;
    };
    if data_rows.is_empty()
        || row0.fields.is_empty()
        || !row0.fields.iter().all(|f| {
            !f.bytes.is_empty() && InferredType::Empty.refine(&f.bytes) == InferredType::Utf8
        })
    {
        return false;
    }
    if infer_column_types(data_rows, row0.fields.len())
        .iter()
        .any(|t| !matches!(t, InferredType::Empty | InferredType::Utf8))
    {
        return true;
    }
    let mut seen = BTreeSet::new();
    row0.fields
        .iter()
        .all(|f| looks_like_header_name(&f.bytes) && seen.insert(f.bytes.as_slice()))
}

/// Sniffs dialect (BOM, delimiter, header) and column [`LogicalType`]s from `src`.
pub fn sniff_csv(src: &[u8], opts: &CsvOptions) -> Result<CsvSchema, CsvError> {
    let start = skip_leading_blank_lines(src, if src.starts_with(&UTF8_BOM) { 3 } else { 0 });
    sniff_csv_inner(src, start, 0, opts, true)
}

/// Sniffs dialect (BOM, delimiter, header) and column [`LogicalType`]s from a [`ReadAt`] source.
pub fn sniff_csv_read_at(reader: &dyn ReadAt, opts: &CsvOptions) -> Result<CsvSchema, CsvError> {
    if let Some(slice) = reader.as_slice() {
        return sniff_csv(slice, opts);
    }
    let total_len = reader.len();
    if total_len == 0 {
        return sniff_csv_inner(&[], 0, 0, opts, true);
    }
    let mut base_off: u64 = 0;
    if total_len >= UTF8_BOM.len() as u64 {
        let mut bom = [0u8; 3];
        reader.read_exact_at(0, &mut bom)?;
        if bom == UTF8_BOM {
            base_off = UTF8_BOM.len() as u64;
        }
    }

    // Stream past leading blank lines (capped by MAX_SNIFF_ROW0_BYTES).
    let blank_limit = total_len.min(base_off.saturating_add(MAX_SNIFF_ROW0_BYTES as u64));
    let mut buf = Vec::new();
    let scratch_len = total_len
        .saturating_sub(base_off)
        .min(SNIFF_SAMPLE_BYTES as u64) as usize;
    let mut scratch = vec![0u8; scratch_len];
    while base_off < blank_limit {
        let chunk_len = (blank_limit - base_off).min(scratch.len() as u64) as usize;
        if chunk_len == 0 {
            break;
        }
        reader.read_exact_at(base_off, &mut scratch[..chunk_len])?;
        let skipped = skip_leading_blank_lines(&scratch[..chunk_len], 0);
        if skipped < chunk_len {
            if skipped + 1 == chunk_len
                && scratch[skipped] == b'\r'
                && base_off + (chunk_len as u64) < total_len
            {
                let mut next = [0u8; 1];
                reader.read_exact_at(base_off + (chunk_len as u64), &mut next)?;
                if next[0] == b'\n' {
                    base_off += (chunk_len as u64) + 1;
                    continue;
                }
            }
            base_off += skipped as u64;
            buf.extend_from_slice(&scratch[skipped..chunk_len]);
            break;
        }
        base_off += skipped as u64;
    }

    let extend_buf = |buf: &mut Vec<u8>, target: usize| -> Result<(), CsvError> {
        if buf.len() < target {
            let old = buf.len();
            buf.resize(target, 0);
            reader.read_exact_at(base_off + old as u64, &mut buf[old..])?;
        }
        Ok(())
    };
    let rem_total = usize::try_from(total_len.saturating_sub(base_off)).unwrap_or(usize::MAX);
    extend_buf(&mut buf, rem_total.min(SNIFF_SAMPLE_BYTES))?;

    if !buf.is_empty() && (buf.len() as u64) < total_len - base_off {
        let mut in_quote = false;
        let mut row0_end = find_row0_end_parity(&buf, &mut in_quote, opts.quote);
        let max_row0_buf = rem_total.min(MAX_SNIFF_ROW0_BYTES);
        let mut step = SNIFF_SAMPLE_BYTES;
        while row0_end.is_none() && buf.len() < max_row0_buf {
            let old_len = buf.len();
            extend_buf(&mut buf, old_len + step.min(max_row0_buf - old_len))?;
            row0_end = find_row0_end_parity(&buf[old_len..], &mut in_quote, opts.quote)
                .map(|rel| old_len + rel);
            step = step.saturating_mul(2).min(MAX_SNIFF_EXTEND_STEP);
        }
        if let Some(r0_end) = row0_end {
            let want = rem_total
                .min(r0_end.saturating_add(SNIFF_SAMPLE_BYTES))
                .min(MAX_SNIFF_ROW0_BYTES.saturating_add(SNIFF_SAMPLE_BYTES));
            extend_buf(&mut buf, want)?;
        }
    }

    let is_eof = base_off + (buf.len() as u64) == total_len;
    sniff_csv_inner(&buf, 0, base_off as usize, opts, is_eof)
}

fn sniff_csv_inner(
    src: &[u8],
    start: usize,
    base_offset: usize,
    opts: &CsvOptions,
    is_eof: bool,
) -> Result<CsvSchema, CsvError> {
    let empty_schema = |delimiter| CsvSchema {
        columns: Vec::new(),
        delimiter,
        quote: opts.quote,
        has_header: opts.has_header.unwrap_or(false),
        data_start: base_offset + start,
    };
    if start >= src.len() {
        return Ok(empty_schema(opts.delimiter.unwrap_or(b',')));
    }
    let row0_end = find_row0_end_parity(&src[start..], &mut false, opts.quote).map(|r| start + r);
    let sample_end = match row0_end {
        Some(r0) => src.len().min(r0.saturating_add(SNIFF_SAMPLE_BYTES)),
        None if is_eof => src.len().min(start.saturating_add(MAX_SNIFF_ROW0_BYTES)),
        None => src.len().min(start.saturating_add(SNIFF_SAMPLE_BYTES)),
    };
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
        base_offset,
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
    let data_start = base_offset
        + if has_header {
            rows[0].next_offset
        } else {
            start
        };
    let data_rows = if has_header { &rows[1..] } else { &rows[..] };
    let columns = infer_column_types(data_rows, ncols)
        .into_iter()
        .enumerate()
        .map(|(idx, ty)| {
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
            Ok(CsvColumn {
                name,
                logical_type: ty.into_logical_type(),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(CsvSchema {
        columns,
        delimiter,
        quote: opts.quote,
        has_header,
        data_start,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_all_string_header_inference_is_fast_and_checks_duplicates() {
        let mut csv = String::new();
        for i in 0..2_000 {
            if i > 0 {
                csv.push(',');
            }
            csv.push_str(&format!("col_{i}"));
        }
        csv.push('\n');
        for i in 0..2_000 {
            if i > 0 {
                csv.push(',');
            }
            csv.push_str(&format!("val_{i}"));
        }
        csv.push('\n');

        let schema = sniff_csv(csv.as_bytes(), &CsvOptions::default()).unwrap();
        assert!(schema.has_header);
        assert_eq!(schema.columns.len(), 2_000);
        assert_eq!(schema.columns[1_999].name, "col_1999");

        // Duplicate column name in row 0 disables header inference.
        let dup_csv = csv.replacen("col_1999", "col_0", 1);
        let dup_schema = sniff_csv(dup_csv.as_bytes(), &CsvOptions::default()).unwrap();
        assert!(!dup_schema.has_header);
    }
}
