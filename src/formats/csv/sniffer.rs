//! Five-phase CSV/TSV schema and dialect sniffer.

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::host::{IoError, ReadAt};
use crate::model::columnar::LogicalType;

use super::{CsvColumn, CsvError, CsvOptions, CsvSchema, MAX_CSV_COLUMNS, validate_csv_dialect};
use crate::model::columnar::parse_num::{
    parse_bool_word, parse_date32_ymd, parse_f64_fast, parse_i64_fast,
};

const SNIFF_SAMPLE_BYTES: usize = 32 * 1024;
const EXTRA_SNIFF_SAMPLE_BYTES: usize = 8 * 1024;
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

#[inline]
fn has_leading_zero_int(cell: &[u8]) -> bool {
    let b = cell
        .strip_prefix(b"-")
        .or_else(|| cell.strip_prefix(b"+"))
        .unwrap_or(cell);
    b.len() > 1 && b[0] == b'0' && b[1].is_ascii_digit()
}

impl InferredType {
    fn refine(self, cell: &[u8]) -> Self {
        if cell.is_empty() || self == Self::Utf8 {
            return self;
        }
        let leading_zero = has_leading_zero_int(cell);
        match self {
            Self::Empty | Self::Bool if parse_bool_word(cell).is_some() => Self::Bool,
            Self::Empty | Self::Int64 if !leading_zero && parse_i64_fast(cell).is_some() => {
                Self::Int64
            }
            Self::Empty | Self::Int64 | Self::Float64
                if !leading_zero && parse_f64_fast(cell).is_some_and(f64::is_finite) =>
            {
                Self::Float64
            }
            Self::Empty | Self::Date32 if parse_date32_ymd(cell).is_some() => Self::Date32,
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
    comment: Option<u8>,
    max_rows: usize,
) -> Vec<usize> {
    let mut counts = Vec::with_capacity(max_rows.min(64));
    let (mut i, len) = (0usize, sample.len());
    while i < len && counts.len() < max_rows {
        if comment.is_some_and(|c| sample[i] == c) {
            i = memchr::memchr(b'\n', &sample[i..]).map_or(len, |r| i + r + 1);
            continue;
        }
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

fn detect_delimiter(sample: &[u8], is_full_file: bool, quote: u8, comment: Option<u8>) -> u8 {
    let fallback = if quote == b',' { b'\t' } else { b',' };
    CANDIDATE_DELIMS
        .iter()
        .enumerate()
        .filter(|&(_, &delim)| delim != quote && comment != Some(delim))
        .map(|(idx, &delim)| {
            let counts = count_fields_per_row(sample, is_full_file, delim, quote, comment, 64);
            (
                score_delimiter(&counts, (CANDIDATE_DELIMS.len() - idx) as u64),
                delim,
            )
        })
        .fold(
            (0u64, fallback),
            |best, cand| if cand.0 > best.0 { cand } else { best },
        )
        .1
}

#[allow(clippy::too_many_arguments)]
fn extract_sample_rows(
    src: &[u8],
    start: usize,
    base_offset: usize,
    delim: u8,
    quote: u8,
    comment: Option<u8>,
    reject_errors: bool,
    is_eof: bool,
    max_rows: usize,
) -> Result<Vec<SampleRow>, CsvError> {
    let mut sample_limit = src.len().min(start.saturating_add(SNIFF_SAMPLE_BYTES));
    let (mut rows, mut pos) = (Vec::new(), start);

    while pos < src.len() && rows.len() < max_rows && (rows.len() < 2 || pos < sample_limit) {
        if comment.is_some_and(|c| src[pos] == c) {
            pos = memchr::memchr(b'\n', &src[pos..]).map_or(src.len(), |r| pos + r + 1);
            continue;
        }
        let is_row0 = rows.is_empty();
        let row_limit = if rows.len() < 2 {
            src.len().min(pos.saturating_add(MAX_SNIFF_ROW0_BYTES))
        } else {
            sample_limit
        };
        let (mut fields, mut i, mut row_closed, mut unclosed_quote_at) =
            (Vec::new(), pos, false, None);

        loop {
            if fields.len() >= MAX_CSV_COLUMNS {
                return Err(CsvError::Io(IoError::InvalidInput));
            }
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
                            offset: base_offset.saturating_add(seg_start),
                        });
                    }
                } else if let Some(rel) = src[seg_start..seg_end].iter().position(|&b| b == quote) {
                    return Err(CsvError::MalformedQuote {
                        offset: base_offset.saturating_add(seg_start).saturating_add(rel),
                    });
                }
            }
            buf.extend_from_slice(&src[seg_start..seg_end]);

            fields.push(SampleField {
                bytes: buf,
                offset: base_offset.saturating_add(field_start),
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
                    offset: base_offset.saturating_add(q_off),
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

fn skip_leading_blank_and_comment_lines(src: &[u8], mut pos: usize, comment: Option<u8>) -> usize {
    while pos < src.len() {
        if src[pos] == b'\n' {
            pos += 1;
        } else if src[pos] == b'\r' && pos + 1 < src.len() && src[pos + 1] == b'\n' {
            pos += 2;
        } else if comment.is_some_and(|c| src[pos] == c) {
            pos = memchr::memchr(b'\n', &src[pos..]).map_or(src.len(), |r| pos + r + 1);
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

/// Refines `types` using complete, arity-verified rows sampled from a secondary offset window
/// (`middle` or `tail`). Skips the first partial line (after an arbitrary seek offset) and
/// conservatively ignores the window if any row fails strict quote framing or disagrees with
/// `ncols`, preventing a seek landing inside a multiline quoted field from corrupting types.
#[allow(clippy::too_many_arguments)]
fn refine_types_from_window(
    window: &[u8],
    base_offset: usize,
    delim: u8,
    quote: u8,
    comment: Option<u8>,
    ncols: usize,
    is_eof: bool,
    types: &mut [InferredType],
) {
    let Some(nl) = memchr::memchr(b'\n', window) else {
        return;
    };
    let start = nl + 1;
    if start >= window.len() {
        return;
    }
    let Ok(rows) = extract_sample_rows(
        window,
        start,
        base_offset,
        delim,
        quote,
        comment,
        true,
        is_eof,
        usize::MAX,
    ) else {
        return;
    };
    if rows.is_empty() || !rows.iter().all(|r| r.fields.len() == ncols) {
        return;
    }
    for row in &rows {
        for (c, field) in row.fields.iter().enumerate().take(ncols) {
            types[c] = types[c].refine(&field.bytes);
        }
    }
}

fn validate_opts_dialect(opts: &CsvOptions) -> Result<(), CsvError> {
    if let Some(c) = opts.comment
        && (matches!(c, b'\n' | b'\r') || c == opts.quote || opts.delimiter == Some(c))
    {
        return Err(CsvError::Io(IoError::InvalidInput));
    }
    if let Some(delim) = opts.delimiter {
        validate_csv_dialect(delim, opts.quote)
    } else if matches!(opts.quote, b'\n' | b'\r') {
        Err(CsvError::Io(IoError::InvalidInput))
    } else {
        Ok(())
    }
}

/// Sniffs dialect (BOM, delimiter, header) and column [`LogicalType`]s from `src`.
pub fn sniff_csv(src: &[u8], opts: &CsvOptions) -> Result<CsvSchema, CsvError> {
    validate_opts_dialect(opts)?;
    let start = skip_leading_blank_and_comment_lines(
        src,
        if src.starts_with(&UTF8_BOM) { 3 } else { 0 },
        opts.comment,
    );
    sniff_csv_inner(src, start, 0, opts, true, None)
}

/// Sniffs dialect (BOM, delimiter, header) and column [`LogicalType`]s from a [`ReadAt`] source.
pub fn sniff_csv_read_at(reader: &dyn ReadAt, opts: &CsvOptions) -> Result<CsvSchema, CsvError> {
    validate_opts_dialect(opts)?;
    if let Some(slice) = reader.as_slice() {
        return sniff_csv(slice, opts);
    }
    let total_len = reader.len();
    if total_len == 0 {
        return sniff_csv_inner(&[], 0, 0, opts, true, None);
    }
    let mut base_off = 0u64;
    if total_len >= UTF8_BOM.len() as u64 {
        let mut bom = [0u8; 3];
        reader.read_exact_at(0, &mut bom)?;
        if bom == UTF8_BOM {
            base_off = UTF8_BOM.len() as u64;
        }
    }

    let mut buf = Vec::new();
    let extend_buf = |buf: &mut Vec<u8>, base: u64, target: usize| -> Result<(), CsvError> {
        if buf.len() < target {
            let old = buf.len();
            buf.resize(target, 0);
            reader.read_exact_at(base + old as u64, &mut buf[old..])?;
        }
        Ok(())
    };
    let blank_limit = total_len.min(base_off.saturating_add(MAX_SNIFF_ROW0_BYTES as u64));
    while base_off < blank_limit {
        let n = (blank_limit - base_off).min(SNIFF_SAMPLE_BYTES as u64) as usize;
        buf.resize(n, 0);
        reader.read_exact_at(base_off, &mut buf)?;
        let skipped = skip_leading_blank_and_comment_lines(&buf, 0, opts.comment);
        let cr_split =
            skipped + 1 == n && buf[skipped] == b'\r' && base_off + (n as u64) < total_len && {
                let mut next = [0u8; 1];
                reader.read_exact_at(base_off + n as u64, &mut next)?;
                next[0] == b'\n'
            };
        if skipped == n || cr_split {
            base_off += n as u64 + u64::from(cr_split);
            buf.clear();
            continue;
        }
        base_off += skipped as u64;
        if skipped > 0 {
            buf.copy_within(skipped..n, 0);
            buf.truncate(n - skipped);
        }
        break;
    }

    let rem_total = usize::try_from(total_len.saturating_sub(base_off)).unwrap_or(usize::MAX);
    extend_buf(&mut buf, base_off, rem_total.min(SNIFF_SAMPLE_BYTES))?;
    if !buf.is_empty() && (buf.len() as u64) < total_len - base_off {
        let (mut in_quote, max_row0, mut step) = (
            false,
            rem_total.min(MAX_SNIFF_ROW0_BYTES),
            SNIFF_SAMPLE_BYTES,
        );
        let mut row0_end = find_row0_end_parity(&buf, &mut in_quote, opts.quote);
        while row0_end.is_none() && buf.len() < max_row0 {
            let old = buf.len();
            extend_buf(&mut buf, base_off, old + step.min(max_row0 - old))?;
            row0_end =
                find_row0_end_parity(&buf[old..], &mut in_quote, opts.quote).map(|r| old + r);
            step = step.saturating_mul(2).min(MAX_SNIFF_EXTEND_STEP);
        }
        if let Some(r0) = row0_end {
            extend_buf(
                &mut buf,
                base_off,
                rem_total
                    .min(r0.saturating_add(SNIFF_SAMPLE_BYTES))
                    .min(MAX_SNIFF_ROW0_BYTES + SNIFF_SAMPLE_BYTES),
            )?;
        }
    }
    let head_end = base_off.saturating_add(buf.len() as u64);
    let base_off_usize =
        usize::try_from(base_off).map_err(|_| CsvError::Io(IoError::InvalidInput))?;
    sniff_csv_inner(
        &buf,
        0,
        base_off_usize,
        opts,
        head_end == total_len,
        Some((reader, head_end, total_len)),
    )
}

fn sniff_csv_inner(
    src: &[u8],
    start: usize,
    base_offset: usize,
    opts: &CsvOptions,
    is_eof: bool,
    extra_reader: Option<(&dyn ReadAt, u64, u64)>,
) -> Result<CsvSchema, CsvError> {
    validate_opts_dialect(opts)?;
    let fallback_delim = if opts.quote == b',' { b'\t' } else { b',' };
    let empty_schema = |delimiter| CsvSchema {
        columns: Vec::new(),
        delimiter,
        quote: opts.quote,
        has_header: opts.has_header.unwrap_or(false),
        data_start: base_offset.saturating_add(start),
    };
    if start >= src.len() {
        return Ok(empty_schema(opts.delimiter.unwrap_or(fallback_delim)));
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
            opts.comment,
        )
    });
    validate_csv_dialect(delimiter, opts.quote)?;
    let rows = extract_sample_rows(
        src,
        start,
        base_offset,
        delimiter,
        opts.quote,
        opts.comment,
        opts.reject_errors,
        is_eof,
        SNIFF_MAX_ROWS,
    )?;
    if rows.is_empty() {
        return Ok(empty_schema(delimiter));
    }

    let has_header = opts.has_header.unwrap_or_else(|| infer_has_header(&rows));
    let ncols = rows[0].fields.len();
    if ncols > MAX_CSV_COLUMNS {
        return Err(CsvError::Io(IoError::InvalidInput));
    }
    let data_start = base_offset.saturating_add(if has_header {
        skip_leading_blank_and_comment_lines(src, rows[0].next_offset, opts.comment)
    } else {
        start
    });
    let data_rows = if has_header { &rows[1..] } else { &rows[..] };
    let mut types = if opts.all_strings {
        vec![InferredType::Utf8; ncols]
    } else {
        infer_column_types(data_rows, ncols)
    };

    // Multi-offset sniffing (middle + tail) catches late-file schema drift (e.g. `Int64 ->
    // Float64/Utf8`, `Empty -> typed`) without re-scanning the file. Skipped when all columns
    // are already `Utf8` or the file fits inside the initial head sample.
    if ncols > 0 && types.iter().any(|&t| t != InferredType::Utf8) {
        let local_head_end = rows.last().map_or(start, |r| r.next_offset);
        let head_sampled_end = (base_offset as u64).saturating_add(local_head_end as u64);
        if let Some((reader, _head_file_end, total_len)) = extra_reader {
            if total_len > head_sampled_end.saturating_add(EXTRA_SNIFF_SAMPLE_BYTES as u64)
                && total_len > (SNIFF_SAMPLE_BYTES + EXTRA_SNIFF_SAMPLE_BYTES) as u64
            {
                let mut win = vec![0u8; EXTRA_SNIFF_SAMPLE_BYTES];
                let mid_off = (total_len / 2).max(head_sampled_end);
                let tail_off = total_len - EXTRA_SNIFF_SAMPLE_BYTES as u64;
                if mid_off.saturating_add(EXTRA_SNIFF_SAMPLE_BYTES as u64) <= tail_off
                    && reader.read_exact_at(mid_off, &mut win).is_ok()
                {
                    refine_types_from_window(
                        &win,
                        usize::try_from(mid_off).unwrap_or(usize::MAX),
                        delimiter,
                        opts.quote,
                        opts.comment,
                        ncols,
                        false,
                        &mut types,
                    );
                }
                if types.iter().any(|&t| t != InferredType::Utf8)
                    && reader.read_exact_at(tail_off, &mut win).is_ok()
                {
                    refine_types_from_window(
                        &win,
                        usize::try_from(tail_off).unwrap_or(usize::MAX),
                        delimiter,
                        opts.quote,
                        opts.comment,
                        ncols,
                        true,
                        &mut types,
                    );
                }
            }
        } else if is_eof {
            let total_len = src.len();
            if total_len > local_head_end.saturating_add(EXTRA_SNIFF_SAMPLE_BYTES)
                && total_len > SNIFF_SAMPLE_BYTES + EXTRA_SNIFF_SAMPLE_BYTES
            {
                let mid_off = (total_len / 2).max(local_head_end);
                let tail_off = total_len - EXTRA_SNIFF_SAMPLE_BYTES;
                if mid_off + EXTRA_SNIFF_SAMPLE_BYTES <= tail_off {
                    refine_types_from_window(
                        &src[mid_off..mid_off + EXTRA_SNIFF_SAMPLE_BYTES],
                        base_offset.saturating_add(mid_off),
                        delimiter,
                        opts.quote,
                        opts.comment,
                        ncols,
                        false,
                        &mut types,
                    );
                }
                if types.iter().any(|&t| t != InferredType::Utf8) {
                    refine_types_from_window(
                        &src[tail_off..],
                        base_offset.saturating_add(tail_off),
                        delimiter,
                        opts.quote,
                        opts.comment,
                        ncols,
                        true,
                        &mut types,
                    );
                }
            }
        }
    }

    let columns = types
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
        let n_cols = if cfg!(miri) { 64usize } else { 2_000usize };
        let mut csv = String::new();
        for i in 0..n_cols {
            if i > 0 {
                csv.push(',');
            }
            csv.push_str(&format!("col_{i}"));
        }
        csv.push('\n');
        for i in 0..n_cols {
            if i > 0 {
                csv.push(',');
            }
            csv.push_str(&format!("val_{i}"));
        }
        csv.push('\n');

        let schema = sniff_csv(csv.as_bytes(), &CsvOptions::default()).unwrap();
        assert!(schema.has_header);
        assert_eq!(schema.columns.len(), n_cols);
        let last_name = format!("col_{}", n_cols - 1);
        assert_eq!(schema.columns[n_cols - 1].name, last_name);

        // Duplicate column name in row 0 disables header inference.
        let dup_csv = csv.replacen(&last_name, "col_0", 1);
        let dup_schema = sniff_csv(dup_csv.as_bytes(), &CsvOptions::default()).unwrap();
        assert!(!dup_schema.has_header);
    }

    #[test]
    fn leading_zero_zip_stays_utf8_and_all_strings_and_comment_options_work() {
        let zip_csv = b"zip,num,frac,zero\n01234,42,0.5,0\n00701,99,-0.25,0\n";
        let s = sniff_csv(zip_csv, &CsvOptions::default()).unwrap();
        assert_eq!(s.columns[0].logical_type, LogicalType::Utf8);
        assert_eq!(s.columns[1].logical_type, LogicalType::Int64);
        assert_eq!(s.columns[2].logical_type, LogicalType::Float64);
        assert_eq!(s.columns[3].logical_type, LogicalType::Int64);

        let s_all = sniff_csv(
            zip_csv,
            &CsvOptions {
                all_strings: true,
                ..CsvOptions::default()
            },
        )
        .unwrap();
        assert!(
            s_all
                .columns
                .iter()
                .all(|c| c.logical_type == LogicalType::Utf8)
        );

        let commented = b"# file header\n# another comment\nid,val\n1,10\n2,20\n";
        let s_com = sniff_csv(
            commented,
            &CsvOptions {
                comment: Some(b'#'),
                ..CsvOptions::default()
            },
        )
        .unwrap();
        assert!(s_com.has_header);
        assert_eq!(s_com.columns[0].name, "id");
        assert_eq!(s_com.columns[0].logical_type, LogicalType::Int64);
        assert_eq!(&commented[s_com.data_start..], b"1,10\n2,20\n");
    }
}
