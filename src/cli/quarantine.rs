//! Quarantine NDJSON writer, shared NDJSON/DSV screening helpers, and circuit-breaker tracking
//! (`--quarantine FILE`, `--skip-bad`, `--max-bad-rows N`, `--max-bad-ratio R`).

#![forbid(unsafe_code)]

use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};

use stury::formats::json as fjson;
use stury::model::TreeTape;
use stury::model::columnar::ScalarValue as SV;

use super::args::CliOptions;
use super::cancel;
use super::diag::CliError as E;
use super::input::{sf, ss, su};
use super::out::compact_json_scalar;

const MAX_QUARANTINE_TEXT_BYTES: usize = 64 * 1024;
/// Minimum rows observed before mid-stream ratio trip (EOF always checks exact ratio).
const RATIO_STREAM_WINDOW: u64 = 20;
const CIRCUIT_BREAKER_PREFIX: &str = "stury: quarantine circuit breaker tripped";

#[derive(Debug, Clone)]
pub(crate) struct QuarantineProblem<'a> {
    pub(crate) pointer: &'a str,
    pub(crate) code: &'a str,
    pub(crate) message: &'a str,
}

/// Returns `true` when `e` was raised by a quarantine circuit breaker (`--max-bad-rows` /
/// `--max-bad-ratio`) and must abort immediately rather than be treated as a normal finding.
pub(crate) fn is_circuit_breaker_error(e: &E) -> bool {
    e.message.starts_with(CIRCUIT_BREAKER_PREFIX)
}

enum QuarantineSink {
    File(BufWriter<File>),
    Stderr,
    Stdout,
    None,
}

/// Active quarantine writer + circuit-breaker state for bad rows/records.
/// Must be opened ONCE per CLI invocation so multi-file runs append and enforce limits cumulatively.
pub(crate) struct QuarantineGuard {
    sink: QuarantineSink,
    path: Option<String>,
    pub(crate) max_bad_rows: Option<u64>,
    pub(crate) max_bad_ratio: Option<f64>,
    pub(crate) total_rows: u64,
    pub(crate) bad_rows: u64,
}

impl QuarantineGuard {
    pub(crate) fn is_enabled(o: &CliOptions) -> bool {
        o.quarantine.is_some()
            || o.skip_bad
            || o.max_bad_rows.is_some()
            || o.max_bad_ratio.is_some()
    }

    pub(crate) fn open_if_enabled(o: &CliOptions) -> Result<Option<Self>, E> {
        if Self::is_enabled(o) {
            Self::open(o).map(Some)
        } else {
            Ok(None)
        }
    }

    pub(crate) fn open(o: &CliOptions) -> Result<Self, E> {
        let sink = match o.quarantine.as_deref() {
            None => QuarantineSink::None,
            Some("-") => {
                return Err(E::usage(
                    "stury: error: --quarantine requires a file path (use /dev/stderr to stream to stderr), not '-'",
                ));
            }
            Some("/dev/stderr") => QuarantineSink::Stderr,
            Some("/dev/stdout") => QuarantineSink::Stdout,
            Some(path) => {
                let f = OpenOptions::new()
                    .write(true)
                    .create(true)
                    .truncate(true)
                    .open(path)
                    .map_err(|e| {
                        E::usage(format!("stury: error: Could not open file {path}: {e}"))
                    })?;
                QuarantineSink::File(BufWriter::new(f))
            }
        };
        Ok(Self {
            sink,
            path: o.quarantine.clone(),
            max_bad_rows: o.max_bad_rows,
            max_bad_ratio: o.max_bad_ratio,
            total_rows: 0,
            bad_rows: 0,
        })
    }

    /// Records a valid row/record.
    pub(crate) fn record_good(&mut self) {
        self.total_rows = self.total_rows.saturating_add(1);
    }

    /// Records a bad row/record, writes its NDJSON envelope if `--quarantine` is active,
    /// and checks the circuit breakers immediately.
    pub(crate) fn record_bad(
        &mut self,
        record_no: u64,
        at: &str,
        raw_text: &[u8],
        title: &str,
        status: u16,
        errors: &[QuarantineProblem<'_>],
    ) -> Result<(), E> {
        self.total_rows = self.total_rows.saturating_add(1);
        self.bad_rows = self.bad_rows.saturating_add(1);
        self.emit_envelope(record_no, at, raw_text, title, status, errors)?;

        if let Some(lim) = self.max_bad_rows
            && self.bad_rows > lim
        {
            self.flush()?;
            return Err(E::runtime(format!(
                "{CIRCUIT_BREAKER_PREFIX} at {at}: {} bad rows exceeded --max-bad-rows {lim}",
                self.bad_rows
            )));
        }
        if let Some(max_r) = self.max_bad_ratio
            && self.total_rows >= RATIO_STREAM_WINDOW
        {
            let ratio = self.bad_rows as f64 / self.total_rows as f64;
            if ratio > max_r {
                self.flush()?;
                return Err(E::runtime(format!(
                    "{CIRCUIT_BREAKER_PREFIX} at {at}: bad row ratio {:.4} ({}/{}) exceeded --max-bad-ratio {max_r}",
                    ratio, self.bad_rows, self.total_rows
                )));
            }
        }
        Ok(())
    }

    /// Performs final ratio circuit-breaker check at EOF and flushes the quarantine file.
    pub(crate) fn finish(&mut self) -> Result<(), E> {
        self.flush()?;
        if let Some(max_r) = self.max_bad_ratio
            && self.total_rows > 0
        {
            let ratio = self.bad_rows as f64 / self.total_rows as f64;
            if ratio > max_r {
                return Err(E::runtime(format!(
                    "{CIRCUIT_BREAKER_PREFIX}: bad row ratio {:.4} ({}/{}) exceeded --max-bad-ratio {max_r}",
                    ratio, self.bad_rows, self.total_rows
                )));
            }
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), E> {
        match &mut self.sink {
            QuarantineSink::File(w) => w.flush().map_err(|e| {
                E::runtime(format!(
                    "stury: error: Could not write file {}: {e}",
                    self.path.as_deref().unwrap_or("<quarantine>")
                ))
            }),
            QuarantineSink::Stderr => io::stderr().lock().flush().map_err(E::rt),
            QuarantineSink::Stdout => io::stdout().lock().flush().map_err(E::rt),
            QuarantineSink::None => Ok(()),
        }
    }

    fn emit_envelope(
        &mut self,
        record_no: u64,
        at: &str,
        raw_text: &[u8],
        title: &str,
        status: u16,
        errors: &[QuarantineProblem<'_>],
    ) -> Result<(), E> {
        if matches!(self.sink, QuarantineSink::None) {
            return Ok(());
        }
        let raw_text = raw_text.strip_suffix(b"\n").unwrap_or(raw_text);
        let raw_text = raw_text.strip_suffix(b"\r").unwrap_or(raw_text);
        let truncated = raw_text.len() > MAX_QUARANTINE_TEXT_BYTES;
        let capped = if truncated {
            let mut cut = MAX_QUARANTINE_TEXT_BYTES;
            while cut > 0
                && cut > MAX_QUARANTINE_TEXT_BYTES.saturating_sub(4)
                && (raw_text[cut] & 0xC0) == 0x80
            {
                cut -= 1;
            }
            &raw_text[..cut]
        } else {
            raw_text
        };

        let errs: Vec<SV> = errors
            .iter()
            .map(|e| {
                SV::Struct(vec![
                    ss("pointer", e.pointer),
                    ss("code", e.code),
                    ss("message", e.message),
                ])
            })
            .collect();
        let mut fields = vec![
            su("record", record_no),
            ss("at", at),
            ss("text", String::from_utf8_lossy(capped).into_owned()),
        ];
        if truncated {
            fields.push(sf("truncated", SV::Bool(true)));
        }
        fields.push(sf(
            "problem",
            SV::Struct(vec![
                ss("title", title),
                su("status", u64::from(status)),
                sf("errors", SV::List(errs)),
            ]),
        ));
        let mut line = compact_json_scalar(&SV::Struct(fields));
        line.push('\n');

        let write_res = match &mut self.sink {
            QuarantineSink::File(w) => w.write_all(line.as_bytes()),
            QuarantineSink::Stderr => io::stderr().lock().write_all(line.as_bytes()),
            QuarantineSink::Stdout => io::stdout().lock().write_all(line.as_bytes()),
            QuarantineSink::None => Ok(()),
        };
        write_res.map_err(|e| {
            E::runtime(format!(
                "stury: error: Could not write file {}: {e}",
                self.path.as_deref().unwrap_or("<quarantine>")
            ))
        })
    }
}

/// Screens a single NDJSON line, quarantining parse/node-cap failures into `guard`.
/// When `build_tape` is `true`, parses into a [`TreeTape`] and passes `Some(&tape)` to `on_good`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn screen_ndjson_line<R>(
    line: &[u8],
    ln: i64,
    nm: &str,
    po: fjson::ParseOptions,
    max_nodes: Option<usize>,
    build_tape: bool,
    guard: &mut QuarantineGuard,
    mut on_good: impl FnMut(&[u8], Option<&TreeTape<'_>>) -> Result<R, E>,
) -> Result<Option<R>, E> {
    cancel::check_cancelled()?;
    let res: Result<Option<TreeTape<'_>>, (usize, String)> = if build_tape || max_nodes.is_some() {
        match fjson::build_with_options(line, po) {
            Ok(t) if max_nodes.is_some_and(|cap| t.nodes().len() > cap) => Err((
                0,
                format!(
                    "node count ({}) exceeds --max-nodes ({})",
                    t.nodes().len(),
                    max_nodes.unwrap_or(0)
                ),
            )),
            Ok(t) => Ok(Some(t)),
            Err(_) if cancel::is_cancelled() => return Err(cancel::cancelled_error()),
            Err(e) => Err((e.offset as usize, e.kind.to_string())),
        }
    } else {
        match fjson::validate_with_options(line, po) {
            Ok(()) => Ok(None),
            Err(_) if cancel::is_cancelled() => return Err(cancel::cancelled_error()),
            Err(e) => Err((e.offset as usize, e.kind.to_string())),
        }
    };
    match res {
        Ok(tape) => {
            guard.record_good();
            on_good(line, tape.as_ref()).map(Some)
        }
        Err((off, msg)) => {
            let at = format!("{nm}:{ln}:{}", off + 1);
            let prob = [QuarantineProblem {
                pointer: "",
                code: "json.parse",
                message: &msg,
            }];
            guard.record_bad(ln as u64, &at, line, "Bad record", 400, &prob)?;
            Ok(None)
        }
    }
}

/// Screens raw NDJSON bytes into clean NDJSON bytes using a shared [`QuarantineGuard`].
pub(crate) fn screen_ndjson_bytes(
    raw: &[u8],
    nm: &str,
    po: fjson::ParseOptions,
    max_nodes: Option<usize>,
    guard: &mut QuarantineGuard,
) -> Result<Vec<u8>, E> {
    let mut clean = Vec::with_capacity(raw.len());
    for (idx, line) in raw.split(|&b| b == b'\n').enumerate() {
        let trimmed = line.strip_suffix(b"\r").unwrap_or(line);
        if trimmed.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let _ = screen_ndjson_line(
            trimmed,
            (idx + 1) as i64,
            nm,
            po,
            max_nodes,
            false,
            guard,
            |ok_line, _| {
                clean.extend_from_slice(ok_line);
                clean.push(b'\n');
                Ok(())
            },
        )?;
    }
    Ok(clean)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DsvScreenOpts {
    pub(crate) delim: u8,
    pub(crate) quote: u8,
    pub(crate) comment: Option<u8>,
    pub(crate) has_header: bool,
    pub(crate) ragged: bool,
    /// When `false`, syntax-valid rows are NOT counted via `record_good()` yet because a
    /// downstream schema validator will count each row as good or bad once.
    pub(crate) count_good: bool,
}

fn trim_crlf(raw: &[u8]) -> &[u8] {
    let s = raw.strip_suffix(b"\n").unwrap_or(raw);
    s.strip_suffix(b"\r").unwrap_or(s)
}

fn first_line_end(body: &[u8], start: usize) -> usize {
    match body[start..].iter().position(|&b| b == b'\n') {
        Some(rel) => start + rel + 1,
        None => body.len(),
    }
}

/// Validates and filters CSV/TSV bytes row-by-row for quarantine mode.
///
/// Validates UTF-8 per row, bounds unterminated quotes cleanly by rewinding to the single
/// offending line so subsequent valid rows are never swallowed or quote-flipped, and rejects
/// malformed header rows cleanly.
pub(crate) fn screen_dsv_bytes(
    raw: &[u8],
    display: &str,
    opts: DsvScreenOpts,
    guard: &mut QuarantineGuard,
) -> Result<Vec<u8>, E> {
    let DsvScreenOpts {
        delim,
        quote,
        comment,
        has_header,
        ragged,
        count_good,
    } = opts;
    let body = raw.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(raw);
    let mut clean = Vec::with_capacity(body.len());
    let mut expected_cols: Option<usize> = None;
    let mut header_seen = false;
    let mut rec_no = 0u64;
    let mut pos = 0usize;
    let mut line_no = 1usize;

    while pos < body.len() {
        cancel::check_cancelled()?;
        let start = pos;
        let start_line = line_no;
        let mut in_quotes = false;
        let mut crossed_nl = false;
        let mut quote_span_limit = false;
        while pos < body.len() {
            let b = body[pos];
            if b == quote {
                if in_quotes && pos + 1 < body.len() && body[pos + 1] == quote {
                    pos += 2;
                    continue;
                }
                in_quotes = !in_quotes;
                pos += 1;
            } else if b == b'\n' && !in_quotes {
                pos += 1;
                line_no += 1;
                break;
            } else {
                if b == b'\n' {
                    crossed_nl = true;
                    line_no += 1;
                }
                pos += 1;
                if in_quotes && pos - start > MAX_QUARANTINE_TEXT_BYTES {
                    quote_span_limit = true;
                    break;
                }
            }
        }
        let mut trimmed = trim_crlf(&body[start..pos]);
        if trimmed.is_empty() {
            continue;
        }
        if let Some(cm) = comment
            && trimmed.first() == Some(&cm)
        {
            continue;
        }

        let validate_row = |slice: &[u8], unclosed: bool| -> Result<usize, String> {
            if unclosed {
                return Err("unterminated quoted field".into());
            }
            if core::str::from_utf8(slice).is_err() {
                return Err("invalid UTF-8 in row".into());
            }
            count_dsv_fields(slice, delim, quote)
        };

        let mut parsed = validate_row(trimmed, in_quotes || quote_span_limit);
        // If a multi-line scan failed (unterminated quote reached EOF, hit span cap, or broke
        // subsequent rows), rewind to the end of `start_line` so later valid rows are preserved.
        let need_rewind = crossed_nl
            && (parsed.is_err()
                || (!ragged
                    && expected_cols
                        .is_some_and(|exp| parsed.as_ref().ok().copied() != Some(exp))));
        if need_rewind {
            pos = first_line_end(body, start);
            line_no = start_line + 1;
            trimmed = trim_crlf(&body[start..pos]);
            parsed =
                validate_row(trimmed, false).and_then(|_| Err("unterminated quoted field".into()));
        }

        if has_header && !header_seen {
            header_seen = true;
            match parsed {
                Ok(cols) => {
                    expected_cols = Some(cols);
                    clean.extend_from_slice(trimmed);
                    clean.push(b'\n');
                    continue;
                }
                Err(msg) => {
                    let at = format!("{display}:{start_line}:1");
                    guard.record_bad(
                        0,
                        &at,
                        trimmed,
                        "Bad header",
                        400,
                        &[QuarantineProblem {
                            pointer: "",
                            code: "dsv.header",
                            message: &msg,
                        }],
                    )?;
                    return Err(E::rt_at(
                        display,
                        format!("malformed header at line {start_line}: {msg}"),
                    ));
                }
            }
        }

        rec_no += 1;
        let bad_msg = match parsed {
            Err(msg) => Some(msg),
            Ok(n) => {
                if let Some(exp) = expected_cols {
                    if !ragged && n != exp {
                        Some(format!("wrong number of fields: expected {exp}, got {n}"))
                    } else {
                        None
                    }
                } else {
                    expected_cols = Some(n);
                    None
                }
            }
        };

        if let Some(msg) = bad_msg {
            let at = format!("{display}:{start_line}:1");
            guard.record_bad(
                rec_no,
                &at,
                trimmed,
                "Bad record",
                400,
                &[QuarantineProblem {
                    pointer: "",
                    code: "dsv.parse",
                    message: &msg,
                }],
            )?;
        } else {
            if count_good {
                guard.record_good();
            }
            clean.extend_from_slice(trimmed);
            clean.push(b'\n');
        }
    }
    Ok(clean)
}

fn count_dsv_fields(row: &[u8], delim: u8, quote: u8) -> Result<usize, String> {
    let mut fields = 1usize;
    let mut i = 0usize;
    while i < row.len() {
        if row[i] == quote {
            i += 1;
            let mut closed = false;
            while i < row.len() {
                if row[i] == quote {
                    if i + 1 < row.len() && row[i + 1] == quote {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err("unterminated quoted field".into());
            }
            if i < row.len() {
                if row[i] == delim {
                    fields += 1;
                    i += 1;
                } else {
                    return Err("unexpected character after closing quote".into());
                }
            }
        } else {
            while i < row.len() && row[i] != delim {
                if row[i] == quote {
                    return Err("bare quote inside unquoted field".into());
                }
                i += 1;
            }
            if i < row.len() && row[i] == delim {
                fields += 1;
                i += 1;
            }
        }
    }
    Ok(fields)
}
