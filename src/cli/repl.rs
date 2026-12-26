//! Interactive cancellable multi-language REPL (`stury repl` / `stury --repl`).

#![forbid(unsafe_code)]

use std::io::{self, BufReader, IsTerminal, Write};

use stury::host::MonotonicClock;
use stury::model::columnar::ScalarValue;
use stury::model::format::{CapFlags as C, FormatId as F};
use stury::model::write::WriteOptions;
use stury::ops::query::QueryEngine;
use stury::ops::schema::codegen::CodegenTarget;

use super::RunExit;
use super::args::{CliOptions, OutputFormat, QueryLang};
use super::cancel;
use super::completions::HELP_REPL;
use super::diag::{CliError as E, EXIT_OK};
use super::eval::{
    EvalError, QueryInput, compile_query, decode_doc_bytes, eval_compiled, infer_schema_str,
    parse_query_lang, scalar_stats, write_scalars_to_format,
};
use super::input::{ReadLineOutcome, Res, read_bounded_line, table_source_from_input};
use super::io::{LazyExecutor, open_input_bounded};
use super::out::{build_write_options_for, compact_json_scalar};
use super::table::write_scalars_as_display_table;

const MAX_REPL_LINE_BYTES: usize = 1024 * 1024;
const MAX_HISTORY_ENTRIES: usize = 512;

struct ReplModeGuard;
impl ReplModeGuard {
    fn enter() -> Self {
        cancel::set_repl_mode(true);
        cancel::reset();
        Self
    }
}
impl Drop for ReplModeGuard {
    fn drop(&mut self) {
        cancel::set_repl_mode(false);
    }
}

struct LoadedDoc {
    label: String,
    format: F,
    raw: Vec<u8>,
    scalar: ScalarValue,
    ndjson_rows: Option<Vec<u8>>,
}

impl LoadedDoc {
    fn null_doc() -> Self {
        Self {
            label: "<null>".into(),
            format: F::Json,
            raw: b"null".to_vec(),
            scalar: ScalarValue::Null,
            ndjson_rows: None,
        }
    }

    fn load_file(path: &str, o: &CliOptions, from_override: Option<F>) -> Result<Self, E> {
        let mut src = open_input_bounded(Some(path), o.max_memory, from_override)?;
        let label = src.name().to_owned();
        let fmt = src.detect_format(from_override, Some(path));
        let flags = fmt.caps().flags;

        if flags.contains(C::READ_TABLE) && !flags.contains(C::READ_TREE) {
            let ex = LazyExecutor::new(o.threads);
            let len = src.byte_len();
            let tbl = table_source_from_input(src, fmt, o, None)?;
            let bs = tbl
                .scan(None, &[], ex.select(len), cancel::token())
                .map_err(|e| {
                    if cancel::is_engine_cancelled(&e) {
                        cancel::cancelled_error()
                    } else {
                        E::rt_at(&label, e)
                    }
                })?;
            let sh = tbl.table_schema();
            let (mut rows, mut nd, mut est_mem, mut nodes) =
                (Vec::new(), Vec::new(), 0usize, 0usize);
            for b in &bs {
                for r in 0..b.len() {
                    cancel::check_cancelled()?;
                    let p = b.sel.as_ref().map_or(r, |s| s[r] as usize);
                    let row = ScalarValue::Struct(
                        b.columns
                            .iter()
                            .enumerate()
                            .map(|(ci, c)| {
                                let n = sh
                                    .columns
                                    .get(ci)
                                    .map_or_else(|| format!("col_{ci}"), |cd| cd.name.clone());
                                (n.into_boxed_str(), c.slice_row_typed_scalar(p))
                            })
                            .collect(),
                    );
                    let row_json = compact_json_scalar(&row);
                    let (rb, rn) = scalar_stats(&row);
                    est_mem = est_mem
                        .saturating_add(rb)
                        .saturating_add(row_json.len() + 1);
                    nodes = nodes.saturating_add(rn);
                    if let Some(cap) = o.max_memory
                        && est_mem > cap
                    {
                        return Err(E::rt_at(
                            &label,
                            format!("loaded table exceeds --max-memory ({cap} bytes)"),
                        ));
                    }
                    if let Some(cap) = o.max_nodes
                        && nodes > cap
                    {
                        return Err(E::rt_at(
                            &label,
                            format!("loaded table exceeds --max-nodes ({cap})"),
                        ));
                    }
                    nd.extend_from_slice(row_json.as_bytes());
                    nd.push(b'\n');
                    rows.push(row);
                }
            }
            return Ok(Self {
                label,
                format: F::Ndjson,
                raw: nd,
                scalar: ScalarValue::List(rows),
                ndjson_rows: None,
            });
        }

        let raw = src.read_all_bounded(o.max_memory)?;
        let (scalar, ndjson_rows) =
            decode_doc_bytes(&raw, fmt, o).map_err(|e| E::rt_at(&label, e))?;
        Ok(Self {
            label,
            format: fmt,
            raw,
            scalar,
            ndjson_rows,
        })
    }

    fn as_input(&self) -> QueryInput<'_> {
        QueryInput {
            raw: &self.raw,
            format: self.format,
            scalar: Some(&self.scalar),
            ndjson_rows: self
                .ndjson_rows
                .as_deref()
                .or_else(|| (self.format == F::Ndjson).then_some(self.raw.as_slice())),
            raw_line: false,
        }
    }
}

fn has_odd_trailing_backslashes(s: &str) -> bool {
    s.bytes().rev().take_while(|&b| b == b'\\').count() % 2 == 1
}

pub(crate) fn expr_needs_continuation(buf: &str, lang: QueryLang) -> bool {
    let bytes = buf.as_bytes();
    let (mut paren, mut bracket, mut brace, mut quote, mut i) = (0i32, 0i32, 0i32, 0u8, 0usize);
    let mut interp: Vec<i32> = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if quote != 0 {
            if b == b'\\' {
                if quote == b'"'
                    && matches!(lang, QueryLang::Jq | QueryLang::Sq)
                    && bytes.get(i + 1) == Some(&b'(')
                {
                    interp.push(paren);
                    paren += 1;
                    quote = 0;
                    i += 2;
                    continue;
                }
                i = (i + 2).min(bytes.len());
                continue;
            }
            if b == quote {
                quote = 0;
            }
            i += 1;
            continue;
        }
        if (b == b'#' && matches!(lang, QueryLang::Sq | QueryLang::Jq))
            || (b == b'-' && lang == QueryLang::Sql && bytes.get(i + 1) == Some(&b'-'))
        {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/'
            && matches!(lang, QueryLang::Sql | QueryLang::Css)
            && bytes.get(i + 1) == Some(&b'*')
        {
            i += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return true;
            }
            continue;
        }
        match b {
            b'"' | b'\'' => quote = b,
            b'(' => paren += 1,
            b')' => {
                paren -= 1;
                if interp.last() == Some(&paren) {
                    interp.pop();
                    quote = b'"';
                }
            }
            b'[' => bracket += 1,
            b']' => bracket -= 1,
            b'{' => brace += 1,
            b'}' => brace -= 1,
            _ => {}
        }
        i += 1;
    }
    quote != 0 || !interp.is_empty() || paren > 0 || bracket > 0 || brace > 0
}

fn parse_output_format(s: &str) -> Result<OutputFormat, String> {
    match s.to_ascii_lowercase().as_str() {
        "raw" => Ok(OutputFormat::Raw),
        "table" => Ok(OutputFormat::Table),
        other => F::from_name(other)
            .filter(|f| f.caps().flags.intersects(C::WRITE_TREE | C::WRITE_BATCH))
            .map(OutputFormat::Format)
            .ok_or_else(|| format!("unknown or non-writable output format '{s}'")),
    }
}

fn format_output_name(fmt: OutputFormat) -> &'static str {
    match fmt {
        OutputFormat::Raw => "raw",
        OutputFormat::Table => "table",
        OutputFormat::Format(f) => f.name(),
    }
}

fn render_scalars(
    values: &[ScalarValue],
    out_fmt: OutputFormat,
    o: &CliOptions,
    stdout: &mut impl Write,
) -> Result<(), String> {
    if values.is_empty() {
        return Ok(());
    }
    match out_fmt {
        OutputFormat::Raw => {
            for v in values {
                match v {
                    ScalarValue::Utf8(s) => writeln!(stdout, "{s}"),
                    other => writeln!(stdout, "{}", compact_json_scalar(other)),
                }
                .map_err(|e| e.to_string())?;
            }
        }
        OutputFormat::Table => {
            let mut buf = Vec::new();
            write_scalars_as_display_table(values, false, false, &mut buf)
                .map_err(|e| e.to_string())?;
            stdout.write_all(&buf).map_err(|e| e.to_string())?;
        }
        OutputFormat::Format(fmt) => {
            let mut wo: WriteOptions = build_write_options_for(o, fmt);
            wo.color = false;
            if fmt == F::Json && o.explicit_indent.is_none() && !o.tab && !o.compact {
                wo.compact = false;
                wo.indent = 2;
            }
            let mut buf = write_scalars_to_format(values, fmt, wo).map_err(|e| e.to_string())?;
            if !buf.is_empty() && !buf.ends_with(b"\n") {
                buf.push(b'\n');
            }
            stdout.write_all(&buf).map_err(|e| e.to_string())?;
        }
    }
    stdout.flush().map_err(|e| e.to_string())
}

struct ReplState<'a> {
    o: &'a CliOptions,
    is_tty: bool,
    lang: QueryLang,
    from_override: Option<F>,
    out_fmt: OutputFormat,
    doc: LoadedDoc,
    eng: QueryEngine,
    clock: MonotonicClock,
    history: Vec<String>,
}

impl ReplState<'_> {
    fn handle_cmd(&mut self, rest: &str, out: &mut impl Write, err: &mut impl Write) -> bool {
        let mut parts = rest.splitn(2, char::is_whitespace);
        let cmd = parts.next().unwrap_or("").to_ascii_lowercase();
        let arg = parts.next().map_or("", str::trim);
        match cmd.as_str() {
            "quit" | "q" | "exit" => return true,
            "help" | "?" => {
                let _ = write!(out, "{HELP_REPL}").and_then(|()| out.flush());
            }
            "clear" => {
                if self.is_tty {
                    let _ = write!(err, "\x1b[2J\x1b[H").and_then(|()| err.flush());
                }
            }
            "history" => {
                for (i, h) in self.history.iter().enumerate() {
                    let _ = writeln!(out, "{:>4}  {}", i + 1, h.replace('\n', " "));
                }
                let _ = out.flush();
            }
            "lang" if arg.is_empty() => {
                let _ = writeln!(out, "{}", self.lang.name()).and_then(|()| out.flush());
            }
            "lang" => match parse_query_lang(arg) {
                Some(l) => {
                    self.lang = l;
                    if self.is_tty {
                        let _ = writeln!(err, "language: {}", l.name());
                    }
                }
                None => {
                    let _ = writeln!(
                        err,
                        "error: unknown language '{arg}' (expected: sq, jq, sql, jsonpath, xpath, css)"
                    );
                }
            },
            "to" if arg.is_empty() => {
                let _ = writeln!(out, "{}", format_output_name(self.out_fmt))
                    .and_then(|()| out.flush());
            }
            "to" => match parse_output_format(arg) {
                Ok(nf) => {
                    self.out_fmt = nf;
                    if self.is_tty {
                        let _ = writeln!(err, "output: {}", format_output_name(nf));
                    }
                }
                Err(msg) => {
                    let _ = writeln!(err, "error: {msg}");
                }
            },
            "from" if arg.is_empty() => {
                let _ = writeln!(out, "{}", self.from_override.map_or("auto", F::name))
                    .and_then(|()| out.flush());
            }
            "from" if arg.eq_ignore_ascii_case("auto") => self.from_override = None,
            "from" => match F::from_name(arg) {
                Some(nf) => self.from_override = Some(nf),
                None => {
                    let _ = writeln!(err, "error: unknown format '{arg}'");
                }
            },
            "load" if arg.is_empty() => {
                let _ = writeln!(err, "usage: :load <FILE>");
            }
            "load" => match LoadedDoc::load_file(arg, self.o, self.from_override) {
                Ok(nd) => {
                    if self.is_tty {
                        let _ = writeln!(
                            err,
                            "loaded {} ({}, {} bytes)",
                            nd.label,
                            nd.format.name(),
                            nd.raw.len()
                        );
                    }
                    self.doc = nd;
                }
                Err(e) => {
                    let _ = writeln!(err, "error: {}", e.message);
                }
            },
            "schema" => match infer_schema_str(
                &self.doc.raw,
                self.doc.format,
                CodegenTarget::JsonSchema202012,
                self.o,
            ) {
                Ok(s) => {
                    let _ = write!(out, "{s}");
                    if !s.ends_with('\n') {
                        let _ = writeln!(out);
                    }
                    let _ = out.flush();
                }
                Err(e) => {
                    let _ = writeln!(err, "error: {e}");
                }
            },
            _ => {
                let _ = writeln!(
                    err,
                    "error: unknown command ':{cmd}' (type :help for available commands)"
                );
            }
        }
        false
    }

    fn eval_and_print(&self, expr: &str, out: &mut impl Write, err: &mut impl Write) {
        cancel::reset();
        if self.lang == QueryLang::Peg {
            let _ = writeln!(
                err,
                "error: PEG queries are not supported in REPL (use :lang sq|jq|sql|jsonpath|xpath|css)"
            );
            let _ = err.flush();
            return;
        }
        let res = compile_query(self.lang, expr, self.o)
            .and_then(|c| eval_compiled(&c, self.doc.as_input(), self.o, &self.eng, &self.clock));
        match res {
            Ok(vals) if !cancel::is_cancelled() => {
                if let Err(msg) = render_scalars(&vals, self.out_fmt, self.o, out) {
                    let _ = writeln!(err, "error: {msg}");
                }
            }
            Err(EvalError::Compile(msg, _) | EvalError::Runtime(msg))
                if !cancel::is_cancelled() =>
            {
                let _ = writeln!(err, "error: {msg}");
            }
            _ => {
                cancel::reset();
                let _ = writeln!(err, "^C (cancelled)");
            }
        }
        let _ = err.flush();
    }
}

pub(crate) fn run_repl(o: &CliOptions) -> Res {
    let _guard = ReplModeGuard::enter();
    let is_tty = io::stdin().is_terminal();
    let lang = if o.explicit_lang && o.lang != QueryLang::Peg {
        o.lang
    } else {
        QueryLang::Sq
    };
    let doc = match o.files.first() {
        Some(path) => LoadedDoc::load_file(path, o, o.from)?,
        None => LoadedDoc::null_doc(),
    };
    let mut st = ReplState {
        o,
        is_tty,
        lang,
        from_override: o.from,
        out_fmt: o.to.unwrap_or(OutputFormat::Format(F::Json)),
        doc,
        eng: QueryEngine::new(),
        clock: MonotonicClock::new(),
        history: Vec::new(),
    };
    let (mut reader, mut stdout, mut stderr) =
        (BufReader::new(io::stdin()), io::stdout(), io::stderr());
    if is_tty {
        let _ = writeln!(
            stderr,
            "stury REPL ({}, input: {} [{}]) — type :help for commands, :quit to exit",
            st.lang.name(),
            st.doc.label,
            st.doc.format.name()
        );
        let _ = stderr.flush();
    }

    let (mut pending, mut empty_ctrl_c) = (String::new(), 0u8);
    loop {
        if is_tty {
            let _ = if pending.is_empty() {
                write!(stderr, "stury({})> ", st.lang.name())
            } else {
                write!(stderr, "...> ")
            };
            let _ = stderr.flush();
        }
        let max_piece = MAX_REPL_LINE_BYTES.saturating_sub(pending.len());
        let raw_line = match read_bounded_line(&mut reader, max_piece, true) {
            Ok(ReadLineOutcome::Eof) => {
                if !pending.trim().is_empty() {
                    st.eval_and_print(pending.trim(), &mut stdout, &mut stderr);
                }
                break;
            }
            Ok(ReadLineOutcome::TooLarge) => {
                let _ = writeln!(stderr, "error: expression exceeds maximum line length");
                pending.clear();
                empty_ctrl_c = 0;
                continue;
            }
            Ok(ReadLineOutcome::Line(b)) => b,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {
                cancel::reset();
                if !pending.is_empty() {
                    pending.clear();
                    empty_ctrl_c = 0;
                    if is_tty {
                        let _ = writeln!(stderr, "^C");
                    }
                    continue;
                }
                empty_ctrl_c = empty_ctrl_c.saturating_add(1);
                if empty_ctrl_c >= 2 {
                    if is_tty {
                        let _ = writeln!(stderr, "^C");
                    }
                    break;
                }
                if is_tty {
                    let _ = writeln!(stderr, "^C (press Ctrl-C again or :quit to exit)");
                }
                continue;
            }
            Err(e) => return Err(E::rt_at("repl", e)),
        };
        if cancel::is_cancelled() {
            cancel::reset();
            pending.clear();
            empty_ctrl_c = 0;
            if is_tty {
                let _ = writeln!(stderr, "^C");
            }
            continue;
        }
        empty_ctrl_c = 0;
        let Ok(line) = String::from_utf8(raw_line) else {
            let _ = writeln!(stderr, "error: input line is not valid UTF-8");
            pending.clear();
            continue;
        };
        if !pending.is_empty() {
            match line.trim() {
                ":clear" => {
                    pending.clear();
                    if is_tty {
                        let _ = write!(stderr, "\x1b[2J\x1b[H").and_then(|()| stderr.flush());
                    }
                    continue;
                }
                ":quit" | ":q" | ":exit" => break,
                _ => {}
            }
        } else {
            let cmd_line = line.trim();
            if cmd_line.is_empty() {
                continue;
            }
            if let Some(rest) = cmd_line.strip_prefix(':') {
                if st.handle_cmd(rest, &mut stdout, &mut stderr) {
                    break;
                }
                continue;
            }
        }

        let explicit_cont = has_odd_trailing_backslashes(&line);
        let piece = if explicit_cont {
            &line[..line.len() - 1]
        } else {
            &line
        };
        if !pending.is_empty() {
            pending.push('\n');
        }
        pending.push_str(piece);
        if explicit_cont || expr_needs_continuation(&pending, st.lang) {
            continue;
        }
        let expr = std::mem::take(&mut pending);
        let trimmed = expr.trim();
        if trimmed.is_empty() {
            continue;
        }
        if st.history.len() >= MAX_HISTORY_ENTRIES {
            st.history.remove(0);
        }
        st.history.push(trimmed.to_owned());
        st.eval_and_print(trimmed, &mut stdout, &mut stderr);
    }
    Ok(RunExit::Code(EXIT_OK))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuation_handles_escapes_comments_and_backslashes() {
        assert!(!expr_needs_continuation("'it\\'s {'", QueryLang::Sq));
        assert!(!expr_needs_continuation(". # don't { open", QueryLang::Jq));
        assert!(!expr_needs_continuation(
            "SELECT 1 -- don't ( open",
            QueryLang::Sql
        ));
        assert!(!expr_needs_continuation(r#""\("x")""#, QueryLang::Jq));
        assert!(expr_needs_continuation("/* unclosed", QueryLang::Sql));
        assert!(!expr_needs_continuation(
            "/* ok */ SELECT 1",
            QueryLang::Sql
        ));
        assert!(!has_odd_trailing_backslashes(r"foo\\"));
        assert!(has_odd_trailing_backslashes(r"foo\"));
        assert!(has_odd_trailing_backslashes(r"foo\\\"));
    }
}
