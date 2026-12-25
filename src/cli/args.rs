//! Zero-bloat `lexopt` command-line argument parser with jq 1.8.2 flag parity and stury options.

use std::ffi::OsString;
use std::path::Path;

use lexopt::prelude::*;
use stury::model::format::{CapFlags, FormatId};

use super::diag::CliError;

pub(crate) const HELP_TEXT: &str = "\
stury - multi-format structured data query, validation, and lossless edit CLI

USAGE:
  stury [OPTIONS] [FILTER] [FILE...]
  stury validate|check [OPTIONS] [FILE...]
  stury edit [OPTIONS] [FILTER] [FILE...]
  stury help

QUERY LANGUAGES (mutually exclusive; default: sq):
  --sq                         Stury Query language (default)
  --jq                         jq 1.8.2 filter language
  --sql                        Stateless SQL over files/tables
  --jsonpath                   RFC 9535 JSONPath
  --xpath                      W3C XPath 1.0
  --xpath-ns PREFIX=URI        Bind XML namespace prefix for XPath (repeatable)
  --css                        CSS Selectors Level 4 (with pup display suffixes)
  --peg                        LPEG grammar parser

INPUT & FORMAT OPTIONS:
  --from FORMAT                Input format: json, jsonc, json5, ndjson, json-seq,
                               csv, tsv, yaml, xml, parquet
  --to FORMAT                  Output format: json, ndjson, json-seq, csv, tsv, raw
  --with NAME=[FORMAT:]PATH    Register auxiliary table/variable (repeatable)
  --null-missing-columns       Treat missing SQL columns as NULL
  --delimiter CHAR             Override CSV/TSV delimiter byte
  --no-header                  Treat first CSV/TSV row as data
  --ragged                     Allow ragged CSV rows and coerce bad cells to NULL
  --seq                        RFC 7464 0x1E-framed JSON sequences
  --stream                     Zero-DOM jq --stream [path, value] mode
  --stream-errors              Like --stream, emitting [\"error\", path] events
  -n, --null-input             Do not read input; pass null to filter
  -R, --raw-input              Read input lines as strings (-R -s reads entire input)
  -s, --slurp                  Collect all input values into a single array

OUTPUT FORMATTING:
  -c, --compact-output         Compact single-line JSON output
  -r, --raw-output             Output top-level strings unquoted
  -j, --join-output            Like -r without trailing newline
  --raw-output0                Like -r with NUL terminator (fails if string has NUL)
  -S, --sort-keys              Sort object keys lexicographically
  -a, --ascii-output           Escape non-ASCII characters as \\uXXXX
  -C, --color-output           Force ANSI color output
  -M, --monochrome-output      Disable ANSI color output
  --color WHEN                 Color mode: auto, always, never
  --tab                        Indent with tabs
  --indent N                   Indent width (-1 for tab, 0..=7 spaces; default 2)
  --unbuffered                 Flush stdout after every emitted value

FILTER, BINDINGS & EXECUTION:
  -e, --exit-status            Exit 1 on false/null last output, 4 on zero outputs
  -f, --from-file FILE         Read filter source from FILE (- for stdin)
  -L, --library-path DIR       Add jq/sq module search directory (repeatable)
  --arg NAME VALUE             Bind string variable $NAME and $ARGS.named[NAME]
  --argjson NAME JSON          Bind JSON value variable $NAME and $ARGS.named[NAME]
  --rawfile NAME FILE          Bind file contents as string variable $NAME
  --slurpfile NAME FILE        Bind array of JSON values from FILE as $NAME
  --args                       Consume remaining positional args as $ARGS.positional strings
  --jsonargs                   Consume remaining positional args as $ARGS.positional JSON
  --explain                    Print logical and optimized physical query plan to stderr
  --explain-analyze            Run query and print physical plan + execution profile to stderr
  -i, --in-place               Rewrite edited files atomically in place (edit subcommand)
  --check                      Exit 1 if edit would modify any file, without writing
  --threads N                  Worker thread count (>= 1; 1 runs inline)
  --max-depth N                Maximum nesting depth
  --max-memory N               Maximum memory budget in bytes
  --max-steps N                Maximum VM/nav execution steps
  --max-nodes N                Maximum emitted stream events / nodes
  -h, --help                   Show this help message
  -V, --version                Show version and detected SIMD ISA tier
";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Subcommand {
    Query,
    Validate,
    Edit,
    Help,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QueryLang {
    Sq,
    Jq,
    Sql,
    JsonPath,
    XPath,
    Css,
    Peg,
}

impl QueryLang {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Sq => "sq",
            Self::Jq => "jq",
            Self::Sql => "sql",
            Self::JsonPath => "jsonpath",
            Self::XPath => "xpath",
            Self::Css => "css",
            Self::Peg => "peg",
        }
    }

    pub(crate) const fn default_identity(self) -> Option<&'static str> {
        match self {
            Self::Sq => Some("input"),
            Self::Jq => Some("."),
            Self::Sql => Some("SELECT * FROM _"),
            Self::JsonPath => Some("$"),
            Self::XPath => Some("/*"),
            Self::Css => Some("*"),
            Self::Peg => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OutputFormat {
    Format(FormatId),
    Raw,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ColorMode {
    Auto,
    Always,
    Never,
}

#[derive(Debug, Clone)]
pub(crate) enum ArgBinding {
    Str(String, String),
    Json(String, String),
    RawFile(String, String),
    SlurpFile(String, String),
}

#[derive(Debug, Clone)]
pub(crate) struct WithSpec {
    pub(crate) name: String,
    pub(crate) format: Option<FormatId>,
    pub(crate) path: String,
}

#[derive(Debug, Clone)]
pub(crate) struct CliOptions {
    pub(crate) subcommand: Subcommand,
    pub(crate) show_version: bool,
    pub(crate) lang: QueryLang,
    pub(crate) explicit_lang: bool,
    pub(crate) filter: Option<String>,
    pub(crate) filter_file: Option<String>,
    pub(crate) files: Vec<String>,
    pub(crate) from: Option<FormatId>,
    pub(crate) to: Option<OutputFormat>,
    pub(crate) compact: bool,
    pub(crate) explicit_indent: Option<i8>,
    pub(crate) tab: bool,
    pub(crate) raw_output: bool,
    pub(crate) join_output: bool,
    pub(crate) raw_output0: bool,
    pub(crate) sort_keys: bool,
    pub(crate) ascii_output: bool,
    pub(crate) color: ColorMode,
    pub(crate) unbuffered: bool,
    pub(crate) null_input: bool,
    pub(crate) raw_input: bool,
    pub(crate) slurp: bool,
    pub(crate) exit_status: bool,
    pub(crate) seq: bool,
    pub(crate) stream: bool,
    pub(crate) stream_errors: bool,
    pub(crate) lib_paths: Vec<String>,
    pub(crate) bindings: Vec<ArgBinding>,
    pub(crate) positional_args: Vec<String>,
    pub(crate) positional_jsonargs: Vec<String>,
    pub(crate) xpath_ns: Vec<(String, String)>,
    pub(crate) with_tables: Vec<WithSpec>,
    pub(crate) null_missing_columns: bool,
    pub(crate) explain: bool,
    pub(crate) explain_analyze: bool,
    pub(crate) in_place: bool,
    pub(crate) check: bool,
    pub(crate) delimiter: Option<u8>,
    pub(crate) no_header: bool,
    pub(crate) ragged: bool,
    pub(crate) threads: Option<usize>,
    pub(crate) max_depth: Option<usize>,
    pub(crate) max_memory: Option<usize>,
    pub(crate) max_steps: Option<u64>,
    pub(crate) max_nodes: Option<usize>,
}

impl Default for CliOptions {
    fn default() -> Self {
        Self {
            subcommand: Subcommand::Query,
            show_version: false,
            lang: QueryLang::Sq,
            explicit_lang: false,
            filter: None,
            filter_file: None,
            files: Vec::new(),
            from: None,
            to: None,
            compact: false,
            explicit_indent: None,
            tab: false,
            raw_output: false,
            join_output: false,
            raw_output0: false,
            sort_keys: false,
            ascii_output: false,
            color: ColorMode::Auto,
            unbuffered: false,
            null_input: false,
            raw_input: false,
            slurp: false,
            exit_status: false,
            seq: false,
            stream: false,
            stream_errors: false,
            lib_paths: Vec::new(),
            bindings: Vec::new(),
            positional_args: Vec::new(),
            positional_jsonargs: Vec::new(),
            xpath_ns: Vec::new(),
            with_tables: Vec::new(),
            null_missing_columns: false,
            explain: false,
            explain_analyze: false,
            in_place: false,
            check: false,
            delimiter: None,
            no_header: false,
            ragged: false,
            threads: None,
            max_depth: None,
            max_memory: None,
            max_steps: None,
            max_nodes: None,
        }
    }
}

fn next_str_val(parser: &mut lexopt::Parser, flag: &str) -> Result<String, CliError> {
    let os = parser
        .value()
        .map_err(|e| CliError::usage(format!("stury: {flag}: {e}")))?;
    os_to_string(os, flag)
}

fn os_to_string(os: OsString, ctx: &str) -> Result<String, CliError> {
    os.into_string()
        .map_err(|_| CliError::usage(format!("stury: {ctx}: invalid UTF-8 argument")))
}

fn parse_usize_pos(raw: &str, flag: &str) -> Result<usize, CliError> {
    let v: usize = raw.parse().map_err(|_| {
        CliError::usage(format!(
            "stury: {flag}: expected positive integer, got '{raw}'"
        ))
    })?;
    if v == 0 {
        return Err(CliError::usage(format!(
            "stury: {flag}: must be >= 1, got 0"
        )));
    }
    Ok(v)
}

fn parse_with_spec(raw: &str) -> Result<WithSpec, CliError> {
    let (name, rest) = raw.split_once('=').ok_or_else(|| {
        CliError::usage(format!(
            "stury: --with expects NAME=[FORMAT:]PATH, got '{raw}'"
        ))
    })?;
    if name.is_empty() {
        return Err(CliError::usage("stury: --with table name cannot be empty"));
    }
    if rest.is_empty() {
        return Err(CliError::usage("stury: --with path cannot be empty"));
    }
    let (format, path) = if let Some((prefix, tail)) = rest.split_once(':')
        && !prefix.is_empty()
        && !tail.is_empty()
        && prefix.len() > 1
        && let Some(fmt) = FormatId::from_name(prefix)
    {
        (Some(fmt), tail)
    } else {
        (None, rest)
    };
    Ok(WithSpec {
        name: String::from(name),
        format,
        path: String::from(path),
    })
}

fn parse_output_format(raw: &str) -> Result<OutputFormat, CliError> {
    if raw.eq_ignore_ascii_case("raw") {
        return Ok(OutputFormat::Raw);
    }
    let fmt = FormatId::from_name(raw)
        .ok_or_else(|| CliError::usage(format!("stury: unknown --to format '{raw}'")))?;
    let caps = fmt.caps();
    if !caps.flags.contains(CapFlags::WRITE_TREE) && !caps.flags.contains(CapFlags::WRITE_BATCH) {
        return Err(CliError::usage(format!(
            "stury: output format '--to {raw}' is not yet supported (supported: json, ndjson, json-seq, csv, tsv, raw)"
        )));
    }
    Ok(OutputFormat::Format(fmt))
}

fn parse_input_format(raw: &str) -> Result<FormatId, CliError> {
    let fmt = FormatId::from_name(raw)
        .ok_or_else(|| CliError::usage(format!("stury: unknown --from format '{raw}'")))?;
    if !matches!(
        fmt,
        FormatId::Json
            | FormatId::Jsonc
            | FormatId::Json5
            | FormatId::Ndjson
            | FormatId::Rfc7464
            | FormatId::Csv
            | FormatId::Tsv
            | FormatId::Yaml
            | FormatId::Xml
            | FormatId::Parquet
    ) {
        return Err(CliError::usage(format!(
            "stury: input format '--from {raw}' is not supported yet"
        )));
    }
    Ok(fmt)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArgsMode {
    None,
    Strings,
    Json,
}

pub(crate) fn parse_args() -> Result<CliOptions, CliError> {
    parse_args_from(lexopt::Parser::from_env())
}

pub(crate) fn parse_args_from(mut parser: lexopt::Parser) -> Result<CliOptions, CliError> {
    let mut opts = CliOptions::default();
    let mut seen_any_positional = false;
    let mut args_mode = ArgsMode::None;

    let set_lang = |opts: &mut CliOptions, lang: QueryLang| -> Result<(), CliError> {
        if opts.explicit_lang && opts.lang != lang {
            return Err(CliError::usage(format!(
                "stury: conflicting query language flags (--{} and --{})",
                opts.lang.name(),
                lang.name()
            )));
        }
        opts.lang = lang;
        opts.explicit_lang = true;
        Ok(())
    };

    while let Some(arg) = parser
        .next()
        .map_err(|e| CliError::usage(format!("stury: {e}")))?
    {
        match arg {
            Short('h') | Long("help") => {
                opts.subcommand = Subcommand::Help;
                return Ok(opts);
            }
            Short('V') | Long("version") => {
                opts.show_version = true;
                return Ok(opts);
            }
            Long("sq") => set_lang(&mut opts, QueryLang::Sq)?,
            Long("jq") => set_lang(&mut opts, QueryLang::Jq)?,
            Long("sql") => set_lang(&mut opts, QueryLang::Sql)?,
            Long("jsonpath") => set_lang(&mut opts, QueryLang::JsonPath)?,
            Long("xpath") => set_lang(&mut opts, QueryLang::XPath)?,
            Long("xpath-ns") => {
                let raw = next_str_val(&mut parser, "--xpath-ns")?;
                let (pfx, uri) = raw.split_once('=').ok_or_else(|| {
                    CliError::usage(format!("stury: --xpath-ns expects PREFIX=URI, got '{raw}'"))
                })?;
                opts.xpath_ns.push((String::from(pfx), String::from(uri)));
            }
            Long("css") => set_lang(&mut opts, QueryLang::Css)?,
            Long("peg") => set_lang(&mut opts, QueryLang::Peg)?,
            Short('c') | Long("compact-output") => {
                opts.compact = true;
                opts.tab = false;
                opts.explicit_indent = None;
            }
            Short('r') | Long("raw-output") => opts.raw_output = true,
            Short('j') | Long("join-output") => {
                opts.raw_output = true;
                opts.join_output = true;
            }
            Long("raw-output0") => {
                opts.raw_output = true;
                opts.join_output = true;
                opts.raw_output0 = true;
            }
            Short('S') | Long("sort-keys") => opts.sort_keys = true,
            Short('a') | Long("ascii-output") => opts.ascii_output = true,
            Short('C') | Long("color-output") => opts.color = ColorMode::Always,
            Short('M') | Long("monochrome-output") => opts.color = ColorMode::Never,
            Long("color") => {
                let v = next_str_val(&mut parser, "--color")?;
                opts.color = match v.to_ascii_lowercase().as_str() {
                    "auto" => ColorMode::Auto,
                    "always" | "true" | "1" => ColorMode::Always,
                    "never" | "false" | "0" => ColorMode::Never,
                    _ => {
                        return Err(CliError::usage(format!(
                            "stury: --color: expected auto, always, or never, got '{v}'"
                        )));
                    }
                };
            }
            Long("tab") => {
                opts.tab = true;
                opts.compact = false;
                opts.explicit_indent = Some(-1);
            }
            Long("indent") => {
                let raw = next_str_val(&mut parser, "--indent")?;
                let n: i8 = raw.parse().map_err(|_| {
                    CliError::usage(format!(
                        "stury: --indent: expected integer in -1..=7, got '{raw}'"
                    ))
                })?;
                if !(-1..=7).contains(&n) {
                    return Err(CliError::usage(format!(
                        "stury: --indent: must be between -1 and 7, got {n}"
                    )));
                }
                opts.compact = false;
                opts.tab = n == -1;
                opts.explicit_indent = Some(n);
            }
            Long("unbuffered") => opts.unbuffered = true,
            Short('n') | Long("null-input") => opts.null_input = true,
            Short('R') | Long("raw-input") => opts.raw_input = true,
            Short('s') | Long("slurp") => opts.slurp = true,
            Short('e') | Long("exit-status") => opts.exit_status = true,
            Short('f') | Long("from-file") => {
                opts.filter_file = Some(next_str_val(&mut parser, "-f")?);
            }
            Short('L') | Long("library-path") => {
                opts.lib_paths.push(next_str_val(&mut parser, "-L")?);
            }
            Long("arg") => {
                let name = next_str_val(&mut parser, "--arg")?;
                let val = next_str_val(&mut parser, "--arg")?;
                opts.bindings.push(ArgBinding::Str(name, val));
            }
            Long("argjson") => {
                let name = next_str_val(&mut parser, "--argjson")?;
                let val = next_str_val(&mut parser, "--argjson")?;
                opts.bindings.push(ArgBinding::Json(name, val));
            }
            Long("rawfile") => {
                let name = next_str_val(&mut parser, "--rawfile")?;
                let path = next_str_val(&mut parser, "--rawfile")?;
                opts.bindings.push(ArgBinding::RawFile(name, path));
            }
            Long("slurpfile") => {
                let name = next_str_val(&mut parser, "--slurpfile")?;
                let path = next_str_val(&mut parser, "--slurpfile")?;
                opts.bindings.push(ArgBinding::SlurpFile(name, path));
            }
            Long("args") => {
                args_mode = ArgsMode::Strings;
                if opts.filter.is_some() || opts.filter_file.is_some() {
                    if let Ok(raw) = parser.raw_args() {
                        for item in raw {
                            opts.positional_args.push(os_to_string(item, "--args")?);
                        }
                    }
                    break;
                }
            }
            Long("jsonargs") => {
                args_mode = ArgsMode::Json;
                if opts.filter.is_some() || opts.filter_file.is_some() {
                    if let Ok(raw) = parser.raw_args() {
                        for item in raw {
                            opts.positional_jsonargs
                                .push(os_to_string(item, "--jsonargs")?);
                        }
                    }
                    break;
                }
            }
            Long("seq") => opts.seq = true,
            Long("stream") => opts.stream = true,
            Long("stream-errors") => {
                opts.stream = true;
                opts.stream_errors = true;
            }
            Long("from") => {
                let raw = next_str_val(&mut parser, "--from")?;
                opts.from = Some(parse_input_format(&raw)?);
            }
            Long("to") => {
                let raw = next_str_val(&mut parser, "--to")?;
                opts.to = Some(parse_output_format(&raw)?);
            }
            Long("with") => {
                let raw = next_str_val(&mut parser, "--with")?;
                let spec = parse_with_spec(&raw)?;
                if opts
                    .with_tables
                    .iter()
                    .any(|w| w.name.eq_ignore_ascii_case(&spec.name))
                {
                    return Err(CliError::usage(format!(
                        "stury: duplicate --with table name '{}'",
                        spec.name
                    )));
                }
                opts.with_tables.push(spec);
            }
            Long("null-missing-columns") => opts.null_missing_columns = true,
            Long("explain") => opts.explain = true,
            Long("explain-analyze") => opts.explain_analyze = true,
            Short('i') | Long("in-place") => opts.in_place = true,
            Long("check") => opts.check = true,
            Long("delimiter") => {
                let raw = next_str_val(&mut parser, "--delimiter")?;
                let bytes = raw.as_bytes();
                let delim = match raw.as_str() {
                    "\\t" | "tab" => b'\t',
                    _ if bytes.len() == 1 => bytes[0],
                    _ => {
                        return Err(CliError::usage(format!(
                            "stury: --delimiter: expected single ASCII byte, got '{raw}'"
                        )));
                    }
                };
                opts.delimiter = Some(delim);
            }
            Long("no-header") => opts.no_header = true,
            Long("ragged") => opts.ragged = true,
            Long("threads") => {
                let raw = next_str_val(&mut parser, "--threads")?;
                opts.threads = Some(parse_usize_pos(&raw, "--threads")?);
            }
            Long("max-depth") => {
                let raw = next_str_val(&mut parser, "--max-depth")?;
                opts.max_depth = Some(parse_usize_pos(&raw, "--max-depth")?);
            }
            Long("max-memory") => {
                let raw = next_str_val(&mut parser, "--max-memory")?;
                opts.max_memory = Some(parse_usize_pos(&raw, "--max-memory")?);
            }
            Long("max-steps") => {
                let raw = next_str_val(&mut parser, "--max-steps")?;
                let v: u64 = raw.parse().map_err(|_| {
                    CliError::usage(format!(
                        "stury: --max-steps: expected positive integer, got '{raw}'"
                    ))
                })?;
                if v == 0 {
                    return Err(CliError::usage("stury: --max-steps: must be >= 1"));
                }
                opts.max_steps = Some(v);
            }
            Long("max-nodes") => {
                let raw = next_str_val(&mut parser, "--max-nodes")?;
                opts.max_nodes = Some(parse_usize_pos(&raw, "--max-nodes")?);
            }
            Long(legacy @ ("argfile" | "run-tests" | "debug-dump-disasm" | "debug-trace")) => {
                return Err(CliError::usage(format!(
                    "stury: unsupported legacy flag '--{legacy}'"
                )));
            }
            Value(val) => {
                let s = os_to_string(val, "argument")?;
                if !seen_any_positional
                    && opts.filter_file.is_none()
                    && !opts.explicit_lang
                    && opts.filter.is_none()
                    && args_mode == ArgsMode::None
                {
                    match s.as_str() {
                        "validate" | "check" => {
                            opts.subcommand = Subcommand::Validate;
                            seen_any_positional = true;
                            continue;
                        }
                        "edit" => {
                            opts.subcommand = Subcommand::Edit;
                            seen_any_positional = true;
                            continue;
                        }
                        "help" => {
                            opts.subcommand = Subcommand::Help;
                            return Ok(opts);
                        }
                        _ => {}
                    }
                }
                seen_any_positional = true;
                match opts.subcommand {
                    Subcommand::Validate => opts.files.push(s),
                    Subcommand::Query | Subcommand::Edit => {
                        if opts.filter.is_none() && opts.filter_file.is_none() {
                            opts.filter = Some(s);
                            if args_mode != ArgsMode::None {
                                if let Ok(raw) = parser.raw_args() {
                                    for item in raw {
                                        let v = os_to_string(item, "--args")?;
                                        match args_mode {
                                            ArgsMode::Strings => opts.positional_args.push(v),
                                            ArgsMode::Json => opts.positional_jsonargs.push(v),
                                            ArgsMode::None => {}
                                        }
                                    }
                                }
                                break;
                            }
                        } else {
                            match args_mode {
                                ArgsMode::Strings => opts.positional_args.push(s),
                                ArgsMode::Json => opts.positional_jsonargs.push(s),
                                ArgsMode::None => opts.files.push(s),
                            }
                        }
                    }
                    Subcommand::Help => {}
                }
            }
            other => {
                return Err(CliError::usage(format!("stury: {}", other.unexpected())));
            }
        }
    }

    // Auto-select language from `-f` file extension when no explicit mode flag was given.
    if !opts.explicit_lang
        && let Some(ref fpath) = opts.filter_file
        && let Some(ext) = Path::new(fpath).extension().and_then(|e| e.to_str())
    {
        match ext.to_ascii_lowercase().as_str() {
            "sq" => opts.lang = QueryLang::Sq,
            "jq" => opts.lang = QueryLang::Jq,
            "sql" => opts.lang = QueryLang::Sql,
            "peg" => opts.lang = QueryLang::Peg,
            _ => {}
        }
    }

    // Validate option combinations.
    if opts.in_place && opts.check {
        return Err(CliError::usage(
            "stury: --in-place and --check cannot be combined",
        ));
    }
    if let Some(OutputFormat::Format(fmt @ (FormatId::Ndjson | FormatId::Rfc7464))) = opts.to
        && (opts.tab || opts.explicit_indent.is_some_and(|n| n > 0))
    {
        return Err(CliError::usage(format!(
            "stury: --to {} cannot be combined with --tab or --indent > 0",
            fmt.name()
        )));
    }
    if opts.seq && opts.from.is_none() {
        opts.from = Some(FormatId::Rfc7464);
    }

    Ok(opts)
}
