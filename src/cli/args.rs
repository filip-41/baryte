//! Zero-bloat `lexopt` CLI argument parser with jq 1.8.2 flag parity and stury options.

#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::fmt::Display;
use std::path::Path;

use lexopt::prelude::*;
use stury::model::format::{CapFlags, FormatId};

use super::diag::CliError;

pub(crate) const HELP_TEXT: &str = "\
stury - multi-format structured data query, validation, and lossless edit CLI

USAGE:
  stury [OPTIONS] [FILTER] [FILE...]
  stury validate|check [OPTIONS] [FILE...]
  stury check --sq [OPTIONS] FILTER [FILE...]
  stury fmt [OPTIONS] [FILE...]
  stury edit [OPTIONS] [FILTER] [FILE...]
  stury diff [OPTIONS] OLD NEW
  stury merge [OPTIONS] BASE OURS THEIRS
  stury help

QUERY LANGUAGES (mutually exclusive; default: sq):
  --sq                         Stury Query language (default)
  --sq-shadowing-keywords MODE warn, disabled, enforce, strict-enforce
  --jq / --sql / --jsonpath / --xpath / --css / --peg
  --xpath-ns PREFIX=URI        Bind XML namespace prefix (repeatable)

INPUT, OUTPUT & SUBCOMMAND OPTIONS:
  --from FORMAT                json, jsonc, json5, ndjson, json-seq, csv, tsv, yaml, toml,
                               hcl, xml, html, ini, dotenv, properties, lua, cbor, msgpack,
                               parquet, arrow, sty, xlsx, ods
  --to FORMAT                  Any writable format above or raw
  -o/--output FILE             Write output to FILE instead of stdout
  --force                      Allow writing binary formats to an interactive terminal
  --facts-policy MODE          preserve, drop, strict
  --emit-patch                 Emit RFC 6902 JSON Patch (diff)
  --key COLS                   Primary key column(s) for diff/merge
  --strategy MODE              ours, theirs, strict, conflict-markers (merge)
  --with NAME=[FORMAT:]PATH    Register auxiliary table/variable (repeatable)
  --null-missing-columns       Treat missing SQL columns as NULL
  --delimiter CHAR / --no-header / --ragged
  --seq / --stream / --stream-errors
  -n/--null-input, -R/--raw-input, -s/--slurp, -e/--exit-status
  -c/--compact-output, -r/--raw-output, -j/--join-output, --raw-output0
  -S/--sort-keys, -a/--ascii-output, -C/--color-output, -M/--monochrome-output
  --color auto|always|never, --tab, --indent N, --unbuffered
  -f/--from-file FILE, -L/--library-path DIR, --arg, --argjson, --rawfile, --slurpfile
  --args, --jsonargs, --explain, --explain-analyze, -i/--in-place, --check
  --threads N, --max-depth N, --max-memory N, --max-steps N, --max-nodes N
  -h/--help, -V/--version
";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum Subcommand {
    #[default]
    Query,
    Validate,
    Edit,
    Fmt,
    Diff,
    Merge,
    Help,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum CliFactsPolicy {
    #[default]
    Preserve,
    Drop,
    Strict,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum MergeStrategyArg {
    #[default]
    Strict,
    Ours,
    Theirs,
    ConflictMarkers,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum QueryLang {
    #[default]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum ColorMode {
    #[default]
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

#[derive(Debug, Clone, Default)]
pub(crate) struct CliOptions {
    pub(crate) subcommand: Subcommand,
    pub(crate) show_version: bool,
    pub(crate) lang: QueryLang,
    pub(crate) explicit_lang: bool,
    pub(crate) sq_shadowing: stury::lang::sq::ShadowingPolicy,
    pub(crate) filter: Option<String>,
    pub(crate) filter_file: Option<String>,
    pub(crate) files: Vec<String>,
    pub(crate) from: Option<FormatId>,
    pub(crate) to: Option<OutputFormat>,
    pub(crate) output_file: Option<String>,
    pub(crate) force: bool,
    pub(crate) facts_policy: CliFactsPolicy,
    pub(crate) emit_patch: bool,
    pub(crate) keys: Vec<String>,
    pub(crate) merge_strategy: MergeStrategyArg,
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
    pub(crate) args_mode_used: bool,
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

fn uerr(m: impl Display) -> CliError {
    CliError::usage(format!("stury: {m}"))
}

fn os_str(os: OsString, ctx: &str) -> Result<String, CliError> {
    os.into_string()
        .map_err(|_| uerr(format!("{ctx}: invalid UTF-8 argument")))
}

fn next_val(p: &mut lexopt::Parser, flag: &str) -> Result<String, CliError> {
    let os = p.value().map_err(|e| uerr(format!("{flag}: {e}")))?;
    os_str(os, flag)
}

fn parse_pos<T: core::str::FromStr + PartialEq + From<u8>>(
    p: &mut lexopt::Parser,
    flag: &str,
) -> Result<T, CliError> {
    let raw = next_val(p, flag)?;
    let v: T = raw
        .parse()
        .map_err(|_| uerr(format!("{flag}: expected positive integer, got '{raw}'")))?;
    if v == T::from(0) {
        return Err(uerr(format!("{flag}: must be >= 1, got 0")));
    }
    Ok(v)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArgsMode {
    None,
    Strings,
    Json,
}

fn drain_pos(p: &mut lexopt::Parser, mode: ArgsMode, o: &mut CliOptions) -> Result<(), CliError> {
    let (flag, dst) = match mode {
        ArgsMode::Strings => ("--args", &mut o.positional_args),
        ArgsMode::Json => ("--jsonargs", &mut o.positional_jsonargs),
        ArgsMode::None => return Ok(()),
    };
    if let Ok(raw) = p.raw_args() {
        for item in raw {
            dst.push(os_str(item, flag)?);
        }
    }
    Ok(())
}

fn parse_with(raw: &str) -> Result<WithSpec, CliError> {
    let (name, rest) = raw
        .split_once('=')
        .ok_or_else(|| uerr(format!("--with expects NAME=[FORMAT:]PATH, got '{raw}'")))?;
    if name.is_empty() || rest.is_empty() {
        return Err(uerr("--with name and path cannot be empty"));
    }
    let (format, path) = if let Some((pfx, tail)) = rest.split_once(':')
        && pfx.len() > 1
        && !tail.is_empty()
        && let Some(f) = FormatId::from_name(pfx)
    {
        (Some(f), tail)
    } else {
        (None, rest)
    };
    Ok(WithSpec {
        name: name.into(),
        format,
        path: path.into(),
    })
}

fn parse_fmt(raw: &str, flag: &str, caps: CapFlags) -> Result<FormatId, CliError> {
    let f =
        FormatId::from_name(raw).ok_or_else(|| uerr(format!("unknown {flag} format '{raw}'")))?;
    if !f.caps().flags.intersects(caps) {
        return Err(uerr(format!("format '{flag} {raw}' is not supported")));
    }
    Ok(f)
}

pub(crate) fn parse_args() -> Result<CliOptions, CliError> {
    parse_args_from(lexopt::Parser::from_env())
}

pub(crate) fn parse_args_from(mut p: lexopt::Parser) -> Result<CliOptions, CliError> {
    let mut o = CliOptions::default();
    let mut seen_pos = false;
    let mut amode = ArgsMode::None;
    let set_lang = |o: &mut CliOptions, l: QueryLang| -> Result<(), CliError> {
        if o.explicit_lang && o.lang != l {
            let msg = format!(
                "conflicting query language flags (--{} and --{})",
                o.lang.name(),
                l.name()
            );
            return Err(uerr(msg));
        }
        o.lang = l;
        o.explicit_lang = true;
        Ok(())
    };

    while let Some(arg) = p.next().map_err(uerr)? {
        match arg {
            Short('h') | Long("help") => {
                o.subcommand = Subcommand::Help;
                return Ok(o);
            }
            Short('V') | Long("version") => {
                o.show_version = true;
                return Ok(o);
            }
            Long("sq") => set_lang(&mut o, QueryLang::Sq)?,
            Long("jq") => set_lang(&mut o, QueryLang::Jq)?,
            Long("sql") => set_lang(&mut o, QueryLang::Sql)?,
            Long("jsonpath") => set_lang(&mut o, QueryLang::JsonPath)?,
            Long("xpath") => set_lang(&mut o, QueryLang::XPath)?,
            Long("css") => set_lang(&mut o, QueryLang::Css)?,
            Long("peg") => set_lang(&mut o, QueryLang::Peg)?,
            Long("sq-shadowing-keywords") => {
                set_lang(&mut o, QueryLang::Sq)?;
                let v = next_val(&mut p, "--sq-shadowing-keywords")?;
                match v.to_ascii_lowercase().as_str() {
                    "warn" => o.sq_shadowing = stury::lang::sq::ShadowingPolicy::Warn,
                    "disabled" => o.sq_shadowing = stury::lang::sq::ShadowingPolicy::Disabled,
                    "enforce" => o.sq_shadowing = stury::lang::sq::ShadowingPolicy::Enforce,
                    "strict-enforce" | "strict_enforce" => {
                        o.sq_shadowing = stury::lang::sq::ShadowingPolicy::StrictEnforce;
                    }
                    _ => return Err(uerr(format!("--sq-shadowing-keywords: invalid '{v}'"))),
                }
            }
            Long("xpath-ns") => {
                let raw = next_val(&mut p, "--xpath-ns")?;
                let (pfx, uri) = raw
                    .split_once('=')
                    .ok_or_else(|| uerr(format!("--xpath-ns expects PREFIX=URI, got '{raw}'")))?;
                o.xpath_ns.push((pfx.into(), uri.into()));
            }
            Short('c') | Long("compact-output") => {
                o.compact = true;
                o.tab = false;
                o.explicit_indent = None;
            }
            Short('r') | Long("raw-output") => o.raw_output = true,
            Short('j') | Long("join-output") => {
                o.raw_output = true;
                o.join_output = true;
            }
            Long("raw-output0") => {
                o.raw_output = true;
                o.join_output = true;
                o.raw_output0 = true;
            }
            Short('S') | Long("sort-keys") => o.sort_keys = true,
            Short('a') | Long("ascii-output") => o.ascii_output = true,
            Short('C') | Long("color-output") => o.color = ColorMode::Always,
            Short('M') | Long("monochrome-output") => o.color = ColorMode::Never,
            Long("color") => {
                let v = next_val(&mut p, "--color")?;
                o.color = match v.to_ascii_lowercase().as_str() {
                    "auto" => ColorMode::Auto,
                    "always" | "true" | "1" => ColorMode::Always,
                    "never" | "false" | "0" => ColorMode::Never,
                    _ => {
                        return Err(uerr(format!(
                            "--color: expected auto, always, or never, got '{v}'"
                        )));
                    }
                };
            }
            Long("tab") => {
                o.tab = true;
                o.compact = false;
                o.explicit_indent = Some(-1);
            }
            Long("indent") => {
                let raw = next_val(&mut p, "--indent")?;
                let n: i8 = raw
                    .parse()
                    .ok()
                    .filter(|n| (-1..=7).contains(n))
                    .ok_or_else(|| {
                        uerr(format!("--indent: must be between -1 and 7, got '{raw}'"))
                    })?;
                o.compact = false;
                o.tab = n == -1;
                o.explicit_indent = Some(n);
            }
            Long("unbuffered") => o.unbuffered = true,
            Short('n') | Long("null-input") => o.null_input = true,
            Short('R') | Long("raw-input") => o.raw_input = true,
            Short('s') | Long("slurp") => o.slurp = true,
            Short('e') | Long("exit-status") => o.exit_status = true,
            Short('f') | Long("from-file") => o.filter_file = Some(next_val(&mut p, "-f")?),
            Short('L') | Long("library-path") => o.lib_paths.push(next_val(&mut p, "-L")?),
            Long(f @ ("arg" | "argjson" | "rawfile" | "slurpfile")) => {
                let (fl, ctor): (&str, fn(String, String) -> ArgBinding) = match f {
                    "arg" => ("--arg", ArgBinding::Str),
                    "argjson" => ("--argjson", ArgBinding::Json),
                    "rawfile" => ("--rawfile", ArgBinding::RawFile),
                    _ => ("--slurpfile", ArgBinding::SlurpFile),
                };
                o.bindings
                    .push(ctor(next_val(&mut p, fl)?, next_val(&mut p, fl)?));
            }
            Long(f @ ("args" | "jsonargs")) => {
                o.args_mode_used = true;
                amode = if f == "jsonargs" {
                    ArgsMode::Json
                } else {
                    ArgsMode::Strings
                };
                if o.filter.is_some() || o.filter_file.is_some() {
                    drain_pos(&mut p, amode, &mut o)?;
                    break;
                }
            }
            Long("seq") => o.seq = true,
            Long("stream") => o.stream = true,
            Long("stream-errors") => {
                o.stream = true;
                o.stream_errors = true;
            }
            Long("from") => {
                let raw = next_val(&mut p, "--from")?;
                o.from = Some(parse_fmt(
                    &raw,
                    "--from",
                    CapFlags::READ_TREE | CapFlags::READ_TABLE,
                )?);
            }
            Long("to") => {
                let raw = next_val(&mut p, "--to")?;
                o.to = Some(if raw.eq_ignore_ascii_case("raw") {
                    OutputFormat::Raw
                } else {
                    let f = parse_fmt(&raw, "--to", CapFlags::WRITE_TREE | CapFlags::WRITE_BATCH)?;
                    OutputFormat::Format(f)
                });
            }
            Short('o') | Long("output") => {
                o.output_file = Some(next_val(&mut p, "-o/--output")?);
            }
            Long("force") => o.force = true,
            Long("facts-policy") => {
                let v = next_val(&mut p, "--facts-policy")?;
                o.facts_policy = match v.to_ascii_lowercase().as_str() {
                    "preserve" => CliFactsPolicy::Preserve,
                    "drop" => CliFactsPolicy::Drop,
                    "strict" => CliFactsPolicy::Strict,
                    _ => return Err(uerr(format!("--facts-policy: invalid '{v}'"))),
                };
            }
            Long("emit-patch") => o.emit_patch = true,
            Long("key") => {
                let raw = next_val(&mut p, "--key")?;
                let cols: Vec<String> = raw
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect();
                if cols.is_empty() {
                    return Err(uerr("--key expects non-empty column name(s)"));
                }
                o.keys.extend(cols);
            }
            Long("strategy") => {
                let v = next_val(&mut p, "--strategy")?;
                o.merge_strategy = match v.to_ascii_lowercase().as_str() {
                    "ours" => MergeStrategyArg::Ours,
                    "theirs" => MergeStrategyArg::Theirs,
                    "strict" | "fail" => MergeStrategyArg::Strict,
                    "conflict-markers" | "markers" => MergeStrategyArg::ConflictMarkers,
                    _ => return Err(uerr(format!("--strategy: invalid '{v}'"))),
                };
            }
            Long("with") => {
                let spec = parse_with(&next_val(&mut p, "--with")?)?;
                if o.with_tables
                    .iter()
                    .any(|w| w.name.eq_ignore_ascii_case(&spec.name))
                {
                    return Err(uerr(format!("duplicate --with table name '{}'", spec.name)));
                }
                o.with_tables.push(spec);
            }
            Long("null-missing-columns") => o.null_missing_columns = true,
            Long("explain") => o.explain = true,
            Long("explain-analyze") => o.explain_analyze = true,
            Short('i') | Long("in-place") => o.in_place = true,
            Long("check") => o.check = true,
            Long("delimiter") => {
                let raw = next_val(&mut p, "--delimiter")?;
                o.delimiter = Some(match raw.as_str() {
                    "\\t" | "tab" => b'\t',
                    _ if raw.len() == 1 => raw.as_bytes()[0],
                    _ => {
                        return Err(uerr(format!(
                            "--delimiter: expected single ASCII byte, got '{raw}'"
                        )));
                    }
                });
            }
            Long("no-header") => o.no_header = true,
            Long("ragged") => o.ragged = true,
            Long("threads") => o.threads = Some(parse_pos(&mut p, "--threads")?),
            Long("max-depth") => o.max_depth = Some(parse_pos(&mut p, "--max-depth")?),
            Long("max-memory") => o.max_memory = Some(parse_pos(&mut p, "--max-memory")?),
            Long("max-steps") => o.max_steps = Some(parse_pos(&mut p, "--max-steps")?),
            Long("max-nodes") => o.max_nodes = Some(parse_pos(&mut p, "--max-nodes")?),
            Long(l @ ("argfile" | "run-tests" | "debug-dump-disasm" | "debug-trace")) => {
                return Err(uerr(format!("unsupported legacy flag '--{l}'")));
            }
            Value(val) => {
                let s = os_str(val, "argument")?;
                if !seen_pos
                    && o.filter_file.is_none()
                    && !o.explicit_lang
                    && o.filter.is_none()
                    && amode == ArgsMode::None
                {
                    let sub = match s.as_str() {
                        "validate" | "check" => Some(Subcommand::Validate),
                        "edit" => Some(Subcommand::Edit),
                        "fmt" => Some(Subcommand::Fmt),
                        "diff" => Some(Subcommand::Diff),
                        "merge" => Some(Subcommand::Merge),
                        "help" => {
                            o.subcommand = Subcommand::Help;
                            return Ok(o);
                        }
                        _ => None,
                    };
                    if let Some(sc) = sub {
                        o.subcommand = sc;
                        seen_pos = true;
                        continue;
                    }
                }
                seen_pos = true;
                match o.subcommand {
                    Subcommand::Validate
                    | Subcommand::Fmt
                    | Subcommand::Diff
                    | Subcommand::Merge => {
                        o.files.push(s);
                    }
                    Subcommand::Query | Subcommand::Edit => {
                        if o.filter.is_none() && o.filter_file.is_none() {
                            o.filter = Some(s);
                            if amode != ArgsMode::None {
                                drain_pos(&mut p, amode, &mut o)?;
                                break;
                            }
                        } else {
                            match amode {
                                ArgsMode::Strings => o.positional_args.push(s),
                                ArgsMode::Json => o.positional_jsonargs.push(s),
                                ArgsMode::None => o.files.push(s),
                            }
                        }
                    }
                    Subcommand::Help => {}
                }
            }
            other => return Err(uerr(other.unexpected())),
        }
    }

    if !o.explicit_lang
        && let Some(ref fp) = o.filter_file
        && let Some(ext) = Path::new(fp).extension().and_then(|e| e.to_str())
    {
        match ext.to_ascii_lowercase().as_str() {
            "sq" => o.lang = QueryLang::Sq,
            "jq" => o.lang = QueryLang::Jq,
            "sql" => o.lang = QueryLang::Sql,
            "peg" => o.lang = QueryLang::Peg,
            _ => {}
        }
    }
    if o.subcommand == Subcommand::Validate
        && o.explicit_lang
        && o.lang == QueryLang::Sq
        && o.filter.is_none()
        && o.filter_file.is_none()
        && !o.files.is_empty()
    {
        o.filter = Some(o.files.remove(0));
    }
    if o.in_place && o.check {
        return Err(uerr("--in-place and --check cannot be combined"));
    }
    if o.in_place && o.output_file.is_some() {
        return Err(uerr("--in-place and --output cannot be combined"));
    }
    if o.check && o.output_file.is_some() {
        return Err(uerr("--check and --output cannot be combined"));
    }
    if o.in_place && o.subcommand == Subcommand::Diff {
        return Err(uerr("--in-place is not supported with 'diff'"));
    }
    if let Some(OutputFormat::Format(fmt @ (FormatId::Ndjson | FormatId::Rfc7464))) = o.to
        && (o.tab || o.explicit_indent.is_some_and(|n| n > 0))
    {
        return Err(uerr(format!(
            "--to {} cannot be combined with --tab or --indent > 0",
            fmt.name()
        )));
    }
    if o.seq {
        o.from.get_or_insert(FormatId::Rfc7464);
        o.to.get_or_insert(OutputFormat::Format(FormatId::Rfc7464));
    }
    Ok(o)
}
