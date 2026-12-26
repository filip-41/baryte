//! Shell completion script generator (`bash`, `zsh`, `fish`, `powershell`, `elvish`)
//! and focused tiered `--help` topic pages.

#![forbid(unsafe_code)]

use std::fmt::Write as _;

use stury::host::ByteWrite;
use stury::model::format::{CapFlags as C, FormatId as F};

use super::RunExit;
use super::args::{
    CONFIG_SUBCMDS, CliOptions, DB_SUBCMDS, HELP_TOPICS, KNOWN_FORMATS, SCHEMA_SUBCMDS,
};
use super::diag::{CliError as E, EXIT_OK};
use super::input::{Res, map_write_err};
use super::out::OutWriter;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Shell {
    Bash,
    Zsh,
    Fish,
    Pwsh,
    Elvish,
}

pub(crate) const SHELL_NAMES: &[&str] = &["bash", "zsh", "fish", "powershell", "elvish"];

impl Shell {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "bash" => Some(Self::Bash),
            "zsh" => Some(Self::Zsh),
            "fish" => Some(Self::Fish),
            "powershell" | "pwsh" | "ps" => Some(Self::Pwsh),
            "elvish" => Some(Self::Elvish),
            _ => None,
        }
    }
}

const SUBCOMMANDS: &[(&str, &str)] = &[
    ("validate", "Validate syntax of structured data files"),
    ("check", "Validate syntax, schemas, or declarative sq rules"),
    ("fmt", "Format or convert between structured formats"),
    ("edit", "Lossless byte-preserving CST editing"),
    ("patch", "Apply RFC 6902 JSON Patch losslessly via CST"),
    ("diff", "Semantic tree and keyed columnar diff"),
    ("merge", "Guarded 3-way semantic CST merge"),
    ("inspect", "Zero-scan O(1) metadata and schema inspection"),
    ("schema", "Infer, impact, migrate, or codegen schemas"),
    (
        "config",
        "Inspect, validate, or emit JSON Schema for stury.toml",
    ),
    ("db", "Manage embedded .dbsty/ ACID/MVCC databases"),
    ("repl", "Interactive cancellable multi-language query REPL"),
    (
        "serve",
        "Run persistent JSON-RPC/NDJSON daemon (--stdio or --socket)",
    ),
    (
        "mcp",
        "Run Model Context Protocol (MCP) JSON-RPC 2.0 stdio server",
    ),
    ("completions", "Generate shell completion scripts"),
    ("help", "Show focused help for a subcommand or topic"),
];

fn formats_for(writable: bool) -> Vec<&'static str> {
    KNOWN_FORMATS
        .iter()
        .copied()
        .filter(|&n| {
            if writable {
                matches!(n, "raw" | "table")
                    || (!matches!(n, "jsonl" | "yml" | "toml:1.0" | "toml:1.1" | "arrow:file")
                        && F::from_name(n).is_some_and(|f| {
                            f.caps().flags.intersects(C::WRITE_TREE | C::WRITE_BATCH)
                        }))
            } else {
                !matches!(n, "yml" | "arrow:stream" | "arrow:file" | "raw" | "table")
                    && F::from_name(n)
                        .is_some_and(|f| f.caps().flags.intersects(C::READ_TREE | C::READ_TABLE))
            }
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VK {
    None,
    Any,
    File,
    Dir,
    FromFmt,
    ToFmt,
    Color,
    Report,
    Facts,
    Strategy,
}

impl VK {
    const fn choices(self) -> Option<&'static str> {
        match self {
            Self::Color => Some("auto always never"),
            Self::Report => Some("lines json sarif github gitlab junit"),
            Self::Facts => Some("preserve drop strict warn"),
            Self::Strategy => Some("strict ours theirs conflict-markers"),
            _ => None,
        }
    }
}

type FlagSpec = (&'static str, Option<char>, VK, &'static str);

macro_rules! flag {
    ($l:literal, $d:literal) => {
        ($l, None, VK::None, $d)
    };
    ($l:literal, $s:literal, $d:literal) => {
        ($l, Some($s), VK::None, $d)
    };
    ($l:literal, $v:ident, $d:literal) => {
        ($l, None, VK::$v, $d)
    };
    ($l:literal, $s:literal, $v:ident, $d:literal) => {
        ($l, Some($s), VK::$v, $d)
    };
}

const FLAGS: &[FlagSpec] = &[
    flag!("help", 'h', "Show help"),
    flag!("version", 'V', "Print version and ISA tier"),
    flag!("sq", "Evaluate query as Stury Query (default)"),
    flag!("jq", "Evaluate query as jq 1.8.2"),
    flag!("sql", "Evaluate query as stateless SQL"),
    flag!("jsonpath", "Evaluate query as RFC 9535 JSONPath"),
    flag!("xpath", "Evaluate query as W3C XPath 1.0"),
    flag!("css", "Evaluate query as CSS selector"),
    flag!("peg", "Evaluate query as PEG grammar"),
    flag!("sq-shadowing-keywords", Any, "Keyword shadowing policy"),
    flag!("xpath-ns", Any, "Bind XML namespace PREFIX=URI"),
    flag!("from", FromFmt, "Force input format"),
    flag!("to", ToFmt, "Set output format"),
    flag!("table", "Render aligned terminal table"),
    flag!("output", 'o', File, "Write output to file"),
    flag!("force", "Allow writing binary formats to a TTY"),
    flag!("in-place", 'i', "Atomically update files in place"),
    flag!("check", "Exit 1 if any file would change"),
    flag!("diff", "Preview unified diff without writing"),
    flag!("compact-output", 'c', "Compact single-line output"),
    flag!(
        "raw-output",
        'r',
        "Emit raw unquoted strings (-r is --recursive on fmt/edit)"
    ),
    flag!("join-output", 'j', "Raw output without trailing newline"),
    flag!("raw-output0", "Raw output terminated by NUL byte"),
    flag!("sort-keys", 'S', "Sort object keys"),
    flag!("ascii-output", 'a', "Escape non-ASCII characters"),
    flag!("color-output", 'C', "Force colored output"),
    flag!("monochrome-output", 'M', "Disable colored output"),
    flag!("color", Color, "Color mode (auto, always, never)"),
    flag!("indent", Any, "Indent width (-1..7)"),
    flag!("tab", "Indent with tabs"),
    flag!("unbuffered", "Flush output after each value"),
    flag!("null-input", 'n', "Use null as single input"),
    flag!("raw-input", 'R', "Read lines as raw strings"),
    flag!("slurp", 's', "Read all inputs into an array"),
    flag!("exit-status", 'e', "Set exit status from output truthiness"),
    flag!("from-file", 'f', File, "Read filter from file"),
    flag!("library-path", 'L', Dir, "Module search directory"),
    flag!("arg", Any, "Bind string variable"),
    flag!("argjson", Any, "Bind JSON variable"),
    flag!("rawfile", Any, "Bind file contents as raw string"),
    flag!("slurpfile", Any, "Bind file JSON values as array"),
    flag!("args", "Remaining args as positional strings"),
    flag!("jsonargs", "Remaining args as positional JSON"),
    flag!("with", Any, "Register auxiliary table or source"),
    flag!("with-filename", "Include _filename provenance column"),
    flag!("null-missing-columns", "Treat missing SQL columns as NULL"),
    flag!("seq", "Use RFC 7464 JSON text sequences"),
    flag!("stream", "Streaming jq parse mode"),
    flag!("stream-errors", "Emit jq stream parse errors as values"),
    flag!("binary-format", Any, "Binary scalar encoding (base64, hex)"),
    flag!("show-tags", "Emit CBOR/YAML/MsgPack tags as wrappers"),
    flag!("sheet", Any, "Select XLSX/ODS worksheet"),
    flag!("eval-formulas", "Re-evaluate spreadsheet formulas"),
    flag!("expand-env", "Expand $VAR references in Dotenv"),
    flag!("delimiter", Any, "CSV/TSV field delimiter byte"),
    flag!("header", "Force CSV/TSV header row on"),
    flag!("no-header", "Force CSV/TSV header row off"),
    flag!("quote", Any, "CSV/TSV quote byte"),
    flag!("all-strings", "Read all CSV/TSV columns as strings"),
    flag!("comment", Any, "CSV/TSV comment prefix byte"),
    flag!("ragged", "Allow ragged CSV/TSV rows"),
    flag!("repl", "Start interactive cancellable REPL"),
    flag!("follow", 'F', "Follow growing NDJSON/JSON-seq/line files"),
    flag!("follow-poll-ms", Any, "Poll interval in ms for --follow"),
    flag!("from-start", "Read followed files from byte 0"),
    flag!(
        "follow-max-events",
        Any,
        "Stop --follow after N emitted events"
    ),
    flag!("stdio", "Serve JSON-RPC/NDJSON over stdin/stdout"),
    flag!("socket", File, "Unix domain socket path for serve"),
    flag!("max-cache", Any, "Max cached queries/schemas in serve"),
    flag!("max-request-bytes", Any, "Max request size in bytes"),
    flag!("mcp", "Run Model Context Protocol stdio server"),
    flag!("schema", File, "Schema file for check"),
    flag!("dialect", Any, "Schema dialect (json-schema, sql-ddl, xsd)"),
    flag!("two-pass", "Run two-pass schema inference"),
    flag!("out", File, "Output file for schema subcommands"),
    flag!("mode", Any, "Schema compatibility/migration mode"),
    flag!("format", Any, "Schema output format (json/text)"),
    flag!("target", Any, "Schema codegen target language"),
    flag!("name", Any, "Root type/table name for schema"),
    flag!("serde", "Emit serde derives in Rust codegen"),
    flag!("no-serde", "Omit serde derives in Rust codegen"),
    flag!("python-style", Any, "Python codegen style"),
    flag!("report", Report, "CI report format"),
    flag!("ci-format", Report, "CI report format alias"),
    flag!("baseline", File, "Baseline file for drift suppression"),
    flag!("update-baseline", File, "Write findings to baseline file"),
    flag!("write-baseline", File, "Alias for --update-baseline"),
    flag!("baseline-root", Dir, "Root dir for baseline relative paths"),
    flag!("no-baseline", "Ignore configured baseline file"),
    flag!("max-errors", Any, "Maximum findings per file"),
    flag!("config", File, "Explicit stury.toml path"),
    flag!("no-config", "Disable stury.toml discovery"),
    flag!("explain-config", "Print resolved stury.toml config"),
    flag!("glob", 'g', Any, "Filter walked files by glob"),
    flag!("include", Any, "Include glob pattern for walk"),
    flag!("exclude", Any, "Exclude glob pattern for walk"),
    flag!("no-ignore", "Do not honor .gitignore"),
    flag!("hidden", "Include hidden dotfiles"),
    flag!("recursive", "Allow recursive in-place rewrites"),
    flag!("files-from", File, "Read input file paths from file"),
    flag!("facts-policy", Facts, "Cross-format facts policy"),
    flag!("strategy", Strategy, "3-way merge conflict strategy"),
    flag!("emit-patch", "Emit RFC 6902 JSON Patch"),
    flag!("stat", "Show diff summary counts"),
    flag!("no-moves", "Disable move detection in diff"),
    flag!("create", "Create missing keys/paths during edit"),
    flag!("upsert", "Upsert keys/paths during edit"),
    flag!("verify", "Run post-commit CST verifier"),
    flag!("edit-anchors", "Allow unsharing YAML anchors"),
    flag!("key", Any, "Primary key column(s)"),
    flag!("budget-bytes", Any, "Compaction byte budget (db compact)"),
    flag!("cols", Any, "Indexed column(s) (db index create)"),
    flag!("unique", "Create unique index"),
    flag!("secondary", "Create secondary index"),
    flag!("search", "Create full-text search index"),
    flag!("weights", Any, "Per-column BM25F weights"),
    flag!("explain", "Print query execution plan"),
    flag!("explain-analyze", "Print execution plan with timings"),
    flag!("threads", Any, "Worker thread count"),
    flag!("max-depth", Any, "Maximum nesting depth"),
    flag!("max-steps", Any, "Maximum query evaluation steps"),
    flag!("max-nodes", Any, "Maximum tape nodes"),
    flag!("max-memory", Any, "Memory budget in bytes"),
    flag!("quarantine", File, "Write bad rows to NDJSON file"),
    flag!("skip-bad", "Skip malformed rows"),
    flag!("max-bad-rows", Any, "Circuit-breaker max bad rows"),
    flag!("max-bad-ratio", Any, "Circuit-breaker max bad row ratio"),
    flag!("xinclude", "Expand sandboxed XML XInclude 1.0"),
    flag!("xinclude-base", Dir, "Base directory sandbox for XInclude"),
];

fn all_flag_words() -> String {
    let mut out = String::with_capacity(2048);
    for &(l, s, _, _) in FLAGS {
        if !out.is_empty() {
            out.push(' ');
        }
        let _ = write!(out, "--{l}");
        if let Some(c) = s {
            let _ = write!(out, " -{c}");
        }
    }
    out
}

fn value_completions() -> Vec<(String, String)> {
    let mut m = vec![
        ("--from".into(), formats_for(false).join(" ")),
        ("--to".into(), formats_for(true).join(" ")),
        ("completions".into(), SHELL_NAMES.join(" ")),
        ("help".into(), HELP_TOPICS.join(" ")),
        ("schema".into(), SCHEMA_SUBCMDS.join(" ")),
        ("db".into(), DB_SUBCMDS.join(" ")),
        ("config".into(), CONFIG_SUBCMDS.join(" ")),
    ];
    for &(l, _, k, _) in FLAGS {
        if let Some(c) = k.choices() {
            m.push((format!("--{l}"), c.into()));
        }
    }
    m
}

fn gen_bash() -> String {
    let subcmds = SUBCOMMANDS
        .iter()
        .map(|c| c.0)
        .collect::<Vec<_>>()
        .join(" ");
    let mut cases = String::new();
    for (k, act) in [
        (
            VK::FromFmt,
            r#"COMPREPLY=( $(compgen -W "$from_formats" -- "$cur") )"#.to_owned(),
        ),
        (
            VK::ToFmt,
            r#"COMPREPLY=( $(compgen -W "$to_formats" -- "$cur") )"#.to_owned(),
        ),
        (
            VK::Dir,
            r#"COMPREPLY=( $(compgen -d -- "$cur") )"#.to_owned(),
        ),
        (
            VK::File,
            r#"COMPREPLY=( $(compgen -f -- "$cur") )"#.to_owned(),
        ),
    ]
    .into_iter()
    .chain(
        [VK::Color, VK::Report, VK::Facts, VK::Strategy]
            .into_iter()
            .map(|k| {
                (
                    k,
                    format!(
                        r#"COMPREPLY=( $(compgen -W "{}" -- "$cur") )"#,
                        k.choices().unwrap()
                    ),
                )
            }),
    ) {
        let pats: Vec<String> = FLAGS
            .iter()
            .filter(|f| f.2 == k)
            .flat_map(|&(l, s, _, _)| {
                s.map(|c| format!("-{c}"))
                    .into_iter()
                    .chain(std::iter::once(format!("--{l}")))
            })
            .collect();
        if !pats.is_empty() {
            let _ = writeln!(cases, "    {}) {act}; return 0 ;;", pats.join("|"));
        }
    }
    format!(
        r#"# bash completion for stury (generated by `stury completions bash`)
_stury_completions() {{
  local cur prev subcmd
  COMPREPLY=()
  cur="${{COMP_WORDS[COMP_CWORD]}}"
  prev=""
  if [ "$COMP_CWORD" -gt 0 ]; then prev="${{COMP_WORDS[COMP_CWORD-1]}}"; fi

  local subcommands="{subcmds}"
  local from_formats="{from_f}"
  local to_formats="{to_f}"
  local all_flags="{flags}"

  subcmd=""
  local i=1
  while [ "$i" -lt "$COMP_CWORD" ]; do
    local w="${{COMP_WORDS[i]}}"
    case "$w" in
      --) break ;;
      -*) i=$((i + 1)); continue ;;
      *) subcmd="$w"; break ;;
    esac
  done

  case "$prev" in
{cases}  esac

  case "$subcmd:$prev" in
    completions:completions) COMPREPLY=( $(compgen -W "{shells}" -- "$cur") ); return 0 ;;
    help:help) COMPREPLY=( $(compgen -W "{topics}" -- "$cur") ); return 0 ;;
    schema:schema) COMPREPLY=( $(compgen -W "{sverbs}" -- "$cur") ); return 0 ;;
    db:db) COMPREPLY=( $(compgen -W "{dverbs}" -- "$cur") ); return 0 ;;
    config:config) COMPREPLY=( $(compgen -W "{cverbs}" -- "$cur") ); return 0 ;;
  esac

  if [[ "$cur" == -* ]]; then COMPREPLY=( $(compgen -W "$all_flags" -- "$cur") ); return 0; fi
  if [ -z "$subcmd" ]; then COMPREPLY=( $(compgen -W "$subcommands" -- "$cur") ); return 0; fi
  COMPREPLY=( $(compgen -f -- "$cur") )
}}
complete -o default -F _stury_completions stury
"#,
        from_f = formats_for(false).join(" "),
        to_f = formats_for(true).join(" "),
        flags = all_flag_words(),
        shells = SHELL_NAMES.join(" "),
        topics = HELP_TOPICS.join(" "),
        sverbs = SCHEMA_SUBCMDS.join(" "),
        dverbs = DB_SUBCMDS.join(" "),
        cverbs = CONFIG_SUBCMDS.join(" "),
    )
}

fn gen_zsh() -> String {
    let mut s = String::with_capacity(6144);
    let _ = writeln!(
        s,
        "#compdef stury\n# zsh completion for stury (generated by `stury completions zsh`)\n"
    );
    let _ = writeln!(
        s,
        "_stury_from_formats() {{\n  local -a fmts=({})\n  compadd -a fmts\n}}\n",
        formats_for(false).join(" ")
    );
    let _ = writeln!(
        s,
        "_stury_to_formats() {{\n  local -a fmts=({})\n  compadd -a fmts\n}}\n",
        formats_for(true).join(" ")
    );
    s.push_str("_stury() {\n  local -a subcmds=(\n");
    for &(n, d) in SUBCOMMANDS {
        let _ = writeln!(s, "    '{n}:{}'", d.replace('\'', "'\\''"));
    }
    s.push_str("  )\n  _arguments -s -C \\\n");
    for &(l, sh, val, desc) in FLAGS {
        let suf = match val {
            VK::None => String::new(),
            VK::Any => ":value:".into(),
            VK::File => ":file:_files".into(),
            VK::Dir => ":dir:_directories".into(),
            VK::FromFmt => ":format:_stury_from_formats".into(),
            VK::ToFmt => ":format:_stury_to_formats".into(),
            _ => format!(":value:({})", val.choices().unwrap_or("")),
        };
        let eq = if val == VK::None { "" } else { "=" };
        let d = desc.replace('\'', "'\\''");
        if let Some(c) = sh {
            let _ = writeln!(s, "    '(-{c} --{l})'{{-{c},--{l}{eq}}}'[{d}]{suf}' \\");
        } else {
            let _ = writeln!(s, "    '--{l}{eq}[{d}]{suf}' \\");
        }
    }
    let _ = writeln!(
        s,
        r#"    '1:subcommand or filter:->cmd' \
    '*::arg:->args'
  case "$state" in
    cmd) _describe -t subcommands 'stury subcommand' subcmds ;;
    args)
      case "$line[1]" in
        completions) _values 'shell' {} ;;
        help) _values 'topic' {} ;;
        schema) _values 'schema subcommand' {} ;;
        db) _values 'db subcommand' {} ;;
        config) _values 'config subcommand' {} ;;
        *) _files ;;
      esac ;;
  esac
}}
if [[ "$funcstack[1]" == "_stury" ]]; then _stury "$@"; else compdef _stury stury; fi"#,
        SHELL_NAMES.join(" "),
        HELP_TOPICS.join(" "),
        SCHEMA_SUBCMDS.join(" "),
        DB_SUBCMDS.join(" "),
        CONFIG_SUBCMDS.join(" "),
    );
    s
}

fn gen_fish() -> String {
    let mut s = String::with_capacity(6144);
    s.push_str("# fish completion for stury (generated by `stury completions fish`)\n");
    for &(n, d) in SUBCOMMANDS {
        let _ = writeln!(
            s,
            "complete -c stury -n '__fish_use_subcommand' -f -a '{n}' -d '{}'",
            d.replace('\'', "\\'")
        );
    }
    for (sub, verbs, desc) in [
        ("schema", SCHEMA_SUBCMDS, "Schema subcommand"),
        ("db", DB_SUBCMDS, "Database subcommand"),
        ("config", CONFIG_SUBCMDS, "Config subcommand"),
        ("completions", SHELL_NAMES, "Target shell"),
        ("help", HELP_TOPICS, "Help topic"),
    ] {
        let _ = writeln!(
            s,
            "complete -c stury -n '__fish_seen_subcommand_from {sub}' -f -a '{}' -d '{desc}'",
            verbs.join(" ")
        );
    }
    let (from_f, to_f) = (formats_for(false).join(" "), formats_for(true).join(" "));
    for &(l, sh, val, desc) in FLAGS {
        let _ = write!(s, "complete -c stury");
        if let Some(c) = sh {
            let _ = write!(s, " -s {c}");
        }
        let _ = write!(s, " -l {l}");
        match val {
            VK::None => {}
            VK::Any => s.push_str(" -r"),
            VK::File => s.push_str(" -r -F"),
            VK::Dir => s.push_str(" -x -a '(__fish_complete_directories)'"),
            VK::FromFmt => {
                let _ = write!(s, " -x -a '{from_f}'");
            }
            VK::ToFmt => {
                let _ = write!(s, " -x -a '{to_f}'");
            }
            _ if val.choices().is_some() => {
                let _ = write!(s, " -x -a '{}'", val.choices().unwrap());
            }
            _ => {}
        }
        let _ = writeln!(s, " -d '{}'", desc.replace('\'', "\\'"));
    }
    s
}

fn gen_powershell() -> String {
    let mut s = String::with_capacity(6144);
    s.push_str("# PowerShell completion for stury (generated by `stury completions powershell`)\n");
    s.push_str("Register-ArgumentCompleter -Native -CommandName stury -ScriptBlock {\n");
    s.push_str("    param($wordToComplete, $commandAst, $cursorPosition)\n");
    s.push_str("    $tokens = $commandAst.CommandElements | ForEach-Object { $_.Extent.Text }\n");
    s.push_str("    $prev = if ($tokens.Count -ge 2) { $tokens[$tokens.Count - 2] } else { '' }\n");
    s.push_str("    $valMap = @{\n");
    for (k, vals) in value_completions() {
        let arr = vals
            .split_whitespace()
            .map(|x| format!("'{x}'"))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(s, "        '{k}' = @({arr})");
    }
    s.push_str("    }\n    if ($valMap.ContainsKey($prev)) {\n");
    s.push_str("        return $valMap[$prev] | Where-Object { $_ -like \"$wordToComplete*\" } | ForEach-Object { [System.Management.Automation.CompletionResult]::new($_, $_, 'ParameterValue', $_) }\n    }\n");
    s.push_str("    $subcommands = @(\n");
    for &(n, d) in SUBCOMMANDS {
        let _ = writeln!(
            s,
            "        @{{ Name = '{n}'; Desc = '{}' }}",
            d.replace('\'', "''")
        );
    }
    s.push_str("    )\n    $flags = @(\n");
    for &(l, sh, _, desc) in FLAGS {
        let d = desc.replace('\'', "''");
        let _ = writeln!(s, "        @{{ Name = '--{l}'; Desc = '{d}' }}");
        if let Some(c) = sh {
            let _ = writeln!(s, "        @{{ Name = '-{c}'; Desc = '{d}' }}");
        }
    }
    s.push_str(
        "    )\n    if ($wordToComplete -like '-*') { return $flags | Where-Object { $_.Name -like \"$wordToComplete*\" } | ForEach-Object { [System.Management.Automation.CompletionResult]::new($_.Name, $_.Name, 'ParameterName', $_.Desc) } }\n\
         if ($tokens.Count -le 2) { return $subcommands | Where-Object { $_.Name -like \"$wordToComplete*\" } | ForEach-Object { [System.Management.Automation.CompletionResult]::new($_.Name, $_.Name, 'Command', $_.Desc) } }\n}\n",
    );
    s
}

fn gen_elvish() -> String {
    let mut s = String::with_capacity(4096);
    s.push_str(
        "# Elvish completion for stury (generated by `stury completions elvish`)\nuse str\n",
    );
    s.push_str("set edit:completion:arg-completer[stury] = {|@words|\n");
    s.push_str("  var n = (count $words)\n  var cur = $words[(- $n 1)]\n");
    s.push_str(
        "  var prev = ''\n  if (> $n 2) { set prev = $words[(- $n 2)] }\n  var val_map = [\n",
    );
    for (k, vals) in value_completions() {
        let _ = writeln!(s, "    &'{k}'=[{vals}]");
    }
    let _ = writeln!(
        s,
        "  ]\n  var subcmds = [{}]",
        SUBCOMMANDS
            .iter()
            .map(|c| c.0)
            .collect::<Vec<_>>()
            .join(" ")
    );
    let _ = writeln!(s, "  var flags = [{}]", all_flag_words());
    s.push_str(
        "  if (has-key $val_map $prev) { for x $val_map[$prev] { put $x } }\n\
         elif (str:has-prefix $cur '-') { for x $flags { put $x } }\n\
         elif (== $n 2) { for x $subcmds { put $x } }\n\
         else { edit:complete-filename $cur }\n}\n",
    );
    s
}

pub(crate) fn generate_script(shell: Shell) -> String {
    match shell {
        Shell::Bash => gen_bash(),
        Shell::Zsh => gen_zsh(),
        Shell::Fish => gen_fish(),
        Shell::Pwsh => gen_powershell(),
        Shell::Elvish => gen_elvish(),
    }
}

pub(crate) fn run_completions(o: &CliOptions, shell: Shell) -> Res {
    let script = generate_script(shell);
    let mut out = OutWriter::for_options(o)?;
    if let Err(e) = out
        .write_all(script.as_bytes())
        .and_then(|()| out.flush_final())
    {
        return map_write_err(stury::model::write::WriteError::Io(e));
    }
    Ok(RunExit::Code(EXIT_OK))
}

// ============================================================================
// Focused Tiered Help Pages
// ============================================================================

pub(crate) const HELP_REPL: &str = "\
stury repl - interactive cancellable multi-language query REPL

USAGE:
  stury repl [OPTIONS] [FILE]
  stury --repl [OPTIONS] [FILE]

REPL COMMANDS:
  :lang <sq|jq|sql|jsonpath|xpath|css>   Switch active query language
  :load <FILE>                           Load a new input document
  :to <json|yaml|toml|csv|table|raw|...> Switch output format
  :from <FORMAT>                         Override input format detection
  :schema                                Infer JSON Schema of the loaded document
  :history                               Show session expression history
  :clear                                 Clear screen / reset multi-line buffer
  :help                                  Show REPL command reference
  :quit | :q                             Exit the REPL cleanly

NOTES:
  Multi-line expressions continue automatically on unclosed (), [], {} or trailing '\\'.
  Pressing Ctrl-C cancels an in-flight query or pending multi-line buffer;
  pressing Ctrl-C twice on an empty prompt exits cleanly.
";

pub(crate) const HELP_FOLLOW: &str = "\
stury --follow - budget-bound incremental file tailing

USAGE:
  stury --follow [OPTIONS] [FILTER] FILE [FILE...]
  stury -F [OPTIONS] [FILTER] FILE [FILE...]

OPTIONS:
  -F, --follow             Follow growing NDJSON, JSON-seq, or raw-line files
  --follow-poll-ms N       Poll interval in milliseconds while idle (default: 25)
  --from-start             Start reading from byte 0 (default: tail from EOF)
  --follow-max-events N    Stop cleanly after emitting N output events
  -R, --raw-input          Read newline-delimited raw strings instead of JSON
  --seq                    Follow RFC 7464 JSON text sequences
  --max-memory BYTES       Hard cap on partial line buffer and per-record memory

NOTES:
  Detects file truncation (size < pos) and Unix log rotation (inode/dev/unlink).
  Flushes stdout after every record and exits with code 130 on SIGINT.
";

pub(crate) const HELP_SERVE: &str = "\
stury serve - persistent NDJSON / JSON-RPC 2.0 daemon

USAGE:
  stury serve --stdio [OPTIONS]
  stury serve --socket PATH [OPTIONS]    (Unix domain socket, mode 0600)

OPTIONS:
  --stdio                  Serve requests over stdin/stdout
  --socket PATH            Listen on Unix domain socket (removed cleanly on exit)
  --max-cache N            Max cached compiled queries & schemas (default: 128; 0 disables)
  --max-request-bytes N    Max request payload size in bytes (default: 4194304)
  --max-depth N, --max-steps N, --max-nodes N, --max-memory BYTES

OPERATIONS:
  ping, version, stats, query, validate/check, convert/fmt,
  diff, edit, inspect, schema.check, schema.infer
";

pub(crate) const HELP_MCP: &str = "\
stury mcp - Model Context Protocol (MCP) JSON-RPC 2.0 stdio server

USAGE:
  stury mcp [OPTIONS]
  stury --mcp [OPTIONS]

OPTIONS:
  --max-cache N            Max cached compiled queries & schemas (default: 128)
  --max-request-bytes N    Max JSON-RPC payload size in bytes (default: 4194304)
  --max-depth N, --max-steps N, --max-nodes N, --max-memory BYTES

PROTOCOL:
  Supports both newline-delimited JSON-RPC 2.0 and Content-Length framing over stdio.
  Methods: initialize, notifications/initialized, ping, tools/list, tools/call
  Tools:   stury_query, stury_validate, stury_convert, stury_diff,
           stury_inspect, stury_schema_check, stury_schema_infer
";

pub(crate) const HELP_COMPLETIONS: &str = "\
stury completions - generate shell completion scripts

USAGE:
  stury completions <bash|zsh|fish|powershell|elvish> [-o FILE]

EXAMPLES:
  stury completions bash       > ~/.local/share/bash-completion/completions/stury
  stury completions zsh        > \"${fpath[1]}/_stury\"
  stury completions fish       > ~/.config/fish/completions/stury.fish
  stury completions powershell > stury.ps1
  stury completions elvish     > ~/.config/elvish/lib/stury.elv
";

pub(crate) const HELP_FORMATS: &str = "\
stury help formats - supported structured data formats (--from / --to)

TEXT & DOCUMENT FORMATS:
  json          Strict RFC 8259 JSON
  jsonc         JSON with comments and trailing commas
  json5         JSON5 (unquoted keys, single quotes, trailing commas)
  ndjson        Newline-delimited JSON (alias: jsonl)
  json-seq      RFC 7464 RS-delimited JSON text sequences (--seq)
  yaml          YAML 1.2 (multi-doc, anchors/aliases, comments)
  toml          TOML 1.1 (use --from toml:1.0 for strict TOML 1.0)
  hcl           HCL2 / Terraform (.hcl, .tf, .tfvars)
  xml           XML 1.0 (with optional sandboxed --xinclude)
  html          HTML5
  ini           INI sections & key-values
  dotenv        .env key-values (--expand-env)
  properties    Java .properties
  lua           Data-only Lua 5.4 tables

TABULAR, COLUMNAR & BINARY FORMATS:
  csv / tsv     Delimited tables (--header/--no-header, --delimiter, --quote, --ragged)
  parquet       Apache Parquet columnar files
  arrow         Apache Arrow IPC file (--to arrow:stream for IPC stream)
  sty           Native stury columnar container (.sty)
  xlsx / ods    Excel & OpenDocument spreadsheets (--sheet, --eval-formulas)
  cbor          RFC 8949 CBOR binary
  msgpack       MessagePack binary

OUTPUT-ONLY RENDERERS (--to):
  table         Aligned terminal table (--table)
  raw           Unquoted raw scalar strings (-r)
";

pub(crate) const HELP_LANGUAGES: &str = "\
stury help languages - query languages (mutually exclusive; default: --sq)

  --sq        Stury Query (default): readable pipelines, update {}, check {}
              Example: stury 'for x in input.items where x.n > 0 { yield x.name }' data.json
  --jq        jq 1.8.2 compatible filters, streaming (--stream), modules (-L)
              Example: stury --jq '.items[] | select(.n > 0) | .name' data.json
  --sql       Stateless SQL over any format (table name: _ or input; --with NAME=PATH)
              Example: stury --sql 'SELECT team, COUNT(*) FROM _ GROUP BY team' data.csv
  --jsonpath  RFC 9535 JSONPath navigation
              Example: stury --jsonpath '$.items[?@.n > 0].name' data.json
  --xpath     W3C XPath 1.0 over XML/HTML (--xpath-ns PREFIX=URI)
              Example: stury --xpath '//item[@active=\"true\"]/text()' feed.xml
  --css       CSS selectors with display suffixes: text{}, attr{name}, html{}, json{}, table{}
              Example: stury --css 'a[href] attr{href}' page.html
  --peg       PEG grammar extraction over raw text (-R) or documents
";

pub(crate) const HELP_EXIT_CODES: &str = "\
stury help exit-codes - CLI exit status codes

  0    Success (or valid / documents equal / clean under --check)
  1    Falsy result under -e, differences found (diff/merge conflict),
       schema/check findings, or dirty files under --check / --diff
  2    CLI usage error, invalid flag/option, config error, or I/O open error
  3    Query, edit, or grammar compile error
  4    No output produced under -e
  5    Runtime, parse, validation, or resource-budget limit error
  130  Interrupted by SIGINT / Ctrl-C
";

pub(crate) fn validate_shell_or_err(s: &str) -> Result<Shell, E> {
    if let Some(sh) = Shell::parse(s) {
        return Ok(sh);
    }
    let hint = stury::lang::did_you_mean(&s.to_ascii_lowercase(), SHELL_NAMES.iter().copied())
        .map(|c| format!(" (did you mean '{c}'?)"))
        .unwrap_or_default();
    Err(E::usage(format!(
        "stury: unknown shell '{s}'{hint} (expected: {})",
        SHELL_NAMES.join(", ")
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completions_cover_all_known_flags() {
        for &flag in super::super::args::KNOWN_FLAGS {
            assert!(
                FLAGS.iter().any(|&(name, _, _, _)| name == flag),
                "completions::FLAGS missing known flag --{flag}"
            );
        }
    }
}
