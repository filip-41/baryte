//! Zero-bloat `lexopt` CLI argument parser with jq 1.8.2 flag parity and stury options.

#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::fmt::Display;
use std::path::Path;

use lexopt::prelude::*;
use stury::lang::did_you_mean;
use stury::model::format::{CapFlags, FormatId};
use stury::model::write::BinaryFormat;

use super::completions::{
    HELP_COMPLETIONS, HELP_EXIT_CODES, HELP_FOLLOW, HELP_FORMATS, HELP_LANGUAGES, HELP_MCP,
    HELP_REPL, HELP_SERVE, Shell, validate_shell_or_err,
};
use super::diag::CliError;

pub(crate) const HELP_TEXT: &str = "\
stury - multi-format structured data query, validation, and lossless edit CLI

USAGE:
  stury [OPTIONS] [FILTER] [FILE...]
  stury <SUBCOMMAND> [OPTIONS] ...
  stury help [SUBCOMMAND|formats|languages|config|exit-codes|all]

SUBCOMMANDS:
  validate|check  Validate syntax, schemas (--schema), or sq assertions (--sq)
  fmt             Format or convert between structured formats (--from / --to)
  edit | patch    Lossless byte-preserving CST editing and RFC 6902 patching
  diff | merge    Semantic tree / keyed columnar diff and guarded 3-way merge
  inspect         Zero-scan O(1) metadata and schema inspection
  schema          Infer, impact, migrate, or codegen schemas
  config          Inspect, validate, or emit JSON Schema for stury.toml
  db              Manage .dbsty/ databases (init, import, export, compact, verify, status, index)
  repl            Interactive cancellable query REPL (also: stury --repl)
  serve | mcp     Persistent JSON-RPC/NDJSON daemon (--stdio/--socket) & MCP server (--mcp)
  completions     Generate shell completions (bash, zsh, fish, powershell, elvish)
  help            Show focused help for a subcommand or topic

COMMON OPTIONS:
  --sq | --jq | --sql | --jsonpath | --xpath | --css | --peg
                               Select query language (default: sq)
  --from FORMAT / --to FORMAT  Force input or output format (run 'stury help formats')
  --table                      Render aligned terminal table (--to table)
  -o/--output FILE             Write output to FILE (atomic on overwrite)
  -i/--in-place, --check, --diff
                               Rewrite in place, check cleanliness, or preview diff
  -c/--compact-output, -r/--raw-output, -S/--sort-keys, -C/-M/--color
  -n/--null-input, -R/--raw-input, -s/--slurp, -e/--exit-status, -f/--from-file FILE
  -F/--follow                  Tail growing NDJSON/JSON-seq/line files (--from-start)
  --repl / --mcp               Start interactive REPL or Model Context Protocol server
  --key COLS, --budget-bytes N Keyed diff/merge/db import & incremental db compact budget
  --threads N, --max-depth N, --max-steps N, --max-nodes N, --max-memory N
  -h/--help, -V/--version

Run 'stury help <subcommand|formats|languages|config|exit-codes|all>' for detailed help.
";

const HELP_ALL_TEXT: &str = "\
stury - multi-format structured data query, validation, and lossless edit CLI

USAGE:
  stury [OPTIONS] [FILTER] [FILE...]
  stury validate|check [OPTIONS] [FILE...]
  stury check --schema SCHEMA [OPTIONS] [FILE...]
  stury check --sq [OPTIONS] FILTER [FILE...]
  stury schema <infer|impact|migrate|codegen> [OPTIONS] ...
  stury fmt [OPTIONS] [FILE...]
  stury edit [OPTIONS] [FILTER] [FILE...]
  stury patch [OPTIONS] PATCH [FILE...]
  stury diff [OPTIONS] OLD NEW
  stury merge [OPTIONS] BASE OURS THEIRS
  stury inspect [OPTIONS] [FILE...]
  stury config [show|validate|schema] [OPTIONS]
  stury db <init|import|export|compact|verify|status|index> [OPTIONS] ...
  stury repl [OPTIONS] [FILE]
  stury serve <--stdio|--socket PATH> [OPTIONS]
  stury mcp [OPTIONS]
  stury completions <bash|zsh|fish|powershell|elvish>
  stury help [SUBCOMMAND|formats|languages|config|exit-codes|all]

QUERY LANGUAGES (mutually exclusive; default: sq):
  --sq                         Stury Query language (default)
  --sq-shadowing-keywords MODE warn, disabled, enforce, strict-enforce
  --jq / --sql / --jsonpath / --xpath / --css / --peg
  --xpath-ns PREFIX=URI        Bind XML namespace prefix (repeatable)
  CSS display suffixes:        text{}, attr{name}, html{}, json{}, table{}

INPUT, OUTPUT & SUBCOMMAND OPTIONS:
  --from FORMAT                json, jsonc, json5, ndjson, json-seq, csv, tsv, yaml, toml,
                               toml:1.0, hcl, xml, html, ini, dotenv, properties, lua, cbor,
                               msgpack, parquet, arrow, sty, xlsx, ods
  --to FORMAT                  Any writable format above, arrow:stream, raw, or table
  --table                      Render aligned terminal table (shorthand for --to table)
  -o/--output FILE             Write output to FILE instead of stdout (atomic on overwrite)
  --force                      Allow writing binary formats to an interactive terminal
  --facts-policy MODE          preserve, drop, strict, warn
  --binary-format MODE         base64 (default), hex
  --show-tags                  Emit CBOR/YAML/MsgPack tags as JSON wrapper objects
  --sheet NAME_OR_INDEX        Select worksheet for XLSX/ODS inputs
  --eval-formulas              Re-evaluate spreadsheet formulas instead of cached values
  --expand-env                 Expand $VAR / ${VAR} references in Dotenv inputs
  --header / --no-header       Force CSV/TSV header row on or off
  --delimiter CHAR             CSV/TSV field delimiter (e.g. ',', ';', '\\t', tab)
  --quote CHAR                 CSV/TSV quote byte (default: '\"')
  --all-strings                Disable CSV/TSV type inference (read all columns as strings)
  --comment CHAR               CSV/TSV line comment prefix (e.g. '#')
  --ragged                     Allow ragged CSV/TSV rows (pad/truncate instead of error)
  --with NAME=[FORMAT:]PATH    Register auxiliary table/variable (repeatable)
  --with-filename              Include _filename provenance column on SQL/relational queries
  --null-missing-columns       Treat missing SQL/union columns as NULL
  --emit-patch                 Emit RFC 6902 JSON Patch (diff)
  --stat / --no-moves          Show summary counts / disable move detection (diff)
  --key COLS                   Primary key column(s) for diff/merge/db import
  --budget-bytes N             Incremental maintenance byte budget (db compact)
  --cols COLS                  Indexed column(s) (db index create)
  --unique / --secondary / --search
                               Index kind (db index create; default: --unique)
  --weights W[,W...]           Per-column BM25F weights (db index create --search)
  --strategy MODE              ours, theirs, strict, conflict-markers (merge)
  --diff                       Preview unified diff without writing changes (fmt/edit/patch)
  --create / --upsert          Create missing keys/paths during edit
  --verify                     Run post-commit CST verifier (edit/patch)
  --edit-anchors               Allow unsharing YAML anchors/aliases during edit/patch
  --seq                        Read and write RFC 7464 JSON text sequences
  --stream / --stream-errors   Emit jq [path, leaf] stream events (--jq only)
  --repl                       Interactive cancellable REPL (same as 'stury repl')
  -F/--follow                  Incrementally tail NDJSON/JSON-seq/line files
  --follow-poll-ms N           Poll interval in ms for --follow (default: 25)
  --from-start                 Read followed files from byte 0
  --follow-max-events N        Stop --follow cleanly after N records
  --stdio / --socket PATH      Transport for 'stury serve' (stdio or Unix domain socket)
  --max-cache N                Compiled query/schema LRU cap in serve/mcp (default: 128)
  --max-request-bytes N        Max request payload bytes in serve/mcp (default: 4194304)
  --mcp                        Run Model Context Protocol stdio server (same as 'stury mcp')
  -n/--null-input, -R/--raw-input, -s/--slurp, -e/--exit-status
  -c/--compact-output, -r/--raw-output, -j/--join-output, --raw-output0
  -S/--sort-keys, -a/--ascii-output, -C/--color-output, -M/--monochrome-output
  --color auto|always|never, --tab, --unbuffered
  --indent N                   Indent width -1..7 (-1 = tab)
  -f/--from-file FILE, -L/--library-path DIR, --arg, --argjson, --rawfile, --slurpfile
  --args, --jsonargs, --explain, --explain-analyze, -i/--in-place, --check
  --threads N, --max-depth N, --max-steps N, --max-nodes N
  --max-memory N               Memory budget in bytes (plain integer, no suffix)
  -g/--glob PAT, --include PAT, --exclude PAT
                               Filter directory walk with gitignore-style globs
  --no-ignore, --hidden, -r/--recursive, --files-from FILE
                               Directory walk & ignore controls
  --config FILE, --no-config, --explain-config
                               Project stury.toml discovery & policy tracing
  --report/--ci-format FORMAT  CI report: lines, json, sarif, github, gitlab, junit
  --baseline FILE, --update-baseline/--write-baseline FILE, --baseline-root DIR, --no-baseline
                               Baseline drift tracking
  --max-errors N               Cap emitted findings per file
  --quarantine FILE, --skip-bad, --max-bad-rows N, --max-bad-ratio R
                               Quarantine bad rows as NDJSON & circuit-breaker thresholds
  --xinclude, --xinclude-base DIR
                               Safe sandboxed XML XInclude 1.0 expansion
  -h/--help, -V/--version

EXIT CODES:
  0  Success (or documents equal / clean under --check)
  1  Falsy result under -e, differences found (diff/merge conflict), or dirty (--check/--diff)
  2  CLI usage, invalid option, or I/O open error
  3  Query / edit / grammar compile error
  4  No output produced under -e
  5  Runtime, parse, validation, or resource-limit error
  130 Interrupted by SIGINT / Ctrl-C
";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HelpTopic {
    Validate,
    Edit,
    Patch,
    Fmt,
    Diff,
    Merge,
    Inspect,
    Config,
    Db,
    Schema,
    Repl,
    Follow,
    Serve,
    Mcp,
    Completions,
    Formats,
    Languages,
    ExitCodes,
    All,
}

pub(crate) fn subcommand_help(topic: Option<HelpTopic>) -> &'static str {
    match topic {
        None => HELP_TEXT,
        Some(HelpTopic::Validate) => {
            "\
stury validate|check - validate syntax, schemas, or declarative sq checks

USAGE:
  stury validate [OPTIONS] [FILE...]
  stury check [OPTIONS] [FILE...]
  stury check --schema SCHEMA [OPTIONS] [FILE...]
  stury check --sq [OPTIONS] FILTER [FILE...]

OPTIONS:
  --schema PATH       Validate input(s) against JSON Schema, SQL DDL, or XSD 1.0
  --format text|json  Output format for schema validation diagnostics (default: text)
  --from FORMAT       Force input format (including toml:1.0, csv, ndjson, json-seq, ...)
  --to json           Emit structured JSON findings (with check --sq / --schema)
  -o/--output/--out   Write schema check report to FILE instead of stdout (with --schema)
  --sheet NAME|IDX    Select worksheet (XLSX/ODS)
  --eval-formulas     Re-evaluate spreadsheet formulas
  --header/--no-header, --delimiter, --quote, --all-strings, --comment, --ragged
  --max-depth N, --max-nodes N, --max-memory BYTES, --threads N
  --max-steps N       Step budget for 'check --sq' / 'check --schema'
  -f/--from-file FILE Load sq check script from FILE
  -C/--color-output, -M/--monochrome-output, --color auto|always|never

EXIT CODES:
  0  Valid
  1  Validation or input syntax failure ('check --schema' / 'check --sq')
  2  CLI usage, invalid option, schema parse, or I/O open error
  5  Runtime, parse ('validate'), or resource-limit error
"
        }
        Some(HelpTopic::Edit) => {
            "\
stury edit - lossless byte-preserving CST editing

USAGE:
  stury edit [OPTIONS] FILTER [FILE...]
  stury edit --sq [OPTIONS] FILTER [FILE...]

EDIT GRAMMAR (default / --jq):
  .a.b = <json>              Set existing key/element
  .\"a.b\"[-1] = <json>        Quoted key and negative array index
  add(.a.b; <json>)          Add/insert member or element
  del(.a.b)                  Delete member or element
  rename(.a.b; \"new\")        Rename object/mapping key
  [{\"op\":...}]               Apply RFC 6902 JSON Patch array
  Pipe multiple operations with '|' (e.g. '.a = 1 | del(.b)')

OPTIONS:
  --from FORMAT        Force input format
  -f/--from-file FILE  Load the edit script from FILE
  -i/--in-place        Atomically update file(s) in place (refuses compressed files)
  -o/--output FILE     Write edited output to FILE (atomic on overwrite)
  --check              Exit 1 if any file would change (lists dirty files on stderr)
  --diff               Print unified diff preview without writing (exits 1 if changed)
  --create / --upsert  Create missing parent/leaf keys when setting paths
  --verify             Run post-commit CST verification
  --edit-anchors       Allow unsharing YAML anchors/aliases
  --facts-policy MODE  preserve, drop, strict, warn
"
        }
        Some(HelpTopic::Patch) => {
            "\
stury patch - apply RFC 6902 JSON Patch losslessly via CST

USAGE:
  stury patch [OPTIONS] PATCH [FILE...]
  stury patch -f PATCH_FILE [OPTIONS] [FILE...]

  PATCH may be an inline JSON Patch array '[{\"op\":...}]' or a path to a JSON Patch file.

OPTIONS:
  --from FORMAT        Force input format
  -f/--from-file FILE  Load the JSON Patch from FILE
  -i/--in-place        Atomically update file(s) in place (refuses compressed files)
  -o/--output FILE     Write patched output to FILE
  --check              Exit 1 if any file would change
  --diff               Print unified diff preview without writing
  --verify             Run post-commit CST verification
  --edit-anchors       Allow unsharing YAML anchors/aliases
  --facts-policy MODE  preserve, drop, strict, warn
"
        }
        Some(HelpTopic::Fmt) => {
            "\
stury fmt - format or convert between structured formats

USAGE:
  stury fmt [OPTIONS] [FILE...]

OPTIONS:
  --from FORMAT        Force input format (e.g. jsonc, toml:1.0, csv, parquet, ...)
  --to FORMAT          Output format (including arrow:stream, parquet, sty, yaml, toml, ...)
  -i/--in-place        Atomically rewrite file(s) in place (refuses compressed files)
  -o/--output FILE     Write output to FILE (atomic on overwrite)
  --check              Exit 1 if any file would be reformatted
  --diff               Print unified diff preview without writing
  -c/--compact-output, --indent -1..7, --tab, -S/--sort-keys, -a/--ascii-output
  --facts-policy MODE  preserve, drop, strict, warn
  --binary-format MODE base64, hex
  --show-tags          Surface CBOR/YAML/MsgPack tags in JSON output
  --sheet, --eval-formulas, --expand-env, --delimiter, --header/--no-header, --quote
  --all-strings, --comment CHAR, --ragged
  --threads N, --max-depth N, --max-nodes N, --max-memory BYTES
"
        }
        Some(HelpTopic::Diff) => {
            "\
stury diff - semantic tree and keyed columnar diff

USAGE:
  stury diff [OPTIONS] OLD NEW

OPTIONS:
  --from FORMAT        Force input format for both files
  --to json            Emit structured JSON diff output
  --table              Render columnar diff as an aligned terminal table
  --emit-patch         Emit RFC 6902 JSON Patch array (pipe into 'stury patch')
  --key COLS           Primary key column(s) (comma-separated for tabular diff)
  --stat               Print summary counts (+added, -removed, ~modified)
  --no-moves           Disable move detection on tree diffs
  -C/--color-output, -M/--monochrome-output, --color auto|always|never
  -o/--output FILE     Write diff output to FILE
"
        }
        Some(HelpTopic::Merge) => {
            "\
stury merge - guarded 3-way semantic CST merge

USAGE:
  stury merge [OPTIONS] BASE OURS THEIRS

OPTIONS:
  --from FORMAT        Force input format
  --strategy MODE      strict (default), ours, theirs, conflict-markers (CST formats only)
  --key COL            Primary key field for keyed array merging
  -i/--in-place        Atomically write merged output back to OURS (refuses compressed files)
  -o/--output FILE     Write merged output to FILE (atomic on overwrite)
"
        }
        Some(HelpTopic::Inspect) => {
            "\
stury inspect - zero-scan O(1) metadata & schema inspection

USAGE:
  stury inspect [OPTIONS] [FILE...]

  Reads footers/headers only for Parquet, Arrow IPC, STY, .dbsty/ dirs, XLSX/ODS, CSV/TSV,
  and sniffed files.

OPTIONS:
  --from FORMAT        Force input format
  --to FORMAT          Output format: json (default), yaml, toml, csv, table
  --table              Shorthand for --to table
  --header/--no-header, --delimiter, --quote, --all-strings, --comment (CSV/TSV)
  --max-memory BYTES   Memory budget for footer/header reads
  -c/--compact-output, -C/--color-output, -M/--monochrome-output
"
        }
        Some(HelpTopic::Config) => {
            "\
stury config - inspect, validate, or emit JSON Schema for stury.toml

USAGE:
  stury config [show] [--to json] [--config FILE]
  stury config validate [--config FILE]
  stury config schema

OPTIONS:
  --config FILE        Load an explicit stury.toml file
  --no-config          Ignore discovered stury.toml files
  --check              Alias for 'stury config validate'
  --to json            Emit effective config as JSON
  -o/--output FILE     Write output to FILE instead of stdout
"
        }
        Some(HelpTopic::Db) => {
            "\
stury db - embedded ACID/MVCC .dbsty/ directory database management

USAGE:
  stury db init <DB_DIR>
  stury db import <DB_DIR> <TABLE> <FILE> [--key COL[,COL...]] [--from FORMAT]
  stury db export <DB_DIR> <TABLE> [-o FILE] [--to FORMAT]
  stury db compact <DB_DIR> [--budget-bytes N]
  stury db verify <DB_DIR>
  stury db status <DB_DIR>
  stury db index create <DB_DIR> <TABLE> <NAME> --cols COL[,COL...] [--unique | --secondary | --search] [--weights W[,W...]]
  stury db index list <DB_DIR> [TABLE]
  stury db index drop <DB_DIR> <NAME>

OPTIONS:
  --key COLS           Primary key column(s) for new tables on import (default: first column)
  --cols COLS          Indexed column(s) for 'db index create' (comma-separated)
  --unique             Create a unique secondary index (default for 'db index create')
  --secondary          Create a non-unique secondary index
  --search             Create a full-text / trigram search index
  --weights W[,W...]   Per-column BM25F weights for 'db index create --search'
  --from FORMAT        Force input format on import (csv, parquet, arrow, ndjson, json, xlsx, sty, ...)
  --header/--no-header, --delimiter, --quote, --all-strings, --comment, --ragged
                       CSV/TSV read options on import
  --sheet NAME|IDX, --eval-formulas
                       XLSX/ODS read options on import
  --threads N          Worker threads for import/export
  -e/--exit-status     Exit 4 if export emitted no rows
  --to FORMAT          Output format on export/status/verify (json, ndjson, csv, parquet, arrow, sty, xlsx, yaml, toml, table)
  -o/--output FILE     Write output to FILE instead of stdout
  --budget-bytes N     Incremental maintenance byte budget for 'db compact' (default: full compaction)
  --table              Shorthand for --to table
"
        }
        Some(HelpTopic::Schema) => {
            "\
stury schema - schema inference, impact analysis, migration planning, and codegen

USAGE:
  stury schema infer [INPUT...] [--dialect json-schema|sql-ddl] [--two-pass] [--table NAME] [--name NAME] [--out PATH]
  stury schema impact <OLD> <NEW> [--mode backward|forward|full] [--format text|json] [--out PATH]
  stury schema migrate <OLD> <NEW> [--table NAME] [--format text|json] [--out PATH]
  stury schema codegen <SCHEMA> --target rust|ts|typescript|python|sql|json-schema [--name NAME] [--table NAME] [--serde|--no-serde] [--python-style dataclass|typeddict] [--out PATH]

OPTIONS:
  --dialect NAME      Output schema dialect for 'infer': json-schema (default), sql-ddl
  --two-pass          Re-validate inputs and widen constraints in 'infer'
  --mode MODE         Compatibility direction for 'impact': backward (default), forward, full
  --format text|json  Output format for 'impact' and 'migrate' (default: text; overrides --to json)
  --target TARGET     Codegen target: rust, ts|typescript, python, sql, json-schema
  --name NAME         Root type/schema name ('infer', 'codegen')
  --table NAME        SQL table name ('infer', 'migrate', 'codegen')
  --serde/--no-serde  Enable/disable Rust serde derives in 'codegen' (default: off)
  --python-style MODE dataclass (default) or typeddict ('codegen --target python')
  -o/--output/--out   Write output to PATH instead of stdout
  --max-depth N, --max-nodes N, --max-steps N, --max-memory BYTES, --threads N

EXIT CODES:
  0  Success / compatible ('migrate' always exits 0 on valid schemas)
  1  Breaking or review-required evolution ('impact')
  2  CLI usage, invalid option, schema parse, or I/O open error
  5  Runtime, input parse, or resource-limit error
"
        }
        Some(HelpTopic::Repl) => HELP_REPL,
        Some(HelpTopic::Follow) => HELP_FOLLOW,
        Some(HelpTopic::Serve) => HELP_SERVE,
        Some(HelpTopic::Mcp) => HELP_MCP,
        Some(HelpTopic::Completions) => HELP_COMPLETIONS,
        Some(HelpTopic::Formats) => HELP_FORMATS,
        Some(HelpTopic::Languages) => HELP_LANGUAGES,
        Some(HelpTopic::ExitCodes) => HELP_EXIT_CODES,
        Some(HelpTopic::All) => HELP_ALL_TEXT,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SchemaSubcmd {
    Infer,
    Impact,
    Migrate,
    Codegen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DbIndexSubcmd {
    Create,
    List,
    Drop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DbIndexKindArg {
    Unique,
    Secondary,
    Search,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DbSubcmd {
    Init,
    Import,
    Export,
    Compact,
    Verify,
    Status,
    Index(Option<DbIndexSubcmd>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum ConfigSubcmd {
    #[default]
    Show,
    Validate,
    Schema,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReportFormat {
    Lines,
    Json,
    Sarif,
    Github,
    Gitlab,
    Junit,
}

impl ReportFormat {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "lines" | "text" => Some(Self::Lines),
            "json" => Some(Self::Json),
            "sarif" => Some(Self::Sarif),
            "github" | "github-actions" => Some(Self::Github),
            "gitlab" => Some(Self::Gitlab),
            "junit" | "junit-xml" => Some(Self::Junit),
            _ => None,
        }
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Lines => "lines",
            Self::Json => "json",
            Self::Sarif => "sarif",
            Self::Github => "github",
            Self::Gitlab => "gitlab",
            Self::Junit => "junit",
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CliFlagsSet {
    pub(crate) from: bool,
    pub(crate) schema: bool,
    pub(crate) color: bool,
    pub(crate) layout: bool,
    pub(crate) sort_keys: bool,
    pub(crate) ascii: bool,
    pub(crate) facts_policy: bool,
    pub(crate) sq_shadowing: bool,
    pub(crate) threads: bool,
    pub(crate) max_depth: bool,
    pub(crate) max_memory: bool,
    pub(crate) max_steps: bool,
    pub(crate) max_nodes: bool,
    pub(crate) delimiter: bool,
    pub(crate) comment: bool,
    pub(crate) quote: bool,
    pub(crate) header: bool,
    pub(crate) ragged: bool,
    pub(crate) all_strings: bool,
    pub(crate) sheet: bool,
    pub(crate) eval_formulas: bool,
    pub(crate) expand_env: bool,
    pub(crate) no_ignore: bool,
    pub(crate) hidden: bool,
    pub(crate) report: bool,
    pub(crate) baseline: bool,
    pub(crate) max_errors: bool,
    pub(crate) quarantine: bool,
    pub(crate) skip_bad: bool,
    pub(crate) max_bad_rows: bool,
    pub(crate) max_bad_ratio: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum Subcommand {
    #[default]
    Query,
    Validate,
    Edit,
    Patch,
    Fmt,
    Diff,
    Merge,
    Inspect,
    Config(ConfigSubcmd),
    Db(Option<DbSubcmd>),
    Schema(Option<SchemaSubcmd>),
    Repl,
    Serve,
    Mcp,
    Completions(Option<Shell>),
    Help(Option<HelpTopic>),
}

impl Subcommand {
    const fn help_topic(self) -> Option<HelpTopic> {
        match self {
            Self::Validate => Some(HelpTopic::Validate),
            Self::Edit => Some(HelpTopic::Edit),
            Self::Patch => Some(HelpTopic::Patch),
            Self::Fmt => Some(HelpTopic::Fmt),
            Self::Diff => Some(HelpTopic::Diff),
            Self::Merge => Some(HelpTopic::Merge),
            Self::Inspect => Some(HelpTopic::Inspect),
            Self::Config(_) => Some(HelpTopic::Config),
            Self::Db(_) => Some(HelpTopic::Db),
            Self::Schema(_) => Some(HelpTopic::Schema),
            Self::Repl => Some(HelpTopic::Repl),
            Self::Serve => Some(HelpTopic::Serve),
            Self::Mcp => Some(HelpTopic::Mcp),
            Self::Completions(_) => Some(HelpTopic::Completions),
            Self::Query | Self::Help(_) => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum CliFactsPolicy {
    #[default]
    Preserve,
    Drop,
    Strict,
    Warn,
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
    Table,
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
    pub(crate) toml_spec: Option<u8>,
    pub(crate) to: Option<OutputFormat>,
    pub(crate) arrow_stream: bool,
    pub(crate) output_file: Option<String>,
    pub(crate) force: bool,
    pub(crate) facts_policy: CliFactsPolicy,
    pub(crate) binary_format: BinaryFormat,
    pub(crate) show_tags: bool,
    pub(crate) sheet: Option<String>,
    pub(crate) eval_formulas: bool,
    pub(crate) expand_env: bool,
    pub(crate) emit_patch: bool,
    pub(crate) stat: bool,
    pub(crate) no_moves: bool,
    pub(crate) keys: Vec<String>,
    pub(crate) merge_strategy: MergeStrategyArg,
    pub(crate) diff_preview: bool,
    pub(crate) create: bool,
    pub(crate) verify: bool,
    pub(crate) edit_anchors: bool,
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
    pub(crate) with_filename: bool,
    pub(crate) null_missing_columns: bool,
    pub(crate) explain: bool,
    pub(crate) explain_analyze: bool,
    pub(crate) in_place: bool,
    pub(crate) check: bool,
    pub(crate) delimiter: Option<u8>,
    pub(crate) header: Option<bool>,
    pub(crate) no_header: bool,
    pub(crate) quote: Option<u8>,
    pub(crate) all_strings: bool,
    pub(crate) comment: Option<u8>,
    pub(crate) ragged: bool,
    pub(crate) threads: Option<usize>,
    pub(crate) max_depth: Option<usize>,
    pub(crate) max_memory: Option<usize>,
    pub(crate) max_steps: Option<u64>,
    pub(crate) max_nodes: Option<usize>,
    pub(crate) budget_bytes: Option<usize>,
    pub(crate) index_cols: Vec<String>,
    pub(crate) index_kind: Option<DbIndexKindArg>,
    pub(crate) index_weights: Vec<f64>,
    pub(crate) schema_path: Option<String>,
    pub(crate) schema_dialect: Option<String>,
    pub(crate) schema_two_pass: bool,
    pub(crate) schema_mode: Option<String>,
    pub(crate) schema_json: Option<bool>,
    pub(crate) schema_table: Option<String>,
    pub(crate) schema_target: Option<String>,
    pub(crate) schema_name: Option<String>,
    pub(crate) schema_serde: Option<bool>,
    pub(crate) schema_python_style: Option<stury::ops::schema::PythonStyle>,
    pub(crate) globs: Vec<String>,
    pub(crate) no_ignore: bool,
    pub(crate) hidden: bool,
    pub(crate) recursive: bool,
    pub(crate) files_from: Option<String>,
    pub(crate) walked: bool,
    pub(crate) config_file: Option<String>,
    pub(crate) no_config: bool,
    pub(crate) explain_config: bool,
    pub(crate) report: Option<ReportFormat>,
    pub(crate) baseline: Option<String>,
    pub(crate) update_baseline: Option<String>,
    pub(crate) baseline_root: Option<String>,
    pub(crate) no_baseline: bool,
    pub(crate) max_errors: Option<usize>,
    pub(crate) quarantine: Option<String>,
    pub(crate) skip_bad: bool,
    pub(crate) max_bad_rows: Option<u64>,
    pub(crate) max_bad_ratio: Option<f64>,
    pub(crate) xinclude: bool,
    pub(crate) xinclude_base: Option<String>,
    pub(crate) repl: bool,
    pub(crate) follow: bool,
    pub(crate) follow_poll_ms: Option<u64>,
    pub(crate) from_start: bool,
    pub(crate) follow_max_events: Option<u64>,
    pub(crate) serve_stdio: bool,
    pub(crate) serve_socket: Option<String>,
    pub(crate) serve_max_cache: Option<usize>,
    pub(crate) serve_max_request_bytes: Option<usize>,
    pub(crate) mcp: bool,
    pub(crate) cli_set: CliFlagsSet,
}

pub(crate) const KNOWN_FLAGS: &[&str] = &[
    "help",
    "version",
    "sq",
    "jq",
    "sql",
    "jsonpath",
    "xpath",
    "css",
    "peg",
    "sq-shadowing-keywords",
    "xpath-ns",
    "compact-output",
    "raw-output",
    "join-output",
    "raw-output0",
    "sort-keys",
    "ascii-output",
    "color-output",
    "monochrome-output",
    "color",
    "tab",
    "indent",
    "unbuffered",
    "null-input",
    "raw-input",
    "slurp",
    "exit-status",
    "from-file",
    "library-path",
    "arg",
    "argjson",
    "rawfile",
    "slurpfile",
    "args",
    "jsonargs",
    "seq",
    "stream",
    "stream-errors",
    "from",
    "to",
    "table",
    "output",
    "force",
    "facts-policy",
    "binary-format",
    "show-tags",
    "sheet",
    "eval-formulas",
    "expand-env",
    "emit-patch",
    "stat",
    "no-moves",
    "key",
    "strategy",
    "diff",
    "create",
    "upsert",
    "verify",
    "edit-anchors",
    "with",
    "with-filename",
    "null-missing-columns",
    "explain",
    "explain-analyze",
    "in-place",
    "check",
    "delimiter",
    "header",
    "no-header",
    "quote",
    "all-strings",
    "comment",
    "ragged",
    "threads",
    "max-depth",
    "max-memory",
    "max-steps",
    "max-nodes",
    "budget-bytes",
    "cols",
    "unique",
    "secondary",
    "search",
    "weights",
    "schema",
    "dialect",
    "two-pass",
    "out",
    "mode",
    "format",
    "target",
    "name",
    "serde",
    "no-serde",
    "python-style",
    "glob",
    "include",
    "exclude",
    "no-ignore",
    "hidden",
    "recursive",
    "files-from",
    "config",
    "no-config",
    "explain-config",
    "report",
    "ci-format",
    "baseline",
    "update-baseline",
    "write-baseline",
    "baseline-root",
    "no-baseline",
    "max-errors",
    "quarantine",
    "skip-bad",
    "max-bad-rows",
    "max-bad-ratio",
    "xinclude",
    "xinclude-base",
    "repl",
    "follow",
    "follow-poll-ms",
    "from-start",
    "follow-max-events",
    "stdio",
    "socket",
    "max-cache",
    "max-request-bytes",
    "mcp",
];

pub(crate) const KNOWN_FORMATS: &[&str] = &[
    "json",
    "jsonc",
    "json5",
    "ndjson",
    "jsonl",
    "json-seq",
    "csv",
    "tsv",
    "yaml",
    "yml",
    "toml",
    "toml:1.0",
    "toml:1.1",
    "hcl",
    "xml",
    "html",
    "ini",
    "dotenv",
    "properties",
    "lua",
    "cbor",
    "msgpack",
    "parquet",
    "arrow",
    "arrow:stream",
    "arrow:file",
    "sty",
    "xlsx",
    "ods",
    "raw",
    "table",
];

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

fn parse_single_ascii(raw: &str, flag: &str) -> Result<u8, CliError> {
    match raw {
        "\\t" | "tab" => Ok(b'\t'),
        _ if raw.len() == 1 => Ok(raw.as_bytes()[0]),
        _ => Err(uerr(format!(
            "{flag}: expected single ASCII byte, got '{raw}'"
        ))),
    }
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
    let Some(f) = FormatId::from_name(raw) else {
        let low = raw.to_ascii_lowercase();
        let hint = did_you_mean(&low, KNOWN_FORMATS.iter().copied())
            .map(|s| format!(" (did you mean '{s}'?)"))
            .unwrap_or_default();
        return Err(uerr(format!("unknown {flag} format '{raw}'{hint}")));
    };
    if !f.caps().flags.intersects(caps) {
        return Err(uerr(format!("format '{flag} {raw}' is not supported")));
    }
    Ok(f)
}

pub(crate) const HELP_TOPICS: &[&str] = &[
    "validate",
    "check",
    "edit",
    "patch",
    "fmt",
    "diff",
    "merge",
    "inspect",
    "config",
    "db",
    "schema",
    "repl",
    "follow",
    "serve",
    "mcp",
    "completions",
    "formats",
    "languages",
    "exit-codes",
    "all",
];

fn parse_help_topic(s: &str) -> Option<HelpTopic> {
    match s {
        "validate" | "check" => Some(HelpTopic::Validate),
        "edit" => Some(HelpTopic::Edit),
        "patch" => Some(HelpTopic::Patch),
        "fmt" => Some(HelpTopic::Fmt),
        "diff" => Some(HelpTopic::Diff),
        "merge" => Some(HelpTopic::Merge),
        "inspect" => Some(HelpTopic::Inspect),
        "config" => Some(HelpTopic::Config),
        "db" => Some(HelpTopic::Db),
        "schema" => Some(HelpTopic::Schema),
        "repl" => Some(HelpTopic::Repl),
        "follow" => Some(HelpTopic::Follow),
        "serve" => Some(HelpTopic::Serve),
        "mcp" => Some(HelpTopic::Mcp),
        "completions" | "completion" => Some(HelpTopic::Completions),
        "formats" | "format" => Some(HelpTopic::Formats),
        "languages" | "language" | "lang" => Some(HelpTopic::Languages),
        "exit-codes" | "exit_codes" | "exits" => Some(HelpTopic::ExitCodes),
        "all" => Some(HelpTopic::All),
        _ => None,
    }
}

pub(crate) const CONFIG_SUBCMDS: &[&str] = &["show", "validate", "schema"];

pub(crate) const SCHEMA_SUBCMDS: &[&str] = &["infer", "impact", "migrate", "codegen"];

pub(crate) const DB_SUBCMDS: &[&str] = &[
    "init", "import", "export", "compact", "verify", "status", "index",
];
const DB_INDEX_SUBCMDS: &[&str] = &["create", "list", "drop"];

fn parse_db_subcmd(s: &str) -> Option<DbSubcmd> {
    match s {
        "init" => Some(DbSubcmd::Init),
        "import" => Some(DbSubcmd::Import),
        "export" => Some(DbSubcmd::Export),
        "compact" => Some(DbSubcmd::Compact),
        "verify" => Some(DbSubcmd::Verify),
        "status" => Some(DbSubcmd::Status),
        "index" => Some(DbSubcmd::Index(None)),
        _ => None,
    }
}

fn parse_db_index_subcmd(s: &str) -> Option<DbIndexSubcmd> {
    match s {
        "create" => Some(DbIndexSubcmd::Create),
        "list" => Some(DbIndexSubcmd::List),
        "drop" => Some(DbIndexSubcmd::Drop),
        _ => None,
    }
}

pub(crate) fn parse_args_raw() -> Result<CliOptions, CliError> {
    parse_args_from_raw(lexopt::Parser::from_env())
}

#[cfg(test)]
pub(crate) fn parse_args_from(p: lexopt::Parser) -> Result<CliOptions, CliError> {
    let mut o = parse_args_from_raw(p)?;
    validate_option_matrix(&mut o)?;
    Ok(o)
}

fn parse_args_from_raw(mut p: lexopt::Parser) -> Result<CliOptions, CliError> {
    let mut o = CliOptions::default();
    let mut seen_pos = false;
    let mut config_sub_set = false;
    let mut amode = ArgsMode::None;
    let set_lang = |o: &mut CliOptions, l: QueryLang| -> Result<(), CliError> {
        if o.explicit_lang && o.lang != l {
            return Err(uerr(format!(
                "conflicting query language flags (--{} and --{})",
                o.lang.name(),
                l.name()
            )));
        }
        o.lang = l;
        o.explicit_lang = true;
        Ok(())
    };

    while let Some(arg) = p.next().map_err(uerr)? {
        match arg {
            Short('h') | Long("help") => {
                let topic = o.subcommand.help_topic().or(if o.repl {
                    Some(HelpTopic::Repl)
                } else if o.mcp {
                    Some(HelpTopic::Mcp)
                } else if o.follow {
                    Some(HelpTopic::Follow)
                } else {
                    None
                });
                o.subcommand = Subcommand::Help(topic);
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
                o.cli_set.sq_shadowing = true;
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
                o.cli_set.layout = true;
            }
            Short('r') if matches!(o.subcommand, Subcommand::Fmt | Subcommand::Edit) => {
                o.recursive = true;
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
            Short('S') | Long("sort-keys") => {
                o.sort_keys = true;
                o.cli_set.sort_keys = true;
            }
            Short('a') | Long("ascii-output") => {
                o.ascii_output = true;
                o.cli_set.ascii = true;
            }
            Short('C') | Long("color-output") => {
                o.color = ColorMode::Always;
                o.cli_set.color = true;
            }
            Short('M') | Long("monochrome-output") => {
                o.color = ColorMode::Never;
                o.cli_set.color = true;
            }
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
                o.cli_set.color = true;
            }
            Long("tab") => {
                o.tab = true;
                o.compact = false;
                o.explicit_indent = Some(-1);
                o.cli_set.layout = true;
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
                o.cli_set.layout = true;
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
                let low = raw.to_ascii_lowercase();
                if matches!(low.as_str(), "toml:1.0" | "toml1.0") {
                    o.toml_spec = Some(0);
                } else if matches!(low.as_str(), "toml:1.1" | "toml1.1") {
                    o.toml_spec = Some(1);
                }
                o.from = Some(parse_fmt(
                    &raw,
                    "--from",
                    CapFlags::READ_TREE | CapFlags::READ_TABLE,
                )?);
                o.cli_set.from = true;
            }
            Long("to") => {
                let raw = next_val(&mut p, "--to")?;
                let low = raw.to_ascii_lowercase();
                let next_to = if low == "raw" {
                    OutputFormat::Raw
                } else if low == "table" {
                    OutputFormat::Table
                } else {
                    if matches!(low.as_str(), "arrow:stream" | "arrows") {
                        o.arrow_stream = true;
                    } else if matches!(low.as_str(), "arrow:file" | "arrow") {
                        o.arrow_stream = false;
                    }
                    let f = parse_fmt(&raw, "--to", CapFlags::WRITE_TREE | CapFlags::WRITE_BATCH)?;
                    OutputFormat::Format(f)
                };
                if o.to == Some(OutputFormat::Table) && next_to != OutputFormat::Table {
                    return Err(uerr("--table cannot be combined with --to"));
                }
                o.to = Some(next_to);
            }
            Long("table") => {
                if matches!(o.subcommand, Subcommand::Schema(_)) {
                    o.schema_table = Some(next_val(&mut p, "--table")?);
                } else {
                    if o.to.is_some_and(|t| t != OutputFormat::Table) {
                        return Err(uerr("--table cannot be combined with --to"));
                    }
                    o.to = Some(OutputFormat::Table);
                }
            }
            Short('o') | Long("output") | Long("out") => {
                o.output_file = Some(next_val(&mut p, "-o/--output")?);
            }
            Long("schema") => {
                o.schema_path = Some(next_val(&mut p, "--schema")?);
                o.cli_set.schema = true;
            }
            Long("dialect") => o.schema_dialect = Some(next_val(&mut p, "--dialect")?),
            Long("two-pass") => o.schema_two_pass = true,
            Long("mode") => o.schema_mode = Some(next_val(&mut p, "--mode")?),
            Long("format") => {
                let v = next_val(&mut p, "--format")?;
                o.schema_json = Some(match v.to_ascii_lowercase().as_str() {
                    "text" => false,
                    "json" => true,
                    _ => return Err(uerr(format!("--format: expected text or json, got '{v}'"))),
                });
            }
            Long("target") => o.schema_target = Some(next_val(&mut p, "--target")?),
            Long("name") => o.schema_name = Some(next_val(&mut p, "--name")?),
            Long("serde") => o.schema_serde = Some(true),
            Long("no-serde") => o.schema_serde = Some(false),
            Long("python-style") => {
                let v = next_val(&mut p, "--python-style")?;
                o.schema_python_style = Some(match v.to_ascii_lowercase().as_str() {
                    "dataclass" => stury::ops::schema::PythonStyle::Dataclass,
                    "typeddict" | "typed-dict" | "typed_dict" => {
                        stury::ops::schema::PythonStyle::TypedDict
                    }
                    _ => return Err(uerr(format!("--python-style: invalid '{v}'"))),
                });
            }
            Long("force") => o.force = true,
            Long("facts-policy") => {
                let v = next_val(&mut p, "--facts-policy")?;
                o.facts_policy = match v.to_ascii_lowercase().as_str() {
                    "preserve" => CliFactsPolicy::Preserve,
                    "drop" => CliFactsPolicy::Drop,
                    "strict" => CliFactsPolicy::Strict,
                    "warn" => CliFactsPolicy::Warn,
                    _ => {
                        return Err(uerr(format!(
                            "--facts-policy: expected preserve, drop, strict, or warn, got '{v}'"
                        )));
                    }
                };
                o.cli_set.facts_policy = true;
            }
            Long("binary-format") => {
                let v = next_val(&mut p, "--binary-format")?;
                o.binary_format = match v.to_ascii_lowercase().as_str() {
                    "base64" => BinaryFormat::Base64,
                    "hex" => BinaryFormat::Hex,
                    _ => {
                        return Err(uerr(format!(
                            "--binary-format: expected base64 or hex, got '{v}'"
                        )));
                    }
                };
            }
            Long("show-tags") => o.show_tags = true,
            Long("sheet") => {
                o.sheet = Some(next_val(&mut p, "--sheet")?);
                o.cli_set.sheet = true;
            }
            Long("eval-formulas") => {
                o.eval_formulas = true;
                o.cli_set.eval_formulas = true;
            }
            Long("expand-env") => {
                o.expand_env = true;
                o.cli_set.expand_env = true;
            }
            Long("emit-patch") => o.emit_patch = true,
            Long("stat") => o.stat = true,
            Long("no-moves") => o.no_moves = true,
            Long("key") => {
                let raw = next_val(&mut p, "--key")?;
                let mut cols = Vec::new();
                for part in raw.split(',') {
                    let trimmed = part.trim();
                    if trimmed.is_empty() {
                        return Err(uerr(format!(
                            "--key expects non-empty column name(s), got '{raw}'"
                        )));
                    }
                    cols.push(trimmed.to_owned());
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
            Long("diff") => o.diff_preview = true,
            Long("create") | Long("upsert") => o.create = true,
            Long("verify") => o.verify = true,
            Long("edit-anchors") => o.edit_anchors = true,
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
            Long("with-filename") => o.with_filename = true,
            Long("null-missing-columns") => o.null_missing_columns = true,
            Long("explain") => o.explain = true,
            Long("explain-analyze") => o.explain_analyze = true,
            Short('i') | Long("in-place") => o.in_place = true,
            Long("check") => o.check = true,
            Long("delimiter") => {
                o.delimiter = Some(parse_single_ascii(
                    &next_val(&mut p, "--delimiter")?,
                    "--delimiter",
                )?);
                o.cli_set.delimiter = true;
            }
            Long("header") => {
                o.header = Some(true);
                o.no_header = false;
                o.cli_set.header = true;
            }
            Long("no-header") => {
                o.header = Some(false);
                o.no_header = true;
                o.cli_set.header = true;
            }
            Long("quote") => {
                o.quote = Some(parse_single_ascii(
                    &next_val(&mut p, "--quote")?,
                    "--quote",
                )?);
                o.cli_set.quote = true;
            }
            Long("all-strings") => {
                o.all_strings = true;
                o.cli_set.all_strings = true;
            }
            Long("comment") => {
                o.comment = Some(parse_single_ascii(
                    &next_val(&mut p, "--comment")?,
                    "--comment",
                )?);
                o.cli_set.comment = true;
            }
            Long("ragged") => {
                o.ragged = true;
                o.cli_set.ragged = true;
            }
            Long("threads") => {
                o.threads = Some(parse_pos(&mut p, "--threads")?);
                o.cli_set.threads = true;
            }
            Long("max-depth") => {
                o.max_depth = Some(parse_pos(&mut p, "--max-depth")?);
                o.cli_set.max_depth = true;
            }
            Long("max-memory") => {
                o.max_memory = Some(parse_pos(&mut p, "--max-memory")?);
                o.cli_set.max_memory = true;
            }
            Long("max-steps") => {
                o.max_steps = Some(parse_pos(&mut p, "--max-steps")?);
                o.cli_set.max_steps = true;
            }
            Long("max-nodes") => {
                o.max_nodes = Some(parse_pos(&mut p, "--max-nodes")?);
                o.cli_set.max_nodes = true;
            }
            Short('g') | Long("glob") => {
                let pat = next_val(&mut p, "--glob")?;
                if pat.is_empty() {
                    return Err(uerr("--glob takes a non-empty pattern"));
                }
                o.globs.push(pat);
            }
            Long("include") => {
                let pat = next_val(&mut p, "--include")?;
                if pat.is_empty() {
                    return Err(uerr("--include takes a non-empty pattern"));
                }
                o.globs.push(pat);
            }
            Long("exclude") => {
                let pat = next_val(&mut p, "--exclude")?;
                if pat.is_empty() {
                    return Err(uerr("--exclude takes a non-empty pattern"));
                }
                let neg = if pat.starts_with('!') {
                    pat
                } else {
                    format!("!{pat}")
                };
                o.globs.push(neg);
            }
            Long("no-ignore") => {
                o.no_ignore = true;
                o.cli_set.no_ignore = true;
            }
            Long("hidden") => {
                o.hidden = true;
                o.cli_set.hidden = true;
            }
            Long("recursive") => o.recursive = true,
            Long("files-from") => o.files_from = Some(next_val(&mut p, "--files-from")?),
            Long("config") => o.config_file = Some(next_val(&mut p, "--config")?),
            Long("no-config") => o.no_config = true,
            Long("explain-config") => o.explain_config = true,
            Long(f @ ("report" | "ci-format")) => {
                let flag = if f == "report" {
                    "--report"
                } else {
                    "--ci-format"
                };
                let raw = next_val(&mut p, flag)?;
                let rf = ReportFormat::parse(&raw).ok_or_else(|| {
                    uerr(format!(
                        "invalid {flag} '{raw}' (expected lines, json, sarif, github, gitlab, or junit)"
                    ))
                })?;
                o.report = Some(rf);
                o.cli_set.report = true;
            }
            Long("baseline") => {
                o.baseline = Some(next_val(&mut p, "--baseline")?);
                o.cli_set.baseline = true;
            }
            Long(f @ ("update-baseline" | "write-baseline")) => {
                let flag = if f == "update-baseline" {
                    "--update-baseline"
                } else {
                    "--write-baseline"
                };
                o.update_baseline = Some(next_val(&mut p, flag)?);
            }
            Long("baseline-root") => {
                o.baseline_root = Some(next_val(&mut p, "--baseline-root")?);
            }
            Long("no-baseline") => o.no_baseline = true,
            Long("max-errors") => {
                o.max_errors = Some(parse_pos(&mut p, "--max-errors")?);
                o.cli_set.max_errors = true;
            }
            Long("quarantine") => {
                o.quarantine = Some(next_val(&mut p, "--quarantine")?);
                o.skip_bad = true;
                o.cli_set.quarantine = true;
                o.cli_set.skip_bad = true;
            }
            Long("skip-bad") => {
                o.skip_bad = true;
                o.cli_set.skip_bad = true;
            }
            Long("max-bad-rows") => {
                let raw = next_val(&mut p, "--max-bad-rows")?;
                let n: u64 = raw.parse().map_err(|_| {
                    uerr(format!(
                        "--max-bad-rows: expected non-negative integer, got '{raw}'"
                    ))
                })?;
                o.max_bad_rows = Some(n);
                o.cli_set.max_bad_rows = true;
            }
            Long("max-bad-ratio") => {
                let raw = next_val(&mut p, "--max-bad-ratio")?;
                let r: f64 = raw.parse().map_err(|_| {
                    uerr(format!(
                        "--max-bad-ratio: expected number in 0.0..=1.0, got '{raw}'"
                    ))
                })?;
                if !r.is_finite() || !(0.0..=1.0).contains(&r) {
                    return Err(uerr(format!(
                        "--max-bad-ratio: must be in 0.0..=1.0, got '{raw}'"
                    )));
                }
                o.max_bad_ratio = Some(r);
                o.cli_set.max_bad_ratio = true;
            }
            Long("xinclude") => o.xinclude = true,
            Long("xinclude-base") => {
                o.xinclude_base = Some(next_val(&mut p, "--xinclude-base")?);
            }
            Long("repl") => o.repl = true,
            Short('F') | Long("follow") => o.follow = true,
            Long("follow-poll-ms") => {
                o.follow_poll_ms = Some(parse_pos(&mut p, "--follow-poll-ms")?);
            }
            Long("from-start") => o.from_start = true,
            Long("follow-max-events") => {
                o.follow_max_events = Some(parse_pos(&mut p, "--follow-max-events")?);
            }
            Long("stdio") => o.serve_stdio = true,
            Long("socket") => o.serve_socket = Some(next_val(&mut p, "--socket")?),
            Long("max-cache") => {
                let raw = next_val(&mut p, "--max-cache")?;
                let n: usize = raw.parse().map_err(|_| {
                    uerr(format!(
                        "--max-cache: expected non-negative integer, got '{raw}'"
                    ))
                })?;
                o.serve_max_cache = Some(n);
            }
            Long("max-request-bytes") => {
                o.serve_max_request_bytes = Some(parse_pos(&mut p, "--max-request-bytes")?);
            }
            Long("mcp") => o.mcp = true,
            Long("budget-bytes") => o.budget_bytes = Some(parse_pos(&mut p, "--budget-bytes")?),
            Long("cols") => {
                let raw = next_val(&mut p, "--cols")?;
                for part in raw.split(',') {
                    let trimmed = part.trim();
                    if trimmed.is_empty() {
                        return Err(uerr(format!(
                            "--cols expects non-empty column name(s), got '{raw}'"
                        )));
                    }
                    o.index_cols.push(trimmed.to_owned());
                }
            }
            Long(k @ ("unique" | "secondary" | "search")) => {
                let next = match k {
                    "unique" => DbIndexKindArg::Unique,
                    "secondary" => DbIndexKindArg::Secondary,
                    _ => DbIndexKindArg::Search,
                };
                if o.index_kind.is_some_and(|prev| prev != next) {
                    return Err(uerr(
                        "conflicting index kind flags (--unique, --secondary, --search)",
                    ));
                }
                o.index_kind = Some(next);
            }
            Long("weights") => {
                let raw = next_val(&mut p, "--weights")?;
                for part in raw.split(',') {
                    let trimmed = part.trim();
                    let w: f64 = trimmed.parse().map_err(|_| {
                        uerr(format!(
                            "--weights expects positive finite numbers, got '{trimmed}'"
                        ))
                    })?;
                    if !w.is_finite() || w <= 0.0 || w > 4095.0 {
                        return Err(uerr(format!(
                            "--weights value must be in (0, 4095], got '{trimmed}'"
                        )));
                    }
                    o.index_weights.push(w);
                }
            }
            Long(l @ ("argfile" | "run-tests" | "debug-dump-disasm" | "debug-trace")) => {
                return Err(uerr(format!("unsupported legacy flag '--{l}'")));
            }
            Long(unknown) => {
                let hint = did_you_mean(unknown, KNOWN_FLAGS.iter().copied())
                    .map(|s| format!(" (did you mean '--{s}'?)"))
                    .unwrap_or_default();
                return Err(uerr(format!("invalid option '--{unknown}'{hint}")));
            }
            Value(val) => {
                let s = os_str(val, "argument")?;
                if !seen_pos
                    && o.filter_file.is_none()
                    && !o.explicit_lang
                    && o.filter.is_none()
                    && amode == ArgsMode::None
                {
                    if s == "help" {
                        let topic = match p.next().map_err(uerr)? {
                            Some(Value(v)) => {
                                let t = os_str(v, "help")?;
                                let Some(topic) = parse_help_topic(&t) else {
                                    let hint = did_you_mean(&t, HELP_TOPICS.iter().copied())
                                        .map(|c| format!(" (did you mean '{c}'?)"))
                                        .unwrap_or_default();
                                    return Err(uerr(format!("unknown help topic '{t}'{hint}")));
                                };
                                Some(topic)
                            }
                            _ => None,
                        };
                        o.subcommand = Subcommand::Help(topic);
                        return Ok(o);
                    }
                    let sub = match s.as_str() {
                        "validate" | "check" => Some(Subcommand::Validate),
                        "edit" => Some(Subcommand::Edit),
                        "patch" => Some(Subcommand::Patch),
                        "fmt" => Some(Subcommand::Fmt),
                        "diff" => Some(Subcommand::Diff),
                        "merge" => Some(Subcommand::Merge),
                        "inspect" => Some(Subcommand::Inspect),
                        "config" => Some(Subcommand::Config(ConfigSubcmd::Show)),
                        "db" => Some(Subcommand::Db(None)),
                        "schema" => Some(Subcommand::Schema(None)),
                        "repl" => Some(Subcommand::Repl),
                        "serve" => Some(Subcommand::Serve),
                        "mcp" => Some(Subcommand::Mcp),
                        "completions" => Some(Subcommand::Completions(None)),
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
                    Subcommand::Completions(None) => {
                        o.subcommand = Subcommand::Completions(Some(validate_shell_or_err(&s)?));
                    }
                    Subcommand::Completions(Some(_)) => {
                        return Err(uerr(format!(
                            "completions takes a single shell argument, unexpected '{s}'"
                        )));
                    }
                    Subcommand::Serve | Subcommand::Mcp => {
                        return Err(uerr(format!("unexpected positional argument '{s}'")));
                    }
                    Subcommand::Repl => {
                        o.files.push(s);
                    }
                    Subcommand::Db(None) => {
                        let Some(db_sub) = parse_db_subcmd(&s) else {
                            let hint = did_you_mean(&s, DB_SUBCMDS.iter().copied())
                                .map(|cand| format!(" (did you mean '{cand}'?)"))
                                .unwrap_or_default();
                            return Err(uerr(format!("unknown db subcommand '{s}'{hint}")));
                        };
                        o.subcommand = Subcommand::Db(Some(db_sub));
                    }
                    Subcommand::Db(Some(DbSubcmd::Index(None))) => {
                        let Some(idx_sub) = parse_db_index_subcmd(&s) else {
                            let hint = did_you_mean(&s, DB_INDEX_SUBCMDS.iter().copied())
                                .map(|cand| format!(" (did you mean '{cand}'?)"))
                                .unwrap_or_default();
                            return Err(uerr(format!("unknown db index subcommand '{s}'{hint}")));
                        };
                        o.subcommand = Subcommand::Db(Some(DbSubcmd::Index(Some(idx_sub))));
                    }
                    Subcommand::Schema(None) => {
                        let sc = match s.as_str() {
                            "infer" => SchemaSubcmd::Infer,
                            "impact" => SchemaSubcmd::Impact,
                            "migrate" => SchemaSubcmd::Migrate,
                            "codegen" => SchemaSubcmd::Codegen,
                            _ => {
                                let hint = did_you_mean(&s, SCHEMA_SUBCMDS.iter().copied())
                                    .map(|c| format!(" (did you mean '{c}'?)"))
                                    .unwrap_or_default();
                                return Err(uerr(format!("unknown schema subcommand '{s}'{hint}")));
                            }
                        };
                        o.subcommand = Subcommand::Schema(Some(sc));
                    }
                    Subcommand::Config(_) => {
                        if !config_sub_set {
                            let next = match s.as_str() {
                                "show" => ConfigSubcmd::Show,
                                "validate" | "check" => ConfigSubcmd::Validate,
                                "schema" => ConfigSubcmd::Schema,
                                _ => {
                                    let hint = did_you_mean(&s, CONFIG_SUBCMDS.iter().copied())
                                        .map(|c| format!(" (did you mean '{c}'?)"))
                                        .unwrap_or_default();
                                    return Err(uerr(format!(
                                        "unknown config subcommand '{s}'{hint}"
                                    )));
                                }
                            };
                            o.subcommand = Subcommand::Config(next);
                            config_sub_set = true;
                        } else {
                            return Err(uerr(format!(
                                "config takes no positional arguments, got '{s}'"
                            )));
                        }
                    }
                    Subcommand::Db(Some(_))
                    | Subcommand::Schema(Some(_))
                    | Subcommand::Validate
                    | Subcommand::Fmt
                    | Subcommand::Diff
                    | Subcommand::Merge
                    | Subcommand::Inspect => {
                        o.files.push(s);
                    }
                    Subcommand::Query | Subcommand::Edit | Subcommand::Patch => {
                        if o.subcommand == Subcommand::Query && o.repl {
                            o.files.push(s);
                        } else if o.filter.is_none() && o.filter_file.is_none() {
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
                    Subcommand::Help(_) => {}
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
            "jsonpath" | "jp" => o.lang = QueryLang::JsonPath,
            "xpath" | "xp" => o.lang = QueryLang::XPath,
            "css" => o.lang = QueryLang::Css,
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
    if o.no_config && o.config_file.is_some() {
        return Err(uerr("--no-config and --config cannot be combined"));
    }
    Ok(o)
}

pub(crate) fn validate_option_matrix(o: &mut CliOptions) -> Result<(), CliError> {
    if o.repl {
        if o.subcommand == Subcommand::Query {
            o.subcommand = Subcommand::Repl;
        } else if o.subcommand != Subcommand::Repl {
            return Err(uerr("--repl cannot be combined with another subcommand"));
        }
    }
    if o.mcp {
        if o.subcommand == Subcommand::Query {
            o.subcommand = Subcommand::Mcp;
        } else if o.subcommand != Subcommand::Mcp {
            return Err(uerr("--mcp cannot be combined with another subcommand"));
        }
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
    if o.in_place && o.diff_preview {
        return Err(uerr("--in-place and --diff cannot be combined"));
    }
    if o.check && o.diff_preview {
        return Err(uerr("--check and --diff cannot be combined"));
    }
    match o.subcommand {
        Subcommand::Validate => {
            if o.in_place {
                return Err(uerr("--in-place is not supported with 'validate'/'check'"));
            }
            if o.check {
                return Err(uerr("--check is not supported with 'validate'/'check'"));
            }
            if o.output_file.is_some() && o.schema_path.is_none() && o.report.is_none() {
                return Err(uerr("--output is not supported with 'validate'/'check'"));
            }
            let sq_check = (o.filter_file.is_some() || o.explicit_lang) && o.lang == QueryLang::Sq;
            if sq_check && o.schema_path.is_some() {
                return Err(uerr("--schema cannot be combined with 'check --sq'"));
            }
            if o.null_input && o.schema_path.is_some() {
                return Err(uerr(
                    "-n/--null-input is not supported with 'check --schema'",
                ));
            }
            if o.cli_set.max_steps && !sq_check && o.schema_path.is_none() {
                return Err(uerr("--max-steps is only supported with 'check --sq'"));
            }
        }
        Subcommand::Diff => {
            if o.in_place {
                return Err(uerr("--in-place is not supported with 'diff'"));
            }
            if o.check {
                return Err(uerr("--check is not supported with 'diff'"));
            }
        }
        Subcommand::Merge => {
            if o.check {
                return Err(uerr("--check is not supported with 'merge'"));
            }
            if o.diff_preview {
                return Err(uerr("--diff is not supported with 'merge'"));
            }
            if o.keys.len() > 1 {
                return Err(uerr(
                    "composite --key with multiple columns is not supported with 'merge'",
                ));
            }
        }
        Subcommand::Fmt => {
            if o.files.len() > 1
                && let Some(OutputFormat::Format(
                    f @ (FormatId::Parquet
                    | FormatId::ArrowIpc
                    | FormatId::Xlsx
                    | FormatId::Ods
                    | FormatId::Sty),
                )) = o.to
            {
                return Err(uerr(format!(
                    "fmt --to {} does not support multiple input files (use --sql 'SELECT * FROM _' to union files)",
                    f.name()
                )));
            }
        }
        Subcommand::Inspect => {
            if o.sheet.is_some() {
                return Err(uerr("--sheet is not supported with 'inspect'"));
            }
            if o.explain || o.explain_analyze {
                return Err(uerr("--explain is not supported with 'inspect'"));
            }
        }
        Subcommand::Db(None) => {
            return Err(uerr(
                "db requires a subcommand (init, import, export, compact, verify, status, index)",
            ));
        }
        Subcommand::Db(Some(DbSubcmd::Index(None))) => {
            return Err(uerr("db index requires a subcommand (create, list, drop)"));
        }
        Subcommand::Db(Some(_)) => {
            if o.in_place {
                return Err(uerr("--in-place is not supported with 'db'"));
            }
            if o.check {
                return Err(uerr("--check is not supported with 'db'"));
            }
            if o.diff_preview {
                return Err(uerr("--diff is not supported with 'db'"));
            }
        }
        Subcommand::Schema(None) => {
            return Err(uerr("schema requires: infer, impact, migrate, or codegen"));
        }
        Subcommand::Schema(Some(sub)) => {
            if o.in_place || o.check || o.diff_preview {
                return Err(uerr(
                    "--in-place/--check/--diff not supported with 'schema'",
                ));
            }
            let (name, disallowed): (&str, &[(bool, &str)]) = match sub {
                SchemaSubcmd::Infer => (
                    "infer",
                    &[
                        (o.schema_mode.is_some(), "--mode"),
                        (o.schema_target.is_some(), "--target"),
                        (o.schema_serde.is_some(), "--serde/--no-serde"),
                        (o.schema_python_style.is_some(), "--python-style"),
                        (o.schema_json.is_some(), "--format"),
                    ],
                ),
                SchemaSubcmd::Impact => (
                    "impact",
                    &[
                        (o.schema_dialect.is_some(), "--dialect"),
                        (o.schema_two_pass, "--two-pass"),
                        (o.schema_table.is_some(), "--table"),
                        (o.schema_target.is_some(), "--target"),
                        (o.schema_name.is_some(), "--name"),
                        (o.schema_serde.is_some(), "--serde/--no-serde"),
                        (o.schema_python_style.is_some(), "--python-style"),
                    ],
                ),
                SchemaSubcmd::Migrate => (
                    "migrate",
                    &[
                        (o.schema_dialect.is_some(), "--dialect"),
                        (o.schema_two_pass, "--two-pass"),
                        (o.schema_mode.is_some(), "--mode"),
                        (o.schema_target.is_some(), "--target"),
                        (o.schema_name.is_some(), "--name"),
                        (o.schema_serde.is_some(), "--serde/--no-serde"),
                        (o.schema_python_style.is_some(), "--python-style"),
                    ],
                ),
                SchemaSubcmd::Codegen => (
                    "codegen",
                    &[
                        (o.schema_dialect.is_some(), "--dialect"),
                        (o.schema_two_pass, "--two-pass"),
                        (o.schema_mode.is_some(), "--mode"),
                        (o.schema_json.is_some(), "--format"),
                    ],
                ),
            };
            if let Some(&(_, flag)) = disallowed.iter().find(|&&(set, _)| set) {
                return Err(uerr(format!(
                    "{flag} is not supported with 'schema {name}'"
                )));
            }
        }
        Subcommand::Completions(None) => {
            return Err(uerr(
                "completions requires a shell argument (bash, zsh, fish, powershell, elvish)",
            ));
        }
        Subcommand::Serve => {
            if o.in_place || o.check || o.diff_preview {
                return Err(uerr("--in-place/--check/--diff not supported with 'serve'"));
            }
            if o.serve_stdio && o.serve_socket.is_some() {
                return Err(uerr("--stdio and --socket cannot be combined"));
            }
            if !o.serve_stdio && o.serve_socket.is_none() {
                return Err(uerr("serve requires either --stdio or --socket PATH"));
            }
        }
        Subcommand::Mcp => {
            if o.in_place || o.check || o.diff_preview || o.follow || o.repl {
                return Err(uerr(
                    "--in-place/--check/--diff/--follow/--repl not supported with 'mcp'",
                ));
            }
            if o.serve_socket.is_some() {
                return Err(uerr(
                    "--socket is not supported with 'mcp' (MCP uses stdio)",
                ));
            }
        }
        Subcommand::Repl => {
            if o.in_place || o.check || o.diff_preview || o.follow || o.mcp {
                return Err(uerr(
                    "--in-place/--check/--diff/--follow/--mcp not supported with 'repl'",
                ));
            }
            if o.files.len() > 1 {
                return Err(uerr(
                    "repl accepts at most one initial FILE (use :load inside REPL to switch files)",
                ));
            }
        }
        _ => {}
    }
    let is_serve_or_mcp = matches!(o.subcommand, Subcommand::Serve | Subcommand::Mcp);
    if !is_serve_or_mcp
        && (o.serve_stdio
            || o.serve_socket.is_some()
            || o.serve_max_cache.is_some()
            || o.serve_max_request_bytes.is_some())
    {
        return Err(uerr(
            "--stdio/--socket/--max-cache/--max-request-bytes require 'serve' or 'mcp'",
        ));
    }
    if !o.follow && (o.follow_poll_ms.is_some() || o.from_start || o.follow_max_events.is_some()) {
        return Err(uerr(
            "--follow-poll-ms/--from-start/--follow-max-events require -F/--follow",
        ));
    }
    if o.follow {
        if o.subcommand != Subcommand::Query {
            return Err(uerr("--follow cannot be combined with subcommands"));
        }
        if o.slurp || o.null_input || o.stream || o.in_place || o.check || o.diff_preview {
            return Err(uerr(
                "--follow cannot be combined with --slurp, --null-input, --stream, --in-place, --check, or --diff",
            ));
        }
        if o.files.is_empty()
            && o.filter_file.is_none()
            && let Some(ref f) = o.filter
        {
            if f == "-" {
                return Err(uerr("--follow follows named files, not stdin ('-')"));
            }
            let p = Path::new(f);
            let is_existing_file = p.is_file();
            let looks_like_path = !p.is_dir()
                && !f.starts_with('.')
                && (f.contains('/')
                    || f.contains('\\')
                    || super::io::detect_format_from_path(Some(f)).is_some()
                    || f.ends_with(".log")
                    || f.ends_with(".txt"));
            if o.lang.default_identity().is_some() && (is_existing_file || looks_like_path) {
                o.files.push(f.clone());
                o.filter = None;
            }
        }
        if o.files.is_empty() {
            return Err(uerr("--follow requires at least one file path"));
        }
        if o.files.iter().any(|p| p == "-") {
            return Err(uerr("--follow follows named files, not stdin ('-')"));
        }
    }
    if o.schema_path.is_some() && o.subcommand != Subcommand::Validate {
        return Err(uerr("--schema is only supported with 'check'/'validate'"));
    }
    let is_schema = matches!(o.subcommand, Subcommand::Schema(Some(_)));
    let has_sf = o.schema_dialect.is_some()
        || o.schema_two_pass
        || o.schema_mode.is_some()
        || o.schema_table.is_some()
        || o.schema_target.is_some()
        || o.schema_name.is_some()
        || o.schema_serde.is_some()
        || o.schema_python_style.is_some();
    if !is_schema && has_sf {
        return Err(uerr("schema option requires 'stury schema <subcmd>'"));
    }
    if o.schema_json.is_some() && !is_schema && o.schema_path.is_none() {
        return Err(uerr("--format requires 'check --schema' or 'schema'"));
    }
    if o.budget_bytes.is_some() && !matches!(o.subcommand, Subcommand::Db(Some(DbSubcmd::Compact)))
    {
        return Err(uerr("--budget-bytes is only supported with 'db compact'"));
    }
    let is_idx_create = matches!(
        o.subcommand,
        Subcommand::Db(Some(DbSubcmd::Index(Some(DbIndexSubcmd::Create))))
    );
    if !is_idx_create
        && (!o.index_cols.is_empty() || o.index_kind.is_some() || !o.index_weights.is_empty())
    {
        return Err(uerr(
            "--cols/--unique/--secondary/--search/--weights are only supported with 'db index create'",
        ));
    }
    if !o.index_weights.is_empty() && o.index_kind != Some(DbIndexKindArg::Search) {
        return Err(uerr(
            "--weights is only supported with 'db index create --search'",
        ));
    }
    if let Some(OutputFormat::Format(fmt @ (FormatId::Ndjson | FormatId::Rfc7464))) = o.to
        && (o.tab || o.explicit_indent.is_some_and(|n| n > 0))
    {
        return Err(uerr(format!(
            "--to {} cannot be combined with --tab or --indent > 0",
            fmt.name()
        )));
    }
    if o.baseline.is_some() && o.update_baseline.is_some() {
        return Err(uerr("--baseline and --update-baseline cannot be combined"));
    }
    if o.no_config && o.config_file.is_some() {
        return Err(uerr("--no-config and --config cannot be combined"));
    }
    if o.xinclude_base.is_some() && !o.xinclude {
        return Err(uerr("--xinclude-base requires --xinclude"));
    }
    if o.xinclude
        && matches!(
            o.subcommand,
            Subcommand::Edit | Subcommand::Patch | Subcommand::Inspect | Subcommand::Config(_)
        )
    {
        return Err(uerr(
            "--xinclude is not supported with 'edit', 'patch', 'inspect', or 'config'",
        ));
    }
    if o.seq {
        o.from.get_or_insert(FormatId::Rfc7464);
        o.to.get_or_insert(OutputFormat::Format(FormatId::Rfc7464));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::diag::EXIT_USAGE;

    fn parse(args: &[&str]) -> Result<CliOptions, CliError> {
        parse_args_from(lexopt::Parser::from_args(args.iter().copied()))
    }

    fn usage_err(args: &[&str]) -> String {
        let e = parse(args).expect_err("expected usage error");
        assert_eq!(e.exit_code, EXIT_USAGE, "{}", e.message);
        e.message
    }

    #[test]
    fn help_topics() {
        assert_eq!(parse(&["help"]).unwrap().subcommand, Subcommand::Help(None));
        assert_eq!(
            parse(&["help", "check"]).unwrap().subcommand,
            Subcommand::Help(Some(HelpTopic::Validate))
        );
        assert_eq!(
            parse(&["help", "db"]).unwrap().subcommand,
            Subcommand::Help(Some(HelpTopic::Db))
        );
        assert_eq!(
            parse(&["help", "schema"]).unwrap().subcommand,
            Subcommand::Help(Some(HelpTopic::Schema))
        );
        for t in HELP_TOPICS {
            assert!(parse_help_topic(t).is_some(), "{t}");
        }
    }

    #[test]
    fn help_unknown_topic_is_usage_error() {
        let m = usage_err(&["help", "mege"]);
        assert!(m.contains("unknown help topic 'mege'"), "{m}");
        assert!(m.contains("did you mean 'merge'?"), "{m}");
        let m = usage_err(&["help", "zzzzzzzz"]);
        assert!(!m.contains("did you mean"), "{m}");
    }

    #[test]
    fn rejects_ignored_flag_combinations() {
        let m = usage_err(&["merge", "--diff", "a", "b", "c"]);
        assert!(m.contains("--diff is not supported with 'merge'"), "{m}");
        let m = usage_err(&["inspect", "--sheet", "1", "a.xlsx"]);
        assert!(m.contains("--sheet is not supported with 'inspect'"), "{m}");
        let m = usage_err(&["inspect", "--explain", "a.csv"]);
        assert!(
            m.contains("--explain is not supported with 'inspect'"),
            "{m}"
        );
        let m = usage_err(&["validate", "--max-steps", "5", "a.json"]);
        assert!(
            m.contains("--max-steps is only supported with 'check --sq'"),
            "{m}"
        );
    }

    #[test]
    fn accepts_supported_flag_combinations() {
        parse(&["check", "--sq", "--max-steps", "5", "true", "a.json"]).unwrap();
        parse(&["check", "-f", "rules.sq", "--max-steps", "5", "a.json"]).unwrap();
        parse(&["validate", "--sheet", "1", "a.xlsx"]).unwrap();
        parse(&["fmt", "--diff", "a.json"]).unwrap();
        parse(&["inspect", "--max-memory", "1024", "a.csv"]).unwrap();
        parse(&[
            "schema",
            "infer",
            "--dialect",
            "sql-ddl",
            "--two-pass",
            "--table",
            "events",
            "--name",
            "Event",
            "--out",
            "out.sql",
            "a.ndjson",
        ])
        .unwrap();
        parse(&[
            "schema", "impact", "old.json", "new.json", "--mode", "full", "--format", "json",
            "--out", "out.json",
        ])
        .unwrap();
        parse(&[
            "schema", "migrate", "old.json", "new.json", "--table", "users", "--format", "json",
            "--out", "m.json",
        ])
        .unwrap();
        parse(&[
            "schema",
            "codegen",
            "s.json",
            "--target",
            "rust",
            "--name",
            "User",
            "--table",
            "users",
            "--no-serde",
            "--python-style",
            "typeddict",
            "--out",
            "u.rs",
        ])
        .unwrap();
    }

    #[test]
    fn rejects_invalid_schema_flag_combinations() {
        assert!(
            usage_err(&["check", "--schema", "s.json", "-n"])
                .contains("-n/--null-input is not supported with 'check --schema'")
        );
        for (args, expected) in [
            (
                &["schema", "migrate", "a.json", "b.json", "--mode", "forward"][..],
                "--mode is not supported with 'schema migrate'",
            ),
            (
                &["schema", "infer", "a.json", "--mode", "backward"][..],
                "--mode is not supported with 'schema infer'",
            ),
            (
                &["schema", "infer", "a.json", "--target", "rust"][..],
                "--target is not supported with 'schema infer'",
            ),
            (
                &["schema", "infer", "a.json", "--serde"][..],
                "--serde/--no-serde is not supported with 'schema infer'",
            ),
            (
                &["schema", "infer", "a.json", "--format", "json"][..],
                "--format is not supported with 'schema infer'",
            ),
            (
                &["schema", "impact", "a.json", "b.json", "--two-pass"][..],
                "--two-pass is not supported with 'schema impact'",
            ),
            (
                &[
                    "schema",
                    "impact",
                    "a.json",
                    "b.json",
                    "--dialect",
                    "sql-ddl",
                ][..],
                "--dialect is not supported with 'schema impact'",
            ),
            (
                &["schema", "impact", "a.json", "b.json", "--table", "t"][..],
                "--table is not supported with 'schema impact'",
            ),
            (
                &["schema", "impact", "a.json", "b.json", "--name", "N"][..],
                "--name is not supported with 'schema impact'",
            ),
            (
                &["schema", "impact", "a.json", "b.json", "--serde"][..],
                "--serde/--no-serde is not supported with 'schema impact'",
            ),
            (
                &[
                    "schema", "codegen", "a.json", "--target", "rust", "--format", "json",
                ][..],
                "--format is not supported with 'schema codegen'",
            ),
            (
                &[
                    "schema", "codegen", "a.json", "--target", "rust", "--mode", "backward",
                ][..],
                "--mode is not supported with 'schema codegen'",
            ),
            (
                &[
                    "schema",
                    "codegen",
                    "a.json",
                    "--target",
                    "rust",
                    "--two-pass",
                ][..],
                "--two-pass is not supported with 'schema codegen'",
            ),
        ] {
            let m = usage_err(args);
            assert!(m.contains(expected), "args={args:?} got={m}");
        }
    }
}
