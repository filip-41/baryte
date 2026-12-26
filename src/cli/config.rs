//! Project configuration (`stury.toml`) upward discovery, zero-dependency TOML parsing via
//! `stury::formats::toml`, strict root-jail path security, `did_you_mean` diagnostics,
//! per-file policy resolution, and `stury config [show|validate|schema]` subcommand.

#![forbid(unsafe_code)]

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use stury::formats::toml::parse_toml_tape;
use stury::host::ByteWrite;
use stury::lang::did_you_mean;
use stury::lang::sq::ShadowingPolicy;
use stury::model::columnar::ScalarValue as SV;
use stury::model::format::FormatId;

use super::RunExit;
use super::args::{
    CliFactsPolicy, CliFlagsSet, CliOptions, ColorMode, ConfigSubcmd, OutputFormat, ReportFormat,
    Subcommand,
};
use super::baseline::load_baseline;
use super::diag::{CliError as E, EXIT_OK};
use super::input::{Res, map_write_err, sf, ss, su};
use super::io::{lexical_clean, strip_win_verbatim_path};
use super::out::{OutWriter, pretty_json_scalar};
use super::report_ci::{canonicalize_best_effort, clean_slashes, rel_path};
use super::walk::{CompiledGlob, glob_list_matches, has_positive_glob};

const MAX_CONFIG_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Debug, Default, Clone)]
pub(crate) struct DsvConfig {
    pub(crate) delimiter: Option<u8>,
    pub(crate) comment: Option<u8>,
    pub(crate) quote: Option<u8>,
    pub(crate) no_header: Option<bool>,
    pub(crate) ragged: Option<bool>,
    pub(crate) all_strings: Option<bool>,
}

fn set_opt<T>(dst: &mut Option<T>, v: Option<T>, cli: bool) {
    if !cli && v.is_some() {
        *dst = v;
    }
}
fn set_val<T>(dst: &mut T, v: Option<T>, cli: bool) {
    if !cli && let Some(x) = v {
        *dst = x;
    }
}

impl DsvConfig {
    fn parse_field(&mut self, path: &str, scope: &str, k: &str, v: &SV) -> Result<bool, E> {
        let fq = |name| format!("{scope}.{name}");
        match k {
            "delimiter" => self.delimiter = Some(parse_ascii_char(path, &fq(k), v)?),
            "comment" => self.comment = Some(parse_ascii_char(path, &fq(k), v)?),
            "quote" => self.quote = Some(parse_ascii_char(path, &fq(k), v)?),
            "no_header" => self.no_header = Some(expect_bool(path, &fq(k), v)?),
            "ragged" => self.ragged = Some(expect_bool(path, &fq(k), v)?),
            "all_strings" => self.all_strings = Some(expect_bool(path, &fq(k), v)?),
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn apply(&self, dst: &mut CliOptions, set: CliFlagsSet) {
        set_opt(&mut dst.delimiter, self.delimiter, set.delimiter);
        set_opt(&mut dst.comment, self.comment, set.comment);
        set_opt(&mut dst.quote, self.quote, set.quote);
        if let Some(nh) = self.no_header
            && !set.header
        {
            dst.no_header = nh;
            dst.header = Some(!nh);
        }
        set_val(&mut dst.ragged, self.ragged, set.ragged);
        set_val(&mut dst.all_strings, self.all_strings, set.all_strings);
    }
}

#[derive(Debug, Default, Clone)]
pub(crate) struct FmtConfig {
    pub(crate) indent: Option<i8>,
    pub(crate) tab: Option<bool>,
    pub(crate) compact: Option<bool>,
    pub(crate) sort_keys: Option<bool>,
    pub(crate) ascii: Option<bool>,
    pub(crate) facts_policy: Option<CliFactsPolicy>,
}

impl FmtConfig {
    fn parse_field(&mut self, path: &str, scope: &str, k: &str, v: &SV) -> Result<bool, E> {
        let fq = |name| format!("{scope}.{name}");
        match k {
            "indent" => {
                let n = expect_i64(path, &fq(k), v)?;
                if !(0..=7).contains(&n) {
                    return Err(cfg_err(path, format!("'{scope}.indent' must be in 0..=7")));
                }
                self.indent = Some(n as i8);
            }
            "tab" => self.tab = Some(expect_bool(path, &fq(k), v)?),
            "compact" => self.compact = Some(expect_bool(path, &fq(k), v)?),
            "sort_keys" => self.sort_keys = Some(expect_bool(path, &fq(k), v)?),
            "ascii" => self.ascii = Some(expect_bool(path, &fq(k), v)?),
            "facts_policy" => self.facts_policy = Some(parse_facts_policy(path, &fq(k), v)?),
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn validate(&self, path: &str, scope: &str) -> Result<(), E> {
        if self.tab == Some(true) && self.indent.is_some() {
            return Err(cfg_err(
                path,
                format!("'tab' and 'indent' cannot both be set in {scope}"),
            ));
        }
        if self.compact == Some(true) && (self.indent.is_some() || self.tab == Some(true)) {
            return Err(cfg_err(
                path,
                format!("'compact' cannot be combined with 'indent' or 'tab' in {scope}"),
            ));
        }
        Ok(())
    }

    fn apply_layout(&self, dst: &mut CliOptions, set: CliFlagsSet) {
        if !set.layout {
            if let Some(c) = self.compact {
                dst.compact = c;
                if c {
                    dst.tab = false;
                    dst.explicit_indent = None;
                }
            }
            if let Some(t) = self.tab {
                dst.tab = t;
                if t {
                    dst.compact = false;
                    dst.explicit_indent = Some(-1);
                }
            }
            if let Some(n) = self.indent {
                dst.compact = false;
                dst.tab = false;
                dst.explicit_indent = Some(n);
            }
        }
        set_val(&mut dst.sort_keys, self.sort_keys, set.sort_keys);
        set_val(&mut dst.ascii_output, self.ascii, set.ascii);
    }

    fn apply_facts(&self, dst: &mut CliOptions, set: CliFlagsSet) {
        set_val(&mut dst.facts_policy, self.facts_policy, set.facts_policy);
    }
}

#[derive(Debug, Default, Clone)]
pub(crate) struct ConfigDefaults {
    pub(crate) color: Option<ColorMode>,
    pub(crate) lib_dirs: Vec<String>,
    pub(crate) threads: Option<usize>,
    pub(crate) max_depth: Option<usize>,
    pub(crate) max_memory: Option<usize>,
    pub(crate) max_steps: Option<u64>,
    pub(crate) max_nodes: Option<usize>,
    pub(crate) dsv: DsvConfig,
    pub(crate) facts_policy: Option<CliFactsPolicy>,
    pub(crate) sq_shadowing: Option<ShadowingPolicy>,
}

#[derive(Debug, Default, Clone)]
pub(crate) struct ConfigFiles {
    pub(crate) include: Vec<CompiledGlob>,
    pub(crate) include_raw: Vec<String>,
    pub(crate) exclude: Vec<CompiledGlob>,
    pub(crate) exclude_raw: Vec<String>,
    pub(crate) respect_gitignore: Option<bool>,
    pub(crate) hidden: Option<bool>,
}

#[derive(Debug, Default, Clone)]
pub(crate) struct ConfigCheck {
    pub(crate) report: Option<ReportFormat>,
    pub(crate) baseline: Option<String>,
    pub(crate) max_errors: Option<usize>,
    pub(crate) skip_bad: Option<bool>,
    pub(crate) max_bad_rows: Option<u64>,
    pub(crate) max_bad_ratio: Option<f64>,
}

#[derive(Debug, Default, Clone)]
pub(crate) struct ConfigFmt {
    pub(crate) layout: FmtConfig,
    pub(crate) report: Option<ReportFormat>,
}

#[derive(Debug, Default, Clone)]
pub(crate) struct ConfigRule {
    pub(crate) index: usize,
    pub(crate) files: Vec<CompiledGlob>,
    pub(crate) files_raw: Vec<String>,
    pub(crate) exclude: Vec<CompiledGlob>,
    pub(crate) exclude_raw: Vec<String>,
    pub(crate) format: Option<(FormatId, String)>,
    pub(crate) schema: Option<(String, String)>, // (resolved_path, raw) — empty clears prior
    pub(crate) layout: FmtConfig,
    pub(crate) dsv: DsvConfig,
    pub(crate) sheet: Option<String>,
    pub(crate) eval_formulas: Option<bool>,
    pub(crate) expand_env: Option<bool>,
}

#[derive(Debug, Clone)]
pub(crate) struct ProjectConfig {
    pub(crate) explicit: bool,
    pub(crate) version: i64,
    pub(crate) path: PathBuf,
    pub(crate) root_dir: PathBuf,
    pub(crate) defaults: ConfigDefaults,
    pub(crate) files: ConfigFiles,
    pub(crate) check: ConfigCheck,
    pub(crate) fmt: ConfigFmt,
    pub(crate) rules: Vec<ConfigRule>,
}

impl ProjectConfig {
    pub(crate) fn path_rel(&self, path: &Path) -> Option<(String, bool)> {
        let p_str = path.to_string_lossy();
        if p_str.is_empty() || p_str == "-" || p_str == "<stdin>" {
            return None;
        }
        let abs = canonicalize_best_effort(path);
        let r = rel_path(&self.root_dir, &abs);
        let outside = r == ".." || r.starts_with("../") || Path::new(&r).is_absolute();
        Some((r, outside))
    }

    pub(crate) fn rule_format_for_rel(&self, rel: &str) -> Option<FormatId> {
        let mut out = None;
        for r in &self.rules {
            if let Some((fmt, _)) = r.format
                && rule_matches_rel(&r.files, &r.exclude, rel)
            {
                out = Some(fmt);
            }
        }
        out
    }

    /// Resolves per-file policy onto a cloned `CliOptions`, respecting CLI precedence.
    pub(crate) fn resolve_for_file(
        &self,
        base: &CliOptions,
        path: &str,
    ) -> (CliOptions, Vec<usize>) {
        let mut eff = base.clone();
        let mut matched = Vec::new();
        if self.rules.is_empty() || path.is_empty() || path == "-" {
            return (eff, matched);
        }
        let Some((rel, outside)) = self.path_rel(Path::new(path)) else {
            return (eff, matched);
        };
        if outside && !self.explicit {
            return (eff, matched);
        }
        let set = base.cli_set;
        let is_fmt_or_edit = matches!(base.subcommand, Subcommand::Fmt | Subcommand::Edit);
        for r in &self.rules {
            if !rule_matches_rel(&r.files, &r.exclude, &rel) {
                continue;
            }
            matched.push(r.index);
            set_opt(&mut eff.from, r.format.as_ref().map(|(f, _)| *f), set.from);
            if let Some((ref sp, _)) = r.schema
                && !set.schema
            {
                eff.schema_path = (!sp.is_empty()).then(|| sp.clone());
            }
            r.dsv.apply(&mut eff, set);
            r.layout.apply_facts(&mut eff, set);
            set_opt(&mut eff.sheet, r.sheet.clone(), set.sheet);
            set_val(&mut eff.eval_formulas, r.eval_formulas, set.eval_formulas);
            set_val(&mut eff.expand_env, r.expand_env, set.expand_env);
            if is_fmt_or_edit {
                r.layout.apply_layout(&mut eff, set);
            }
        }
        (eff, matched)
    }

    /// Returns `true` if any `[[rules]]` entry binds a schema.
    pub(crate) fn has_any_rule_schema(&self) -> bool {
        self.rules
            .iter()
            .any(|r| r.schema.as_ref().is_some_and(|(p, _)| !p.is_empty()))
    }
}

/// Convenience helper for commands that apply per-file `[[rules]]` when a config is loaded.
pub(crate) fn resolve_opt_for_file(
    o: &CliOptions,
    cfg: Option<&ProjectConfig>,
    fp: Option<&str>,
) -> CliOptions {
    let (eff, matched) = match (cfg, fp) {
        (Some(c), Some(p)) => c.resolve_for_file(o, p),
        _ => (o.clone(), Vec::new()),
    };
    if o.explain_config {
        explain_file_policy(fp.unwrap_or("<stdin>"), &eff, &matched);
    }
    eff
}

fn rule_matches_rel(files: &[CompiledGlob], exclude: &[CompiledGlob], rel: &str) -> bool {
    let fallback = !files.is_empty() && !has_positive_glob(files);
    glob_list_matches(files, rel, fallback) && !glob_list_matches(exclude, rel, false)
}

/// Discovers and loads `stury.toml` unless `--no-config` is set.
pub(crate) fn discover_and_load(o: &CliOptions) -> Result<Option<ProjectConfig>, E> {
    if o.no_config {
        return Ok(None);
    }
    if let Some(ref explicit_path) = o.config_file {
        return load_config_file(Path::new(explicit_path), true).map(Some);
    }
    if let Ok(env_path) = env::var("STURY_CONFIG")
        && !env_path.is_empty()
    {
        return load_config_file(Path::new(&env_path), true).map(Some);
    }
    let Ok(cwd) = env::current_dir() else {
        return Ok(None);
    };
    let mut dir = cwd.as_path();
    loop {
        let cand = dir.join("stury.toml");
        if cand.is_file() {
            return load_config_file(&cand, false).map(Some);
        }
        if dir.join(".git").exists() {
            return Ok(None);
        }
        match dir.parent() {
            Some(p) if p != dir => dir = p,
            _ => return Ok(None),
        }
    }
}

/// Applies invocation-level `[defaults]`, `[files]`, `[check]`, `[fmt]` settings onto `o`
/// wherever CLI flags did not explicitly override them.
pub(crate) fn apply_config_to_options(o: &mut CliOptions, cfg: &ProjectConfig) {
    let set = o.cli_set;
    let d = &cfg.defaults;
    set_val(&mut o.color, d.color, set.color);
    o.lib_paths.extend(d.lib_dirs.iter().cloned());
    set_opt(&mut o.threads, d.threads, set.threads);
    set_opt(&mut o.max_depth, d.max_depth, set.max_depth);
    set_opt(&mut o.max_memory, d.max_memory, set.max_memory);
    set_opt(&mut o.max_steps, d.max_steps, set.max_steps);
    set_opt(&mut o.max_nodes, d.max_nodes, set.max_nodes);
    d.dsv.apply(o, set);
    set_val(&mut o.facts_policy, d.facts_policy, set.facts_policy);
    set_val(&mut o.sq_shadowing, d.sq_shadowing, set.sq_shadowing);

    if cfg.files.respect_gitignore == Some(false) && !set.no_ignore {
        o.no_ignore = true;
    }
    if cfg.files.hidden == Some(true) && !set.hidden {
        o.hidden = true;
    }

    if o.subcommand == Subcommand::Validate {
        let ck = &cfg.check;
        set_opt(
            &mut o.report,
            ck.report,
            set.report || o.update_baseline.is_some(),
        );
        let bl_blocked =
            set.baseline || o.no_baseline || o.update_baseline.is_some() || o.quarantine.is_some();
        set_opt(&mut o.baseline, ck.baseline.clone(), bl_blocked);
        set_opt(&mut o.max_errors, ck.max_errors, set.max_errors);
        set_val(&mut o.skip_bad, ck.skip_bad, set.skip_bad);
        set_opt(&mut o.max_bad_rows, ck.max_bad_rows, set.max_bad_rows);
        set_opt(&mut o.max_bad_ratio, ck.max_bad_ratio, set.max_bad_ratio);
    }

    if matches!(o.subcommand, Subcommand::Fmt | Subcommand::Edit) {
        cfg.fmt.layout.apply_layout(o, set);
        cfg.fmt.layout.apply_facts(o, set);
        if o.check {
            set_opt(&mut o.report, cfg.fmt.report, set.report || o.diff_preview);
        }
    }
}

pub(crate) fn explain_config_header(cfg: Option<&ProjectConfig>) {
    let mut se = io::stderr().lock();
    if let Some(c) = cfg {
        let _ = writeln!(
            se,
            "config: {} (root: {})",
            clean_slashes(&c.path.to_string_lossy()),
            clean_slashes(&c.root_dir.to_string_lossy())
        );
    } else {
        let _ = writeln!(se, "config: none");
    }
}

pub(crate) fn explain_file_policy(path: &str, eff: &CliOptions, matched: &[usize]) {
    let mut se = io::stderr().lock();
    let disp = if path == "-" || path.is_empty() {
        "<stdin>"
    } else {
        path
    };
    let fmt = eff.from.map_or("auto", FormatId::name);
    let sp = eff.schema_path.as_deref().unwrap_or("none");
    let _ = write!(se, "{disp}: format={fmt}, schema={sp}");
    if eff.compact {
        let _ = write!(se, ", compact=true");
    } else if eff.tab {
        let _ = write!(se, ", tab=true");
    } else if let Some(n) = eff.explicit_indent {
        let _ = write!(se, ", indent={n}");
    }
    if !matched.is_empty() {
        let rs: Vec<String> = matched.iter().map(|r| format!("#{r}")).collect();
        let _ = write!(se, " (rules {})", rs.join(", "));
    }
    let _ = writeln!(se);
}

// ============================================================================
// TOML loader & strict validator (using stury::formats::toml)
// ============================================================================

#[rustfmt::skip]
const TOP_KEYS: &[&str] = &["version", "defaults", "files", "check", "fmt", "rules"];
#[rustfmt::skip]
const DEFAULTS_KEYS: &[&str] = &[
    "color", "lib_dirs", "threads", "max_depth", "max_memory", "max_steps", "max_nodes",
    "delimiter", "comment", "quote", "no_header", "ragged", "all_strings", "facts_policy",
    "sq_shadowing_keywords",
];
#[rustfmt::skip]
const FILES_KEYS: &[&str] = &["include", "exclude", "respect_gitignore", "hidden"];
#[rustfmt::skip]
const CHECK_KEYS: &[&str] = &["report", "baseline", "max_errors", "skip_bad", "max_bad_rows", "max_bad_ratio"];
#[rustfmt::skip]
const FMT_KEYS: &[&str] = &["indent", "tab", "compact", "sort_keys", "ascii", "facts_policy", "report"];
#[rustfmt::skip]
const RULE_KEYS: &[&str] = &[
    "files", "exclude", "format", "schema", "indent", "tab", "compact", "sort_keys", "ascii",
    "facts_policy", "delimiter", "comment", "quote", "no_header", "ragged", "all_strings",
    "sheet", "eval_formulas", "expand_env",
];

fn cfg_err(path: &str, msg: impl std::fmt::Display) -> E {
    E::usage(format!("stury: config error ({path}): {msg}"))
}

fn check_allowed_keys(
    path: &str,
    section: &str,
    fields: &[(Box<str>, SV)],
    allowed: &[&str],
) -> Result<(), E> {
    for (k, _) in fields {
        if !allowed.contains(&k.as_ref()) {
            let hint = did_you_mean(k, allowed.iter().copied())
                .map(|s| format!("; did you mean '{s}'?"))
                .unwrap_or_default();
            return Err(cfg_err(
                path,
                format!("unknown key '{k}' in {section}{hint}"),
            ));
        }
    }
    Ok(())
}

fn expect_table<'a>(p: &str, k: &str, v: &'a SV) -> Result<&'a [(Box<str>, SV)], E> {
    match v {
        SV::Struct(fs) => Ok(fs),
        _ => Err(cfg_err(p, format!("'{k}' must be a table"))),
    }
}
fn expect_str<'a>(p: &str, k: &str, v: &'a SV) -> Result<&'a str, E> {
    match v {
        SV::Utf8(s) => Ok(s),
        _ => Err(cfg_err(p, format!("'{k}' must be a string"))),
    }
}
fn expect_bool(p: &str, k: &str, v: &SV) -> Result<bool, E> {
    match v {
        SV::Bool(b) => Ok(*b),
        _ => Err(cfg_err(p, format!("'{k}' must be a boolean"))),
    }
}
fn expect_i64(p: &str, k: &str, v: &SV) -> Result<i64, E> {
    match v {
        SV::Int64(n) => Ok(*n),
        SV::UInt64(n) => i64::try_from(*n).map_err(|_| cfg_err(p, format!("'{k}' out of range"))),
        _ => Err(cfg_err(p, format!("'{k}' must be an integer"))),
    }
}
fn expect_pos_usize(p: &str, k: &str, v: &SV) -> Result<usize, E> {
    let n = expect_i64(p, k, v)?;
    usize::try_from(n)
        .ok()
        .filter(|&x| x >= 1)
        .ok_or_else(|| cfg_err(p, format!("'{k}' must be >= 1")))
}
fn expect_str_list(p: &str, k: &str, v: &SV) -> Result<Vec<String>, E> {
    let SV::List(items) = v else {
        return Err(cfg_err(p, format!("'{k}' must be an array of strings")));
    };
    items
        .iter()
        .map(|it| expect_str(p, k, it).map(str::to_owned))
        .collect()
}

fn compile_globs(path: &str, key: &str, raws: &[String]) -> Result<Vec<CompiledGlob>, E> {
    raws.iter()
        .map(|raw| {
            CompiledGlob::parse(raw)
                .map_err(|m| cfg_err(path, format!("invalid glob '{raw}' in '{key}': {m}")))
        })
        .collect()
}

fn parse_ascii_char(path: &str, key: &str, val: &SV) -> Result<u8, E> {
    match expect_str(path, key, val)? {
        "\\t" | "tab" => Ok(b'\t'),
        "\\n" => Ok(b'\n'),
        "\\r" => Ok(b'\r'),
        s if s.len() == 1 => Ok(s.as_bytes()[0]),
        _ => Err(cfg_err(
            path,
            format!("'{key}' must be a single ASCII byte (or \\t)"),
        )),
    }
}

fn parse_facts_policy(path: &str, key: &str, val: &SV) -> Result<CliFactsPolicy, E> {
    let s = expect_str(path, key, val)?;
    match s.to_ascii_lowercase().as_str() {
        "preserve" => Ok(CliFactsPolicy::Preserve),
        "drop" => Ok(CliFactsPolicy::Drop),
        "strict" => Ok(CliFactsPolicy::Strict),
        "warn" => Ok(CliFactsPolicy::Warn),
        _ => Err(cfg_err(
            path,
            format!("invalid '{key}' value '{s}' (expected preserve, drop, strict, or warn)"),
        )),
    }
}

fn parse_report_fmt(path: &str, key: &str, val: &SV) -> Result<ReportFormat, E> {
    let s = expect_str(path, key, val)?;
    ReportFormat::parse(s).ok_or_else(|| {
        cfg_err(
            path,
            format!(
                "invalid '{key}' value '{s}' (expected lines, json, sarif, github, gitlab, or junit)"
            ),
        )
    })
}

/// Resolves a config path relative to `root_dir`, enforcing a strict `root_dir` jail when
/// `stury.toml` was discovered automatically (`!explicit`) so untrusted repositories cannot
/// escape via absolute paths, `..`, `$ORIGIN`, or symlinks (even dangling ones).
fn resolve_config_path(
    cfg_disp: &str,
    key: &str,
    root_dir: &Path,
    raw: &str,
    explicit: bool,
) -> Result<String, E> {
    if raw.is_empty() || raw.as_bytes().contains(&0) {
        return Err(cfg_err(
            cfg_disp,
            format!("'{key}' must be a non-empty local path"),
        ));
    }
    let p = Path::new(raw);
    if !explicit {
        if raw.starts_with("$ORIGIN")
            || p.is_absolute()
            || raw.starts_with('/')
            || raw.starts_with('\\')
        {
            return Err(cfg_err(
                cfg_disp,
                format!("'{key}' path '{raw}' escapes config root directory"),
            ));
        }
        let cand = lexical_clean(&root_dir.join(p));
        let Ok(rel) = cand.strip_prefix(root_dir) else {
            return Err(cfg_err(
                cfg_disp,
                format!("'{key}' path '{raw}' escapes config root directory"),
            ));
        };
        let mut cur = root_dir.to_path_buf();
        for comp in rel.components() {
            cur.push(comp);
            let Ok(lm) = fs::symlink_metadata(&cur) else {
                break;
            };
            if lm.file_type().is_symlink() {
                match fs::canonicalize(&cur) {
                    Ok(rc) if strip_win_verbatim_path(&rc).starts_with(root_dir) => {}
                    _ => {
                        return Err(cfg_err(
                            cfg_disp,
                            format!("'{key}' symlink '{raw}' escapes config root directory"),
                        ));
                    }
                }
            }
        }
        let resolved = canonicalize_best_effort(&cand);
        if !resolved.starts_with(root_dir) {
            return Err(cfg_err(
                cfg_disp,
                format!("'{key}' path '{raw}' escapes config root directory"),
            ));
        }
        return Ok(clean_slashes(&resolved.to_string_lossy()));
    }
    let joined = if p.is_absolute() {
        p.to_path_buf()
    } else {
        root_dir.join(p)
    };
    Ok(clean_slashes(
        &canonicalize_best_effort(&joined).to_string_lossy(),
    ))
}

pub(crate) fn load_config_file(path: &Path, explicit: bool) -> Result<ProjectConfig, E> {
    let p_disp = path.to_string_lossy();
    let meta = fs::metadata(path)
        .map_err(|e| cfg_err(&p_disp, format!("Could not open {p_disp}: {e}")))?;
    if !meta.is_file() {
        return Err(cfg_err(&p_disp, "config must be a regular file"));
    }
    if meta.len() > MAX_CONFIG_BYTES {
        return Err(cfg_err(&p_disp, "exceeds config size limit (16 MiB)"));
    }
    let raw =
        fs::read(path).map_err(|e| cfg_err(&p_disp, format!("Could not read {p_disp}: {e}")))?;
    let tape =
        parse_toml_tape(&raw).map_err(|e| cfg_err(&p_disp, format!("TOML parse error: {e}")))?;
    let root = tape.to_scalar(0);
    let top_fields = expect_table(&p_disp, "root", &root)?;
    check_allowed_keys(&p_disp, "stury.toml", top_fields, TOP_KEYS)?;

    let abs_path = canonicalize_best_effort(path);
    let root_dir = abs_path
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);

    let mut cfg = ProjectConfig {
        explicit,
        version: 1,
        path: abs_path,
        root_dir: root_dir.clone(),
        defaults: ConfigDefaults::default(),
        files: ConfigFiles::default(),
        check: ConfigCheck::default(),
        fmt: ConfigFmt::default(),
        rules: Vec::new(),
    };

    for (k, v) in top_fields {
        match k.as_ref() {
            "version" => {
                let ver = expect_i64(&p_disp, "version", v)?;
                if ver != 1 {
                    return Err(cfg_err(
                        &p_disp,
                        format!("unsupported config version {ver} (expected 1)"),
                    ));
                }
                cfg.version = ver;
            }
            "defaults" => parse_defaults(&p_disp, &root_dir, explicit, v, &mut cfg.defaults)?,
            "files" => parse_files(&p_disp, v, &mut cfg.files)?,
            "check" => parse_check(&p_disp, &root_dir, explicit, v, &mut cfg.check)?,
            "fmt" => parse_fmt(&p_disp, v, &mut cfg.fmt)?,
            "rules" => parse_rules(&p_disp, &root_dir, explicit, v, &mut cfg.rules)?,
            _ => {}
        }
    }
    Ok(cfg)
}

fn parse_defaults(
    p: &str,
    root_dir: &Path,
    explicit: bool,
    v: &SV,
    out: &mut ConfigDefaults,
) -> Result<(), E> {
    let fs = expect_table(p, "defaults", v)?;
    check_allowed_keys(p, "[defaults]", fs, DEFAULTS_KEYS)?;
    for (dk, dv) in fs {
        if out.dsv.parse_field(p, "defaults", dk, dv)? {
            continue;
        }
        match dk.as_ref() {
            "color" => {
                let s = expect_str(p, "defaults.color", dv)?;
                out.color = Some(match s.to_ascii_lowercase().as_str() {
                    "auto" => ColorMode::Auto,
                    "always" => ColorMode::Always,
                    "never" => ColorMode::Never,
                    _ => return Err(cfg_err(p, format!("invalid defaults.color '{s}'"))),
                });
            }
            "lib_dirs" => {
                for raw_d in expect_str_list(p, "defaults.lib_dirs", dv)? {
                    out.lib_dirs.push(resolve_config_path(
                        p,
                        "defaults.lib_dirs",
                        root_dir,
                        &raw_d,
                        explicit,
                    )?);
                }
            }
            "threads" => out.threads = Some(expect_pos_usize(p, "defaults.threads", dv)?),
            "max_depth" => out.max_depth = Some(expect_pos_usize(p, "defaults.max_depth", dv)?),
            "max_memory" => out.max_memory = Some(expect_pos_usize(p, "defaults.max_memory", dv)?),
            "max_steps" => {
                let n = expect_i64(p, "defaults.max_steps", dv)?;
                if n < 1 {
                    return Err(cfg_err(p, "defaults.max_steps must be >= 1"));
                }
                out.max_steps = Some(n as u64);
            }
            "max_nodes" => out.max_nodes = Some(expect_pos_usize(p, "defaults.max_nodes", dv)?),
            "facts_policy" => {
                out.facts_policy = Some(parse_facts_policy(p, "defaults.facts_policy", dv)?);
            }
            "sq_shadowing_keywords" => {
                let s = expect_str(p, "defaults.sq_shadowing_keywords", dv)?;
                out.sq_shadowing = Some(match s.to_ascii_lowercase().as_str() {
                    "warn" => ShadowingPolicy::Warn,
                    "disabled" => ShadowingPolicy::Disabled,
                    "enforce" => ShadowingPolicy::Enforce,
                    "strict-enforce" | "strict_enforce" => ShadowingPolicy::StrictEnforce,
                    _ => {
                        return Err(cfg_err(p, format!("invalid sq_shadowing_keywords '{s}'")));
                    }
                });
            }
            _ => {}
        }
    }
    Ok(())
}

fn parse_files(p: &str, v: &SV, out: &mut ConfigFiles) -> Result<(), E> {
    let fs = expect_table(p, "files", v)?;
    check_allowed_keys(p, "[files]", fs, FILES_KEYS)?;
    for (fk, fv) in fs {
        match fk.as_ref() {
            "include" => {
                let raws = expect_str_list(p, "files.include", fv)?;
                out.include = compile_globs(p, "files.include", &raws)?;
                out.include_raw = raws;
            }
            "exclude" => {
                let raws = expect_str_list(p, "files.exclude", fv)?;
                out.exclude = compile_globs(p, "files.exclude", &raws)?;
                out.exclude_raw = raws;
            }
            "respect_gitignore" => {
                out.respect_gitignore = Some(expect_bool(p, "files.respect_gitignore", fv)?);
            }
            "hidden" => out.hidden = Some(expect_bool(p, "files.hidden", fv)?),
            _ => {}
        }
    }
    Ok(())
}

fn parse_check(
    p: &str,
    root_dir: &Path,
    explicit: bool,
    v: &SV,
    out: &mut ConfigCheck,
) -> Result<(), E> {
    let fs = expect_table(p, "check", v)?;
    check_allowed_keys(p, "[check]", fs, CHECK_KEYS)?;
    for (ck, cv) in fs {
        match ck.as_ref() {
            "report" => out.report = Some(parse_report_fmt(p, "check.report", cv)?),
            "baseline" => {
                let raw_b = expect_str(p, "check.baseline", cv)?;
                if raw_b.is_empty() || raw_b.contains("://") {
                    return Err(cfg_err(
                        p,
                        "check.baseline must be a non-empty local file path",
                    ));
                }
                out.baseline = Some(resolve_config_path(
                    p,
                    "check.baseline",
                    root_dir,
                    raw_b,
                    explicit,
                )?);
            }
            "max_errors" => out.max_errors = Some(expect_pos_usize(p, "check.max_errors", cv)?),
            "skip_bad" => out.skip_bad = Some(expect_bool(p, "check.skip_bad", cv)?),
            "max_bad_rows" => {
                let n = expect_i64(p, "check.max_bad_rows", cv)?;
                if n < 0 {
                    return Err(cfg_err(p, "'check.max_bad_rows' must be >= 0"));
                }
                out.max_bad_rows = Some(n as u64);
            }
            "max_bad_ratio" => {
                let r = match cv {
                    SV::Float64(f) => *f,
                    SV::Int64(n) => *n as f64,
                    SV::UInt64(n) => *n as f64,
                    _ => return Err(cfg_err(p, "'check.max_bad_ratio' must be in 0.0..=1.0")),
                };
                if !r.is_finite() || !(0.0..=1.0).contains(&r) {
                    return Err(cfg_err(p, "'check.max_bad_ratio' must be in 0.0..=1.0"));
                }
                out.max_bad_ratio = Some(r);
            }
            _ => {}
        }
    }
    Ok(())
}

fn parse_fmt(p: &str, v: &SV, out: &mut ConfigFmt) -> Result<(), E> {
    let fs = expect_table(p, "fmt", v)?;
    check_allowed_keys(p, "[fmt]", fs, FMT_KEYS)?;
    for (fk, fv) in fs {
        if out.layout.parse_field(p, "fmt", fk, fv)? {
            continue;
        }
        if fk.as_ref() == "report" {
            out.report = Some(parse_report_fmt(p, "fmt.report", fv)?);
        }
    }
    out.layout.validate(p, "[fmt]")
}

fn parse_rules(
    p: &str,
    root_dir: &Path,
    explicit: bool,
    v: &SV,
    out: &mut Vec<ConfigRule>,
) -> Result<(), E> {
    let SV::List(items) = v else {
        return Err(cfg_err(p, "'rules' must be an array of tables"));
    };
    for (ri, item) in items.iter().enumerate() {
        let rfs = expect_table(p, &format!("rules[{ri}]"), item)?;
        let scope = format!("[[rules]] #{}", ri + 1);
        check_allowed_keys(p, &scope, rfs, RULE_KEYS)?;
        let mut rule = ConfigRule {
            index: ri + 1,
            ..Default::default()
        };
        for (rk, rv) in rfs {
            if rule.layout.parse_field(p, "rules", rk, rv)?
                || rule.dsv.parse_field(p, "rules", rk, rv)?
            {
                continue;
            }
            match rk.as_ref() {
                "files" => {
                    let raws = expect_str_list(p, "rules.files", rv)?;
                    rule.files = compile_globs(p, "rules.files", &raws)?;
                    rule.files_raw = raws;
                }
                "exclude" => {
                    let raws = expect_str_list(p, "rules.exclude", rv)?;
                    rule.exclude = compile_globs(p, "rules.exclude", &raws)?;
                    rule.exclude_raw = raws;
                }
                "format" => {
                    let raw_f = expect_str(p, "rules.format", rv)?;
                    let fid = FormatId::from_name(raw_f).ok_or_else(|| {
                        cfg_err(p, format!("unknown format '{raw_f}' in {scope}"))
                    })?;
                    rule.format = Some((fid, raw_f.to_owned()));
                }
                "schema" => {
                    let raw_s = expect_str(p, "rules.schema", rv)?;
                    if raw_s.is_empty() {
                        rule.schema = Some((String::new(), String::new()));
                    } else {
                        if raw_s.contains("://") {
                            return Err(cfg_err(
                                p,
                                format!("remote schema URIs are not enabled in {scope}"),
                            ));
                        }
                        let resolved =
                            resolve_config_path(p, "rules.schema", root_dir, raw_s, explicit)?;
                        if !Path::new(&resolved).is_file() {
                            return Err(cfg_err(
                                p,
                                format!(
                                    "schema file '{raw_s}' not found (resolved to {resolved}) in {scope}"
                                ),
                            ));
                        }
                        rule.schema = Some((resolved, raw_s.to_owned()));
                    }
                }
                "sheet" => rule.sheet = Some(expect_str(p, "rules.sheet", rv)?.to_owned()),
                "eval_formulas" => {
                    rule.eval_formulas = Some(expect_bool(p, "rules.eval_formulas", rv)?);
                }
                "expand_env" => rule.expand_env = Some(expect_bool(p, "rules.expand_env", rv)?),
                _ => {}
            }
        }
        if rule.files.is_empty() {
            return Err(cfg_err(
                p,
                format!("missing required non-empty 'files' array in {scope}"),
            ));
        }
        rule.layout.validate(p, &scope)?;
        out.push(rule);
    }
    Ok(())
}

// ============================================================================
// `stury config [show|validate|schema]` subcommand
// ============================================================================

pub(crate) fn run_config(o: &CliOptions, sub: ConfigSubcmd, cfg: Option<&ProjectConfig>) -> Res {
    match sub {
        ConfigSubcmd::Schema => write_config_out(o, CONFIG_SCHEMA_JSON),
        ConfigSubcmd::Validate => {
            let Some(c) = cfg else {
                return Err(E::usage("stury: config error: no stury.toml found"));
            };
            if let Some(ref bl) = c.check.baseline {
                let _ = load_baseline(bl, false, o.max_memory)?;
            }
            for r in &c.rules {
                if let Some((ref sp, _)) = r.schema
                    && !sp.is_empty()
                {
                    super::schema::validate_schema_file(sp, o)?;
                }
            }
            Ok(RunExit::Code(EXIT_OK))
        }
        ConfigSubcmd::Show => {
            if o.check {
                return run_config(o, ConfigSubcmd::Validate, cfg);
            }
            let text = if matches!(o.to, Some(OutputFormat::Format(FormatId::Json))) {
                format_config_json(cfg)
            } else {
                format_config_text(cfg)
            };
            write_config_out(o, &text)
        }
    }
}

fn write_config_out(o: &CliOptions, text: &str) -> Res {
    let mut out = OutWriter::for_options(o)?;
    if let Err(e) = out
        .write_all(text.as_bytes())
        .and_then(|()| out.flush_final())
    {
        return map_write_err(stury::model::write::WriteError::Io(e));
    }
    Ok(RunExit::Code(EXIT_OK))
}

fn format_config_text(cfg: Option<&ProjectConfig>) -> String {
    let Some(c) = cfg else {
        return "config: none\n".to_owned();
    };
    let mut s = String::new();
    let _ = writeln!(s, "config: {}", clean_slashes(&c.path.to_string_lossy()));
    let _ = writeln!(s, "root: {}", clean_slashes(&c.root_dir.to_string_lossy()));
    let _ = writeln!(s, "version: {}", c.version);
    let _ = writeln!(
        s,
        "files.respect_gitignore: {}",
        c.files.respect_gitignore.unwrap_or(true)
    );
    if !c.files.include_raw.is_empty() {
        let _ = writeln!(s, "files.include: {}", c.files.include_raw.join(", "));
    }
    if !c.files.exclude_raw.is_empty() {
        let _ = writeln!(s, "files.exclude: {}", c.files.exclude_raw.join(", "));
    }
    if let Some(r) = c.check.report {
        let _ = writeln!(s, "check.report: {}", r.name());
    }
    if let Some(ref b) = c.check.baseline {
        let _ = writeln!(s, "check.baseline: {b}");
    }
    if let Some(n) = c.fmt.layout.indent {
        let _ = writeln!(s, "fmt.indent: {n}");
    }
    if let Some(sk) = c.fmt.layout.sort_keys {
        let _ = writeln!(s, "fmt.sort_keys: {sk}");
    }
    let _ = writeln!(s, "rules: {}", c.rules.len());
    for r in &c.rules {
        let _ = write!(s, "  rule #{}: files=[{}]", r.index, r.files_raw.join(", "));
        if !r.exclude_raw.is_empty() {
            let _ = write!(s, " exclude=[{}]", r.exclude_raw.join(", "));
        }
        if let Some((_, ref fnm)) = r.format {
            let _ = write!(s, " format={fnm}");
        }
        if let Some((ref sp, ref raw)) = r.schema {
            let disp = if sp.is_empty() {
                "<cleared>"
            } else {
                raw.as_str()
            };
            let _ = write!(s, " schema={disp}");
        }
        if let Some(n) = r.layout.indent {
            let _ = write!(s, " indent={n}");
        }
        s.push('\n');
    }
    s
}

fn sv_str_list(xs: &[String]) -> SV {
    SV::List(xs.iter().cloned().map(SV::Utf8).collect())
}

fn format_config_json(cfg: Option<&ProjectConfig>) -> String {
    let doc = match cfg {
        None => SV::Struct(vec![
            sf("loaded", SV::Bool(false)),
            sf("path", SV::Null),
            sf("root", SV::Null),
        ]),
        Some(c) => {
            let rules: Vec<SV> = c
                .rules
                .iter()
                .map(|r| {
                    let mut fs = vec![sf("files", sv_str_list(&r.files_raw))];
                    if let Some((_, ref fnm)) = r.format {
                        fs.push(ss("format", fnm));
                    }
                    if let Some((ref sp, _)) = r.schema {
                        fs.push(ss("schema", sp));
                    }
                    SV::Struct(fs)
                })
                .collect();
            SV::Struct(vec![
                sf("loaded", SV::Bool(true)),
                ss("path", clean_slashes(&c.path.to_string_lossy())),
                ss("root", clean_slashes(&c.root_dir.to_string_lossy())),
                su("version", c.version as u64),
                sf("explicit", SV::Bool(c.explicit)),
                sf(
                    "files",
                    SV::Struct(vec![
                        sf(
                            "respect_gitignore",
                            SV::Bool(c.files.respect_gitignore.unwrap_or(true)),
                        ),
                        sf("include", sv_str_list(&c.files.include_raw)),
                        sf("exclude", sv_str_list(&c.files.exclude_raw)),
                    ]),
                ),
                sf("rules", SV::List(rules)),
            ])
        }
    };
    pretty_json_scalar(&doc)
}

const CONFIG_SCHEMA_JSON: &str = r#"{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "stury.toml",
  "type": "object",
  "additionalProperties": false,
  "properties": {
    "version": { "type": "integer", "const": 1 },
    "defaults": { "type": "object", "additionalProperties": false, "properties": {
      "color": { "enum": ["auto", "always", "never"] },
      "lib_dirs": { "type": "array", "items": { "type": "string" } },
      "threads": { "type": "integer", "minimum": 1 }, "max_depth": { "type": "integer", "minimum": 1 },
      "max_memory": { "type": "integer", "minimum": 1 }, "max_steps": { "type": "integer", "minimum": 1 },
      "max_nodes": { "type": "integer", "minimum": 1 }, "delimiter": { "type": "string" },
      "comment": { "type": "string" }, "quote": { "type": "string" },
      "no_header": { "type": "boolean" }, "ragged": { "type": "boolean" }, "all_strings": { "type": "boolean" },
      "facts_policy": { "enum": ["preserve", "drop", "strict", "warn"] },
      "sq_shadowing_keywords": { "enum": ["warn", "disabled", "enforce", "strict-enforce"] }
    }},
    "files": { "type": "object", "additionalProperties": false, "properties": {
      "include": { "type": "array", "items": { "type": "string" } },
      "exclude": { "type": "array", "items": { "type": "string" } },
      "respect_gitignore": { "type": "boolean" }, "hidden": { "type": "boolean" }
    }},
    "check": { "type": "object", "additionalProperties": false, "properties": {
      "report": { "enum": ["lines", "json", "sarif", "github", "gitlab", "junit"] },
      "baseline": { "type": "string" }, "max_errors": { "type": "integer", "minimum": 1 },
      "skip_bad": { "type": "boolean" }, "max_bad_rows": { "type": "integer", "minimum": 0 },
      "max_bad_ratio": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
    }},
    "fmt": { "type": "object", "additionalProperties": false, "properties": {
      "indent": { "type": "integer", "minimum": 0, "maximum": 7 }, "tab": { "type": "boolean" },
      "compact": { "type": "boolean" }, "sort_keys": { "type": "boolean" }, "ascii": { "type": "boolean" },
      "facts_policy": { "enum": ["preserve", "drop", "strict", "warn"] },
      "report": { "enum": ["lines", "json", "sarif", "github", "gitlab", "junit"] }
    }},
    "rules": { "type": "array", "items": {
      "type": "object", "required": ["files"], "additionalProperties": false, "properties": {
        "files": { "type": "array", "minItems": 1, "items": { "type": "string" } },
        "exclude": { "type": "array", "items": { "type": "string" } },
        "format": { "type": "string" }, "schema": { "type": "string" },
        "indent": { "type": "integer", "minimum": 0, "maximum": 7 }, "tab": { "type": "boolean" },
        "compact": { "type": "boolean" }, "sort_keys": { "type": "boolean" }, "ascii": { "type": "boolean" },
        "facts_policy": { "enum": ["preserve", "drop", "strict", "warn"] },
        "delimiter": { "type": "string" }, "comment": { "type": "string" }, "quote": { "type": "string" },
        "no_header": { "type": "boolean" }, "ragged": { "type": "boolean" }, "all_strings": { "type": "boolean" },
        "sheet": { "type": "string" }, "eval_formulas": { "type": "boolean" }, "expand_env": { "type": "boolean" }
      }
    }}
  }
}
"#;
