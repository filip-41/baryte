//! CI diagnostic reporters (`--report lines|json|sarif|github|gitlab|junit`) and
//! line-independent SHA-256 finding fingerprinting.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};

use stury::VERSION;
use stury::io::checksum::Sha256;
use stury::model::columnar::ScalarValue as SV;

use super::args::ReportFormat;
use super::diag::{EXIT_FALSE_OR_DIRTY, EXIT_OK};
use super::input::{sf, ss, su};
use super::io::{lexical_clean, strip_win_verbatim, strip_win_verbatim_path};
use super::out::pretty_json_scalar;

pub(crate) const SARIF_SCHEMA_URI: &str = "https://json.schemastore.org/sarif-2.1.0.json";
pub(crate) const SARIF_VERSION: &str = "2.1.0";
pub(crate) const STURY_INFO_URI: &str = "https://github.com/filip-41/stury";
pub(crate) const JSON_REPORT_VERSION: u64 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CiLevel {
    Error,
    Warning,
}

impl CiLevel {
    const fn name(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warning => "warning",
        }
    }
    const fn github_cmd(self) -> &'static str {
        match self {
            Self::Error => "::error",
            Self::Warning => "::warning",
        }
    }
    const fn gitlab_severity(self) -> &'static str {
        match self {
            Self::Error => "major",
            Self::Warning => "minor",
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct CiFinding {
    pub(crate) code: String,
    pub(crate) rule_name: String,
    pub(crate) level: CiLevel,
    pub(crate) file: String,
    pub(crate) line: usize,
    pub(crate) col: usize,
    pub(crate) offset: Option<usize>,
    pub(crate) format: String,
    pub(crate) pointer: String,
    pub(crate) schema_path: String,
    pub(crate) detail_key: String,
    pub(crate) message: String,
    pub(crate) suggestion: String,
    pub(crate) fingerprint: String,
    pub(crate) record_id: Option<u64>,
    pub(crate) exit_code: u8,
    pub(crate) baselined: bool,
    pub(crate) truncated_out: bool,
}

impl CiFinding {
    pub(crate) fn visible(&self) -> bool {
        !self.baselined && !self.truncated_out
    }

    pub(crate) fn error(
        code: impl Into<String>,
        file: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        let code = code.into();
        let rule_name = code.clone();
        Self {
            code,
            rule_name,
            level: CiLevel::Error,
            file: file.into(),
            line: 0,
            col: 0,
            offset: None,
            format: String::new(),
            pointer: String::new(),
            schema_path: String::new(),
            detail_key: String::new(),
            message: message.into(),
            suggestion: String::new(),
            fingerprint: String::new(),
            record_id: None,
            exit_code: EXIT_FALSE_OR_DIRTY,
            baselined: false,
            truncated_out: false,
        }
    }

    /// Constructs a `parse.error` finding from a CLI syntax error message, extracting
    /// `(line, col)` and stripping the `stury: <file>:<line>:<col>: ` prefix so the SHA-256
    /// fingerprint stays line/column-independent and SARIF/GitHub/JUnit emit accurate locations.
    pub(crate) fn syntax_error(target: &str, raw_msg: &str, exit_code: u8) -> Self {
        let (line, col, detail) = parse_location_prefix(target, raw_msg);
        let mut f = Self::error("parse.error", target, detail);
        f.line = line;
        f.col = col;
        f.detail_key = detail.to_owned();
        f.exit_code = exit_code;
        f
    }
}

/// Strips optional `stury: ` and `<file>[:<line>[:<col>]]: ` prefix from a syntax error message.
pub(crate) fn parse_location_prefix<'a>(target: &str, raw: &'a str) -> (usize, usize, &'a str) {
    let s = raw.strip_prefix("stury: ").unwrap_or(raw);
    let rest = if !target.is_empty() && s.starts_with(target) {
        &s[target.len()..]
    } else if let Some(after) = s.strip_prefix("<stdin>") {
        after
    } else {
        return (0, 0, s);
    };
    if let Some(detail) = rest.strip_prefix(": ") {
        return (0, 0, detail);
    }
    if let Some(after_colon) = rest.strip_prefix(':') {
        let d1_end = after_colon.bytes().take_while(u8::is_ascii_digit).count();
        if d1_end > 0
            && let Ok(line) = after_colon[..d1_end].parse::<usize>()
        {
            let tail1 = &after_colon[d1_end..];
            if let Some(detail) = tail1.strip_prefix(": ") {
                return (line, 0, detail);
            }
            if let Some(after_c2) = tail1.strip_prefix(':') {
                let d2_end = after_c2.bytes().take_while(u8::is_ascii_digit).count();
                if d2_end > 0
                    && let Ok(col) = after_c2[..d2_end].parse::<usize>()
                    && let Some(detail) = after_c2[d2_end..].strip_prefix(": ")
                {
                    return (line, col, detail);
                }
            }
        }
    }
    (0, 0, s)
}

#[derive(Debug, Default)]
pub(crate) struct CiReport {
    pub(crate) suite_name: String,
    pub(crate) base_dir: Option<PathBuf>,
    pub(crate) targets: Vec<String>,
    target_idx: BTreeMap<String, usize>,
    pub(crate) findings: Vec<CiFinding>,
    pub(crate) baselined_count: usize,
    pub(crate) resolved_count: usize,
    pub(crate) truncated: bool,
}

impl CiReport {
    pub(crate) fn new(suite_name: impl Into<String>, base_dir: Option<PathBuf>) -> Self {
        Self {
            suite_name: suite_name.into(),
            base_dir,
            targets: Vec::new(),
            target_idx: BTreeMap::new(),
            findings: Vec::new(),
            baselined_count: 0,
            resolved_count: 0,
            truncated: false,
        }
    }

    pub(crate) fn normalize_path(&self, raw: &str) -> String {
        normalize_report_path(raw, self.base_dir.as_deref())
    }

    pub(crate) fn add_target(&mut self, raw: &str) {
        let norm = self.normalize_path(raw);
        let label = if norm.is_empty() {
            "<stdin>".to_owned()
        } else {
            norm
        };
        if !self.target_idx.contains_key(&label) {
            let idx = self.targets.len();
            self.targets.push(label.clone());
            self.target_idx.insert(label, idx);
        }
    }

    pub(crate) fn push(&mut self, mut f: CiFinding) {
        f.file = self.normalize_path(&f.file);
        if f.line == 0 {
            f.col = 0;
        }
        if f.exit_code == EXIT_OK && f.level == CiLevel::Error {
            f.exit_code = EXIT_FALSE_OR_DIRTY;
        }
        if f.fingerprint.is_empty() {
            f.fingerprint = compute_fingerprint(&f);
        }
        self.findings.push(f);
    }

    pub(crate) fn apply_max_errors(&mut self, max_errors: Option<usize>) {
        let Some(limit) = max_errors.filter(|&n| n > 0) else {
            return;
        };
        let mut per_file: BTreeMap<String, usize> = BTreeMap::new();
        for f in &mut self.findings {
            if f.baselined {
                continue;
            }
            let cnt = per_file.entry(f.file.clone()).or_insert(0);
            if *cnt >= limit {
                f.truncated_out = true;
                self.truncated = true;
            } else {
                *cnt += 1;
            }
        }
    }

    pub(crate) fn worst_active_exit_code(&self) -> u8 {
        let mut worst = EXIT_OK;
        for f in &self.findings {
            if !f.baselined && f.level == CiLevel::Error {
                worst = worst.max(f.exit_code.max(EXIT_FALSE_OR_DIRTY));
            }
        }
        worst
    }

    pub(crate) fn format_report(&mut self, fmt: ReportFormat) -> String {
        match fmt {
            ReportFormat::Json => emit_json_report(self),
            ReportFormat::Sarif => emit_sarif_report(self),
            ReportFormat::Github => emit_github_report(self),
            ReportFormat::Gitlab => emit_gitlab_report(self),
            ReportFormat::Junit => emit_junit_report(self),
            ReportFormat::Lines => emit_lines_report(self),
        }
    }
}

/// Canonicalizes `path` if it exists; otherwise canonicalizes its deepest existing ancestor
/// and appends the remaining lexical components (handling macOS `/var` -> `/private/var`
/// and stripping Windows `\\?\` verbatim prefixes consistently).
pub(crate) fn canonicalize_best_effort(path: &Path) -> PathBuf {
    let abs = if path.is_absolute() {
        lexical_clean(path)
    } else {
        lexical_clean(&std::env::current_dir().unwrap_or_default().join(path))
    };
    if let Ok(c) = std::fs::canonicalize(&abs) {
        return strip_win_verbatim_path(&c);
    }
    let mut cur = abs.as_path();
    let mut tail: Vec<&std::ffi::OsStr> = Vec::new();
    while let Some(name) = cur.file_name() {
        tail.push(name);
        let Some(parent) = cur.parent() else {
            break;
        };
        cur = parent;
        if let Ok(c) = std::fs::canonicalize(cur) {
            let mut out = strip_win_verbatim_path(&c);
            for comp in tail.into_iter().rev() {
                out.push(comp);
            }
            return out;
        }
    }
    strip_win_verbatim_path(&abs)
}

pub(crate) fn normalize_report_path(raw: &str, base_dir: Option<&Path>) -> String {
    if raw.is_empty() || raw == "-" || raw == "<stdin>" {
        return String::new();
    }
    if let Some(bd) = base_dir {
        let abs = canonicalize_best_effort(Path::new(raw));
        let bd_abs = canonicalize_best_effort(bd);
        rel_path(&bd_abs, &abs)
    } else {
        clean_slashes(raw)
    }
}

pub(crate) fn clean_slashes(raw: &str) -> String {
    let stripped = strip_win_verbatim(raw.to_owned());
    let mut s = stripped.replace('\\', "/");
    while s.contains("//") {
        s = s.replace("//", "/");
    }
    while let Some(rest) = s.strip_prefix("./") {
        s = rest.to_owned();
    }
    while s.contains("/./") {
        s = s.replace("/./", "/");
    }
    if s.len() > 2 && s.ends_with("/.") {
        s.truncate(s.len() - 2);
    }
    s
}

#[inline]
fn comp_eq(a: &Component<'_>, b: &Component<'_>) -> bool {
    #[cfg(windows)]
    {
        a.as_os_str()
            .to_string_lossy()
            .eq_ignore_ascii_case(&b.as_os_str().to_string_lossy())
    }
    #[cfg(not(windows))]
    {
        a == b
    }
}

pub(crate) fn rel_path(base: &Path, target: &Path) -> String {
    let base_clean = strip_win_verbatim_path(base);
    let target_clean = strip_win_verbatim_path(target);
    let b_comps: Vec<_> = base_clean.components().collect();
    let t_comps: Vec<_> = target_clean.components().collect();
    if b_comps
        .first()
        .zip(t_comps.first())
        .is_some_and(|(a, b)| !comp_eq(a, b))
    {
        return clean_slashes(&target_clean.to_string_lossy());
    }
    let mut common = 0;
    while common < b_comps.len()
        && common < t_comps.len()
        && comp_eq(&b_comps[common], &t_comps[common])
    {
        common += 1;
    }
    let mut parts = Vec::new();
    for _ in common..b_comps.len() {
        parts.push("..".to_owned());
    }
    for c in &t_comps[common..] {
        parts.push(c.as_os_str().to_string_lossy().into_owned());
    }
    if parts.is_empty() {
        ".".to_owned()
    } else {
        parts.join("/")
    }
}

/// Deterministic, line/column-independent 64-char lowercase SHA-256 fingerprint.
pub(crate) fn compute_fingerprint(f: &CiFinding) -> String {
    let mut h = Sha256::new();
    h.update(f.code.as_bytes());
    h.update(&[0]);
    h.update(f.file.as_bytes());
    h.update(&[0]);
    h.update(f.pointer.as_bytes());
    h.update(&[0]);
    h.update(f.schema_path.as_bytes());
    h.update(&[0]);
    let detail = if f.detail_key.is_empty() {
        f.message.as_str()
    } else {
        f.detail_key.as_str()
    };
    h.update(detail.as_bytes());
    let mut hex = String::with_capacity(64);
    for b in h.finalize() {
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

fn emit_lines_report(r: &CiReport) -> String {
    let mut out = String::new();
    for f in &r.findings {
        if !f.visible() {
            continue;
        }
        let disp = if f.file.is_empty() {
            "<stdin>"
        } else {
            &f.file
        };
        if f.line > 0 {
            if f.col > 0 {
                let _ = writeln!(out, "{disp}:{}:{}: {}", f.line, f.col, f.message);
            } else {
                let _ = writeln!(out, "{disp}:{}: {}", f.line, f.message);
            }
        } else {
            let _ = writeln!(out, "{disp}: {}", f.message);
        }
    }
    out
}

fn emit_json_report(r: &CiReport) -> String {
    let (mut errors, mut warnings, mut new_cnt) = (0u64, 0u64, 0u64);
    for f in &r.findings {
        if !f.baselined {
            new_cnt += 1;
            match f.level {
                CiLevel::Error => errors += 1,
                CiLevel::Warning => warnings += 1,
            }
        }
    }
    let mut sum = vec![
        su("total", new_cnt + r.baselined_count as u64),
        su("errors", errors),
        su("warnings", warnings),
        su("baselined", r.baselined_count as u64),
        su("new", new_cnt),
        su("resolved", r.resolved_count as u64),
    ];
    if r.truncated {
        sum.push(sf("truncated", SV::Bool(true)));
    }
    let diags: Vec<SV> = r
        .findings
        .iter()
        .filter(|f| f.visible())
        .map(|f| {
            let mut fs = vec![
                ss("code", &f.code),
                ss("severity", f.level.name()),
                ss("message", &f.message),
                ss("file", &f.file),
                su("line", f.line as u64),
                su("column", f.col as u64),
                ss("pointer", &f.pointer),
                ss("schema_path", &f.schema_path),
                ss("fingerprint", &f.fingerprint),
            ];
            if let Some(off) = f.offset {
                fs.push(su("offset", off as u64));
            }
            if let Some(rec) = f.record_id {
                fs.push(su("record", rec));
            }
            if !f.format.is_empty() {
                fs.push(ss("format", &f.format));
            }
            if !f.suggestion.is_empty() {
                fs.push(ss("suggestion", &f.suggestion));
            }
            SV::Struct(fs)
        })
        .collect();
    pretty_json_scalar(&SV::Struct(vec![
        su("version", JSON_REPORT_VERSION),
        sf("summary", SV::Struct(sum)),
        sf("diagnostics", SV::List(diags)),
    ]))
}

fn sarif_uri(path: &str) -> String {
    let is_win_drive = path.len() >= 3
        && path.as_bytes()[0].is_ascii_alphabetic()
        && path.as_bytes()[1] == b':'
        && path.as_bytes()[2] == b'/';
    let first_slash = path.find('/');
    let mut out = String::with_capacity(path.len() + 16);
    let mut start = 0;
    if is_win_drive {
        out.push_str("file:///");
        out.push_str(&path[..2]);
        start = 2;
    }
    for (i, &c) in path.as_bytes()[start..].iter().enumerate() {
        let abs_i = i + start;
        let colon_rel = !is_win_drive && c == b':' && first_slash.is_none_or(|fs| abs_i < fs);
        let safe = c.is_ascii_alphanumeric() || b"-._~!$&'()*+,;=@/:".contains(&c);
        if !safe || colon_rel {
            let _ = write!(out, "%{c:02X}");
        } else {
            out.push(c as char);
        }
    }
    out
}

fn emit_sarif_report(r: &CiReport) -> String {
    let mut rules: Vec<SV> = Vec::new();
    let mut rule_idx: BTreeMap<&str, usize> = BTreeMap::new();
    for f in &r.findings {
        if f.visible() && !rule_idx.contains_key(f.code.as_str()) {
            let idx = rules.len();
            rule_idx.insert(f.code.as_str(), idx);
            let desc = if f.rule_name.is_empty() {
                &f.code
            } else {
                &f.rule_name
            };
            rules.push(SV::Struct(vec![
                ss("id", &f.code),
                sf("shortDescription", SV::Struct(vec![ss("text", desc)])),
            ]));
        }
    }
    let results: Vec<SV> = r
        .findings
        .iter()
        .filter(|f| f.visible())
        .map(|f| {
            let mut fs = vec![
                ss("ruleId", &f.code),
                su("ruleIndex", rule_idx[f.code.as_str()] as u64),
                ss("level", f.level.name()),
                sf("message", SV::Struct(vec![ss("text", &f.message)])),
            ];
            if !f.fingerprint.is_empty() {
                fs.push(sf(
                    "partialFingerprints",
                    SV::Struct(vec![
                        ss("primaryLocationLineHash", &f.fingerprint),
                        ss("stury/v1", &f.fingerprint),
                    ]),
                ));
            }
            if !f.file.is_empty() {
                let mut phys = vec![sf(
                    "artifactLocation",
                    SV::Struct(vec![ss("uri", sarif_uri(&f.file))]),
                )];
                if f.line > 0 {
                    let mut reg = vec![su("startLine", f.line as u64)];
                    if f.col > 0 {
                        reg.push(su("startColumn", f.col as u64));
                    }
                    phys.push(sf("region", SV::Struct(reg)));
                }
                fs.push(sf(
                    "locations",
                    SV::List(vec![SV::Struct(vec![sf(
                        "physicalLocation",
                        SV::Struct(phys),
                    )])]),
                ));
            }
            let mut props = Vec::new();
            if !f.pointer.is_empty() {
                props.push(ss("pointer", &f.pointer));
            }
            if !f.schema_path.is_empty() {
                props.push(ss("schemaPath", &f.schema_path));
            }
            if !f.suggestion.is_empty() {
                props.push(ss("suggestion", &f.suggestion));
            }
            if !props.is_empty() {
                fs.push(sf("properties", SV::Struct(props)));
            }
            SV::Struct(fs)
        })
        .collect();
    let driver = SV::Struct(vec![
        ss("name", "stury"),
        ss("version", VERSION),
        ss("informationUri", STURY_INFO_URI),
        sf("rules", SV::List(rules)),
    ]);
    pretty_json_scalar(&SV::Struct(vec![
        ss("$schema", SARIF_SCHEMA_URI),
        ss("version", SARIF_VERSION),
        sf(
            "runs",
            SV::List(vec![SV::Struct(vec![
                sf("tool", SV::Struct(vec![sf("driver", driver)])),
                sf("results", SV::List(results)),
            ])]),
        ),
    ]))
}

fn push_github_escaped(out: &mut String, s: &str, is_prop: bool) {
    for ch in s.chars() {
        match ch {
            '%' => out.push_str("%25"),
            '\r' => out.push_str("%0D"),
            '\n' => out.push_str("%0A"),
            ':' if is_prop => out.push_str("%3A"),
            ',' if is_prop => out.push_str("%2C"),
            c => out.push(c),
        }
    }
}

fn emit_github_report(r: &CiReport) -> String {
    let mut out = String::new();
    for f in &r.findings {
        if !f.visible() {
            continue;
        }
        out.push_str(f.level.github_cmd());
        let mut has_param = false;
        if !f.file.is_empty() {
            out.push_str(" file=");
            push_github_escaped(&mut out, &f.file, true);
            has_param = true;
            if f.line > 0 {
                let _ = write!(out, ",line={}", f.line);
                if f.col > 0 {
                    let _ = write!(out, ",col={}", f.col);
                }
            }
        }
        if !f.code.is_empty() {
            out.push_str(if has_param { ",title=" } else { " title=" });
            push_github_escaped(&mut out, &f.code, true);
        }
        out.push_str("::");
        push_github_escaped(&mut out, &f.message, false);
        out.push('\n');
    }
    out
}

fn emit_gitlab_report(r: &CiReport) -> String {
    let items: Vec<SV> = r
        .findings
        .iter()
        .filter(|f| f.visible())
        .map(|f| {
            let loc_path = if f.file.is_empty() {
                "<stdin>"
            } else {
                &f.file
            };
            SV::Struct(vec![
                ss("description", &f.message),
                ss("check_name", &f.code),
                ss("fingerprint", &f.fingerprint),
                ss("severity", f.level.gitlab_severity()),
                sf(
                    "location",
                    SV::Struct(vec![
                        ss("path", loc_path),
                        sf("lines", SV::Struct(vec![su("begin", f.line.max(1) as u64)])),
                    ]),
                ),
            ])
        })
        .collect();
    pretty_json_scalar(&SV::List(items))
}

fn push_xml_escaped(out: &mut String, s: &str, is_attr: bool) {
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\n' if is_attr => out.push_str("&#10;"),
            '\r' => out.push_str("&#13;"),
            '\t' if is_attr => out.push_str("&#9;"),
            c if ((c as u32) < 0x20 && !matches!(c, '\n' | '\r' | '\t'))
                || c == '\u{FFFE}'
                || c == '\u{FFFF}' =>
            {
                out.push('?');
            }
            c => out.push(c),
        }
    }
}

fn emit_junit_report(r: &mut CiReport) -> String {
    let mut by_case: Vec<Vec<usize>> = vec![Vec::new(); r.targets.len()];
    let mut empty_idx = r
        .targets
        .iter()
        .position(|t| matches!(t.as_str(), "<stdin>" | "<filter>" | "<schema>"));
    let mut fail_cases = 0usize;
    let mut case_has_err = vec![false; r.targets.len()];

    for (fi, f) in r.findings.iter().enumerate() {
        if !f.visible() {
            continue;
        }
        let ci = if !f.file.is_empty() {
            if let Some(&idx) = r.target_idx.get(&f.file) {
                idx
            } else {
                let idx = r.targets.len();
                r.targets.push(f.file.clone());
                r.target_idx.insert(f.file.clone(), idx);
                by_case.push(Vec::new());
                case_has_err.push(false);
                idx
            }
        } else {
            match empty_idx {
                Some(idx) => idx,
                None => {
                    let idx = r.targets.len();
                    r.targets.push("<stdin>".to_owned());
                    r.target_idx.insert("<stdin>".to_owned(), idx);
                    by_case.push(Vec::new());
                    case_has_err.push(false);
                    empty_idx = Some(idx);
                    idx
                }
            }
        };
        by_case[ci].push(fi);
        if f.level == CiLevel::Error && !case_has_err[ci] {
            case_has_err[ci] = true;
            fail_cases += 1;
        }
    }

    let suite = if r.suite_name.is_empty() {
        "stury"
    } else {
        r.suite_name.as_str()
    };
    let mut out = String::new();
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    let _ = writeln!(
        out,
        "<testsuites tests=\"{}\" failures=\"{fail_cases}\" errors=\"0\">",
        r.targets.len()
    );
    out.push_str("  <testsuite name=\"");
    push_xml_escaped(&mut out, suite, true);
    let _ = writeln!(
        out,
        "\" tests=\"{}\" failures=\"{fail_cases}\" errors=\"0\">",
        r.targets.len()
    );

    for (ci, target) in r.targets.iter().enumerate() {
        out.push_str("    <testcase classname=\"");
        push_xml_escaped(&mut out, suite, true);
        out.push_str("\" name=\"");
        push_xml_escaped(&mut out, target, true);
        let idxs = &by_case[ci];
        if idxs.is_empty() {
            out.push_str("\"/>\n");
            continue;
        }
        out.push_str("\">\n");
        let err_idxs: Vec<usize> = idxs
            .iter()
            .copied()
            .filter(|&fi| r.findings[fi].level == CiLevel::Error)
            .collect();
        if err_idxs.is_empty() {
            out.push_str("      <system-out>");
            write_junit_lines(&mut out, &r.findings, idxs);
            out.push_str("</system-out>\n    </testcase>\n");
            continue;
        }
        let first = &r.findings[err_idxs[0]];
        out.push_str("      <failure type=\"");
        push_xml_escaped(&mut out, &first.code, true);
        out.push_str("\" message=\"");
        if err_idxs.len() == 1 {
            push_xml_escaped(&mut out, &first.message, true);
        } else {
            let _ = write!(out, "{} failures (first: ", err_idxs.len());
            push_xml_escaped(&mut out, &first.message, true);
            out.push(')');
        }
        out.push_str("\">");
        write_junit_lines(&mut out, &r.findings, idxs);
        out.push_str("</failure>\n    </testcase>\n");
    }
    out.push_str("  </testsuite>\n</testsuites>\n");
    out
}

fn write_junit_lines(out: &mut String, findings: &[CiFinding], idxs: &[usize]) {
    for (pos, &fi) in idxs.iter().enumerate() {
        if pos > 0 {
            out.push('\n');
        }
        let f = &findings[fi];
        if !f.file.is_empty() {
            push_xml_escaped(out, &f.file, false);
            if f.line > 0 {
                let _ = write!(out, ":{}", f.line);
                if f.col > 0 {
                    let _ = write!(out, ":{}", f.col);
                }
            }
            out.push_str(": ");
        }
        if f.level == CiLevel::Warning {
            out.push_str("warning: ");
        }
        if idxs.len() > 1 && !f.code.is_empty() {
            out.push('[');
            push_xml_escaped(out, &f.code, false);
            out.push_str("] ");
        }
        push_xml_escaped(out, &f.message, false);
        if !f.schema_path.is_empty() {
            out.push_str(" (schema: ");
            push_xml_escaped(out, &f.schema_path, false);
            out.push(')');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn syntax_finding_strips_line_col_for_stable_fingerprint() {
        let f1 = CiFinding::syntax_error(
            "bad.json",
            "stury: bad.json:2:5: parse error: unexpected token",
            5,
        );
        let f2 = CiFinding::syntax_error(
            "bad.json",
            "stury: bad.json:19:1: parse error: unexpected token",
            5,
        );
        assert_eq!((f1.line, f1.col), (2, 5));
        assert_eq!((f2.line, f2.col), (19, 1));
        assert_eq!(f1.message, "parse error: unexpected token");
        assert_eq!(compute_fingerprint(&f1), compute_fingerprint(&f2));
    }

    #[test]
    fn clean_slashes_strips_win_verbatim_prefix() {
        assert_eq!(clean_slashes(r"\\?\C:\repo\a.json"), "C:/repo/a.json");
    }
}
