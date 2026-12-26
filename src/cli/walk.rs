//! Deterministic recursive directory walk (`lstat`-only, never following directory symlinks),
//! UTF-8 char-aware gitignore-style globs (`*`, `?`, `**`, `[abc]`, `{a,b}`), hierarchical
//! `.gitignore` (inside git work trees only) / `.ignore` / `.sturyignore`, and bounded `--files-from`.

#![forbid(unsafe_code)]

use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};

use stury::host::StdRead;
use stury::model::format::FormatId;

use super::args::{CliOptions, Subcommand};
use super::cancel;
use super::config::ProjectConfig;
use super::db::is_dbsty_dir;
use super::diag::CliError as E;
use super::io::{detect_format_from_path, read_stream_bounded};

const MAX_WALK_DEPTH: usize = 256;
const MAX_BRACE_EXPANSIONS: usize = 64;
const DEFAULT_FILES_FROM_MAX_BYTES: usize = 64 * 1024 * 1024;
const VCS_DIRS: &[&str] = &[".git", ".hg", ".svn", ".jj"];
const IGNORE_FILES: &[&str] = &[".gitignore", ".ignore", ".sturyignore"];

/// Parsed gitignore(5)-style glob pattern with optional brace expansion.
#[derive(Debug, Clone)]
pub(crate) struct CompiledGlob {
    pub(crate) raw: String,
    pub(crate) negated: bool,
    pub(crate) dir_only: bool,
    pub(crate) anchored: bool,
    patterns: Vec<String>,
}

impl CompiledGlob {
    pub(crate) fn parse(raw: &str) -> Result<Self, String> {
        if raw.is_empty() {
            return Err("glob pattern must not be empty".into());
        }
        if raw.as_bytes().contains(&0) {
            return Err("glob pattern must not contain NUL bytes".into());
        }
        let mut s = raw;
        let mut negated = false;
        if let Some(rest) = s.strip_prefix('!') {
            negated = true;
            s = rest;
        } else if s.starts_with("\\!") || s.starts_with("\\#") {
            s = &s[1..];
        }
        if s.is_empty() {
            return Err("glob pattern must not be empty".into());
        }
        let mut dir_only = false;
        if let Some(rest) = s.strip_suffix('/') {
            dir_only = true;
            s = rest;
        }
        let mut anchored = false;
        if let Some(rest) = s.strip_prefix('/') {
            anchored = true;
            s = rest;
        } else if s.contains('/') {
            anchored = true;
        }
        if s.is_empty() {
            return Err("glob pattern must not be empty".into());
        }
        validate_brackets(s)?;
        let patterns = expand_braces(s, MAX_BRACE_EXPANSIONS)?;
        Ok(Self {
            raw: raw.to_owned(),
            negated,
            dir_only,
            anchored,
            patterns,
        })
    }

    pub(crate) fn matches(&self, rel: &str, is_dir: bool) -> bool {
        self.matches_with_case(rel, is_dir, false)
    }

    pub(crate) fn matches_with_case(&self, rel: &str, is_dir: bool, ignore_case: bool) -> bool {
        if self.dir_only && !is_dir {
            return false;
        }
        if self.anchored {
            self.patterns
                .iter()
                .any(|p| glob_match_path_ci(p, rel, ignore_case))
        } else {
            let base = rel.rsplit('/').next().unwrap_or(rel);
            self.patterns.iter().any(|p| {
                glob_match_path_ci(p, base, ignore_case) || glob_match_path_ci(p, rel, ignore_case)
            })
        }
    }

    pub(crate) fn matches_dir_ancestor(&self, rel: &str) -> bool {
        for (i, b) in rel.bytes().enumerate() {
            if b == b'/' && self.matches(&rel[..i], true) {
                return true;
            }
        }
        false
    }

    /// Matches a file path for config rules / `--include` / `--exclude` (also matching
    /// files beneath a matched directory-only pattern like `build/`).
    pub(crate) fn matches_file_or_ancestor(&self, rel: &str) -> bool {
        self.matches(rel, false) || (self.dir_only && self.matches_dir_ancestor(rel))
    }
}

fn validate_brackets(p: &str) -> Result<(), String> {
    let chars: Vec<char> = p.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '\\' && i + 1 < chars.len() {
            i += 2;
            continue;
        }
        if chars[i] == '[' {
            let end = class_end_chars(&chars[i..])
                .ok_or_else(|| format!("unclosed character class '[' in glob pattern '{p}'"))?;
            i += end;
            continue;
        }
        i += 1;
    }
    Ok(())
}

/// Returns char length of `[...]` character class starting at `c[0] == '['`, or `None` if unclosed.
fn class_end_chars(c: &[char]) -> Option<usize> {
    if c.first() != Some(&'[') {
        return None;
    }
    let mut i = 1;
    if matches!(c.get(i), Some('!' | '^')) {
        i += 1;
    }
    if c.get(i) == Some(&']') {
        i += 1;
    }
    while i < c.len() {
        if c[i] == '\\' && i + 1 < c.len() {
            i += 2;
            continue;
        }
        if c[i] == ']' {
            return Some(i + 1);
        }
        i += 1;
    }
    None
}

/// Returns byte length of `[...]` character class in UTF-8 string `s` starting at `[`.
fn class_end_bytes(s: &str) -> Option<usize> {
    let chars: Vec<char> = s.chars().collect();
    let len = class_end_chars(&chars)?;
    Some(chars[..len].iter().map(|c| c.len_utf8()).sum())
}

/// Expands top-level `{a,b,c}` brace alternations up to `limit` results.
fn expand_braces(pat: &str, limit: usize) -> Result<Vec<String>, String> {
    let mut work = vec![pat.to_owned()];
    let mut out = Vec::new();
    while let Some(cur) = work.pop() {
        if let Some((open, close, alts)) = find_brace_group(&cur) {
            let prefix = &cur[..open];
            let suffix = &cur[close + 1..];
            if work.len() + out.len() + alts.len() > limit {
                return Err(format!("glob brace expansion exceeds limit ({limit})"));
            }
            for alt in alts.into_iter().rev() {
                let mut next = String::with_capacity(prefix.len() + alt.len() + suffix.len());
                next.push_str(prefix);
                next.push_str(&alt);
                next.push_str(suffix);
                work.push(next);
            }
        } else {
            out.push(cur);
        }
    }
    Ok(out)
}

fn find_brace_group(s: &str) -> Option<(usize, usize, Vec<String>)> {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\' && i + 1 < b.len() {
            i += 1 + s[i + 1..].chars().next().map_or(1, char::len_utf8);
            continue;
        }
        if b[i] == b'['
            && let Some(len) = class_end_bytes(&s[i..])
        {
            i += len;
            continue;
        }
        if b[i] == b'{' {
            let open = i;
            let mut depth = 1usize;
            let mut j = i + 1;
            let mut parts = Vec::new();
            let mut part_start = j;
            while j < b.len() && depth > 0 {
                if b[j] == b'\\' && j + 1 < b.len() {
                    j += 1 + s[j + 1..].chars().next().map_or(1, char::len_utf8);
                    continue;
                }
                match b[j] {
                    b'{' => depth += 1,
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            parts.push(s[part_start..j].to_owned());
                            if parts.len() >= 2 {
                                return Some((open, j, parts));
                            }
                            break;
                        }
                    }
                    b',' if depth == 1 => {
                        parts.push(s[part_start..j].to_owned());
                        part_start = j + 1;
                    }
                    _ => {}
                }
                j += 1;
            }
        }
        i += 1;
    }
    None
}

/// Segment-aware UTF-8 glob matcher supporting `*`, `?`, `**`, `[abc]`/`[a-z]`/`[!a-z]`, and `\x`.
pub(crate) fn glob_match_path_ci(pat: &str, text: &str, ignore_case: bool) -> bool {
    let p_segs: Vec<&str> = pat.split('/').collect();
    let t_segs: Vec<&str> = text.split('/').collect();
    match_segments(&p_segs, &t_segs, ignore_case)
}

fn match_segments(p: &[&str], t: &[&str], ignore_case: bool) -> bool {
    // Iterative backtracking over `**` segments to avoid exponential recursion.
    // Note: trailing `/**` requires at least one child segment (`foo/**` does NOT match `foo`).
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star: Option<(usize, usize)> = None;
    while ti < t.len() {
        if pi < p.len() && p[pi] == "**" {
            // Collapse consecutive `**` segments.
            while pi + 1 < p.len() && p[pi + 1] == "**" {
                pi += 1;
            }
            star = Some((pi, ti));
            pi += 1;
        } else if pi < p.len() && match_segment(p[pi], t[ti], ignore_case) {
            pi += 1;
            ti += 1;
        } else if let Some((sp, st)) = star {
            ti = st + 1;
            star = Some((sp, ti));
            pi = sp + 1;
        } else {
            return false;
        }
    }
    pi == p.len()
}

#[inline]
fn char_eq(a: char, b: char, ignore_case: bool) -> bool {
    if ignore_case {
        a.eq_ignore_ascii_case(&b)
    } else {
        a == b
    }
}

/// UTF-8 character-level segment matcher (never splits multi-byte code points).
fn match_segment(p_str: &str, s_str: &str, ignore_case: bool) -> bool {
    let p: Vec<char> = p_str.chars().collect();
    let s: Vec<char> = s_str.chars().collect();
    let (mut pi, mut si) = (0usize, 0usize);
    let mut star: Option<(usize, usize)> = None;
    while si < s.len() {
        if pi < p.len() && p[pi] == '*' {
            star = Some((pi, si));
            pi += 1;
            continue;
        }
        let step = if pi >= p.len() {
            None
        } else if p[pi] == '?' {
            Some(1)
        } else if p[pi] == '[' {
            match match_char_class(&p[pi..], s[si], ignore_case) {
                Some((end, true)) => Some(end),
                Some((_, false)) => None,
                None => return false,
            }
        } else if p[pi] == '\\' && pi + 1 < p.len() {
            char_eq(p[pi + 1], s[si], ignore_case).then_some(2)
        } else {
            char_eq(p[pi], s[si], ignore_case).then_some(1)
        };
        if let Some(dp) = step {
            pi += dp;
            si += 1;
        } else if let Some((sp, ss)) = star {
            si = ss + 1;
            star = Some((sp, si));
            pi = sp + 1;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn match_char_class(p: &[char], ch: char, ignore_case: bool) -> Option<(usize, bool)> {
    let end = class_end_chars(p)?;
    let body = &p[1..end - 1];
    let (neg, body) = match body.first() {
        Some('!' | '^') => (true, &body[1..]),
        _ => (false, body),
    };
    let fold = |c: char| {
        if ignore_case {
            c.to_ascii_lowercase()
        } else {
            c
        }
    };
    let tc = fold(ch);
    let mut matched = false;
    let mut i = 0;
    while i < body.len() {
        let (lo, step) = if body[i] == '\\' && i + 1 < body.len() {
            (body[i + 1], 2)
        } else {
            (body[i], 1)
        };
        if i + step + 1 < body.len() && body[i + step] == '-' {
            let (hi, hstep) = if body[i + step + 1] == '\\' && i + step + 2 < body.len() {
                (body[i + step + 2], 2)
            } else {
                (body[i + step + 1], 1)
            };
            if tc >= fold(lo) && tc <= fold(hi) {
                matched = true;
            }
            i += step + 1 + hstep;
        } else {
            if tc == fold(lo) {
                matched = true;
            }
            i += step;
        }
    }
    Some((end, if neg { !matched } else { matched }))
}

pub(crate) fn has_positive_glob(globs: &[CompiledGlob]) -> bool {
    globs.iter().any(|g| !g.negated)
}

pub(crate) fn glob_list_matches(globs: &[CompiledGlob], rel: &str, fallback: bool) -> bool {
    for g in globs.iter().rev() {
        if g.matches_file_or_ancestor(rel) {
            return !g.negated;
        }
    }
    fallback
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GlobHit {
    None,
    Include,
    Exclude,
    DirMatch,
}

fn cli_glob_match_file(globs: &[CompiledGlob], rel: &str) -> GlobHit {
    for g in globs.iter().rev() {
        if g.matches(rel, false) {
            return if g.negated {
                GlobHit::Exclude
            } else {
                GlobHit::Include
            };
        }
        if g.dir_only && !g.negated && g.matches_dir_ancestor(rel) {
            return GlobHit::DirMatch;
        }
    }
    GlobHit::None
}

fn last_negated_dir(globs: &[CompiledGlob], rel: &str) -> bool {
    for g in globs.iter().rev() {
        if g.matches(rel, true) {
            return g.negated;
        }
    }
    false
}

fn cfg_dir_excluded(excludes: &[CompiledGlob], rel: &str) -> bool {
    if excludes.iter().any(|g| g.negated) {
        return false;
    }
    for g in excludes {
        if g.matches(rel, true) {
            return true;
        }
        if let Some(prefix) = g.raw.strip_suffix("/**")
            && let Ok(pg) = CompiledGlob::parse(prefix)
            && pg.matches(rel, true)
        {
            return true;
        }
    }
    false
}

struct IgnoreRule {
    glob: CompiledGlob,
    base: String,
}

fn trim_unescaped_trailing_spaces(line: &str) -> &str {
    let b = line.as_bytes();
    let mut end = b.len();
    while end > 0 && b[end - 1] == b' ' {
        let mut bs = 0usize;
        let mut k = end - 1;
        while k > 0 && b[k - 1] == b'\\' {
            bs += 1;
            k -= 1;
        }
        if bs % 2 == 1 {
            break;
        }
        end -= 1;
    }
    &line[..end]
}

fn load_ignore_file(path: &Path, base: &str, rules: &mut Vec<IgnoreRule>) {
    let Ok(text) = fs::read_to_string(path) else {
        return;
    };
    let s = text.strip_prefix('\u{FEFF}').unwrap_or(&text);
    for raw in s.lines() {
        let line = trim_unescaped_trailing_spaces(raw.trim_end_matches('\r'));
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Ok(glob) = CompiledGlob::parse(line) {
            rules.push(IgnoreRule {
                glob,
                base: base.to_owned(),
            });
        }
    }
}

fn load_dir_ignores(dir: &Path, base: &str, in_work_tree: bool, rules: &mut Vec<IgnoreRule>) {
    for (idx, name) in IGNORE_FILES.iter().enumerate() {
        // `.gitignore` is only honored inside a git work tree; `.ignore` / `.sturyignore` always.
        if idx == 0 && !in_work_tree {
            continue;
        }
        let p = dir.join(name);
        if p.is_file() {
            load_ignore_file(&p, base, rules);
        }
    }
}

fn is_ignored(rules: &[IgnoreRule], path: &str, is_dir: bool, ignore_case: bool) -> bool {
    for r in rules.iter().rev() {
        let rel = if r.base.is_empty() {
            path
        } else if let Some(rest) = path
            .strip_prefix(r.base.as_str())
            .and_then(|s| s.strip_prefix('/'))
        {
            rest
        } else {
            continue;
        };
        if r.glob.matches_with_case(rel, is_dir, ignore_case) {
            return !r.glob.negated;
        }
    }
    false
}

/// Reads `core.ignorecase` from a repo's git config file if set.
fn read_git_ignorecase(config_path: &Path) -> Option<bool> {
    let text = fs::read_to_string(config_path).ok()?;
    let mut in_core = false;
    for raw in text.lines() {
        let line = raw.trim();
        if line.starts_with('[') && line.ends_with(']') {
            in_core = line[1..line.len() - 1].trim().eq_ignore_ascii_case("core");
            continue;
        }
        if in_core
            && let Some((k, v)) = line.split_once('=')
            && k.trim().eq_ignore_ascii_case("ignorecase")
        {
            let val = v.split(['#', ';']).next().unwrap_or("").trim();
            if val.eq_ignore_ascii_case("true") {
                return Some(true);
            } else if val.eq_ignore_ascii_case("false") {
                return Some(false);
            }
        }
    }
    None
}

/// Returns whether the subcommand supports directory walking.
pub(crate) const fn can_walk_command(cmd: Subcommand) -> bool {
    matches!(
        cmd,
        Subcommand::Query
            | Subcommand::Validate
            | Subcommand::Fmt
            | Subcommand::Edit
            | Subcommand::Inspect
            | Subcommand::Schema(Some(super::args::SchemaSubcmd::Infer))
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntryKind {
    File,
    Dir,
    Other,
}

struct DirEntryItem {
    name: String,
    kind: EntryKind,
}

fn walk_before(a: &DirEntryItem, b: &DirEntryItem) -> std::cmp::Ordering {
    let n = a.name.len().min(b.name.len());
    let cmp = a.name.as_bytes()[..n].cmp(&b.name.as_bytes()[..n]);
    if cmp != std::cmp::Ordering::Equal {
        return cmp;
    }
    let after = |e: &DirEntryItem, idx: usize| -> i32 {
        if idx < e.name.len() {
            i32::from(e.name.as_bytes()[idx])
        } else if e.kind == EntryKind::Dir {
            i32::from(b'/')
        } else {
            -1
        }
    };
    after(a, n).cmp(&after(b, n))
}

struct Walker<'a> {
    globs: &'a [CompiledGlob],
    has_pos_glob: bool,
    from: Option<FormatId>,
    use_ignore: bool,
    ignore_case: bool,
    in_place: bool,
    cfg: Option<&'a ProjectConfig>,
    above_git: String,
    in_work_tree: bool,
    cfg_above: String,
    in_cfg_root: bool,
    ignores: Vec<IgnoreRule>,
    out: Vec<String>,
}

impl<'a> Walker<'a> {
    fn open_work_tree(&mut self, root: &Path) -> bool {
        let Ok(abs) = fs::canonicalize(root) else {
            return false;
        };
        let mut top = abs.as_path();
        let mut found = false;
        loop {
            if top.join(".git").exists() {
                found = true;
                break;
            }
            match top.parent() {
                Some(p) if p != top => top = p,
                _ => break,
            }
        }
        if !found {
            return false;
        }
        self.in_work_tree = true;
        self.above_git = abs
            .strip_prefix(top)
            .ok()
            .map(norm_slash_path)
            .unwrap_or_default();

        // Resolve .git dir (handles worktrees/submodules + linked worktree `commondir`).
        let dot_git = top.join(".git");
        let git_dir = if dot_git.is_file() {
            fs::read_to_string(&dot_git)
                .ok()
                .and_then(|s| {
                    s.trim()
                        .strip_prefix("gitdir:")
                        .map(|r| r.trim().to_owned())
                })
                .map(|named| {
                    let p = PathBuf::from(named);
                    if p.is_absolute() { p } else { top.join(p) }
                })
                .unwrap_or(dot_git)
        } else {
            dot_git
        };
        let common_dir = fs::read_to_string(git_dir.join("commondir"))
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .map(|rel| {
                let p = PathBuf::from(rel);
                if p.is_absolute() { p } else { git_dir.join(p) }
            })
            .unwrap_or_else(|| git_dir.clone());

        if let Some(ic) = read_git_ignorecase(&common_dir.join("config")) {
            self.ignore_case = ic;
        }
        let excl = common_dir.join("info").join("exclude");
        if excl.is_file() {
            load_ignore_file(&excl, "", &mut self.ignores);
        }
        if !self.above_git.is_empty() {
            load_dir_ignores(top, "", true, &mut self.ignores);
            let mut cur = top.to_path_buf();
            let mut prefix = String::new();
            let segs: Vec<&str> = self.above_git.split('/').collect();
            for (i, seg) in segs.iter().enumerate() {
                if !prefix.is_empty() {
                    prefix.push('/');
                }
                prefix.push_str(seg);
                if is_ignored(&self.ignores, &prefix, true, self.ignore_case) {
                    return true;
                }
                cur.push(seg);
                if i + 1 < segs.len() {
                    load_dir_ignores(&cur, &prefix, true, &mut self.ignores);
                }
            }
        }
        false
    }

    fn is_ignored(&self, sub: &str, is_dir: bool) -> bool {
        if !self.use_ignore || self.ignores.is_empty() {
            return false;
        }
        if self.in_work_tree && !self.above_git.is_empty() {
            let joined = join_rel(&self.above_git, sub);
            is_ignored(&self.ignores, &joined, is_dir, self.ignore_case)
        } else {
            is_ignored(&self.ignores, sub, is_dir, self.ignore_case)
        }
    }

    fn walk_dir(&mut self, dir: &Path, rel: &str, depth: usize) -> Result<(), E> {
        cancel::check_cancelled()?;
        if depth > MAX_WALK_DEPTH {
            return Ok(());
        }

        let rd = match fs::read_dir(dir) {
            Ok(rd) => rd,
            Err(_) => {
                // Keep unreadable directory path in output so caller reports a normal open error.
                self.out.push(dir.to_string_lossy().into_owned());
                return Ok(());
            }
        };

        // Pure `lstat` (`symlink_metadata`): never follow directory or file symlinks during walk.
        let mut entries = Vec::new();
        for item in rd.flatten() {
            let name = item.file_name().to_string_lossy().into_owned();
            let p = item.path();
            let Ok(lmeta) = fs::symlink_metadata(&p) else {
                continue;
            };
            let kind = if lmeta.file_type().is_symlink() {
                EntryKind::Other
            } else if lmeta.is_dir() {
                EntryKind::Dir
            } else if lmeta.is_file() {
                EntryKind::File
            } else {
                EntryKind::Other
            };
            entries.push(DirEntryItem { name, kind });
        }
        entries.sort_by(walk_before);

        let rules_mark = self.ignores.len();
        if self.use_ignore {
            let base = if self.in_work_tree {
                join_rel(&self.above_git, rel)
            } else {
                rel.to_owned()
            };
            load_dir_ignores(dir, &base, self.in_work_tree, &mut self.ignores);
        }

        for e in &entries {
            cancel::check_cancelled()?;
            if e.kind == EntryKind::Other {
                continue;
            }
            if e.kind == EntryKind::Dir && VCS_DIRS.contains(&e.name.as_str()) {
                continue;
            }
            let sub = join_rel(rel, &e.name);
            if e.kind == EntryKind::Dir {
                if self.is_ignored(&sub, true) || last_negated_dir(self.globs, &sub) {
                    continue;
                }
                if self.in_cfg_root
                    && let Some(cfg) = self.cfg
                    && !cfg.files.exclude.is_empty()
                {
                    let csub = join_rel(&self.cfg_above, &sub);
                    if cfg_dir_excluded(&cfg.files.exclude, &csub) {
                        continue;
                    }
                }
                let child = dir.join(&e.name);
                // Do not descend into `.dbsty/` database directories as plain files.
                if is_dbsty_dir(&child.to_string_lossy()) {
                    continue;
                }
                self.walk_dir(&child, &sub, depth + 1)?;
            } else {
                if self.is_ignored(&sub, false) {
                    continue;
                }
                let csub = if self.in_cfg_root {
                    join_rel(&self.cfg_above, &sub)
                } else {
                    String::new()
                };
                if self.in_cfg_root
                    && let Some(cfg) = self.cfg
                    && !cfg.files.exclude.is_empty()
                    && glob_list_matches(&cfg.files.exclude, &csub, false)
                {
                    continue;
                }
                let hit = cli_glob_match_file(self.globs, &sub);
                if !self.file_accepted(hit, &e.name, &csub) {
                    continue;
                }
                self.out
                    .push(dir.join(&e.name).to_string_lossy().into_owned());
            }
        }

        self.ignores.truncate(rules_mark);
        Ok(())
    }

    fn file_accepted(&self, hit: GlobHit, name: &str, cfg_rel: &str) -> bool {
        match hit {
            GlobHit::Include => return true,
            GlobHit::Exclude => return false,
            GlobHit::None if self.has_pos_glob => return false,
            GlobHit::None | GlobHit::DirMatch => {}
        }
        if !self.has_pos_glob
            && self.in_cfg_root
            && let Some(cfg) = self.cfg
            && !cfg.files.include.is_empty()
        {
            let fallback = !has_positive_glob(&cfg.files.include);
            if !glob_list_matches(&cfg.files.include, cfg_rel, fallback) {
                return false;
            }
        }
        if self.in_place && has_compression_suffix(name) {
            return false;
        }
        let detected = self
            .cfg
            .filter(|_| self.in_cfg_root)
            .and_then(|c| c.rule_format_for_rel(cfg_rel))
            .or_else(|| detect_format_from_path(Some(name)));
        let Some(fmt) = detected else {
            return false;
        };
        if let Some(want) = self.from {
            format_matches_from(fmt, want)
        } else {
            true
        }
    }
}

fn has_compression_suffix(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    low.ends_with(".gz")
        || low.ends_with(".gzip")
        || low.ends_with(".zst")
        || low.ends_with(".zstd")
        || low.ends_with(".lz4")
}

fn format_matches_from(file_fmt: FormatId, want: FormatId) -> bool {
    if file_fmt == want {
        return true;
    }
    matches!(
        (file_fmt, want),
        (FormatId::Json, FormatId::Jsonc | FormatId::Json5)
    )
}

fn join_rel(a: &str, b: &str) -> String {
    if a.is_empty() {
        b.to_owned()
    } else if b.is_empty() {
        a.to_owned()
    } else {
        format!("{a}/{b}")
    }
}

pub(crate) fn norm_slash_path(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

/// Expands `--files-from` (bounded) and recursively walks any directory arguments in `o.files`.
pub(crate) fn resolve_input_files(
    o: &mut CliOptions,
    cfg: Option<&ProjectConfig>,
) -> Result<(), E> {
    if !can_walk_command(o.subcommand) {
        return Ok(());
    }
    let mut named: Vec<String> = o.files.clone();
    if let Some(ref list_path) = o.files_from {
        let cap = o.max_memory.map_or(DEFAULT_FILES_FROM_MAX_BYTES, |m| {
            m.min(DEFAULT_FILES_FROM_MAX_BYTES)
        });
        let raw = if list_path == "-" {
            read_stream_bounded(&mut StdRead::new(io::stdin()), "<stdin>", cap)?
        } else {
            let f =
                File::open(list_path).map_err(|e| E::usage(format!("stury: {list_path}: {e}")))?;
            if let Ok(m) = f.metadata()
                && m.is_file()
                && !usize::try_from(m.len()).is_ok_and(|n| n <= cap)
            {
                return Err(E::runtime(format!(
                    "stury: {list_path}: exceeds --files-from size limit ({cap} bytes)"
                )));
            }
            read_stream_bounded(&mut StdRead::new(f), list_path, cap)?
        };
        let s = String::from_utf8_lossy(&raw);
        let s = s.strip_prefix('\u{FEFF}').unwrap_or(&s);
        let has_nul = raw.contains(&0);
        if has_nul {
            for item in s.split('\0') {
                if !item.is_empty() {
                    named.push(item.to_owned());
                }
            }
        } else {
            for line in s.lines() {
                let t = line.trim_end_matches('\r');
                if !t.is_empty() {
                    named.push(t.to_owned());
                }
            }
        }
        if list_path == "-" && named.iter().any(|p| p == "-") {
            return Err(E::usage(
                "stury: --files-from - reads the file list from stdin, which cannot also be an input",
            ));
        }
    }
    if named.is_empty() {
        return Ok(());
    }

    let has_dir = named
        .iter()
        .any(|p| p != "-" && !is_dbsty_dir(p) && Path::new(p).is_dir());
    if !has_dir && o.files_from.is_none() {
        return Ok(());
    }
    if o.in_place && has_dir && !o.recursive {
        return Err(E::usage(
            "stury: --in-place on a directory requires -r/--recursive",
        ));
    }

    let mut globs = Vec::with_capacity(o.globs.len());
    for pat in &o.globs {
        globs.push(
            CompiledGlob::parse(pat)
                .map_err(|m| E::usage(format!("stury: invalid glob '{pat}': {m}")))?,
        );
    }

    let default_ic = cfg!(any(target_os = "macos", target_os = "windows"));
    let mut walker = Walker {
        globs: &globs,
        has_pos_glob: has_positive_glob(&globs),
        from: o.from,
        use_ignore: !o.no_ignore,
        ignore_case: default_ic,
        in_place: o.in_place,
        cfg,
        above_git: String::new(),
        in_work_tree: false,
        cfg_above: String::new(),
        in_cfg_root: false,
        ignores: Vec::new(),
        out: Vec::with_capacity(named.len()),
    };

    for path in named {
        cancel::check_cancelled()?;
        let p = Path::new(&path);
        if path != "-" && !is_dbsty_dir(&path) && p.is_dir() {
            walker.ignores.clear();
            walker.above_git.clear();
            walker.in_work_tree = false;
            walker.cfg_above.clear();
            walker.in_cfg_root = false;
            walker.ignore_case = default_ic;
            if let Some(c) = cfg
                && let Some((crel, outside)) = c.path_rel(p)
                && !outside
            {
                walker.in_cfg_root = true;
                if crel != "." {
                    walker.cfg_above = crel;
                }
            }
            let skipped = if walker.use_ignore {
                walker.open_work_tree(p)
            } else {
                false
            };
            if !skipped {
                walker.walk_dir(p, "", 0)?;
            }
        } else {
            walker.out.push(path);
        }
    }

    o.files = walker.out;
    o.walked = true;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glob_wildcards_classes_utf8_and_double_star() {
        let g = CompiledGlob::parse("src/**/*.{json,yaml}").unwrap();
        assert!(g.matches("src/a.json", false));
        assert!(g.matches("src/sub/b.yaml", false));
        assert!(!g.matches("src/sub/c.toml", false));

        // `foo/**` must NOT match a file named `foo` itself.
        let ds = CompiledGlob::parse("foo/**").unwrap();
        assert!(!ds.matches("foo", false));
        assert!(ds.matches("foo/a.json", false));
        assert!(ds.matches("foo/sub/b.json", false));

        // UTF-8 multi-byte chars in `*`, `?`, `[...]`
        let u = CompiledGlob::parse("*é[α-ω]?.json").unwrap();
        assert!(u.matches("caféβx.json", false));
        assert!(!u.matches("caféZx.json", false));

        let c = CompiledGlob::parse("file_[0-9][!a-z].json").unwrap();
        assert!(c.matches("file_3X.json", false));
        assert!(!c.matches("file_3a.json", false));

        let q = CompiledGlob::parse("a?c.json").unwrap();
        assert!(q.matches("abc.json", false));
        assert!(!q.matches("abbc.json", false));

        let dir = CompiledGlob::parse("build/").unwrap();
        assert!(dir.matches("build", true));
        assert!(!dir.matches("build", false));
        assert!(dir.matches_file_or_ancestor("build/out.json"));
    }
}
