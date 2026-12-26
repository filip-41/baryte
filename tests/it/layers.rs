//! Enforces the exact acyclic per-layer module DAG, intra-format rules, ambient-I/O ban, and zero-global-state hygiene.

use std::fs;
use std::path::{Path, PathBuf};

/// Explicit per-layer allowed internal dependencies (acyclic bottom-up module DAG).
fn allowed_deps(layer: &str) -> Option<&'static [&'static str]> {
    match layer {
        "kern" => Some(&["kern"]),
        "host" => Some(&["host"]),
        "model" => Some(&["kern", "host", "model"]),
        "io" => Some(&["kern", "host", "model", "io"]),
        "formats" => Some(&["kern", "host", "model", "io", "formats"]),
        "ir" => Some(&["model", "ir"]),
        "engine" => Some(&["kern", "host", "model", "io", "ir", "engine"]),
        "lang" => Some(&["model", "ir", "lang"]),
        "ops" => Some(&[
            "host", "model", "io", "formats", "ir", "engine", "lang", "ops",
        ]),
        "api" => Some(&[
            "host",
            "model",
            "io",
            "formats",
            "ir",
            "engine",
            "lang",
            "ops",
            "serde_bridge",
            "api",
        ]),
        "serde_bridge" => Some(&["host", "model", "formats", "serde_bridge"]),
        "cli" => Some(&[
            "kern", "host", "model", "io", "formats", "ir", "engine", "lang", "ops", "api", "cli",
        ]),
        _ => None,
    }
}

fn is_layer(name: &str) -> bool {
    allowed_deps(name).is_some()
}

/// Only `dispatch` (the single format gateway) and `yaml -> json` (flow fast-path) are allowed across formats.
fn allowed_format_dep(from_fmt: &str, to_fmt: &str) -> bool {
    from_fmt == to_fmt || from_fmt == "dispatch" || (from_fmt == "yaml" && to_fmt == "json")
}

fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_rs(&p, out);
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

/// Strips `//` line comments, nested `/* ... */` block comments, and string literals while
/// preserving newlines so reported line numbers remain exact.
fn strip_comments_and_strings(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    let mut block_depth = 0usize;
    while i < bytes.len() {
        if block_depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                block_depth += 1;
                i += 2;
            } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                block_depth -= 1;
                i += 2;
            } else {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            block_depth = 1;
            i += 2;
            continue;
        }
        if (bytes[i] == b'r' || (bytes[i] == b'b' && i + 1 < bytes.len() && bytes[i + 1] == b'r'))
            && let Some(end_idx) = try_skip_raw_string(bytes, i)
        {
            for &b in &bytes[i..end_idx] {
                if b == b'\n' {
                    out.push('\n');
                }
            }
            out.push(' ');
            i = end_idx;
            continue;
        }
        if bytes[i] == b'"' {
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(bytes.len());
                    continue;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.push(' ');
            continue;
        }
        if bytes[i] == b'\'' {
            if i + 2 < bytes.len() && bytes[i + 1] != b'\\' && bytes[i + 2] == b'\'' {
                out.push(' ');
                i += 3;
                continue;
            }
            if i + 3 < bytes.len() && bytes[i + 1] == b'\\' && bytes[i + 3] == b'\'' {
                out.push(' ');
                i += 4;
                continue;
            }
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

fn try_skip_raw_string(bytes: &[u8], start: usize) -> Option<usize> {
    let mut j = if bytes[start] == b'b' {
        start + 2
    } else {
        start + 1
    };
    let mut hashes = 0usize;
    while j < bytes.len() && bytes[j] == b'#' {
        hashes += 1;
        j += 1;
    }
    if j >= bytes.len() || bytes[j] != b'"' {
        return None;
    }
    j += 1;
    while j < bytes.len() {
        if bytes[j] == b'"' {
            let mut k = 0;
            while k < hashes && j + 1 + k < bytes.len() && bytes[j + 1 + k] == b'#' {
                k += 1;
            }
            if k == hashes {
                return Some(j + 1 + hashes);
            }
        }
        j += 1;
    }
    Some(bytes.len())
}

fn line_at(src: &str, byte_offset: usize) -> usize {
    src[..byte_offset.min(src.len())]
        .bytes()
        .filter(|&b| b == b'\n')
        .count()
        + 1
}

/// Computes for each byte offset whether it falls inside an item/block annotated with `#[cfg(test)]`.
fn compute_test_mask(clean: &str) -> Vec<bool> {
    let bytes = clean.as_bytes();
    let mut mask = vec![false; bytes.len()];
    let mut i = 0;
    while i < bytes.len() {
        if clean[i..].starts_with("#[cfg(test)]") {
            let mut j = i + "#[cfg(test)]".len();
            loop {
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'#' {
                    let mut bracket = 0usize;
                    while j < bytes.len() {
                        if bytes[j] == b'[' {
                            bracket += 1;
                        } else if bytes[j] == b']' {
                            bracket = bracket.saturating_sub(1);
                            if bracket == 0 {
                                j += 1;
                                break;
                            }
                        }
                        j += 1;
                    }
                    continue;
                }
                break;
            }
            let mut depth = 0usize;
            let mut saw_brace = false;
            while j < bytes.len() {
                match bytes[j] {
                    b'{' => {
                        depth += 1;
                        saw_brace = true;
                    }
                    b'}' => {
                        depth = depth.saturating_sub(1);
                        if saw_brace && depth == 0 {
                            j += 1;
                            break;
                        }
                    }
                    b';' if !saw_brace => {
                        j += 1;
                        break;
                    }
                    _ => {}
                }
                j += 1;
            }
            for m in &mut mask[i..j.min(bytes.len())] {
                *m = true;
            }
            i = j;
        } else {
            i += 1;
        }
    }
    mask
}

fn take_ident(s: &str) -> (&str, &str) {
    let n = s
        .bytes()
        .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
        .count();
    (&s[..n], &s[n..])
}

/// Splits the contents of `{ ... }` (starting right after `{`) at top-level commas up to its
/// matching `}`.
fn split_brace_items(s: &str) -> Vec<&str> {
    let mut items = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                if depth == 0 {
                    let tail = s[start..idx].trim();
                    if !tail.is_empty() {
                        items.push(tail);
                    }
                    return items;
                }
                depth -= 1;
            }
            ',' if depth == 0 => {
                let piece = s[start..idx].trim();
                if !piece.is_empty() {
                    items.push(piece);
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        items.push(tail);
    }
    items
}

/// Recursively expands a path/use-tree suffix (e.g. `formats::{json, xml::Foo}` or
/// `{formats::{json, xml}, super::xml}`) into concrete path segment lists.
/// Handles nested `super` segments inside braces by popping `cur`; sets `*overflow = true` if a
/// `super` pops past the crate root.
fn expand_path_tree(
    mut s: &str,
    prefix: &[String],
    out: &mut Vec<Vec<String>>,
    overflow: &mut bool,
) {
    let mut cur = prefix.to_vec();
    loop {
        s = s.trim_start();
        if let Some(after_brace) = s.strip_prefix('{') {
            for item in split_brace_items(after_brace) {
                expand_path_tree(item, &cur, out, overflow);
            }
            return;
        }
        let (ident, rest) = take_ident(s);
        if ident.is_empty() {
            if !cur.is_empty() {
                out.push(cur);
            }
            return;
        }
        if ident == "super" {
            if cur.pop().is_none() {
                *overflow = true;
                return;
            }
        } else if ident != "self" {
            cur.push(ident.to_owned());
        }
        let rest = rest.trim_start();
        if let Some(after_colons) = rest.strip_prefix("::") {
            s = after_colons;
        } else {
            if !cur.is_empty() {
                out.push(cur);
            }
            return;
        }
    }
}

fn is_ident_boundary_before(clean: &str, abs: usize) -> bool {
    if abs == 0 {
        return true;
    }
    let b = clean.as_bytes()[abs - 1];
    !(b.is_ascii_alphanumeric() || b == b'_' || b == b':')
}

/// Like `is_ident_boundary_before`, but also allows root-qualified `::std::...`.
fn is_root_or_word_boundary_before(clean: &str, abs: usize) -> bool {
    if is_ident_boundary_before(clean, abs) {
        return true;
    }
    abs >= 2 && &clean.as_bytes()[abs - 2..abs] == b"::" && is_ident_boundary_before(clean, abs - 2)
}

/// Computes inline `mod <name> { ... }` stack at `target_pos` so `super::` inside inline modules
/// resolves to the true module path rather than the enclosing file path.
fn inline_mod_segments_at(clean: &str, file_segs: &[String], target_pos: usize) -> Vec<String> {
    let bytes = clean.as_bytes();
    let mut brace_depth = 0usize;
    let mut mod_stack: Vec<(String, usize)> = Vec::new();
    let mut i = 0usize;
    let limit = target_pos.min(bytes.len());
    while i < limit {
        match bytes[i] {
            b'{' => {
                brace_depth += 1;
                i += 1;
            }
            b'}' => {
                brace_depth = brace_depth.saturating_sub(1);
                while mod_stack.last().is_some_and(|&(_, d)| d == brace_depth) {
                    mod_stack.pop();
                }
                i += 1;
            }
            b'm' if clean[i..].starts_with("mod")
                && is_ident_boundary_before(clean, i)
                && bytes.get(i + 3).is_some_and(|b| b.is_ascii_whitespace()) =>
            {
                let mut j = i + 3;
                while j < limit && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let (name, rest) = take_ident(&clean[j..]);
                let after_name = j + name.len();
                if !name.is_empty() && rest.trim_start().starts_with('{') {
                    let open_brace = after_name + (rest.len() - rest.trim_start().len());
                    if open_brace < limit {
                        mod_stack.push((name.to_owned(), brace_depth));
                        brace_depth += 1;
                        i = open_brace + 1;
                        continue;
                    }
                }
                i += 3;
            }
            _ => i += 1,
        }
    }
    let mut full = file_segs.to_vec();
    for (name, _) in mod_stack {
        full.push(name);
    }
    full
}

/// Normalizes a `src/`-relative path to forward slashes so checks behave identically on Windows.
fn normalize_rel(rel: &Path) -> String {
    rel.to_string_lossy().replace('\\', "/")
}

/// Computes module path components for a normalized source path under `src/`, e.g. `formats/json/parser.rs` -> `["formats", "json", "parser"]`.
fn module_segments(rel_norm: &str) -> Vec<String> {
    let mut segs: Vec<String> = rel_norm
        .split('/')
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    if let Some(last) = segs.last_mut() {
        if last == "mod.rs" || last == "lib.rs" || last == "main.rs" {
            segs.pop();
        } else if let Some(stem) = last.strip_suffix(".rs") {
            *last = stem.to_owned();
        }
    }
    segs
}

struct LayerCtx<'a> {
    rel: &'a str,
    top: &'a str,
    allowed: &'a [&'static str],
    cur_fmt: Option<&'a str>,
}

fn check_resolved_path(
    ctx: &LayerCtx<'_>,
    line: usize,
    path: &[String],
    via: &str,
    violations: &mut Vec<String>,
) {
    let Some(target) = path.first().map(String::as_str) else {
        return;
    };
    if is_layer(target) && !ctx.allowed.contains(&target) {
        violations.push(format!(
            "{}:{line}: {via} from `{}` into `{target}` violates DAG (allowed: {:?})",
            ctx.rel, ctx.top, ctx.allowed
        ));
    }
    if let Some(from_fmt) = ctx.cur_fmt
        && target == "formats"
        && let Some(to_fmt) = path.get(1).map(String::as_str)
        && !allowed_format_dep(from_fmt, to_fmt)
    {
        violations.push(format!(
            "{}:{line}: {via} from format `{from_fmt}` into sibling format `{to_fmt}`",
            ctx.rel
        ));
    }
}

fn is_forbidden_std_path(path: &[String]) -> bool {
    let first = path.first().map(String::as_str).unwrap_or("");
    let second = path.get(1).map(String::as_str).unwrap_or("");
    matches!(
        first,
        "fs" | "net" | "env" | "process" | "thread" | "os" | "time" | "hash" | "collections"
    ) || (first == "io" && (second.is_empty() || matches!(second, "stdin" | "stdout" | "stderr")))
}

/// Checks a single source file's content against the module DAG, ambient-I/O ban, and global-state rules.
fn check_source_file(rel: &Path, raw: &str, violations: &mut Vec<String>) {
    let rel_norm = normalize_rel(rel);
    let rel_str = rel_norm.as_str();
    let is_main = rel_str == "main.rs";
    let is_lib = rel_str == "lib.rs";
    let segs = module_segments(rel_str);
    let top = segs.first().map(String::as_str);

    // 0. Reject undeclared top-level files/modules outside the 12-layer DAG.
    if !is_main && !is_lib {
        match top {
            Some(t) if allowed_deps(t).is_some() => {}
            _ => {
                violations.push(format!(
                    "{rel_str}:1: undeclared top-level module outside the 12-layer DAG",
                ));
                return;
            }
        }
    }

    let clean = strip_comments_and_strings(raw);
    let test_mask = compute_test_mask(&clean);

    // 0b. Ban `#[path = ...]` and `extern crate self` DAG bypasses outside `#[cfg(test)]`.
    {
        let mut pos = 0;
        while let Some(rel_pos) = clean[pos..].find('#') {
            let abs = pos + rel_pos;
            if !test_mask[abs] {
                let rest = clean[abs + 1..].trim_start();
                if let Some(in_br) = rest.strip_prefix('[') {
                    let in_br = in_br.trim_start();
                    if let Some(after_path) = in_br.strip_prefix("path")
                        && after_path.trim_start().starts_with('=')
                    {
                        violations.push(format!(
                            "{rel_str}:{}: forbidden `#[path = ...]` module bypass",
                            line_at(&clean, abs)
                        ));
                    }
                }
            }
            pos = abs + 1;
        }
        let mut pos = 0;
        while let Some(rel_pos) = clean[pos..].find("extern") {
            let abs = pos + rel_pos;
            if !test_mask[abs] && is_ident_boundary_before(&clean, abs) {
                let r1 = clean[abs + 6..].trim_start();
                if let Some(r2) = r1.strip_prefix("crate")
                    && r2.starts_with(char::is_whitespace)
                    && r2.trim_start().starts_with("self")
                {
                    violations.push(format!(
                        "{rel_str}:{}: forbidden `extern crate self` DAG bypass",
                        line_at(&clean, abs)
                    ));
                }
            }
            pos = abs + 6;
        }
    }

    // 1. Layer DAG + intra-format rules (applies to every layer module).
    if let Some(top_layer) = top
        && let Some(allowed) = allowed_deps(top_layer)
    {
        let ctx = LayerCtx {
            rel: rel_str,
            top: top_layer,
            allowed,
            cur_fmt: if top_layer == "formats" {
                segs.get(1).map(String::as_str)
            } else {
                None
            },
        };

        // 1a. `crate::...` references (arbitrary nested brace trees).
        let mut pos = 0;
        while let Some(rel_pos) = clean[pos..].find("crate::") {
            let abs = pos + rel_pos;
            if is_ident_boundary_before(&clean, abs) {
                let mut paths = Vec::new();
                let mut ovf = false;
                expand_path_tree(&clean[abs + 7..], &[], &mut paths, &mut ovf);
                let line = line_at(&clean, abs);
                for path in paths {
                    check_resolved_path(&ctx, line, &path, "import", violations);
                }
            }
            pos = abs + 7;
        }

        // 1b. `super::...` escapes (tracking inline `mod` nesting and nested `super::` inside braces).
        let mut pos = 0;
        while let Some(rel_pos) = clean[pos..].find("super::") {
            let abs = pos + rel_pos;
            if is_ident_boundary_before(&clean, abs) {
                let eff_segs = inline_mod_segments_at(&clean, &segs, abs);
                let mut paths = Vec::new();
                let mut ovf = false;
                expand_path_tree(&clean[abs..], &eff_segs, &mut paths, &mut ovf);
                let line = line_at(&clean, abs);
                if ovf {
                    violations.push(format!(
                        "{rel_str}:{line}: `super::` depth exceeds module depth ({})",
                        eff_segs.len()
                    ));
                }
                for path in paths {
                    check_resolved_path(&ctx, line, &path, "`super::` escape", violations);
                }
            }
            pos = abs + 7;
        }
    }

    // 2. Ambient OS I/O, clock, entropy, std-alias & stdio-macro ban outside `host`, `cli`, `main.rs`, and `#[cfg(test)]`.
    let allow_ambient_io = is_main || matches!(top, Some("host" | "cli"));
    if !allow_ambient_io {
        let mut pos = 0;
        while let Some(r) = clean[pos..].find("std::") {
            let abs = pos + r;
            if !test_mask[abs] && is_root_or_word_boundary_before(&clean, abs) {
                let mut paths = Vec::new();
                let mut ovf = false;
                expand_path_tree(&clean[abs + 5..], &[], &mut paths, &mut ovf);
                let line = line_at(&clean, abs);
                for path in paths {
                    if is_forbidden_std_path(&path) {
                        violations.push(format!(
                            "{rel_str}:{line}: forbidden ambient OS access (`std::{}`) outside `host`/`cli`",
                            path.join("::")
                        ));
                    }
                }
            }
            pos = abs + 5;
        }
        // Ban `use std as ...` and `extern crate std` aliasing.
        let mut pos = 0;
        while let Some(r) = clean[pos..].find("std") {
            let abs = pos + r;
            let after = clean.as_bytes().get(abs + 3).copied().unwrap_or(0);
            if !test_mask[abs]
                && is_root_or_word_boundary_before(&clean, abs)
                && !(after.is_ascii_alphanumeric() || after == b'_' || after == b':')
            {
                let before = clean[..abs].trim_end();
                let rest = clean[abs + 3..].trim_start();
                if (before.ends_with("use") || before.ends_with("crate"))
                    && (rest.starts_with("as ") || rest.starts_with(';'))
                {
                    violations.push(format!(
                        "{rel_str}:{}: forbidden `std` crate import/alias outside `host`/`cli`",
                        line_at(&clean, abs)
                    ));
                }
            }
            pos = abs + 3;
        }
        // Ban unqualified ambient stdio macros (`println!`, `eprintln!`, `print!`, `eprint!`, `dbg!`).
        for mac in ["println", "eprintln", "print", "eprint", "dbg"] {
            let mut pos = 0;
            while let Some(r) = clean[pos..].find(mac) {
                let abs = pos + r;
                if !test_mask[abs]
                    && is_root_or_word_boundary_before(&clean, abs)
                    && clean[abs + mac.len()..].trim_start().starts_with('!')
                {
                    violations.push(format!(
                        "{rel_str}:{}: forbidden ambient stdio macro (`{mac}!`) outside `host`/`cli`",
                        line_at(&clean, abs)
                    ));
                }
                pos = abs + mac.len();
            }
        }
    }

    // 3. Global mutable state check outside `cli`/`main.rs` and `#[cfg(test)]` (includes `src/lib.rs`).
    let allow_globals = is_main || top == Some("cli");
    if !allow_globals && (is_lib || top.is_some()) {
        // Whitespace- and path-tolerant `thread_local!` check (`std::thread_local!` / `::std::thread_local!`).
        let mut p = 0;
        while let Some(r) = clean[p..].find("thread_local") {
            let abs = p + r;
            let prev_ok = abs == 0
                || !(clean.as_bytes()[abs - 1].is_ascii_alphanumeric()
                    || clean.as_bytes()[abs - 1] == b'_');
            if !test_mask[abs] && prev_ok && clean[abs + 12..].trim_start().starts_with('!') {
                violations.push(format!(
                    "{rel_str}:{}: forbidden global/thread-local mutable state (`thread_local!`)",
                    line_at(&clean, abs)
                ));
            }
            p = abs + 12;
        }

        // Whitespace-tolerant `static mut` + full-statement mutable-wrapper `static` check.
        let mut p = 0;
        while let Some(r) = clean[p..].find("static") {
            let abs = p + r;
            let prev_ok = abs == 0
                || !(clean.as_bytes()[abs - 1].is_ascii_alphanumeric()
                    || clean.as_bytes()[abs - 1] == b'_'
                    || clean.as_bytes()[abs - 1] == b'\'');
            let after_kw = clean.as_bytes().get(abs + 6).copied().unwrap_or(0);
            if prev_ok && after_kw.is_ascii_whitespace() && !test_mask[abs] {
                let rest = clean[abs + 6..].trim_start();
                if let Some(after_mut) = rest.strip_prefix("mut")
                    && after_mut.starts_with(char::is_whitespace)
                {
                    violations.push(format!(
                        "{rel_str}:{}: forbidden global mutable state (`static mut`)",
                        line_at(&clean, abs)
                    ));
                }
                let stmt = rest.split(';').next().unwrap_or("");
                for bad in [
                    "OnceLock",
                    "LazyLock",
                    "OnceCell",
                    "Once",
                    "Mutex",
                    "RwLock",
                    "Condvar",
                    "Barrier",
                    "Atomic",
                    "RefCell",
                    "UnsafeCell",
                    "Cell",
                    "SyncLock",
                ] {
                    if stmt.contains(bad) {
                        violations.push(format!(
                            "{rel_str}:{}: forbidden mutable `static` using `{bad}`",
                            line_at(&clean, abs)
                        ));
                    }
                }
            }
            p = abs + 6;
        }
    }

    // 4. Ban downward/cross-layer feature gates across layers 1–8 and `serde_bridge`.
    let banned_gates: &[&str] = match top {
        Some("kern" | "host" | "model" | "io" | "formats") => &[
            "feature = \"query-",
            "feature = \"engine-",
            "feature = \"lang-",
            "feature = \"ops-",
            "feature = \"cli\"",
            "feature = \"serde\"",
            "feature = \"derive\"",
        ],
        Some("ir" | "engine" | "lang") => &[
            "feature = \"cli\"",
            "feature = \"ops-",
            "feature = \"fmt-",
            "feature = \"serde\"",
            "feature = \"derive\"",
        ],
        Some("serde_bridge") => &[
            "feature = \"cli\"",
            "feature = \"ops-",
            "feature = \"query-",
            "feature = \"engine-",
            "feature = \"lang-",
        ],
        _ => &[],
    };
    if !banned_gates.is_empty() {
        for (idx, line_str) in raw.lines().enumerate() {
            let trimmed = line_str.trim();
            if trimmed.starts_with("//") {
                continue;
            }
            for prefix in banned_gates {
                if trimmed.contains(prefix) {
                    violations.push(format!(
                        "{rel_str}:{}: forbidden downward feature gate `{prefix}...` in layer `{}`",
                        idx + 1,
                        top.unwrap_or("")
                    ));
                }
            }
        }
    }
}

#[test]
fn enforce_module_dag_and_hygiene() {
    let src_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs(&src_root, &mut files);
    files.sort();
    assert!(!files.is_empty());

    let mut violations = Vec::new();
    for path in files {
        let rel = path.strip_prefix(&src_root).unwrap();
        let raw = fs::read_to_string(&path).expect("read src file");
        check_source_file(rel, &raw, &mut violations);
    }

    assert!(
        violations.is_empty(),
        "layer/hygiene violations:\n{}",
        violations.join("\n")
    );
}

#[test]
fn layer_checker_catches_all_bypass_vectors() {
    let mut v1 = Vec::new();
    check_source_file(
        Path::new("formats/toml/mod.rs"),
        "use crate::{formats::{json, xml}};\n",
        &mut v1,
    );
    assert_eq!(v1.len(), 2, "nested crate brace escape: {v1:?}");

    let mut v2 = Vec::new();
    check_source_file(
        Path::new("formats/toml/mod.rs"),
        "use super::super::formats::xml;\nuse super::{xml, json};\n",
        &mut v2,
    );
    assert_eq!(v2.len(), 3, "sibling format super escapes: {v2:?}");

    // Inline `mod inner { use super::super::...; }` escapes.
    let mut v3 = Vec::new();
    check_source_file(
        Path::new("kern/mod.rs"),
        "mod inner { use super::super::formats::json; }\n",
        &mut v3,
    );
    assert_eq!(v3.len(), 1, "inline mod super layer escape: {v3:?}");

    let mut v4 = Vec::new();
    check_source_file(
        Path::new("formats/json/mod.rs"),
        "mod inner { use super::super::xml; }\n",
        &mut v4,
    );
    assert_eq!(v4.len(), 1, "inline mod super sibling escape: {v4:?}");

    // Root-qualified `::std::...` and brace-grouped `std::{fs, thread, io::stdin, time::Instant}`.
    let mut v5 = Vec::new();
    check_source_file(
        Path::new("formats/json/parser.rs"),
        "fn a() { let _ = ::std::fs::read(\"x\"); }\nuse std::{thread, io::stdin, time::Instant, hash::RandomState};\n",
        &mut v5,
    );
    assert_eq!(v5.len(), 5, "root/brace std ambient OS access: {v5:?}");

    // Undeclared top-level module, `#[path = ...]`, `extern crate self`, whitespace `static  mut` / `Once`.
    let mut v6 = Vec::new();
    check_source_file(Path::new("util.rs"), "pub fn x() {}\n", &mut v6);
    assert_eq!(v6.len(), 1, "undeclared top-level module: {v6:?}");

    let mut v7 = Vec::new();
    check_source_file(
        Path::new("lib.rs"),
        "#[path = \"formats/json/mod.rs\"] mod cheat;\nextern crate self as stury;\nstatic  mut X: u8 = 0;\nstatic O: std::sync::Once = std::sync::Once::new();\nthread_local ! { static T: u8 = 0; }\n",
        &mut v7,
    );
    assert_eq!(
        v7.len(),
        5,
        "bypass directives and whitespace globals: {v7:?}"
    );

    let mut v8 = Vec::new();
    check_source_file(
        Path::new("model/mod.rs"),
        "#[cfg(test)] fn helper() {}\nstatic BAD: AtomicU64 = AtomicU64::new(0);\n",
        &mut v8,
    );
    assert_eq!(
        v8.len(),
        1,
        "cfg(test) on fn must not mask later static: {v8:?}"
    );

    // Qualified `std::thread_local!`, grouped `super::{super::...}`, std module/alias/stdio, newtype static.
    let mut v9 = Vec::new();
    check_source_file(
        Path::new("kern/json/mod.rs"),
        "use super::{super::formats::json};\nstd::thread_local! { static T: u8 = 0; }\n",
        &mut v9,
    );
    assert_eq!(v9.len(), 2, "grouped super + std::thread_local!: {v9:?}");

    let mut v10 = Vec::new();
    check_source_file(
        Path::new("formats/json/parser.rs"),
        "use super::{super::xml};\nuse std::os::unix;\nuse std as s;\nfn p() { println!(\"hi\"); }\nstatic G: W = W(AtomicUsize::new(0));\n",
        &mut v10,
    );
    assert_eq!(
        v10.len(),
        5,
        "grouped sibling super, std::os, std alias, println!, newtype static: {v10:?}"
    );

    // Engine -> formats is unconditionally banned (including `engine/vm -> formats::json`), and
    // downward/cross-layer feature gates across layers 1–8 are banned.
    let mut v11 = Vec::new();
    check_source_file(
        Path::new("engine/pipeline/mod.rs"),
        "use crate::formats::csv::CsvSource;\n",
        &mut v11,
    );
    check_source_file(
        Path::new("engine/vm/jq_exec.rs"),
        "use crate::formats::json::parse;\n",
        &mut v11,
    );
    check_source_file(
        Path::new("formats/json/mod.rs"),
        "#[cfg(feature = \"query-core\")]\nfn bad() {}\n",
        &mut v11,
    );
    check_source_file(
        Path::new(r"model\columnar\batch.rs"),
        "#[cfg(feature = \"cli\")]\nfn bad() {}\n",
        &mut v11,
    );
    check_source_file(
        Path::new("ir/expr.rs"),
        "#[cfg(feature = \"cli\")]\nfn bad() {}\n",
        &mut v11,
    );
    check_source_file(
        Path::new("engine/vm/jq_exec.rs"),
        "#[cfg(feature = \"fmt-json\")]\nfn bad() {}\n",
        &mut v11,
    );
    check_source_file(
        Path::new("lang/sq/mod.rs"),
        "#[cfg(feature = \"ops-query\")]\nfn bad() {}\n",
        &mut v11,
    );
    assert_eq!(
        v11.len(),
        7,
        "engine->formats and layer 1-8 downward feature gate checks (including Windows backslash paths): {v11:?}"
    );
}
