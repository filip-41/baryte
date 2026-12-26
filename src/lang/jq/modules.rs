//! Explicit capability-driven jq module linker (`ModuleLoader`, search path resolution, path
//! validation, cycle detection, `import`/`include`, data imports, and `modulemeta`).

use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::vec::Vec;

use super::ast::*;
use super::parse::{parse_program, write_json_escaped};
use super::{JqCompileOptions, JqError, JqErrorKind};

/// Maximum transitive module import nesting depth.
const MAX_MODULE_IMPORT_DEPTH: usize = 64;

use crate::lang::ModuleLoader;

/// Linked module function definition with optional namespace prefix (`alias::name` or `name`).
#[derive(Debug, Clone)]
pub(crate) struct LinkedDef {
    pub qualified_name: String,
    pub decl: DefDecl,
    /// Source text & file name for `$__loc__` and diagnostics inside this module.
    pub file: String,
    pub src: String,
    /// Namespace prefix of the module defining this function (for unqualified internal calls).
    pub own_ns: Option<String>,
    /// Aliases imported inside this module (`local_alias -> resolved_ns`).
    pub visible_aliases: Vec<(String, String)>,
}

/// Linked module JSON or raw data import (`import "data" as $d;`).
#[derive(Debug, Clone)]
pub(crate) struct LinkedData {
    pub var_names: Vec<String>,
    pub raw_text: bool,
    pub content: String,
}

/// Output of linking all transitive `import` / `include` directives of a jq program.
#[derive(Debug, Clone, Default)]
pub(crate) struct LinkedModules {
    pub imports: Vec<String>,
    pub defs: Vec<LinkedDef>,
    pub data: Vec<LinkedData>,
    pub module_meta: Vec<(String, String)>,
}

pub(crate) fn link_modules(
    root: &ParsedProgram,
    root_src: &str,
    root_file: &str,
    opts: &JqCompileOptions<'_>,
    max_depth: usize,
) -> Result<LinkedModules, JqError> {
    let mut out = LinkedModules::default();
    if root.imports.is_empty() {
        return Ok(out);
    }
    let mut active_stack = BTreeSet::new();
    let mut ns_counter = 0u32;
    let norm_root_file = normalize_host_path(root_file);
    let base_dir = parent_dir(&norm_root_file);
    let _ = link_import_list(
        &root.imports,
        root_src,
        root_file,
        base_dir,
        None,
        opts,
        max_depth,
        0,
        &mut active_stack,
        &mut ns_counter,
        &mut out,
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn link_import_list(
    imports: &[ImportDecl],
    src: &str,
    file: &str,
    cur_dir: &str,
    enclosing_ns: Option<&str>,
    opts: &JqCompileOptions<'_>,
    max_depth: usize,
    import_depth: usize,
    active_stack: &mut BTreeSet<String>,
    ns_counter: &mut u32,
    out: &mut LinkedModules,
) -> Result<Vec<(String, String)>, JqError> {
    let mut local_aliases: Vec<(String, String)> = Vec::new();
    for imp in imports {
        if import_depth >= MAX_MODULE_IMPORT_DEPTH {
            return Err(JqError::at(
                src,
                file,
                imp.offset,
                JqErrorKind::Depth,
                "module import recursion depth limit exceeded",
            ));
        }
        validate_module_path(&imp.path, src, file, imp.offset)?;
        let (opt_search, optional, raw) = extract_import_meta(imp.meta.as_ref());
        let search_dirs = build_search_dirs(
            cur_dir,
            opt_search.as_deref(),
            opts.search_paths,
            src,
            file,
            imp.offset,
        )?;
        let ext = if imp.is_data { "json" } else { "jq" };

        let resolved = find_module_file(&imp.path, ext, &search_dirs, opts.loader);
        let Some((resolved_path, content)) = resolved else {
            if optional {
                continue;
            }
            return Err(JqError::at(
                src,
                file,
                imp.offset,
                JqErrorKind::Module,
                alloc::format!("module not found: {}", imp.path),
            ));
        };

        let canon_path = normalize_path(&resolved_path);
        out.imports.push(resolved_path.clone());

        if imp.is_data {
            let alias = imp.alias.as_deref().unwrap_or("");
            let mut var_names = Vec::new();
            if let Some(ns) = enclosing_ns {
                var_names.push(alloc::format!("{ns}::{alias}"));
                var_names.push(alloc::format!("{ns}::{alias}::{alias}"));
            } else {
                var_names.push(String::from(alias));
                var_names.push(alloc::format!("{alias}::{alias}"));
            }
            out.data.push(LinkedData {
                var_names,
                raw_text: raw,
                content,
            });
            continue;
        }

        if !active_stack.insert(canon_path.clone()) {
            return Err(JqError::at(
                src,
                file,
                imp.offset,
                JqErrorKind::Module,
                alloc::format!("circular import of {resolved_path}"),
            ));
        }

        let parsed = parse_program(&content, &resolved_path, max_depth)?;
        if !parsed.is_library_only {
            active_stack.remove(&canon_path);
            return Err(JqError::at(
                &content,
                &resolved_path,
                0,
                JqErrorKind::Module,
                "library should only have function definitions, not a main expression",
            ));
        }
        if let Some(meta_json) = &parsed.module_meta_json {
            out.module_meta.push((imp.path.clone(), meta_json.clone()));
        }

        // Compute unique internal namespace for this module if imported with an alias.
        let mod_ns = if let Some(alias) = &imp.alias {
            if enclosing_ns.is_none() {
                alias.clone()
            } else {
                *ns_counter += 1;
                alloc::format!("__mod{}_{alias}", *ns_counter)
            }
        } else {
            enclosing_ns.map(String::from).unwrap_or_default()
        };
        if let Some(alias) = &imp.alias {
            local_aliases.push((alias.clone(), mod_ns.clone()));
        }

        let child_dir = parent_dir(&canon_path);
        let child_aliases = link_import_list(
            &parsed.imports,
            &content,
            &resolved_path,
            child_dir,
            if mod_ns.is_empty() {
                None
            } else {
                Some(&mod_ns)
            },
            opts,
            max_depth,
            import_depth + 1,
            active_stack,
            ns_counter,
            out,
        )?;
        active_stack.remove(&canon_path);

        // Extract top-level `def` declarations from `parsed.body`.
        let mut cur = &parsed.body;
        let mut mod_defs = Vec::new();
        while let ExprKind::Def { decl, rest } = &cur.kind {
            mod_defs.push((**decl).clone());
            cur = rest;
        }
        for decl in mod_defs {
            let qualified_name = if mod_ns.is_empty() {
                decl.name.clone()
            } else {
                alloc::format!("{mod_ns}::{}", decl.name)
            };
            out.defs.push(LinkedDef {
                qualified_name,
                decl,
                file: resolved_path.clone(),
                src: content.clone(),
                own_ns: (!mod_ns.is_empty()).then(|| mod_ns.clone()),
                visible_aliases: child_aliases.clone(),
            });
        }
    }
    Ok(local_aliases)
}

fn validate_module_path(path: &str, src: &str, file: &str, off: usize) -> Result<(), JqError> {
    crate::lang::validate_module_rel_path(path)
        .map_err(|msg| JqError::at(src, file, off, JqErrorKind::Module, msg))?;
    let mut prev: Option<&str> = None;
    for part in path.split('/') {
        if !part.is_empty() && part != "." && prev == Some(part) {
            return Err(JqError::at(
                src,
                file,
                off,
                JqErrorKind::Module,
                alloc::format!("module names must not have equal consecutive components: {path}"),
            ));
        }
        prev = Some(part);
    }
    Ok(())
}

fn extract_import_meta(meta: Option<&Expr>) -> (Option<String>, bool, bool) {
    let mut search = None;
    let mut optional = false;
    let mut raw = false;
    if let Some(Expr {
        kind: ExprKind::Object(entries),
        ..
    }) = meta
    {
        for ent in entries {
            let k = match &ent.key {
                ObjKey::Ident(s) => s.as_str(),
                ObjKey::Expr(Expr {
                    kind: ExprKind::Str(s),
                    ..
                }) => s.as_str(),
                _ => continue,
            };
            match (k, ent.value.as_ref().map(|e| &e.kind)) {
                ("search", Some(ExprKind::Str(s))) => search = Some(s.clone()),
                ("optional", Some(ExprKind::Bool(b))) => optional = *b,
                ("raw", Some(ExprKind::Bool(b))) => raw = *b,
                _ => {}
            }
        }
    }
    (search, optional, raw)
}

fn normalize_host_path(path: &str) -> String {
    if path.contains('\\') {
        normalize_path(&path.replace('\\', "/"))
    } else {
        normalize_path(path)
    }
}

fn has_drive_prefix(path: &str) -> bool {
    let b = path.as_bytes();
    b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':'
}

fn parent_dir(path: &str) -> &str {
    if path.starts_with('<') {
        return "";
    }
    path.rfind('/').map_or("", |idx| &path[..idx])
}

fn join_path(base: &str, rel: &str) -> String {
    let mut rel_clean = rel;
    while let Some(rest) = rel_clean.strip_prefix("./") {
        rel_clean = rest;
    }
    if base.is_empty() {
        String::from(rel_clean)
    } else if rel_clean.is_empty() {
        String::from(base)
    } else {
        alloc::format!(
            "{}/{}",
            base.trim_end_matches('/'),
            rel_clean.trim_start_matches('/')
        )
    }
}

fn normalize_path(path: &str) -> String {
    let (prefix, rest) = if let Some(r) = path.strip_prefix('/') {
        ("/", r)
    } else if has_drive_prefix(path) {
        let drive = &path[..2];
        let r = path[2..].strip_prefix('/').unwrap_or(&path[2..]);
        (drive, r)
    } else {
        ("", path)
    };
    let is_abs = !prefix.is_empty();
    let mut parts: Vec<&str> = Vec::new();
    for seg in rest.split('/') {
        match seg {
            "" | "." => {}
            ".." if parts.last().is_some_and(|&p| p != "..") => {
                parts.pop();
            }
            ".." if !is_abs => parts.push(".."),
            ".." => {}
            s => parts.push(s),
        }
    }
    let joined = parts.join("/");
    if prefix == "/" {
        alloc::format!("/{joined}")
    } else if !prefix.is_empty() {
        if joined.is_empty() {
            alloc::format!("{prefix}/")
        } else {
            alloc::format!("{prefix}/{joined}")
        }
    } else {
        joined
    }
}

fn is_within_root(cand: &str, root: &str) -> bool {
    if root.is_empty() {
        !cand.starts_with(['/', '~'])
            && !has_drive_prefix(cand)
            && cand != ".."
            && !cand.starts_with("../")
    } else if root == "/" {
        cand.starts_with('/')
    } else {
        let r = root.trim_end_matches('/');
        cand == r
            || cand
                .strip_prefix(r)
                .is_some_and(|tail| tail.starts_with('/'))
    }
}

fn build_search_dirs(
    cur_dir: &str,
    opt_search: Option<&str>,
    base_paths: &[&str],
    src: &str,
    file: &str,
    off: usize,
) -> Result<Vec<String>, JqError> {
    let norm_cur = normalize_host_path(cur_dir);
    let norm_roots: Vec<String> = if !base_paths.is_empty() {
        base_paths.iter().map(|&p| normalize_host_path(p)).collect()
    } else {
        alloc::vec![norm_cur.clone()]
    };
    let mut dirs = Vec::new();
    if let Some(s) = opt_search {
        let mut s_stripped = s;
        while let Some(rest) = s_stripped.strip_prefix("./") {
            s_stripped = rest;
        }
        if s.contains('\\')
            || s.contains('\0')
            || s_stripped.starts_with(['/', '~'])
            || s_stripped.as_bytes().get(1) == Some(&b':')
        {
            return Err(JqError::at(
                src,
                file,
                off,
                JqErrorKind::Module,
                alloc::format!("module search path must be a relative path ({s})"),
            ));
        }
        let check_roots: Vec<String> = if (s == "." || s.starts_with("./")) && !norm_cur.is_empty()
        {
            alloc::vec![normalize_path(&join_path(&norm_cur, s))]
        } else {
            norm_roots
                .iter()
                .map(|r| normalize_path(&join_path(r, s)))
                .collect()
        };
        for cand in check_roots {
            if !norm_roots.iter().any(|r| is_within_root(&cand, r)) {
                return Err(JqError::at(
                    src,
                    file,
                    off,
                    JqErrorKind::Module,
                    alloc::format!("module search path escapes search root ({s})"),
                ));
            }
            dirs.push(cand);
        }
    }
    dirs.extend(norm_roots);
    if dirs.is_empty() && !norm_cur.is_empty() {
        dirs.push(norm_cur);
    }
    Ok(dirs)
}

/// Inspects a module by name using `opts` and returns its jq `modulemeta` JSON string
/// (`{...module_header, "deps": [...], "defs": [...]}`).
#[doc(hidden)]
pub fn inspect_module_meta(mod_name: &str, opts: &JqCompileOptions<'_>) -> Result<String, JqError> {
    validate_module_path(mod_name, mod_name, "<modulemeta>", 0)?;
    let search_dirs: Vec<String> = opts
        .search_paths
        .iter()
        .map(|&s| normalize_host_path(s))
        .collect();
    let Some((resolved_path, content)) =
        find_module_file(mod_name, "jq", &search_dirs, opts.loader)
    else {
        return Err(JqError::at(
            mod_name,
            "<modulemeta>",
            0,
            JqErrorKind::Module,
            alloc::format!("module not found: {mod_name}"),
        ));
    };
    let parsed = parse_program(&content, &resolved_path, opts.max_depth.max(8))?;
    let mut parts: Vec<String> = Vec::new();
    if let Some(meta_json) = &parsed.module_meta_json {
        let trimmed = meta_json.trim();
        if let Some(inner) = trimmed.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
            let inner_t = inner.trim();
            if !inner_t.is_empty() {
                parts.push(String::from(inner_t));
            }
        }
    }
    // Build `deps` array.
    let mut deps_json = String::from("\"deps\":[");
    for (idx, imp) in parsed.imports.iter().enumerate() {
        if idx > 0 {
            deps_json.push(',');
        }
        let mut dparts: Vec<String> = Vec::new();
        if let Some(meta_expr) = &imp.meta
            && let Ok(mj) =
                super::parse::const_expr_to_json(meta_expr, &content, &resolved_path, imp.offset)
            && let Some(inner) = mj
                .trim()
                .strip_prefix('{')
                .and_then(|s| s.strip_suffix('}'))
        {
            let it = inner.trim();
            if !it.is_empty() {
                dparts.push(String::from(it));
            }
        }
        if let Some(alias) = &imp.alias {
            let mut s = String::from("\"as\":");
            write_json_escaped(alias, &mut s);
            dparts.push(s);
        }
        dparts.push(alloc::format!("\"is_data\":{}", imp.is_data));
        let mut rp = String::from("\"relpath\":");
        write_json_escaped(&imp.path, &mut rp);
        dparts.push(rp);
        deps_json.push('{');
        deps_json.push_str(&dparts.join(","));
        deps_json.push('}');
    }
    deps_json.push(']');
    parts.push(deps_json);

    // Build `defs` array.
    let mut defs_json = String::from("\"defs\":[");
    let mut cur = &parsed.body;
    let mut first = true;
    while let ExprKind::Def { decl, rest } = &cur.kind {
        if !first {
            defs_json.push(',');
        }
        first = false;
        let def_sig = alloc::format!("{}/{}", decl.name, decl.params.len());
        write_json_escaped(&def_sig, &mut defs_json);
        cur = rest;
    }
    defs_json.push(']');
    parts.push(defs_json);

    Ok(alloc::format!("{{{}}}", parts.join(",")))
}

fn find_module_file(
    mod_path: &str,
    ext: &str,
    search_dirs: &[String],
    loader: Option<&dyn ModuleLoader>,
) -> Option<(String, String)> {
    let loader = loader?;
    let base_name = mod_path.rsplit('/').next().unwrap_or(mod_path);
    for dir in search_dirs {
        let direct = normalize_path(&join_path(dir, &alloc::format!("{mod_path}.{ext}")));
        if is_within_root(&direct, dir)
            && let Some(c) = loader.load(&direct)
        {
            return Some((direct, c));
        }
        let nested = normalize_path(&join_path(
            dir,
            &alloc::format!("{mod_path}/{base_name}.{ext}"),
        ));
        if is_within_root(&nested, dir)
            && let Some(c) = loader.load(&nested)
        {
            return Some((nested, c));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lang::jq::compile_jq_with_options;

    struct SingleLoader(&'static str, &'static str);
    impl ModuleLoader for SingleLoader {
        fn load(&self, path: &str) -> Option<String> {
            (path == self.0).then(|| String::from(self.1))
        }
    }

    #[test]
    fn windows_host_paths_normalize_while_import_backslashes_rejected() {
        let loader = SingleLoader("C:/Users/dev/mods/foo.jq", "def answer: 42;");
        let opts = JqCompileOptions {
            search_paths: &[r"C:\Users\dev\mods"],
            loader: Some(&loader),
            file_name: r"C:\Users\dev\app\main.jq",
            ..JqCompileOptions::default()
        };
        assert!(compile_jq_with_options(r#"import "foo" as f; f::answer"#, &opts).is_ok());
        assert!(compile_jq_with_options(r#"import "sub\\foo" as f; f::answer"#, &opts).is_err());
        assert_eq!(normalize_host_path(r"C:\a\b\..\c"), "C:/a/c");
        assert_eq!(normalize_host_path(r"C:\..\x"), "C:/x");
        assert!(is_within_root("C:/Users/dev/mods/sub", "C:/Users/dev/mods"));
        assert!(!is_within_root("C:/Users/other", "C:/Users/dev/mods"));
    }

    #[test]
    fn module_path_rejects_drive_prefix_tilde_and_nul() {
        for bad in [
            "C:/Windows/win.ini",
            "C:foo",
            "~/secret",
            "a\0b",
            ".//etc/passwd",
            "././/etc/passwd",
            "././C:/Windows/win.ini",
            "./C:foo",
            "./~/secret",
            "a//b",
            "a/",
            ".",
            "./",
        ] {
            assert!(
                validate_module_path(bad, bad, "<test>", 0).is_err(),
                "validate_module_path should reject {bad:?}"
            );
            assert!(
                crate::lang::validate_module_rel_path(bad).is_err(),
                "validate_module_rel_path should reject {bad:?}"
            );
        }
        assert!(validate_module_path("./foo/bar", "./foo/bar", "<test>", 0).is_ok());
        let loader = SingleLoader("/etc/passwd.jq", "def pwn: 1;");
        let opts = JqCompileOptions {
            search_paths: &[""],
            loader: Some(&loader),
            ..JqCompileOptions::default()
        };
        for src in [
            r#"import "C:/Windows/win.ini" as w; w::pwn"#,
            r#"import "C:foo" as w; w::pwn"#,
            r#"import "~/secret" as w; w::pwn"#,
            r#"import ".//etc/passwd" as w; w::pwn"#,
            r#"import "./C:/Windows/win.ini" as w; w::pwn"#,
            r#"import "./~/secret" as w; w::pwn"#,
            r#"import "foo" as w {search: "./~/secret"}; w::pwn"#,
            r#"import "foo" as w {search: ".//etc"}; w::pwn"#,
            "import \"a\\u0000b\" as w; w::pwn",
        ] {
            assert!(
                compile_jq_with_options(src, &opts).is_err(),
                "compile_jq_with_options should reject {src}"
            );
        }
        assert!(inspect_module_meta(".//etc/passwd", &opts).is_err());
    }
}
