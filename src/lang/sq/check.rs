//! 2-pass static analyzer, module linker, category checker (Value vs Sequence), closed-shape
//! field-typo checker, regex fragment expander, and `uses_facts` analyzer for `sq`.

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::{vec, vec::Vec};

use crate::lang::{did_you_mean, validate_module_rel_path};

use super::ast::*;
use super::lex::is_contextual_keyword;
use super::parse::parse_program;
use super::{ShadowingPolicy, SqCompileOptions, SqError, SqErrorKind, SqWarning, SqWrapMode};

const MAX_IMPORT_DEPTH: usize = 64;
const MAX_REGEX_EXPANDED_BYTES: usize = 64 * 1024;
const MAX_CUBE_KEYS: usize = 12;
const ALL_SEQ: u32 = 1 << 31;

/// Static expression category (`Value` vs `Sequence`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Category {
    Value,
    Sequence,
}

#[derive(Debug, Clone)]
struct VarInfo {
    cat: Category,
    ty: Option<TypeExpr>,
    is_regex_frag: Option<(String, String)>,
    is_pattern: bool,
    from_outer_join: bool,
    is_row_scoped: bool,
}

impl VarInfo {
    fn val(ty: Option<TypeExpr>) -> Self {
        mk!(Self, cat: Category::Value; ty; is_regex_frag: None; is_pattern: false; from_outer_join: false; is_row_scoped: false)
    }
    fn seq(ty: Option<TypeExpr>) -> Self {
        mk!(Self, cat: Category::Sequence; ty; is_regex_frag: None; is_pattern: false; from_outer_join: false; is_row_scoped: false)
    }
}

#[derive(Debug, Clone)]
struct DefSig {
    arity: usize,
    seq_mask: u64,
    ret_ty: Option<TypeExpr>,
    returns_seq: bool,
}

/// Builtin signature metadata `(min_args, max_args, seq_param_mask, returns_seq, uses_facts)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BuiltinSig {
    pub min: usize,
    pub max: usize,
    /// Bit `i` set => parameter `i` consumes a Sequence whole (bit 31 set => all args consume Sequence).
    pub seq_mask: u32,
    pub returns_seq: bool,
    pub uses_facts: bool,
}

// Per-line format: `min,max,mask,flags:name1 name2 ...` (mask 255 = ALL_SEQ; flags: 1=ret_seq, 2=facts).
const BUILTIN_TABLE: &str = "\
1,1,1,0:count sum avg mean min max first last collect any all count_distinct approx_count_distinct approx_median distinct dedup reverse from_members median variance stddev sample_variance sample_stddev iqr mad zscore minmax_scale fractions summary cumsum cummin cummax deltas pct_change fill_forward fill_backward
2,2,1,0:percentile approx_quantile chunk histogram ewma moving_avg windows unnest
3,3,1,0:approx_quantile_rel
1,2,1,0:sort flatten str_join unsparsify
2,2,3,0:union intersect except corr cov linreg
1,64,255,1:zip
1,1,0,0:lower upper clean_whitespace to_snake to_camel to_kebab to_pascal grapheme_length byte_length codepoint_length text raw to_string try_string to_int try_int to_float try_float to_number try_number to_bool try_bool to_date try_date to_datetime try_datetime abs floor ceil trunc sqrt log log10 log2 exp sin cos tan md5 sha1 sha256 sha512 crc32 fnv1a64 hex_encode hex_decode base32_encode base32_decode base58_encode base58_decode base64_encode base64_decode base64url_encode base64url_decode uri_encode uri_decode url_encode url_decode html_escape parse_url parse_query_string parse_query parse_qs parse_logfmt ip_valid ip_class ip_canonical keys values members type present is_empty prune_nulls prune
1,2,0,0:trim ltrim rtrim round
2,3,0,0:split substr pad_left pad_right parse try_parse regex_match regex_capture
2,2,0,0:starts_with ends_with contains matches pow date_part hmac_sha256 hmac_sha512 ip_in_cidr has nullif deep_merge merge_patch
3,4,0,0:replace regex_replace regex_replace_all
2,3,0,1:search
3,3,0,0:clamp
0,1,0,0:uuid_v7 loc source_format
4,4,1,0:pivot
2,4,1,0:melt
1,1,0,2:facts
2,2,0,2:fact attr copy_facts";

/// Iterates every builtin name registered in [`BUILTIN_TABLE`].
pub(crate) fn all_builtin_names() -> impl Iterator<Item = &'static str> {
    BUILTIN_TABLE
        .lines()
        .filter_map(|l| l.split_once(':').map(|(_, ns)| ns))
        .flat_map(|ns| ns.split(' '))
        .filter(|n| !n.is_empty())
}

/// Iterates every `std/*` module builtin name registered in [`STD_TABLE`].
#[cfg(test)]
pub(crate) fn all_std_builtin_names() -> impl Iterator<Item = &'static str> {
    STD_TABLE
        .lines()
        .filter_map(|l| l.split_once(':').map(|(_, ns)| ns))
        .flat_map(|ns| ns.split(' '))
        .filter(|n| !n.is_empty())
}

/// Looks up a prelude or `std/*` builtin signature.
pub(crate) fn lookup_builtin_sig(name: &str) -> Option<BuiltinSig> {
    let meta = BUILTIN_TABLE.lines().find_map(|l| {
        let (m, ns) = l.split_once(':')?;
        ns.split(' ').any(|n| n == name).then_some(m)
    })?;
    let mut it = meta.split(',').map(|s| s.parse::<u32>().unwrap_or(0));
    let (min, max, mask, fl) = (it.next()?, it.next()?, it.next()?, it.next()?);
    let seq_mask = if mask == 255 { ALL_SEQ } else { mask };
    let sig = mk!(BuiltinSig, min: min as usize; max: max as usize; seq_mask; returns_seq: (fl & 1) != 0; uses_facts: (fl & 2) != 0);
    Some(sig)
}

const STD_TABLE: &str = "\
std/encode:hex_encode hex_decode base32_encode base32_decode base58_encode base58_decode base64_encode base64_decode base64url_encode base64url_decode uri_encode uri_decode url_encode url_decode html_escape
std/crypto:sha1 sha256 sha512 md5 hmac_sha256 hmac_sha512 crc32 fnv1a64 uuid_v7
std/stats:approx_count_distinct approx_quantile approx_median approx_quantile_rel mean median percentile variance stddev sample_variance sample_stddev iqr mad corr cov linreg zscore minmax_scale fractions histogram ewma summary
std/net:parse_url parse_query_string parse_query parse_qs parse_logfmt ip_valid ip_class ip_canonical ip_in_cidr";

fn std_mod_fns(m: &str) -> Option<&'static str> {
    STD_TABLE
        .lines()
        .find_map(|l| l.strip_prefix(m)?.strip_prefix(':'))
}

/// Checks whether a name belongs to a built-in `std/<module>` namespace.
pub(crate) fn std_module_contains(std_mod: &str, fn_name: &str) -> bool {
    std_mod_fns(std_mod).is_some_and(|fns| fns.split(' ').any(|f| f == fn_name))
}

/// Output of static checking & module linking.
pub(crate) struct CheckedProgram {
    pub program: Program,
    pub shapes: Vec<ShapeDecl>,
    pub input_type: Option<TypeExpr>,
    pub warnings: Vec<SqWarning>,
    pub imports: Vec<String>,
    pub uses_facts: bool,
    pub std_aliases: BTreeMap<String, String>,
}

struct LinkCtx<'a> {
    opts: &'a SqCompileOptions<'a>,
    active: BTreeSet<String>,
    imports: Vec<String>,
    std_aliases: BTreeMap<String, String>,
    out: Vec<Decl>,
}

pub(crate) fn check_and_link(
    mut prog: Program,
    src: &str,
    opts: &SqCompileOptions<'_>,
) -> Result<CheckedProgram, SqError> {
    let mut lctx = mk!(LinkCtx, opts; active: BTreeSet::new(); imports: Vec::new(); std_aliases: BTreeMap::new(); out: Vec::new());
    lctx.link_decls(&prog.decls, (src, opts.file_name), 0, None)?;
    prog.decls = lctx.out;

    let mut ck = mk!(Checker, src; file: opts.file_name; policy: opts.shadowing_policy; shapes: BTreeMap::new(); defs: BTreeMap::new(); std_aliases: lctx.std_aliases.clone(); scopes: vec![BTreeMap::new()]; warnings: Vec::new(); uses_facts: false; in_row_scope: false);
    for n in ["input", "args", "sources"] {
        ck.scopes[0].insert(String::from(n), VarInfo::val(None));
    }
    ck.scopes[0].insert(String::from("inputs"), VarInfo::seq(None));

    // Pass 1: register shapes, def signatures, input_type.
    let (mut shapes, mut input_type) = (Vec::new(), None);
    for decl in &prog.decls {
        match decl {
            Decl::Shape(sd) => {
                let dup = ck.shapes.insert(sd.name.clone(), sd.clone()).is_some();
                let m = format!("duplicate shape '{}'", sd.name);
                ck.fail_if(dup, sd.span.start, &m)?;
                shapes.push(sd.clone());
            }
            Decl::Def(dd) => {
                let mut mask = 0u64;
                for (i, p) in dd.params.iter().enumerate() {
                    mask |= u64::from(i < 63 && p.ty == Some(TypeExpr::Seq)) << i;
                }
                let sig = mk!(DefSig, arity: dd.params.len(); seq_mask: mask; ret_ty: dd.ret_ty.clone(); returns_seq: false);
                let dup = ck.defs.insert(dd.name.clone(), sig).is_some();
                let n = &dd.name;
                let m = format!("duplicate def '{n}' (single namespace per def name)");
                ck.fail_if(dup, dd.span.start, &m)?;
            }
            Decl::InputType { ty, span } => {
                let dup = input_type.replace(ty.clone()).is_some();
                ck.fail_if(dup, span.start, "duplicate 'input:' type declaration")?;
            }
            _ => {}
        }
    }
    for f in shapes.iter().flat_map(|sd| &sd.fields) {
        ck.validate_type(&f.ty, f.span.start, false)?;
    }
    if let Some(ref ty) = input_type {
        ck.validate_type(ty, 0, false)?;
        ck.scopes[0].get_mut("input").unwrap().ty = Some(ty.clone());
    }

    // Pass 2: check declarations & program body.
    for decl in &mut prog.decls {
        match decl {
            Decl::Source(sd) => {
                ck.validate_opt(sd.ty.as_ref(), sd.span.start, false)?;
                if let SourceInit::Provider { args, .. } = &mut sd.init {
                    ck.check_vals(args, "source provider arguments must be single values")?;
                }
                ck.bind_name(&sd.name, sd.span.start, VarInfo::val(sd.ty.clone()))?;
            }
            Decl::Let {
                pat,
                ty,
                value,
                span,
            } => ck.check_let(pat, ty.as_ref(), value, span.start, true)?,
            Decl::Def(dd) => {
                ck.validate_opt(dd.ret_ty.as_ref(), dd.span.start, false)?;
                let ret_seq = ck.with_scope(|ck| {
                    for p in &dd.params {
                        ck.validate_opt(p.ty.as_ref(), p.span.start, true)?;
                        let is_seq = p.ty == Some(TypeExpr::Seq);
                        let info = if is_seq {
                            VarInfo::seq(None)
                        } else {
                            VarInfo::val(p.ty.clone())
                        };
                        ck.bind_name(&p.name, p.span.start, info)?;
                    }
                    Ok(ck.check_expr(&mut dd.body)?.0 == Category::Sequence)
                })?;
                ck.defs.get_mut(&dd.name).unwrap().returns_seq = ret_seq;
            }
            _ => {}
        }
    }
    match &mut prog.body {
        ProgramBody::Expr(e) => _ = ck.check_expr(e)?,
        ProgramBody::Update(items) => ck.check_update_items(items)?,
        ProgramBody::Check(items) => ck.check_check_items(items)?,
        ProgramBody::ShapeOnly => {}
    }

    let out = mk!(CheckedProgram, program: prog; shapes; input_type; warnings: ck.warnings; imports: lctx.imports; uses_facts: ck.uses_facts; std_aliases: lctx.std_aliases);
    Ok(out)
}

fn at(sc: (&str, &str), off: usize, kind: SqErrorKind, msg: impl Into<String>) -> SqError {
    SqError::at(sc.0, sc.1, off, kind, msg)
}

impl<'a> LinkCtx<'a> {
    fn link_decls(
        &mut self,
        decls: &[Decl],
        sc: (&str, &str),
        depth: usize,
        ns: Option<&str>,
    ) -> Result<(), SqError> {
        for decl in decls {
            match decl {
                Decl::Import { path, alias, span } if std_mod_fns(path).is_some() => {
                    if depth >= MAX_IMPORT_DEPTH {
                        let m = "module import depth limit exceeded";
                        return Err(at(sc, span.start, SqErrorKind::Depth, m));
                    }
                    self.std_aliases.insert(alias.clone(), path.clone());
                    self.imports.push(path.clone());
                    continue;
                }
                Decl::Import { path, alias, span } => {
                    self.load_and_link(path, Some(alias), span.start, sc, depth, ns)?;
                    continue;
                }
                Decl::Include { path, span } => {
                    self.load_and_link(path, None, span.start, sc, depth, ns)?;
                    continue;
                }
                _ => {}
            }
            let mut d = decl.clone();
            if let Some(pfx) = ns {
                let q = |s: &mut String| {
                    if !s.contains('.') {
                        *s = format!("{pfx}.{s}");
                    }
                };
                match &mut d {
                    Decl::Def(dd) => q(&mut dd.name),
                    Decl::Shape(sd) => q(&mut sd.name),
                    Decl::Let { pat, .. } => {
                        if let PatternKind::Bind(ref mut n) = pat.kind {
                            q(n);
                        }
                    }
                    Decl::InputType { span, .. } => {
                        let m = "'input:' declaration is not allowed in imported modules";
                        return Err(at(sc, span.start, SqErrorKind::Module, m));
                    }
                    _ => {}
                }
            }
            self.out.push(d);
        }
        Ok(())
    }

    fn load_and_link(
        &mut self,
        path: &str,
        alias: Option<&str>,
        off: usize,
        sc: (&str, &str),
        depth: usize,
        ns: Option<&str>,
    ) -> Result<(), SqError> {
        let merr = |m: String| at(sc, off, SqErrorKind::Module, m);
        let ks = if alias.is_some() { "import" } else { "include" };
        if depth >= MAX_IMPORT_DEPTH {
            let m = format!("module {ks} depth limit exceeded");
            return Err(at(sc, off, SqErrorKind::Depth, m));
        }
        validate_module_rel_path(path).map_err(merr)?;
        let Some(loader) = self.opts.loader else {
            let m = format!("cannot import '{path}': no ModuleLoader configured");
            return Err(merr(m));
        };
        let exts: &[&str] = if path.ends_with(".sq") {
            &[""]
        } else {
            &[".sq", ""]
        };
        let mut found = None;
        for ext in exts {
            for dir in core::iter::once("").chain(self.opts.search_paths.iter().copied()) {
                let d = dir.trim_end_matches('/');
                let j = if d.is_empty() {
                    format!("{path}{ext}")
                } else {
                    format!("{d}/{path}{ext}")
                };
                if found.is_none()
                    && let Some(c) = loader.load(&j)
                {
                    found = Some((j, c));
                }
            }
        }
        let Some((resolved, content)) = found else {
            return Err(merr(format!("module not found: '{path}'")));
        };
        if !self.active.insert(resolved.clone()) {
            return Err(merr(format!("circular module {ks}: {resolved}")));
        }
        self.imports.push(resolved.clone());
        let parsed = parse_program(&content, &resolved, self.opts.max_depth, SqWrapMode::Query)?;
        let csc = (content.as_str(), resolved.as_str());
        if !matches!(parsed.body, ProgramBody::ShapeOnly) {
            self.active.remove(&resolved);
            let w = if alias.is_some() {
                "imported module"
            } else {
                "included file"
            };
            let m = format!("{w} must contain only declarations, not a main body");
            return Err(at(csc, 0, SqErrorKind::Module, m));
        }
        let mut decls = parsed.decls;
        let cns = alias.map(|a| ns.map_or_else(|| String::from(a), |p| format!("{p}.{a}")));
        if let Some(ref c) = cns {
            qualify_module_decls(&mut decls, c);
        }
        self.link_decls(&decls, csc, depth + 1, cns.as_deref().or(ns))?;
        self.active.remove(&resolved);
        Ok(())
    }
}

struct Checker<'a> {
    src: &'a str,
    file: &'a str,
    policy: ShadowingPolicy,
    shapes: BTreeMap<String, ShapeDecl>,
    defs: BTreeMap<String, DefSig>,
    std_aliases: BTreeMap<String, String>,
    scopes: Vec<BTreeMap<String, VarInfo>>,
    warnings: Vec<SqWarning>,
    uses_facts: bool,
    in_row_scope: bool,
}

fn list_elem_type(mut ty: &TypeExpr) -> Option<TypeExpr> {
    while let TypeExpr::Nullable(inner) = ty {
        ty = inner;
    }
    match ty {
        TypeExpr::List(inner) => Some((**inner).clone()),
        _ => None,
    }
}

fn qual(a: &Option<String>, n: &str) -> String {
    a.as_ref()
        .map_or_else(|| String::from(n), |x| format!("{x}.{n}"))
}
fn elem_ty(ty: Option<TypeExpr>) -> Option<TypeExpr> {
    ty.as_ref().and_then(list_elem_type).or(ty)
}

impl<'a> Checker<'a> {
    fn err(&self, off: usize, msg: impl Into<String>) -> SqError {
        SqError::at(self.src, self.file, off, SqErrorKind::Semantic, msg)
    }
    fn fail_if(&self, bad: bool, off: usize, msg: &str) -> Result<(), SqError> {
        if bad { Err(self.err(off, msg)) } else { Ok(()) }
    }
    fn warn(&mut self, off: usize, msg: impl Into<String>) {
        let (line, col) = super::line_col(self.src, off);
        self.warnings
            .push(mk!(SqWarning, offset: off; line; col; message: msg.into()));
    }
    fn with_scope<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<R, SqError>,
    ) -> Result<R, SqError> {
        self.scopes.push(BTreeMap::new());
        let r = f(self);
        self.scopes.pop();
        r
    }
    fn lookup_var(&self, name: &str) -> Option<&VarInfo> {
        self.scopes.iter().rev().find_map(|sc| sc.get(name))
    }
    fn check_val(&mut self, e: &mut Expr, msg: &str) -> Result<Option<TypeExpr>, SqError> {
        let (c, t) = self.check_expr(e)?;
        self.fail_if(c == Category::Sequence, e.span.start, msg)?;
        Ok(t)
    }
    fn chk(&mut self, e: &mut Expr, msg: &str) -> Result<(), SqError> {
        self.check_val(e, msg).map(|_| ())
    }
    fn sv(&mut self, e: &mut Expr, ctx: &str) -> Result<(), SqError> {
        self.chk(e, &format!("{ctx} must be a single value"))
    }
    fn sv_opt(&mut self, e: Option<&mut Expr>, ctx: &str) -> Result<(), SqError> {
        e.map_or(Ok(()), |x| self.sv(x, ctx))
    }
    fn check_vals(&mut self, xs: &mut [Expr], msg: &str) -> Result<(), SqError> {
        xs.iter_mut().try_for_each(|e| self.chk(e, msg))
    }
    fn validate_opt(&self, ty: Option<&TypeExpr>, off: usize, seq: bool) -> Result<(), SqError> {
        ty.map_or(Ok(()), |t| self.validate_type(t, off, seq))
    }
    fn check_lim_off(
        &mut self,
        lim: &mut Option<Expr>,
        off: &mut Option<Expr>,
    ) -> Result<(), SqError> {
        for (e, k) in [(lim, "limit"), (off, "offset")] {
            if let Some(x) = e {
                self.chk(x, &format!("'{k}' must be a single non-negative integer"))?;
            }
        }
        Ok(())
    }
    fn bind_val(&mut self, pat: &Pattern, ty: Option<TypeExpr>, out: bool) -> Result<(), SqError> {
        let v = mk!(VarInfo, cat: Category::Value; ty; is_regex_frag: None; is_pattern: false; from_outer_join: out; is_row_scoped: self.in_row_scope);
        self.bind_pattern(pat, v)
    }

    fn check_let(
        &mut self,
        pat: &Pattern,
        ty: Option<&TypeExpr>,
        value: &mut Expr,
        off: usize,
        track: bool,
    ) -> Result<(), SqError> {
        self.validate_opt(ty, off, false)?;
        let (cat, inf) = self.check_expr(value)?;
        let frag = if track
            && let ExprKind::PatternLit(PatternLit::Regex { source, flags, .. }) = &value.kind
        {
            Some((source.clone(), flags.clone()))
        } else {
            None
        };
        let is_pat = track && matches!(value.kind, ExprKind::PatternLit(_));
        let info = mk!(VarInfo, cat; ty: ty.cloned().or(inf); is_regex_frag: frag; is_pattern: is_pat; from_outer_join: false; is_row_scoped: self.in_row_scope);
        self.bind_pattern(pat, info)
    }

    fn bind_name(&mut self, name: &str, off: usize, info: VarInfo) -> Result<(), SqError> {
        let resv = matches!(name, "input" | "inputs" | "args" | "sources");
        let m = format!("cannot shadow reserved host identifier '{name}'");
        self.fail_if(resv, off, &m)?;
        if lookup_builtin_sig(name).is_some() {
            let msg = format!("binding '{name}' shadows builtin function");
            match self.policy {
                ShadowingPolicy::Disabled => {}
                ShadowingPolicy::Warn => self.warn(off, msg),
                ShadowingPolicy::Enforce | ShadowingPolicy::StrictEnforce => {
                    return Err(self.err(off, msg));
                }
            }
        } else if is_contextual_keyword(name) && self.policy == ShadowingPolicy::StrictEnforce {
            return Err(self.err(off, format!("binding '{name}' shadows contextual keyword")));
        }
        self.scopes
            .last_mut()
            .unwrap()
            .insert(String::from(name), info);
        Ok(())
    }

    fn validate_type(&self, ty: &TypeExpr, off: usize, allow_seq: bool) -> Result<(), SqError> {
        use TypeExpr as TE;
        match ty {
            TE::Prim(_) | TE::Any => Ok(()),
            TE::Seq => {
                let m = "'seq' type is only valid on def parameters";
                self.fail_if(!allow_seq, off, m)
            }
            TE::Named { alias, name } => {
                let q = qual(alias, name);
                let m = format!("unknown shape '{q}'");
                self.fail_if(!self.shapes.contains_key(&q), off, &m)
            }
            TE::List(t) | TE::Map(t) | TE::Nullable(t) => self.validate_type(t, off, false),
            TE::InlineObj { fields, .. } => fields
                .iter()
                .try_for_each(|f| self.validate_type(&f.ty, f.span.start, false)),
            TE::Union(arms) => arms
                .iter()
                .try_for_each(|a| self.validate_type(a, off, false)),
        }
    }

    fn bind_pattern(&mut self, pat: &Pattern, base: VarInfo) -> Result<(), SqError> {
        use PatternKind as PK;
        let (outer, row, off) = (base.from_outer_join, self.in_row_scope, pat.span.start);
        let vinfo = |ty| mk!(VarInfo, cat: Category::Value; ty; is_regex_frag: None; is_pattern: false; from_outer_join: outer; is_row_scoped: row);
        match &pat.kind {
            PK::Wildcard | PK::Absent | PK::Lit(_) => Ok(()),
            PK::Bind(n) => self.bind_name(n, off, base),
            PK::Array { items, rest } => {
                let et = base.ty.as_ref().and_then(list_elem_type);
                items
                    .iter()
                    .try_for_each(|it| self.bind_val(it, et.clone(), outer))?;
                if let Some(Some(r)) = rest {
                    self.bind_name(r, off, vinfo(base.ty))?;
                }
                Ok(())
            }
            PK::Object { fields, rest } => {
                for (k, sub) in fields {
                    let ft = base
                        .ty
                        .as_ref()
                        .and_then(|t| self.field_ty(t, k, sub.span.start).ok().flatten());
                    self.bind_val(sub, ft, outer)?;
                }
                if let Some(Some(r)) = rest {
                    self.bind_name(r, off, vinfo(None))?;
                }
                Ok(())
            }
            PK::PatLit(pl) => extract_pat_lit_binds(pl)
                .iter()
                .try_for_each(|cn| self.bind_name(cn, off, vinfo(None))),
            PK::Or(alts) => {
                let Some(first) = alts.first() else {
                    return Ok(());
                };
                let fv = collect_pat_vars(first);
                let m = "'or' pattern alternatives must bind the same set of variable names";
                alts[1..]
                    .iter()
                    .try_for_each(|a| self.fail_if(collect_pat_vars(a) != fv, a.span.start, m))?;
                self.bind_pattern(first, mk!(VarInfo, cat: base.cat; ty: base.ty; is_regex_frag: None; is_pattern: false; from_outer_join: outer; is_row_scoped: row))
            }
        }
    }

    fn field_ty(
        &self,
        mut ty: &TypeExpr,
        field: &str,
        off: usize,
    ) -> Result<Option<TypeExpr>, SqError> {
        while let TypeExpr::Nullable(inner) = ty {
            ty = inner;
        }
        let (sname, fields, open) = match ty {
            TypeExpr::Named { alias, name } => {
                let q = qual(alias, name);
                let Some(sd) = self.shapes.get(&q) else {
                    return Ok(None);
                };
                (q, sd.fields.as_slice(), sd.open)
            }
            TypeExpr::InlineObj { fields, open } => {
                (String::from("object shape"), fields.as_slice(), *open)
            }
            TypeExpr::Map(v) => return Ok(Some((**v).clone())),
            TypeExpr::Union(arms) => {
                let mut found = Vec::new();
                for arm in arms {
                    if let Ok(opt_t) = self.field_ty(arm, field, off) {
                        let Some(t) = opt_t else {
                            return Ok(None);
                        };
                        found.push(t);
                    }
                }
                return Ok(match found.len() {
                    0 => None,
                    1 => found.pop(),
                    _ => Some(TypeExpr::Union(found)),
                });
            }
            _ => return Ok(None),
        };
        if let Some(f) = fields.iter().find(|f| f.name == field) {
            return Ok(Some(f.ty.clone()));
        }
        if open {
            return Ok(None);
        }
        let msg = match did_you_mean(field, fields.iter().map(|f| f.name.as_str())) {
            Some(s) => format!("shape '{sname}' has no field '{field}'; did you mean '{s}'?"),
            None => format!("shape '{sname}' has no field '{field}'"),
        };
        Err(self.err(off, msg))
    }

    fn check_expr(&mut self, expr: &mut Expr) -> Result<(Category, Option<TypeExpr>), SqError> {
        use ExprKind as EK;
        let (val, seq) = ((Category::Value, None), (Category::Sequence, None));
        let off = expr.span.start;
        match &mut expr.kind {
            EK::Lit(_) => Ok(val),
            EK::Ident(name) => {
                if let Some(v) = self.lookup_var(name) {
                    return Ok((v.cat, v.ty.clone()));
                }
                let pfx = format!("{name}.");
                let ok = self.defs.contains_key(name)
                    || lookup_builtin_sig(name).is_some()
                    || self.std_aliases.contains_key(name)
                    || self
                        .defs
                        .keys()
                        .chain(self.shapes.keys())
                        .any(|k| k.starts_with(&pfx));
                if !ok {
                    let mut cands: Vec<&str> = self
                        .scopes
                        .iter()
                        .rev()
                        .flat_map(|sc| sc.keys().map(String::as_str))
                        .chain(self.defs.keys().map(String::as_str))
                        .chain(self.std_aliases.keys().map(String::as_str))
                        .collect();
                    for b in all_builtin_names() {
                        cands.push(b);
                    }
                    let msg = match did_you_mean(name, cands) {
                        Some(s) => format!("undefined identifier '{name}'; did you mean '{s}'?"),
                        None => format!("undefined identifier '{name}'"),
                    };
                    return Err(self.err(off, msg));
                }
                Ok(val)
            }
            EK::FStr(parts) => {
                let m = "sequence cannot be interpolated in f-string; use str_join or collect";
                for p in parts {
                    if let FStrPart::Expr(e) = p {
                        self.chk(e, m)?;
                    }
                }
                Ok((Category::Value, Some(TypeExpr::Prim(PrimType::String))))
            }
            EK::Array(items) => {
                let (sole, mut et) = (items.len() == 1, None);
                let m = "sequence in multi-element array must use spread '...seq'";
                for it in items {
                    match it {
                        ArrayItem::Elem(e) => {
                            let (c, t) = self.check_expr(e)?;
                            self.fail_if(c == Category::Sequence && !sole, e.span.start, m)?;
                            et = et.or(t);
                        }
                        ArrayItem::Spread(e) => _ = self.check_expr(e)?,
                    }
                }
                Ok((Category::Value, et.map(|t| TypeExpr::List(Box::new(t)))))
            }
            EK::Object(items) => {
                let mv = "sequence cannot be object field value";
                for it in items {
                    match it {
                        ObjectItem::KeyVal { value, .. } => self.chk(value, mv)?,
                        ObjectItem::Computed { key, value } => {
                            self.chk(key, mv)?;
                            self.chk(value, mv)?;
                        }
                        ObjectItem::Spread(e) => {
                            self.chk(e, "object spread requires single value")?
                        }
                    }
                }
                Ok(val)
            }
            EK::Unary { expr: e, .. } => self
                .chk(e, "sequence cannot be unary operand")
                .map(|()| val),
            EK::Binary { op, lhs, rhs } => {
                self.uses_facts |= matches!(op, BinOp::Same | BinOp::Is);
                let m = "sequence cannot be binary operand";
                let lt = self.check_val(lhs, m)?;
                self.chk(rhs, m)?;
                let rt = (*op == BinOp::Coalesce).then_some(lt).flatten();
                Ok((Category::Value, rt))
            }
            EK::If { branches, else_br } => {
                let mut rt = None;
                for (cond, br) in branches {
                    self.sv(cond, "if condition")?;
                    rt = rt.or(self.check_val(br, "if/else branch must be a single value")?);
                }
                self.sv_opt(else_br.as_deref_mut(), "if/else branch")?;
                Ok((Category::Value, rt))
            }
            EK::Field { base, name, .. } => {
                if let EK::Ident(alias) = &base.kind
                    && let Some(info) = self.lookup_var(&format!("{alias}.{name}")).cloned()
                {
                    return Ok((info.cat, info.ty));
                }
                let (bc, bt) = self.check_expr(base)?;
                let ft = match bt {
                    Some(t) => self.field_ty(&t, name, off)?,
                    None => None,
                };
                Ok((bc, ft))
            }
            EK::Index { base, index, .. } => {
                let (bc, bt) = self.check_expr(base)?;
                self.sv(index, "index expression")?;
                let rt = match (&bt, &index.kind) {
                    (Some(t), EK::Lit(Literal::Str(k))) => self.field_ty(t, k, off)?,
                    (Some(t), _) => list_elem_type(t),
                    _ => None,
                };
                Ok((bc, rt))
            }
            EK::Slice { base, lo, hi, .. } => {
                let (bc, bt) = self.check_expr(base)?;
                self.sv_opt(lo.as_deref_mut(), "slice bound")?;
                self.sv_opt(hi.as_deref_mut(), "slice bound")?;
                Ok((bc, bt))
            }
            EK::ProjectAll(base) => {
                let bt = self.check_expr(base)?.1;
                Ok((Category::Sequence, bt.as_ref().and_then(list_elem_type)))
            }
            EK::FactStep { base, .. } => {
                self.uses_facts = true;
                Ok((self.check_expr(base)?.0, None))
            }
            EK::WithFacts { base, entries } => {
                self.uses_facts = true;
                let bt = self.check_val(base, "'with' base must be a single value")?;
                for e in entries {
                    self.sv(&mut e.value, "'with' entry value")?;
                }
                Ok((Category::Value, bt))
            }
            EK::Call { callee, args } => self.check_call(callee, args, off),
            EK::Lambda { params, body } => self.with_scope(|ck| {
                for p in params {
                    ck.bind_name(p, off, VarInfo::val(None))?;
                }
                ck.check_expr(body).map(|_| val)
            }),
            EK::For(fb) => self.check_for_block(fb).map(|()| seq),
            EK::Group(gb) => self.check_group_block(gb).map(|()| seq),
            EK::Match(m) => self.check_match_expr(m).map(|()| val),
            EK::PatternLit(pl) => self.expand_pat_lit(pl, off).map(|()| val),
            EK::Embed(em) => {
                if let Some(t) = &mut em.target {
                    self.check_expr(t)?;
                }
                Ok(val)
            }
            EK::Window(w) => {
                self.check_vals(&mut w.args, "window argument must be scalar")?;
                self.check_vals(&mut w.partition_by, "partition by key must be scalar")?;
                for k in &mut w.order_by {
                    self.chk(&mut k.expr, "order by key must be scalar")?;
                }
                Ok(val)
            }
            EK::DocUpdate { target, items } => {
                self.chk(target, "update target must be a single document value")?;
                self.check_update_items(items).map(|()| val)
            }
        }
    }

    fn check_call(
        &mut self,
        callee: &mut Expr,
        args: &mut [Expr],
        off: usize,
    ) -> Result<(Category, Option<TypeExpr>), SqError> {
        let mut cats = Vec::with_capacity(args.len());
        for a in args.iter_mut() {
            cats.push(self.check_expr(a)?.0);
        }
        let bi_sp = |s: BuiltinSig| {
            let m =
                u64::from(s.seq_mask & !ALL_SEQ) | (u64::from((s.seq_mask & ALL_SEQ) != 0) << 63);
            (s.min, s.max, m, s.returns_seq)
        };
        let (mut name, mut spec, mut rty, mut done) =
            (None, (0, usize::MAX, 0u64, false), None, false);
        if let ExprKind::Field {
            base,
            name: mn,
            optional: false,
        } = &callee.kind
            && let ExprKind::Ident(al) = &base.kind
        {
            if let Some(sm) = self.std_aliases.get(al) {
                if !std_module_contains(sm, mn) {
                    let cands = std_mod_fns(sm)
                        .into_iter()
                        .flat_map(|s| s.split(' '))
                        .filter(|s| !s.is_empty());
                    let msg = match did_you_mean(mn, cands) {
                        Some(s) => format!(
                            "module '{sm}' (as '{al}') has no function '{mn}'; did you mean '{s}'?"
                        ),
                        None => format!("module '{sm}' (as '{al}') has no function '{mn}'"),
                    };
                    return Err(self.err(off, msg));
                }
                let s = lookup_builtin_sig(mn).unwrap();
                self.uses_facts |= s.uses_facts;
                (name, spec, done) = (Some(mn.clone()), bi_sp(s), true);
            } else if let Some(sig) = self.defs.get(&format!("{al}.{mn}")) {
                let sp = (sig.arity, sig.arity, sig.seq_mask, sig.returns_seq);
                (name, spec, rty, done) =
                    (Some(format!("{al}.{mn}")), sp, sig.ret_ty.clone(), true);
            }
        } else if let ExprKind::Ident(n) = &callee.kind {
            done = true;
            if let Some(v) = self.lookup_var(n) {
                let m = format!("cannot call '{n}': shadowed by local variable");
                self.fail_if(lookup_builtin_sig(n).is_some() && !v.is_pattern, off, &m)?;
            } else if let Some(sig) = self.defs.get(n) {
                let sp = (sig.arity, sig.arity, sig.seq_mask, sig.returns_seq);
                (name, spec, rty) = (Some(n.clone()), sp, sig.ret_ty.clone());
            } else if let Some(s) = lookup_builtin_sig(n) {
                self.uses_facts |= s.uses_facts;
                (name, spec) = (Some(n.clone()), bi_sp(s));
            } else {
                let mut cands: Vec<&str> = self.defs.keys().map(String::as_str).collect();
                for b in all_builtin_names() {
                    cands.push(b);
                }
                let msg = match did_you_mean(n, cands) {
                    Some(s) => format!("unknown function '{n}'; did you mean '{s}'?"),
                    None => format!("unknown function '{n}'"),
                };
                return Err(self.err(off, msg));
            }
        }
        if !done {
            self.check_expr(callee)?;
        }
        let ((min, max, mask, rseq), n) = (spec, cats.len());
        if n < min || n > max {
            let nm = name.as_deref().unwrap_or("?");
            let exp = if min == max {
                format!("{min}")
            } else {
                format!("{min}..{max}")
            };
            let m = format!("function '{nm}' expects {exp} arguments, got {n}");
            return Err(self.err(off, m));
        }
        let all = (mask & (1u64 << 63)) != 0;
        let mut seqs = 0usize;
        for (i, &c) in cats.iter().enumerate() {
            if c == Category::Sequence && !(all || (i < 63 && ((mask >> i) & 1) != 0)) {
                seqs += 1;
            }
        }
        if seqs > 1 {
            let who = name.map_or(String::new(), |x| format!(" '{x}'"));
            let m = format!("cannot auto-map{who} over more than one sequence argument");
            return Err(self.err(off, m));
        }
        let cat = if rseq || seqs == 1 {
            Category::Sequence
        } else {
            Category::Value
        };
        Ok((cat, rty))
    }

    fn check_clauses(
        &mut self,
        clauses: &mut [ForClause],
        mut rv: Option<&mut BTreeSet<String>>,
    ) -> Result<(), SqError> {
        for cl in clauses {
            match cl {
                ForClause::Let {
                    pat,
                    ty,
                    value,
                    span,
                } => {
                    if let Some(set) = rv.as_deref_mut() {
                        collect_pat_vars_into(pat, set);
                    }
                    self.check_let(pat, ty.as_ref(), value, span.start, false)?;
                }
                ForClause::Where { cond, .. } => self.sv(cond, "'where' condition")?,
                ForClause::Join {
                    kind,
                    pat,
                    source,
                    on,
                    span,
                } => {
                    let Some(set) = rv.as_deref_mut() else {
                        let m = "join clauses are not permitted inside group blocks";
                        return Err(self.err(span.start, m));
                    };
                    let lat = matches!(kind, JoinKind::Right | JoinKind::Full)
                        && expr_references_any(source, set);
                    let m = "right_join and full_join do not support lateral right sources referencing outer loop bindings";
                    self.fail_if(lat, source.span.start, m)?;
                    let rel_ty = elem_ty(self.check_expr(source)?.1);
                    let semi = matches!(kind, JoinKind::Semi | JoinKind::Anti);
                    let outer = !semi && *kind != JoinKind::Inner;
                    if semi {
                        self.scopes.push(BTreeMap::new());
                    } else {
                        collect_pat_vars_into(pat, set);
                    }
                    self.bind_val(pat, rel_ty, outer)?;
                    self.sv(on, "join 'on' condition")?;
                    if semi {
                        self.scopes.pop();
                    }
                }
            }
        }
        Ok(())
    }

    fn check_for_block(&mut self, fb: &mut ForBlock) -> Result<(), SqError> {
        let et = elem_ty(self.check_expr(&mut fb.source)?.1);
        self.check_lim_off(&mut fb.limit, &mut fb.offset)?;
        let prev = core::mem::replace(&mut self.in_row_scope, true);
        let res = self.with_scope(|ck| {
            let mut rv = collect_pat_vars(&fb.pat);
            ck.bind_val(&fb.pat, et, false)?;
            ck.sv_opt(fb.header_where.as_mut(), "header 'where' condition")?;
            ck.check_clauses(&mut fb.clauses, Some(&mut rv))?;
            fb.order_by.iter_mut().try_for_each(|k| ck.sv(&mut k.expr, "'order by' key"))?;
            match &mut fb.terminal {
                ForTerminal::Yield(e) => {
                    if let ExprKind::Ident(n) = &e.kind
                        && ck.lookup_var(n).is_some_and(|v| v.from_outer_join)
                    {
                        let m = format!("yielding bare outer-join binding '{n}' silently omits unmatched rows (absent); wrap in an object or use '{n} ?? null'");
                        ck.warn(e.span.start, m);
                    }
                    ck.check_expr(e).map(|_| ())
                }
                ForTerminal::For(inner) => ck.check_for_block(inner),
                ForTerminal::Group(gb) => ck.check_group_block(gb),
            }
        });
        self.in_row_scope = prev;
        res
    }

    fn check_group_block(&mut self, gb: &mut GroupBlock) -> Result<(), SqError> {
        let et = match (&mut gb.source, &mut gb.nested_item) {
            (Some((pat, src)), _) => {
                let et = elem_ty(self.check_expr(src)?.1);
                self.scopes.push(BTreeMap::new());
                self.bind_val(pat, et.clone(), false)?;
                et
            }
            (None, Some(ni)) => self.check_expr(ni)?.1,
            (None, None) => None,
        };
        let keys: &mut [GroupKey] = match &mut gb.by {
            GroupByMode::Plain(ks) | GroupByMode::Rollup(ks) => ks,
            GroupByMode::Cube(ks) => {
                let n = ks.len();
                let m = format!("cube(...) supports at most {MAX_CUBE_KEYS} keys, got {n}");
                self.fail_if(n > MAX_CUBE_KEYS, gb.span.start, &m)?;
                ks
            }
            GroupByMode::GroupingSets { keys, .. } => keys,
        };
        let mut binds = Vec::new();
        for k in keys.iter_mut() {
            let kt = self.check_val(&mut k.expr, "group by key must be a single scalar value")?;
            if let Some(a) = &k.alias {
                binds.push((a.clone(), kt, k.span.start));
            }
        }
        if gb.source.is_some() {
            self.scopes.pop();
        }
        self.check_lim_off(&mut gb.limit, &mut gb.offset)?;

        let saved = core::mem::take(&mut self.scopes);
        for sc in &saved {
            let mut m = sc.clone();
            m.retain(|_, v| !v.is_row_scoped);
            self.scopes.push(m);
        }
        let res = self.with_scope(|ck| {
            for (alias, kt, off) in binds {
                ck.bind_name(&alias, off, VarInfo::val(kt))?;
            }
            if !matches!(gb.by, GroupByMode::Plain(_)) {
                let top = ck.scopes.last_mut().unwrap();
                top.insert(String::from("grouping"), VarInfo::val(None));
            }
            ck.bind_name(&gb.into_name, gb.span.start, VarInfo::seq(et))?;
            ck.sv_opt(gb.header_where.as_mut(), "group 'where' condition")?;
            ck.check_clauses(&mut gb.clauses, None)?;
            for k in &mut gb.order_by {
                ck.sv(&mut k.expr, "'order by' key")?;
            }
            ck.check_expr(&mut gb.yield_expr).map(|_| ())
        });
        self.scopes = saved;
        res
    }

    fn check_match_expr(&mut self, m: &mut MatchExpr) -> Result<(), SqError> {
        self.sv(&mut m.subject, "match subject")?;
        for arm in &mut m.arms {
            self.expand_pat(&mut arm.pat)?;
            if let PatternKind::Bind(ref n) = arm.pat.kind
                && self.policy != ShadowingPolicy::Disabled
                && self.lookup_var(n).is_some_and(|v| v.is_pattern)
            {
                let msg = format!(
                    "match arm identifier '{n}' binds a new variable instead of matching pattern '{n}'; use 'x if matches(x, {n}) -> ...'"
                );
                self.warn(arm.pat.span.start, msg);
            }
            self.with_scope(|ck| {
                ck.bind_val(&arm.pat, None, false)?;
                ck.sv_opt(arm.guard.as_mut(), "match guard")?;
                ck.sv(&mut arm.body, "match arm body")
            })?;
        }
        Ok(())
    }

    fn expand_pat(&mut self, pat: &mut Pattern) -> Result<(), SqError> {
        match &mut pat.kind {
            PatternKind::PatLit(pl) => self.expand_pat_lit(pl, pat.span.start),
            PatternKind::Array { items, .. } | PatternKind::Or(items) => {
                items.iter_mut().try_for_each(|it| self.expand_pat(it))
            }
            PatternKind::Object { fields, .. } => {
                fields.iter_mut().try_for_each(|(_, p)| self.expand_pat(p))
            }
            _ => Ok(()),
        }
    }

    fn expand_pat_lit(&mut self, pl: &mut PatternLit, off: usize) -> Result<(), SqError> {
        match pl {
            PatternLit::Regex {
                source,
                typed_captures,
                ..
            } => {
                (*source, *typed_captures) = self.expand_regex_fragments(source, off)?;
                Ok(())
            }
            PatternLit::Struct(inner) => self.expand_pat(inner),
            PatternLit::Peg { source, .. } => {
                crate::lang::peg::compile(source)
                    .map_err(|e| self.err(off, format!("invalid ~peg grammar: {e}")))?;
                Ok(())
            }
            PatternLit::Glob(_) => Ok(()),
        }
    }

    fn expand_regex_fragments(
        &self,
        raw: &str,
        off: usize,
    ) -> Result<(String, Vec<(String, String)>), SqError> {
        let (bytes, mut i) = (raw.as_bytes(), 0usize);
        let (mut out, mut typed) = (String::with_capacity(raw.len()), Vec::new());
        while i < bytes.len() {
            if bytes[i] == b'\\' && bytes.get(i + 1..i + 3) == Some(b"%{") {
                out.push_str("%{");
                i += 3;
                continue;
            }
            if bytes.get(i..i + 2) != Some(b"%{") {
                let ch = raw[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
                continue;
            }
            let Some(rel) = raw[i + 2..].find('}') else {
                return Err(self.err(off, "unterminated '%{...}' regex fragment reference"));
            };
            let spec = &raw[i + 2..i + 2 + rel];
            let parts: Vec<&str> = spec.split(':').collect();
            let bad = parts.is_empty() || parts.len() > 3 || parts[0].is_empty();
            let m = format!("invalid regex fragment syntax '%{{{spec}}}'");
            self.fail_if(bad, off, &m)?;
            let fname = parts[0];
            let Some(var) = self.lookup_var(fname) else {
                return Err(self.err(off, format!("unknown regex fragment '{fname}'")));
            };
            let Some((body, flags)) = &var.is_regex_frag else {
                let m = format!("'{fname}' is not a compile-time ~r/.../ regex fragment");
                return Err(self.err(off, m));
            };
            let w = if flags.is_empty() {
                body.clone()
            } else {
                format!("(?{flags}:{body})")
            };
            match parts.as_slice() {
                [_] => out.push_str(&format!("(?:{w})")),
                [_, cap] | [_, cap, _] => {
                    if let Some(&tag) = parts.get(2) {
                        let m = format!(
                            "unknown regex capture type ':{tag}'; expected :int, :float, or :bool"
                        );
                        self.fail_if(!matches!(tag, "int" | "float" | "bool"), off, &m)?;
                        typed.push((String::from(*cap), String::from(tag)));
                    }
                    out.push_str(&format!("(?P<{cap}>{w})"));
                }
                _ => unreachable!(),
            }
            let m = "expanded regex pattern exceeds 64 KiB limit";
            self.fail_if(out.len() > MAX_REGEX_EXPANDED_BYTES, off, m)?;
            i += 3 + rel;
        }
        Ok((out, typed))
    }

    fn with_for(
        &mut self,
        pat: &Pattern,
        src: &mut Expr,
        hw: &mut Option<Expr>,
        f: impl FnOnce(&mut Self) -> Result<(), SqError>,
    ) -> Result<(), SqError> {
        let et = elem_ty(self.check_expr(src)?.1);
        self.with_scope(|ck| {
            ck.bind_val(pat, et, false)?;
            if let Some(w) = hw {
                ck.check_expr(w)?;
            }
            f(ck)
        })
    }

    fn check_update_items(&mut self, items: &mut [UpdateItem]) -> Result<(), SqError> {
        use UpdateItem as U;
        for item in items {
            match item {
                U::Let {
                    pat,
                    ty,
                    value,
                    span,
                } => self.check_let(pat, ty.as_ref(), value, span.start, false)?,
                U::Where { cond, .. } => self.sv(cond, "'where' condition")?,
                U::For {
                    pat,
                    source: s,
                    header_where: w,
                    items: xs,
                    ..
                } => self.with_for(pat, s, w, |ck| ck.check_update_items(xs))?,
                U::Drop { target, .. } | U::Rename { target, .. } => self.check_lvalue(target)?,
                U::Move { target, anchor, .. } => {
                    self.check_lvalue(target)?;
                    self.check_lvalue(anchor)?;
                }
                U::Set { target, value, .. }
                | U::Insert {
                    anchor: target,
                    value,
                    ..
                }
                | U::Append { target, value, .. }
                | U::Prepend { target, value, .. }
                | U::Merge { target, value, .. } => {
                    self.check_lvalue(target)?;
                    self.sv(value, "update value")?;
                }
            }
        }
        Ok(())
    }

    fn check_lvalue(&mut self, lv: &mut LValue) -> Result<(), SqError> {
        let m = format!("undefined update target root '{}'", lv.root);
        self.fail_if(self.lookup_var(&lv.root).is_none(), lv.span.start, &m)?;
        for step in &mut lv.steps {
            match step {
                LValueStep::Index(e) => self.sv(e, "lvalue index")?,
                LValueStep::Fact(_) | LValueStep::Attr(_) => self.uses_facts = true,
                LValueStep::Field(_) => {}
            }
        }
        Ok(())
    }

    fn check_check_items(&mut self, items: &mut [CheckItem]) -> Result<(), SqError> {
        use CheckItem as C;
        for item in items {
            match item {
                C::Let {
                    pat,
                    ty,
                    value,
                    span,
                } => self.check_let(pat, ty.as_ref(), value, span.start, false)?,
                C::Where { cond, .. } => self.sv(cond, "'where' condition")?,
                C::Rule {
                    on_view,
                    cond,
                    message,
                    ..
                } => {
                    self.sv_opt(on_view.as_mut(), "'on <view>' target")?;
                    self.sv(cond, "assert/warn condition")?;
                    self.sv_opt(message.as_mut(), "assert/warn message")?;
                }
                C::For {
                    pat,
                    source: s,
                    header_where: w,
                    items: xs,
                    ..
                } => self.with_for(pat, s, w, |ck| ck.check_check_items(xs))?,
            }
        }
        Ok(())
    }
}

fn visit_clauses(
    clauses: &mut [ForClause],
    sh: &mut BTreeSet<String>,
    f: &mut impl FnMut(&mut String, &BTreeSet<String>),
) {
    for cl in clauses {
        match cl {
            ForClause::Where { cond, .. } => visit(cond, sh, f),
            ForClause::Let { pat, value, .. } => {
                visit(value, sh, f);
                collect_pat_vars_into(pat, sh);
            }
            ForClause::Join {
                pat, source, on, ..
            } => {
                visit(source, sh, f);
                collect_pat_vars_into(pat, sh);
                visit(on, sh, f);
            }
        }
    }
}

fn visit_for(
    fb: &mut ForBlock,
    sh: &BTreeSet<String>,
    f: &mut impl FnMut(&mut String, &BTreeSet<String>),
) {
    visit(&mut fb.source, sh, f);
    let mut sh2 = sh.clone();
    collect_pat_vars_into(&fb.pat, &mut sh2);
    if let Some(hw) = &mut fb.header_where {
        visit(hw, &sh2, f);
    }
    visit_clauses(&mut fb.clauses, &mut sh2, f);
    for ok in &mut fb.order_by {
        visit(&mut ok.expr, &sh2, f);
    }
    if let Some(l) = &mut fb.limit {
        visit(l, &sh2, f);
    }
    if let Some(o) = &mut fb.offset {
        visit(o, &sh2, f);
    }
    match &mut fb.terminal {
        ForTerminal::Yield(ye) => visit(ye, &sh2, f),
        ForTerminal::For(inner) => visit_for(inner, &sh2, f),
        ForTerminal::Group(gb) => visit_group(gb, &sh2, f),
    }
}

fn visit_group(
    gb: &mut GroupBlock,
    sh: &BTreeSet<String>,
    f: &mut impl FnMut(&mut String, &BTreeSet<String>),
) {
    let mut pre = sh.clone();
    if let Some((pat, src)) = &mut gb.source {
        visit(src, sh, f);
        collect_pat_vars_into(pat, &mut pre);
    }
    if let Some(ni) = &mut gb.nested_item {
        visit(ni, &pre, f);
    }
    let keys = match &mut gb.by {
        GroupByMode::Plain(ks)
        | GroupByMode::Rollup(ks)
        | GroupByMode::Cube(ks)
        | GroupByMode::GroupingSets { keys: ks, .. } => ks,
    };
    let mut post = sh.clone();
    for k in keys {
        visit(&mut k.expr, &pre, f);
        if let Some(a) = &k.alias {
            post.insert(a.clone());
        }
    }
    post.insert(gb.into_name.clone());
    post.insert(String::from("grouping"));
    if let Some(hw) = &mut gb.header_where {
        visit(hw, &post, f);
    }
    visit_clauses(&mut gb.clauses, &mut post, f);
    for ok in &mut gb.order_by {
        visit(&mut ok.expr, &post, f);
    }
    if let Some(l) = &mut gb.limit {
        visit(l, &post, f);
    }
    if let Some(o) = &mut gb.offset {
        visit(o, &post, f);
    }
    visit(&mut gb.yield_expr, &post, f);
}

fn visit_lvalue(
    lv: &mut LValue,
    sh: &BTreeSet<String>,
    f: &mut impl FnMut(&mut String, &BTreeSet<String>),
) {
    f(&mut lv.root, sh);
    for step in &mut lv.steps {
        if let LValueStep::Index(ix) = step {
            visit(ix, sh, f);
        }
    }
}

fn visit_update_items(
    items: &mut [UpdateItem],
    sh: &BTreeSet<String>,
    f: &mut impl FnMut(&mut String, &BTreeSet<String>),
) {
    let mut cur = sh.clone();
    for it in items {
        match it {
            UpdateItem::Let { pat, value, .. } => {
                visit(value, &cur, f);
                collect_pat_vars_into(pat, &mut cur);
            }
            UpdateItem::Where { cond, .. } => visit(cond, &cur, f),
            UpdateItem::For {
                pat,
                source,
                header_where,
                items: body,
                ..
            } => {
                visit(source, &cur, f);
                let mut inner = cur.clone();
                collect_pat_vars_into(pat, &mut inner);
                if let Some(hw) = header_where {
                    visit(hw, &inner, f);
                }
                visit_update_items(body, &inner, f);
            }
            UpdateItem::Set { target, value, .. }
            | UpdateItem::Append { target, value, .. }
            | UpdateItem::Prepend { target, value, .. }
            | UpdateItem::Merge { target, value, .. } => {
                visit_lvalue(target, &cur, f);
                visit(value, &cur, f);
            }
            UpdateItem::Drop { target, .. } | UpdateItem::Rename { target, .. } => {
                visit_lvalue(target, &cur, f);
            }
            UpdateItem::Insert { value, anchor, .. } => {
                visit_lvalue(anchor, &cur, f);
                visit(value, &cur, f);
            }
            UpdateItem::Move { target, anchor, .. } => {
                visit_lvalue(target, &cur, f);
                visit_lvalue(anchor, &cur, f);
            }
        }
    }
}

fn visit(e: &mut Expr, sh: &BTreeSet<String>, f: &mut impl FnMut(&mut String, &BTreeSet<String>)) {
    use ExprKind as EK;
    if let EK::Lambda { params, body } = &mut e.kind {
        let mut sh2 = sh.clone();
        sh2.extend(params.iter().cloned());
        return visit(body, &sh2, f);
    }
    let mut v = |x: &mut Expr| visit(x, sh, f);
    match &mut e.kind {
        EK::Ident(n) => f(n, sh),
        EK::Unary { expr: x, .. }
        | EK::ProjectAll(x)
        | EK::Field { base: x, .. }
        | EK::FactStep { base: x, .. } => v(x),
        EK::DocUpdate { target, items } => {
            visit(target, sh, f);
            visit_update_items(items, sh, f);
        }
        EK::Binary { lhs, rhs, .. } => {
            v(lhs);
            v(rhs);
        }
        EK::Index { base, index, .. } => {
            v(base);
            v(index);
        }
        EK::Slice { base, lo, hi, .. } => {
            v(base);
            lo.iter_mut().chain(hi.iter_mut()).for_each(|x| v(x));
        }
        EK::Call { callee, args } => {
            v(callee);
            args.iter_mut().for_each(v);
        }
        EK::If { branches, else_br } => {
            branches.iter_mut().for_each(|(c, b)| {
                v(c);
                v(b);
            });
            else_br.iter_mut().for_each(|x| v(x));
        }
        EK::Array(is) => is.iter_mut().for_each(|it| match it {
            ArrayItem::Elem(x) | ArrayItem::Spread(x) => v(x),
        }),
        EK::Object(is) => is.iter_mut().for_each(|it| match it {
            ObjectItem::KeyVal { value, .. } | ObjectItem::Spread(value) => v(value),
            ObjectItem::Computed { key, value } => {
                v(key);
                v(value);
            }
        }),
        EK::FStr(ps) => ps.iter_mut().for_each(|p| {
            if let FStrPart::Expr(x) = p {
                v(x);
            }
        }),
        EK::WithFacts { base, entries } => {
            v(base);
            entries.iter_mut().for_each(|ent| v(&mut ent.value));
        }
        EK::For(fb) => visit_for(fb, sh, f),
        EK::Group(gb) => visit_group(gb, sh, f),
        EK::Match(m) => {
            visit(&mut m.subject, sh, f);
            for arm in &mut m.arms {
                let mut sh2 = sh.clone();
                collect_pat_vars_into(&arm.pat, &mut sh2);
                if let Some(g) = &mut arm.guard {
                    visit(g, &sh2, f);
                }
                visit(&mut arm.body, &sh2, f);
            }
        }
        EK::Embed(em) => em.target.iter_mut().for_each(|t| v(t)),
        EK::Window(w) => {
            w.args.iter_mut().for_each(|a| visit(a, sh, f));
            w.partition_by.iter_mut().for_each(|p| visit(p, sh, f));
            w.order_by
                .iter_mut()
                .for_each(|ok| visit(&mut ok.expr, sh, f));
        }
        EK::Lit(_) | EK::PatternLit(_) | EK::Lambda { .. } => {}
    }
}

fn expr_references_any(expr: &mut Expr, names: &BTreeSet<String>) -> bool {
    let mut found = false;
    visit(expr, &BTreeSet::new(), &mut |n, cs| {
        found |= !cs.contains(n) && names.contains(n);
    });
    found
}

fn qualify_module_decls(decls: &mut [Decl], ns: &str) {
    let (mut lvals, mut lshapes) = (BTreeSet::new(), BTreeSet::new());
    for d in decls.iter() {
        match d {
            Decl::Def(dd) => _ = lvals.insert(dd.name.clone()),
            Decl::Shape(sd) => _ = lshapes.insert(sd.name.clone()),
            Decl::Let { pat, .. } => {
                if let PatternKind::Bind(n) = &pat.kind {
                    lvals.insert(n.clone());
                }
            }
            _ => {}
        }
    }
    let qual_e = |e: &mut Expr, sh: &BTreeSet<String>| {
        visit(e, sh, &mut |n, cs| {
            if !cs.contains(n) && lvals.contains(n) {
                *n = format!("{ns}.{n}");
            }
        });
    };
    let qt = |t: &mut TypeExpr| qualify_ty(t, ns, &lshapes);
    for d in decls {
        match d {
            Decl::Def(dd) => {
                let sh: BTreeSet<String> = dd.params.iter().map(|p| p.name.clone()).collect();
                qual_e(&mut dd.body, &sh);
                dd.params
                    .iter_mut()
                    .filter_map(|p| p.ty.as_mut())
                    .for_each(qt);
                dd.ret_ty.iter_mut().for_each(qt);
            }
            Decl::Let { value, ty, .. } => {
                qual_e(value, &BTreeSet::new());
                ty.iter_mut().for_each(qt);
            }
            Decl::Shape(sd) => sd.fields.iter_mut().for_each(|f| qt(&mut f.ty)),
            _ => {}
        }
    }
}

fn qualify_ty(ty: &mut TypeExpr, ns: &str, ls: &BTreeSet<String>) {
    match ty {
        TypeExpr::Named { alias: None, name } if ls.contains(name) => {
            *name = format!("{ns}.{name}")
        }
        TypeExpr::List(e) | TypeExpr::Map(e) | TypeExpr::Nullable(e) => qualify_ty(e, ns, ls),
        TypeExpr::Union(ts) => ts.iter_mut().for_each(|t| qualify_ty(t, ns, ls)),
        TypeExpr::InlineObj { fields, .. } => fields
            .iter_mut()
            .for_each(|f| qualify_ty(&mut f.ty, ns, ls)),
        _ => {}
    }
}
