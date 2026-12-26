//! Unified cross-language `~lang{...}` / `~lang#{...}#` embed registry, per-session compiled-embed
//! cache, `VmStore` reuse across rows, and `NavEmbedProvider` (`jsonpath` / `xpath` / `css`).

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::sync::Arc;
use alloc::{vec, vec::Vec};
use core::fmt::{self, Write as _};

use crate::engine::stdlib::scalars_to_column;
use crate::engine::vm::{
    JqEmbedHook, JqRunConfig, JqRuntimeHooks, ValueHandle as VH, ValueTag as VT, VmConstWatermark,
    VmStore, eval_jq_program, handle_to_scalar, handle_to_scalar_checked,
    write_handle_json_checked,
};
use crate::host::{CancelToken, Clock, Executor, InlineExecutor, NeverCancel, NoopClock};
use crate::ir::nav::{DisplaySuffix, NavPlan};
use crate::ir::{EmbedMode, JqEmbedSpec};
use crate::lang::is_format_tag;
use crate::lang::jq::CompiledJq;
use crate::lang::sq::CompiledSq;
use crate::model::columnar::{LogicalType, OwnedBatch, ScalarValue};
use crate::model::{Node, NodeKind, NodeRole, SourceError, TreeTape, node_flags};

use super::jq_wire::{
    compile_jq_vars, default_json_parse_hook, eval_jq_program_on_batches_at_depth,
    push_checked_str, wire_limits,
};
use super::sources::{BatchTableSource, TableSource, table_schema_from_batches};
use super::sq_wire::SqRunOptions;
use super::{QueryEngine, QueryError, col_name, make_batch, single_col_batch};

pub(super) const MAX_EMBED_DEPTH: usize = 8;
const MAX_EMBED_CACHE_ENTRIES: usize = 64;

/// Extension hook allowing cross-language `~lang{...}` embeds (`jsonpath`, `xpath`, `css`,
/// `jq`, `sq`, `peg`) to register cleanly without coupling `ops::query` to any specific language.
pub trait EmbedProvider: Send + Sync {
    /// Evaluates an embedded `body` query against optional `input` batches, returning output rows.
    fn eval_embed(
        &self,
        lang: &str,
        body: &str,
        input: &[OwnedBatch],
    ) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError>;
}

/// Registry mapping embedded language names (`"jsonpath"`, `"xpath"`, `"css"`, ...) to their
/// [`EmbedProvider`].
#[derive(Clone, Default)]
pub struct EmbedRegistry {
    providers: BTreeMap<String, Arc<dyn EmbedProvider>>,
    custom_langs: BTreeSet<String>,
    include_builtins: bool,
}

impl fmt::Debug for EmbedRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EmbedRegistry")
            .field("include_builtins", &self.include_builtins)
            .field("custom_langs", &self.providers.keys().collect::<Vec<_>>())
            .finish()
    }
}

static SQL_BUILTIN_EMBED: SqlEmbedProvider = SqlEmbedProvider;
static JQ_BUILTIN_EMBED: JqEmbedProvider = JqEmbedProvider;
static SQ_BUILTIN_EMBED: SqEmbedProvider = SqEmbedProvider;
static PEG_BUILTIN_EMBED: PegEmbedProvider = PegEmbedProvider;
static NAV_BUILTIN_EMBED: NavEmbedProvider = NavEmbedProvider;

impl EmbedRegistry {
    /// Creates an empty [`EmbedRegistry`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            providers: BTreeMap::new(),
            custom_langs: BTreeSet::new(),
            include_builtins: false,
        }
    }

    /// Creates a registry backed by static built-in enabled language providers (`jsonpath`,
    /// `xpath`, `css`, `sql`, `jq`, `sq`, `peg`) with zero heap allocations.
    #[must_use]
    pub const fn with_builtins() -> Self {
        Self {
            providers: BTreeMap::new(),
            custom_langs: BTreeSet::new(),
            include_builtins: true,
        }
    }

    /// Registers `provider` under case-insensitive language key `lang`.
    pub fn register(&mut self, lang: &str, provider: Arc<dyn EmbedProvider>) {
        let key = lang.to_ascii_lowercase();
        self.custom_langs.insert(key.clone());
        self.providers.insert(key, provider);
    }

    /// Returns `true` when `lang` was explicitly overridden via [`Self::register`].
    pub(super) fn is_custom(&self, lang: &str) -> bool {
        self.custom_langs.contains(&lang.to_ascii_lowercase())
    }

    /// Resolves a registered provider by case-insensitive language name (custom override first,
    /// then static zero-allocation built-in fallback).
    #[must_use]
    pub fn get(&self, lang: &str) -> Option<&dyn EmbedProvider> {
        let key = lang.to_ascii_lowercase();
        if let Some(p) = self.providers.get(&key) {
            return Some(p.as_ref());
        }
        if !self.include_builtins {
            return None;
        }
        match key.as_str() {
            "sql" => Some(&SQL_BUILTIN_EMBED),
            "jq" => Some(&JQ_BUILTIN_EMBED),
            "sq" => Some(&SQ_BUILTIN_EMBED),
            "peg" => Some(&PEG_BUILTIN_EMBED),
            "jsonpath" | "xpath" | "css" => Some(&NAV_BUILTIN_EMBED),
            _ => None,
        }
    }
}

/// Checks whether `lang` (stripping optional `:mode` suffix) is a data format tag rather than an
/// embedded query language.
#[doc(hidden)]
pub fn validate_embed_tag(raw_lang: &str) -> Result<(String, Option<EmbedMode>), QueryError> {
    let (base, mode) = match raw_lang.split_once(':') {
        Some((l, m)) => {
            let pm = match m.to_ascii_lowercase().as_str() {
                "scalar" => EmbedMode::Scalar,
                "table" => EmbedMode::Table,
                "text" => EmbedMode::Text,
                other => {
                    return Err(QueryError::Embed(alloc::format!(
                        "unknown embed mode ':{other}'; expected :scalar, :table, or :text"
                    )));
                }
            };
            (l.to_ascii_lowercase(), Some(pm))
        }
        None => (raw_lang.to_ascii_lowercase(), None),
    };
    if is_format_tag(&base) {
        return Err(QueryError::Embed(alloc::format!(
            "~{base}{{...}} is a data format, not a query language; supported embedded query languages are ~sq, ~jq, ~sql, ~jsonpath, ~xpath, ~css, ~peg"
        )));
    }
    Ok((base, mode))
}

pub(super) fn child_for_embed(
    parent: Option<&QueryEngine>,
    registry: &EmbedRegistry,
    keep_primary: bool,
    params: Option<BTreeMap<String, ScalarValue>>,
) -> QueryEngine {
    QueryEngine::from_parts(
        keep_primary
            .then(|| parent.and_then(|p| p.primary_source().cloned()))
            .flatten(),
        parent.map(|p| p.tables_map().clone()).unwrap_or_default(),
        params
            .or_else(|| parent.map(|p| p.params_map().clone()))
            .unwrap_or_default(),
        parent.map_or_else(|| registry.clone(), |p| p.embeds_ref().clone()),
        parent.map(|p| p.options_ref().clone()).unwrap_or_default(),
    )
}

// ---------------------------------------------------------------------------
// Built-in providers + nav DisplaySuffix rendering
// ---------------------------------------------------------------------------

struct JqEmbedProvider;
impl EmbedProvider for JqEmbedProvider {
    fn eval_embed(
        &self,
        _: &str,
        body: &str,
        input: &[OwnedBatch],
    ) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
        let compiled = compile_jq_vars(body, &[]).map_err(QueryError::Embed)?;
        eval_jq_program_on_batches_at_depth(
            &compiled.program,
            &[],
            input,
            None,
            &EmbedRegistry::with_builtins(),
            None,
            None,
            1,
            true,
        )
    }
}

struct SqlEmbedProvider;
impl EmbedProvider for SqlEmbedProvider {
    fn eval_embed(
        &self,
        _: &str,
        body: &str,
        input: &[OwnedBatch],
    ) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
        let mut eng = QueryEngine::new();
        if !input.is_empty() {
            let schema = table_schema_from_batches(input, &[], &[]);
            eng = eng.with_primary(Arc::new(BatchTableSource::new(schema, input.to_vec())));
        }
        let res = eng.query_sql_serial(body)?;
        Ok((res.column_names, res.batches))
    }
}

struct SqEmbedProvider;
impl EmbedProvider for SqEmbedProvider {
    fn eval_embed(
        &self,
        _: &str,
        body: &str,
        input: &[OwnedBatch],
    ) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
        let eng = QueryEngine::new();
        let vals = super::sq_wire::batches_to_scalars(input, None, false, false);
        let opts = SqRunOptions {
            extra_inputs: vals.clone(),
            ..SqRunOptions::default()
        };
        let doc = match vals.len() {
            0 => ScalarValue::Null,
            1 => {
                let single = vals.into_iter().next().unwrap();
                #[cfg(feature = "fmt-json")]
                if let ScalarValue::Utf8(ref s) = single
                    && matches!(s.trim().as_bytes().first(), Some(b'{' | b'['))
                    && let Ok(tape) = crate::formats::json::build(s.trim().as_bytes())
                    && !tape.nodes().is_empty()
                {
                    tape.to_scalar(0)
                } else {
                    single
                }
                #[cfg(not(feature = "fmt-json"))]
                single
            }
            _ => ScalarValue::List(vals),
        };
        let compiled = eng.compile_sq_with_options(body, &opts.compile)?;
        let out = eng.eval_compiled_sq_scalar_at_depth(&compiled, doc, &opts, 1)?;
        Ok((
            vec![String::from("value")],
            single_col_batch(LogicalType::Variant, &out.values)?,
        ))
    }
}

fn compile_peg_engine(body: &str) -> Result<crate::engine::auto::PegEngine, QueryError> {
    let prog =
        crate::lang::peg::compile(body).map_err(|e| QueryError::Embed(alloc::format!("{e}")))?;
    crate::engine::auto::PegEngine::new(prog).map_err(|e| QueryError::Embed(alloc::format!("{e}")))
}

fn eval_peg_str(
    eng: &crate::engine::auto::PegEngine,
    s: &str,
    sc: &mut crate::engine::auto::PegScratch,
    out: &mut Vec<ScalarValue>,
) -> Result<(), QueryError> {
    let lim = crate::engine::auto::PegLimits::default();
    match eng.parse_to_tape(s.as_bytes(), true, &lim, sc) {
        Ok(tr) if !tr.tape.nodes().is_empty() => out.push(tr.tape.to_scalar(0)),
        Ok(tr) => out.push(ScalarValue::Utf8(String::from(&s[..tr.end_pos]))),
        Err(crate::engine::auto::PegError::NoMatch(_)) => {}
        Err(e) => return Err(QueryError::Embed(alloc::format!("{e}"))),
    }
    Ok(())
}

struct PegEmbedProvider;
impl EmbedProvider for PegEmbedProvider {
    fn eval_embed(
        &self,
        _: &str,
        body: &str,
        input: &[OwnedBatch],
    ) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
        let eng = compile_peg_engine(body)?;
        let (mut results, mut sc) = (Vec::new(), crate::engine::auto::PegScratch::new());
        if input.is_empty() {
            eval_peg_str(&eng, "", &mut sc, &mut results)?;
        } else {
            for b in input.iter().filter(|b| !b.columns.is_empty()) {
                for r in 0..b.len() {
                    let phys = b.sel.as_ref().map_or(r, |s| s[r] as usize);
                    if let ScalarValue::Utf8(s) = b.columns[0].slice_row_typed_scalar(phys) {
                        eval_peg_str(&eng, &s, &mut sc, &mut results)?;
                    }
                }
            }
        }
        Ok((
            vec![String::from("match")],
            single_col_batch(LogicalType::Variant, &results)?,
        ))
    }
}

fn compile_nav_plan(
    lang_lc: &str,
    body: &str,
    xpath_ns: &[(String, String)],
) -> Result<NavPlan, QueryError> {
    match lang_lc {
        "jsonpath" => crate::lang::jsonpath::compile(body),
        "xpath" => {
            if xpath_ns.is_empty() {
                crate::lang::xpath::compile(body)
            } else {
                crate::lang::xpath::compile_with_options(
                    body,
                    &crate::lang::xpath::XPathOptions {
                        namespaces: xpath_ns.to_vec(),
                        ..Default::default()
                    },
                )
            }
        }
        "css" => crate::lang::css::compile(body),
        other => {
            return Err(QueryError::Embed(alloc::format!(
                "unsupported embed '{other}'"
            )));
        }
    }
    .map_err(|e| QueryError::Embed(alloc::format!("{e}")))
}

fn nlossy(t: &TreeTape<'_>, n: Node) -> String {
    t.raw_bytes(n)
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .unwrap_or_default()
}

type ElemAttrs = (String, Vec<(String, String)>, usize, usize);

fn elem_attrs(t: &TreeTape<'_>, idx: usize, sc: &mut Vec<u8>) -> Option<ElemAttrs> {
    let ns = t.nodes();
    let n = *ns.get(idx)?;
    if n.kind() != Some(NodeKind::Element) {
        return None;
    }
    let end = idx.saturating_add(n.n() as usize).min(ns.len());
    let tag = ns
        .get(idx + 1)
        .map_or_else(String::new, |&tn| nlossy(t, tn));
    let (mut attrs, mut c) = (Vec::new(), idx + 2);
    while c + 1 < end
        && ns[c].role() == Some(NodeRole::Key)
        && ns[c + 1].kind() == Some(NodeKind::Attr)
    {
        attrs.push((t.decode_string_lossy(ns[c], sc), nlossy(t, ns[c + 1])));
        c += 2;
    }
    Some((tag, attrs, c, end))
}

fn elem_text(t: &TreeTape<'_>, idx: usize) -> String {
    let ns = t.nodes();
    let Some(&n) = ns.get(idx) else {
        return String::new();
    };
    match n.kind() {
        Some(NodeKind::Text | NodeKind::Attr) => nlossy(t, n),
        Some(NodeKind::String) => t.decode_string_lossy(n, &mut Vec::new()),
        _ if n.is_container() => {
            let end = idx.saturating_add(n.n() as usize).min(ns.len());
            ns[idx + 1..end]
                .iter()
                .filter(|c| c.kind() == Some(NodeKind::Text))
                .map(|&c| nlossy(t, c))
                .collect()
        }
        _ => String::new(),
    }
}

fn elem_pup(t: &TreeTape<'_>, idx: usize, sc: &mut Vec<u8>) -> ScalarValue {
    let Some((tag, attrs, mut c, end)) = elem_attrs(t, idx, sc) else {
        return if idx < t.nodes().len() {
            t.to_scalar(idx)
        } else {
            ScalarValue::Null
        };
    };
    let mut fs = Vec::with_capacity(attrs.len() + 3);
    fs.push((Box::from("tag"), ScalarValue::Utf8(tag)));
    fs.extend(
        attrs
            .into_iter()
            .map(|(k, v)| (k.into_boxed_str(), ScalarValue::Utf8(v))),
    );
    let (ns, mut txt, mut kids) = (t.nodes(), String::new(), Vec::new());
    while c < end {
        let cn = ns[c];
        if cn.kind() == Some(NodeKind::Element) {
            kids.push(elem_pup(t, c, sc));
            c = t.next_sibling(c);
        } else if cn.kind() == Some(NodeKind::Text) && (cn.flags() & node_flags::IS_WS_ONLY) == 0 {
            txt.push_str(&nlossy(t, cn));
            c += 1;
        } else {
            c = t.next_sibling(c);
        }
    }
    if !txt.is_empty() {
        fs.push((Box::from("text"), ScalarValue::Utf8(txt)));
    }
    if !kids.is_empty() {
        fs.push((Box::from("children"), ScalarValue::List(kids)));
    }
    ScalarValue::Struct(fs)
}

fn elem_xml(t: &TreeTape<'_>, idx: usize, sc: &mut Vec<u8>) -> String {
    let Some((tag, attrs, mut c, end)) = elem_attrs(t, idx, sc) else {
        return elem_text(t, idx);
    };
    let mut out = alloc::format!("<{tag}");
    for (k, v) in attrs {
        let _ = write!(out, " {k}=\"{v}\"");
    }
    out.push('>');
    let ns = t.nodes();
    while c < end {
        let cn = ns[c];
        if cn.kind() == Some(NodeKind::Element) {
            out.push_str(&elem_xml(t, c, sc));
            c = t.next_sibling(c);
        } else if cn.kind() == Some(NodeKind::Text) {
            out.push_str(&nlossy(t, cn));
            c += 1;
        } else {
            c = t.next_sibling(c);
        }
    }
    let _ = write!(out, "</{tag}>");
    out
}

fn eval_nav_doc_bytes(
    lang_lc: &str,
    plan: &NavPlan,
    bytes: &[u8],
    out: &mut Vec<ScalarValue>,
) -> Result<(), QueryError> {
    use crate::engine::nav::{NavOptions, NavValue, eval_plan};
    use crate::formats::{
        detect::sniff_bytes,
        dispatch::{ReadOptions, with_doc_tape},
    };
    use crate::model::format::FormatId;
    enum NavDocErr {
        Src(SourceError),
        Q(QueryError),
    }
    impl From<SourceError> for NavDocErr {
        fn from(e: SourceError) -> Self {
            Self::Src(e)
        }
    }
    let is_markup = matches!(lang_lc, "xpath" | "css");
    let (def, fallback) = if is_markup {
        (FormatId::Xml, FormatId::Json)
    } else {
        (FormatId::Json, FormatId::Xml)
    };
    let primary = sniff_bytes(bytes).format.unwrap_or(def);
    let (opts, ro) = (NavOptions::default(), ReadOptions::default());
    let mut first_src_err: Option<SourceError> = None;
    for fmt in [primary, fallback] {
        match with_doc_tape::<(), NavDocErr>(bytes, fmt, &ro, |tape, _| {
            let res = eval_plan(tape, plan, &opts).map_err(|e| NavDocErr::Q(e.into()))?;
            match res.value {
                NavValue::NodeSet(ns) => {
                    let mut sc = Vec::new();
                    for h in ns {
                        let idx = h as usize;
                        if idx >= tape.nodes().len() {
                            continue;
                        }
                        let val = match &res.display_suffix {
                            DisplaySuffix::Text => ScalarValue::Utf8(elem_text(tape, idx)),
                            DisplaySuffix::Attr(name) => {
                                let Some(v) = elem_attrs(tape, idx, &mut sc).and_then(|e| {
                                    e.1.into_iter().find(|(k, _)| k == name).map(|(_, v)| v)
                                }) else {
                                    continue;
                                };
                                ScalarValue::Utf8(v)
                            }
                            DisplaySuffix::Html => ScalarValue::Utf8(elem_xml(tape, idx, &mut sc)),
                            DisplaySuffix::Json => elem_pup(tape, idx, &mut sc),
                            DisplaySuffix::Table => {
                                if let Some(ScalarValue::List(rows)) =
                                    crate::engine::nav::extract_display_node(
                                        tape,
                                        idx,
                                        &DisplaySuffix::Table,
                                    )
                                {
                                    out.extend(rows);
                                }
                                continue;
                            }
                            DisplaySuffix::Default => tape.to_scalar(idx),
                        };
                        out.push(val);
                    }
                }
                NavValue::Boolean(b) => out.push(ScalarValue::Bool(b)),
                NavValue::Number(n) => out.push(ScalarValue::Float64(n)),
                NavValue::String(s) => out.push(ScalarValue::Utf8(s)),
            }
            Ok(())
        }) {
            Ok(()) => return Ok(()),
            Err(NavDocErr::Q(q)) => return Err(q),
            Err(NavDocErr::Src(se)) if fmt != fallback => {
                first_src_err.get_or_insert(se);
                continue;
            }
            Err(NavDocErr::Src(se)) => {
                let err = first_src_err.unwrap_or(se);
                return Err(QueryError::Embed(alloc::format!(
                    "~{lang_lc}{{...}} document parse error: {err}"
                )));
            }
        }
    }
    Ok(())
}

fn eval_nav_on_batches(
    lang_lc: &str,
    body: &str,
    xpath_ns: &[(String, String)],
    input: &[OwnedBatch],
) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
    let plan = compile_nav_plan(lang_lc, body, xpath_ns)?;
    let is_markup = matches!(lang_lc, "xpath" | "css");
    let mut results = Vec::new();
    if input.is_empty() {
        eval_nav_doc_bytes(
            lang_lc,
            &plan,
            if is_markup { b"<root/>" } else { b"{}" },
            &mut results,
        )?;
    } else {
        for row in super::exec::batches_to_rows(input) {
            if let Some(ScalarValue::Utf8(s)) = row.first() {
                eval_nav_doc_bytes(lang_lc, &plan, s.as_bytes(), &mut results)?;
            }
        }
    }
    Ok((
        vec![String::from("value")],
        single_col_batch(LogicalType::Variant, &results)?,
    ))
}

struct NavEmbedProvider;

impl EmbedProvider for NavEmbedProvider {
    fn eval_embed(
        &self,
        lang: &str,
        body: &str,
        input: &[OwnedBatch],
    ) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
        eval_nav_on_batches(&lang.to_ascii_lowercase(), body, &[], input)
    }
}

// ---------------------------------------------------------------------------
// Unified SQL/Plan `PlanOp::Embed` dispatcher
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_plan_embed(
    engine: &QueryEngine,
    lang: &str,
    body: &str,
    in_names: &[String],
    in_schema: &[LogicalType],
    in_batches: Vec<OwnedBatch>,
    has_input: bool,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    clock: &dyn Clock,
    embed_depth: usize,
) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
    if embed_depth >= MAX_EMBED_DEPTH {
        return Err(QueryError::Embed(String::from(
            "embedded query nesting depth limit exceeded",
        )));
    }
    let (base_lang, mode) = validate_embed_tag(lang)?;
    let next_depth = embed_depth + 1;
    let is_custom = engine.embeds_ref().is_custom(&base_lang);
    let (names, batches) = match base_lang.as_str() {
        "jq" if !is_custom => {
            let vars: Vec<&str> = engine.params_map().keys().map(String::as_str).collect();
            let compiled = compile_jq_vars(body, &vars).map_err(QueryError::Embed)?;
            eval_jq_program_on_batches_at_depth(
                &compiled.program,
                in_names,
                &in_batches,
                Some(engine),
                engine.embeds_ref(),
                Some(clock),
                Some(cancel),
                next_depth,
                true,
            )?
        }
        "sq" if !is_custom => eval_sq_embed_batches_at_depth(
            body,
            in_names,
            &in_batches,
            Some(engine),
            Some(clock),
            Some(cancel),
            next_depth,
        )?,
        "sql" if !is_custom => {
            let mut sub_eng = child_for_embed(Some(engine), engine.embeds_ref(), !has_input, None);
            if has_input {
                let schema = table_schema_from_batches(&in_batches, in_names, in_schema);
                sub_eng = sub_eng.with_primary(Arc::new(BatchTableSource::new(schema, in_batches)));
            }
            let sub_plan = sub_eng.compile_sql(body)?;
            let sub_res = super::exec::execute_plan_at_depth(
                &sub_eng, &sub_plan, exec, cancel, clock, next_depth,
            )?;
            (sub_res.column_names, sub_res.batches)
        }
        "jsonpath" | "xpath" | "css" if !is_custom => eval_nav_on_batches(
            &base_lang,
            body,
            &engine.options_ref().xpath_ns,
            &in_batches,
        )?,
        _ => engine
            .embeds_ref()
            .get(&base_lang)
            .ok_or_else(|| {
                QueryError::Embed(alloc::format!(
                    "no embed provider registered for '~{base_lang}{{...}}'"
                ))
            })?
            .eval_embed(&base_lang, body, &in_batches)?,
    };
    apply_sql_embed_mode(mode, names, batches)
}

fn eval_sq_embed_batches_at_depth(
    body: &str,
    col_names: &[String],
    batches: &[OwnedBatch],
    engine: Option<&QueryEngine>,
    clock: Option<&dyn Clock>,
    cancel: Option<&dyn CancelToken>,
    embed_depth: usize,
) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
    if embed_depth > MAX_EMBED_DEPTH {
        return Err(QueryError::Embed(String::from(
            "embedded query nesting depth limit exceeded",
        )));
    }
    let owned = engine.is_none().then(QueryEngine::new);
    let eng = engine.unwrap_or_else(|| owned.as_ref().unwrap());
    let opts = SqRunOptions {
        clock,
        cancel,
        ..SqRunOptions::default()
    };
    let compiled = eng.compile_sq_with_options(body, &opts.compile)?;
    let rows = if batches.is_empty() {
        vec![ScalarValue::Null]
    } else {
        super::sq_wire::batches_to_scalars(batches, Some(col_names), false, false)
    };
    let mut store = Box::new(VmStore::new(b""));
    let wm = store.const_watermark();
    let mut out = Vec::new();
    for row_sv in rows {
        let res = eng.eval_compiled_sq_scalar_with_store(
            &compiled,
            &row_sv,
            &mut store,
            wm,
            &opts,
            embed_depth,
        )?;
        out.extend(res.values);
    }
    Ok((
        vec![String::from("value")],
        single_col_batch(LogicalType::Variant, &out)?,
    ))
}

fn apply_sql_embed_mode(
    mode: Option<EmbedMode>,
    names: Vec<String>,
    batches: Vec<OwnedBatch>,
) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
    match mode {
        Some(EmbedMode::Text) => {
            let mut store = VmStore::new(b"");
            let text = format_rows_as_text(&super::exec::batches_to_rows(&batches), &mut store);
            Ok((
                vec![String::from("text")],
                single_col_batch(LogicalType::Utf8, &[ScalarValue::Utf8(text)])?,
            ))
        }
        Some(EmbedMode::Scalar) if names.len() > 1 => {
            let vals: Vec<_> = super::exec::batches_to_rows(&batches)
                .into_iter()
                .map(|row| {
                    ScalarValue::Struct(
                        row.into_iter()
                            .enumerate()
                            .map(|(i, v)| (col_name(&names, i).into_boxed_str(), v))
                            .collect(),
                    )
                })
                .collect();
            Ok((
                vec![String::from("value")],
                single_col_batch(LogicalType::Variant, &vals)?,
            ))
        }
        Some(EmbedMode::Table) if names.len() == 1 => {
            let mut store = VmStore::new(b"");
            let items: Vec<_> = super::exec::batches_to_rows(&batches)
                .into_iter()
                .filter_map(|mut r| r.pop())
                .map(|v| handle_to_scalar(store.from_scalar(&v), &store))
                .flat_map(|v| match v {
                    ScalarValue::List(xs)
                        if xs.iter().all(|x| matches!(x, ScalarValue::Struct(_))) =>
                    {
                        xs
                    }
                    other => vec![other],
                })
                .collect();
            if items.is_empty() || !items.iter().all(|v| matches!(v, ScalarValue::Struct(_))) {
                return Ok((names, batches));
            }
            let src = BatchTableSource::from_scalar(ScalarValue::List(items))?;
            let out_names = TableSource::table_schema(&src)
                .columns
                .into_iter()
                .map(|c| c.name)
                .collect();
            let out_batches = TableSource::scan(&src, None, &[], &InlineExecutor, &NeverCancel)?;
            Ok((out_names, out_batches))
        }
        _ => Ok((names, batches)),
    }
}

// ---------------------------------------------------------------------------
// Per-session compiled-embed cache & `RegistryEmbedHook`
// ---------------------------------------------------------------------------

type EmbedCacheKey = (String, String, Vec<String>);

enum CachedEmbed {
    Jq(Arc<CompiledJq>),
    Sq(Arc<CompiledSq>),
    Nav(Arc<NavPlan>),
    Peg(Arc<crate::engine::auto::PegEngine>),
}

/// Bridges `JqEmbedHook` inside `engine::vm` to [`EmbedRegistry`] with 3-mode materialization,
/// per-session compiled-embed caching keyed by `(lang, body, param_names)`, and reusable
/// [`VmStore`] / `PegScratch` across rows.
#[doc(hidden)]
pub struct RegistryEmbedHook<'a> {
    registry: &'a EmbedRegistry,
    engine: Option<&'a QueryEngine>,
    embed_depth: usize,
    cfg: JqRunConfig,
    clock: Option<&'a dyn Clock>,
    cancel: Option<&'a dyn CancelToken>,
    sq_opts: Option<&'a SqRunOptions<'a>>,
    cache: BTreeMap<EmbedCacheKey, CachedEmbed>,
    sq_store: Option<(Box<VmStore<'static>>, VmConstWatermark)>,
    peg_scratch: Option<crate::engine::auto::PegScratch>,
}

const DEFAULT_WIRE_CFG: JqRunConfig = JqRunConfig {
    max_steps: crate::engine::vm::DEFAULT_MAX_STEPS,
    max_mem_bytes: 64 * 1024 * 1024,
    max_stack_depth: 4096,
    max_fork_depth: 8192,
    max_call_depth: 1024,
    exit_status: false,
};

impl<'a> RegistryEmbedHook<'a> {
    const fn init(registry: &'a EmbedRegistry, engine: Option<&'a QueryEngine>) -> Self {
        Self {
            registry,
            engine,
            embed_depth: 0,
            cfg: DEFAULT_WIRE_CFG,
            clock: None,
            cancel: None,
            sq_opts: None,
            cache: BTreeMap::new(),
            sq_store: None,
            peg_scratch: None,
        }
    }
    /// Creates a new [`RegistryEmbedHook`] backed by `registry`.
    #[must_use]
    pub const fn new(registry: &'a EmbedRegistry) -> Self {
        Self::init(registry, None)
    }
    pub(super) const fn from_engine(engine: &'a QueryEngine) -> Self {
        Self::init(engine.embeds_ref(), Some(engine))
    }
    pub(super) const fn with_runtime(
        mut self,
        cfg: JqRunConfig,
        clock: Option<&'a dyn Clock>,
        cancel: Option<&'a dyn CancelToken>,
    ) -> Self {
        (self.cfg, self.clock, self.cancel) = (cfg, clock, cancel);
        self
    }
    pub(super) const fn with_embed_depth(mut self, embed_depth: usize) -> Self {
        self.embed_depth = embed_depth;
        self
    }
    pub(super) const fn with_sq_opts(mut self, opts: &'a SqRunOptions<'a>) -> Self {
        self.sq_opts = Some(opts);
        self
    }

    fn insert_cache(&mut self, key: EmbedCacheKey, val: CachedEmbed) {
        if self.cache.len() >= MAX_EMBED_CACHE_ENTRIES {
            self.cache.clear();
        }
        self.cache.insert(key, val);
    }

    fn get_or_compile_jq(
        &mut self,
        body: &str,
        param_names: Vec<String>,
    ) -> Result<Arc<CompiledJq>, String> {
        let key = (String::from("jq"), String::from(body), param_names);
        if let Some(CachedEmbed::Jq(c)) = self.cache.get(&key) {
            return Ok(Arc::clone(c));
        }
        let vrefs: Vec<&str> = key.2.iter().map(String::as_str).collect();
        let compiled = Arc::new(compile_jq_vars(body, &vrefs)?);
        self.insert_cache(key, CachedEmbed::Jq(Arc::clone(&compiled)));
        Ok(compiled)
    }

    fn get_or_compile_sq(
        &mut self,
        sub_eng: &QueryEngine,
        body: &str,
        sq_opts: &SqRunOptions<'_>,
        param_names: Vec<String>,
    ) -> Result<Arc<CompiledSq>, String> {
        let key = (String::from("sq"), String::from(body), param_names);
        if let Some(CachedEmbed::Sq(c)) = self.cache.get(&key) {
            return Ok(Arc::clone(c));
        }
        let compiled = Arc::new(
            sub_eng
                .compile_sq_with_options(body, &sq_opts.compile)
                .map_err(|e| alloc::format!("{e}"))?,
        );
        self.insert_cache(key, CachedEmbed::Sq(Arc::clone(&compiled)));
        Ok(compiled)
    }

    fn get_or_compile_nav(&mut self, lang: &str, body: &str) -> Result<Arc<NavPlan>, String> {
        let ns = self
            .engine
            .map(|e| e.options_ref().xpath_ns.as_slice())
            .unwrap_or(&[]);
        let key = (String::from(lang), String::from(body), Vec::new());
        if let Some(CachedEmbed::Nav(p)) = self.cache.get(&key) {
            return Ok(Arc::clone(p));
        }
        let plan = Arc::new(compile_nav_plan(lang, body, ns).map_err(|e| alloc::format!("{e}"))?);
        self.insert_cache(key, CachedEmbed::Nav(Arc::clone(&plan)));
        Ok(plan)
    }

    fn get_or_compile_peg(
        &mut self,
        body: &str,
    ) -> Result<Arc<crate::engine::auto::PegEngine>, String> {
        let key = (String::from("peg"), String::from(body), Vec::new());
        if let Some(CachedEmbed::Peg(p)) = self.cache.get(&key) {
            return Ok(Arc::clone(p));
        }
        let eng = Arc::new(compile_peg_engine(body).map_err(|e| alloc::format!("{e}"))?);
        self.insert_cache(key, CachedEmbed::Peg(Arc::clone(&eng)));
        Ok(eng)
    }
}

fn handle_as_embed_text(
    h: VH,
    store: &mut VmStore<'_>,
    cfg: JqRunConfig,
    cancel: Option<&dyn CancelToken>,
) -> Result<String, String> {
    let (hu, (_, str_lim, work_lim)) = (store.unbox_tree_scalar(h), wire_limits(cfg));
    if matches!(hu.tag(), VT::StrInline | VT::StrSpan) {
        let bytes = store.str_bytes(&hu);
        if bytes.len() > str_lim {
            return Err(String::from("embed text exceeds memory limit"));
        }
        Ok(String::from_utf8_lossy(bytes).into_owned())
    } else {
        let mut out = String::new();
        write_handle_json_checked(hu, store, &mut out, str_lim, work_lim, cancel)?;
        Ok(out)
    }
}

fn project_embed_handles(
    mode: EmbedMode,
    outs: Vec<VH>,
    cfg: JqRunConfig,
    cancel: Option<&dyn CancelToken>,
    store: &mut VmStore<'_>,
) -> Result<Vec<VH>, String> {
    Ok(match mode {
        EmbedMode::Scalar => outs,
        EmbedMode::Table => vec![store.alloc_array(outs)],
        EmbedMode::Text => {
            let (_, str_lim, _) = wire_limits(cfg);
            let mut joined = String::new();
            for (i, h) in outs.into_iter().enumerate() {
                if i > 0 {
                    joined.push('\n');
                }
                push_checked_str(
                    &mut joined,
                    &handle_as_embed_text(h, store, cfg, cancel)?,
                    str_lim,
                )?;
            }
            vec![store.alloc_owned_str(joined.as_bytes())]
        }
    })
}

fn scalar_to_jq_handle(v: &ScalarValue, store: &mut VmStore<'_>) -> VH {
    match *v {
        ScalarValue::Decimal128 {
            value, scale: 0, ..
        } => i64::try_from(value).map_or_else(
            |_| store.alloc_bigint(crate::engine::vm::BigIntVal::from_i128(value)),
            VH::from_i64,
        ),
        _ => store.from_scalar(v),
    }
}

fn row_to_jq_object(row: Vec<ScalarValue>, names: &[String], store: &mut VmStore<'_>) -> VH {
    let es = row
        .into_iter()
        .enumerate()
        .map(|(i, v)| {
            (
                store.alloc_owned_str(col_name(names, i).as_bytes()),
                scalar_to_jq_handle(&v, store),
            )
        })
        .collect();
    store.alloc_object(es)
}

fn format_rows_as_text_checked(
    rows: &[Vec<ScalarValue>],
    cfg: JqRunConfig,
    cancel: Option<&dyn CancelToken>,
    store: &mut VmStore<'_>,
) -> Result<String, String> {
    let (_, str_lim, work_lim) = wire_limits(cfg);
    let mut text = String::new();
    for (ri, row) in rows.iter().enumerate() {
        if ri > 0 {
            text.push('\n');
        }
        for (ci, val) in row.iter().enumerate() {
            if ci > 0 {
                text.push('\t');
            }
            match val {
                ScalarValue::Utf8(s) => push_checked_str(&mut text, s, str_lim)?,
                other => {
                    let h = store.from_scalar(other);
                    write_handle_json_checked(h, store, &mut text, str_lim, work_lim, cancel)?;
                }
            }
        }
    }
    Ok(text)
}

pub(super) fn format_rows_as_text(rows: &[Vec<ScalarValue>], store: &mut VmStore<'_>) -> String {
    format_rows_as_text_checked(rows, JqRunConfig::default(), None, store).unwrap_or_default()
}

fn project_embed_mode(
    mode: EmbedMode,
    names: &[String],
    batches: &[OwnedBatch],
    cfg: JqRunConfig,
    cancel: Option<&dyn CancelToken>,
    store: &mut VmStore<'_>,
) -> Result<Vec<VH>, String> {
    let rows = super::exec::batches_to_rows(batches);
    Ok(match mode {
        EmbedMode::Scalar => rows
            .into_iter()
            .map(|r| {
                if r.len() == 1 {
                    scalar_to_jq_handle(&r[0], store)
                } else {
                    row_to_jq_object(r, names, store)
                }
            })
            .collect(),
        EmbedMode::Table => {
            let objs = rows
                .into_iter()
                .map(|r| row_to_jq_object(r, names, store))
                .collect();
            vec![store.alloc_array(objs)]
        }
        EmbedMode::Text => {
            let text = format_rows_as_text_checked(&rows, cfg, cancel, store)?;
            vec![store.alloc_owned_str(text.as_bytes())]
        }
    })
}

impl JqEmbedHook for RegistryEmbedHook<'_> {
    fn eval_embed(
        &mut self,
        spec: &JqEmbedSpec,
        input: VH,
        arg2: Option<VH>,
        store: &mut VmStore<'_>,
    ) -> Result<Vec<VH>, String> {
        if self.embed_depth >= MAX_EMBED_DEPTH {
            return Err(String::from("embedded query nesting depth limit exceeded"));
        }
        if self.cancel.is_some_and(CancelToken::is_cancelled) {
            return Err(String::from("cancelled"));
        }
        let (lang, _) = validate_embed_tag(&spec.lang).map_err(|e| alloc::format!("{e}"))?;
        let (byte_lim, _, work_lim) = wire_limits(self.cfg);
        let mut params = self
            .engine
            .map(|e| e.params_map().clone())
            .unwrap_or_default();
        if let Some(bh) = arg2 {
            match handle_to_scalar_checked(bh, store, byte_lim, work_lim, self.cancel)? {
                ScalarValue::Struct(fs) => fs.into_iter().for_each(|(k, v)| {
                    params.insert(String::from(k.as_ref()), v);
                }),
                ScalarValue::Null => {}
                _ => return Err(String::from("embed bindings argument must be an object")),
            }
        }
        let is_custom = self.registry.is_custom(&lang);
        if lang == "sql" && !is_custom {
            let sc = handle_to_scalar_checked(input, store, byte_lim, work_lim, self.cancel)?;
            let src = BatchTableSource::from_scalar(sc).map_err(|e| alloc::format!("{e}"))?;
            let eng = child_for_embed(self.engine, self.registry, false, Some(params))
                .with_primary(Arc::new(src));
            let plan = eng
                .compile_sql(&spec.body)
                .map_err(|e| alloc::format!("{e}"))?;
            let res = super::exec::execute_plan_at_depth(
                &eng,
                &plan,
                &InlineExecutor,
                self.cancel.unwrap_or(&NeverCancel),
                self.clock.unwrap_or(&NoopClock),
                self.embed_depth + 1,
            )
            .map_err(|e| alloc::format!("{e}"))?;
            return project_embed_mode(
                spec.mode,
                &res.column_names,
                &res.batches,
                self.cfg,
                self.cancel,
                store,
            );
        }
        if lang == "sq" && !is_custom {
            let in_sv = handle_to_scalar_checked(input, store, byte_lim, work_lim, self.cancel)?;
            let param_names: Vec<String> = params.keys().cloned().collect();
            let sub_eng = child_for_embed(self.engine, self.registry, false, Some(params));
            let mut sq_opts = self.sq_opts.cloned().unwrap_or_else(|| SqRunOptions {
                max_steps: self.cfg.max_steps,
                max_mem_bytes: self.cfg.max_mem_bytes,
                clock: self.clock,
                cancel: self.cancel,
                ..SqRunOptions::default()
            });
            sq_opts.extra_inputs = vec![in_sv.clone()];
            let compiled = self.get_or_compile_sq(&sub_eng, &spec.body, &sq_opts, param_names)?;
            let (sq_store, wm) = self.sq_store.get_or_insert_with(|| {
                let mut st = Box::new(VmStore::new(b""));
                let wm = st.const_watermark();
                (st, wm)
            });
            let res = sub_eng
                .eval_compiled_sq_scalar_with_store(
                    &compiled,
                    &in_sv,
                    sq_store,
                    *wm,
                    &sq_opts,
                    self.embed_depth + 1,
                )
                .map_err(|e| alloc::format!("{e}"))?;
            let outs: Vec<VH> = res.values.iter().map(|v| store.from_scalar(v)).collect();
            return project_embed_handles(spec.mode, outs, self.cfg, self.cancel, store);
        }
        if lang == "jq" && !is_custom {
            let param_names: Vec<String> = params.keys().cloned().collect();
            let compiled = self.get_or_compile_jq(&spec.body, param_names)?;
            let vars = params
                .iter()
                .map(|(k, v)| (k.clone(), store.from_scalar(v)))
                .collect();
            let (cfg, clock, cancel) = (self.cfg, self.clock, self.cancel);
            self.embed_depth += 1;
            let mut hooks = JqRuntimeHooks {
                vars,
                clock,
                cancel,
                embed_hook: Some(self),
                json_parse: default_json_parse_hook(),
                ..JqRuntimeHooks::default()
            };
            let out = eval_jq_program(&compiled.program, input, store, cfg, &mut hooks);
            self.embed_depth -= 1;
            if let Some(err) = out.error {
                return Err(err.message);
            }
            return project_embed_handles(spec.mode, out.outputs, cfg, cancel, store);
        }
        if matches!(lang.as_str(), "jsonpath" | "xpath" | "css") && !is_custom {
            let plan = self.get_or_compile_nav(&lang, &spec.body)?;
            let text = handle_as_embed_text(input, store, self.cfg, self.cancel)?;
            let mut results = Vec::new();
            eval_nav_doc_bytes(&lang, &plan, text.as_bytes(), &mut results)
                .map_err(|e| alloc::format!("{e}"))?;
            let outs: Vec<VH> = results
                .iter()
                .map(|v| scalar_to_jq_handle(v, store))
                .collect();
            return project_embed_handles(spec.mode, outs, self.cfg, self.cancel, store);
        }
        if lang == "peg" && !is_custom {
            let eng = self.get_or_compile_peg(&spec.body)?;
            let text = handle_as_embed_text(input, store, self.cfg, self.cancel)?;
            let sc = self
                .peg_scratch
                .get_or_insert_with(crate::engine::auto::PegScratch::new);
            let mut results = Vec::new();
            eval_peg_str(&eng, &text, sc, &mut results).map_err(|e| alloc::format!("{e}"))?;
            let outs: Vec<VH> = results
                .iter()
                .map(|v| scalar_to_jq_handle(v, store))
                .collect();
            return project_embed_handles(spec.mode, outs, self.cfg, self.cancel, store);
        }
        let provider = self
            .registry
            .get(&lang)
            .ok_or_else(|| alloc::format!("no embed provider registered for '~{lang}{{...}}'"))?;
        let in_col = scalars_to_column(
            LogicalType::Utf8,
            &[ScalarValue::Utf8(handle_as_embed_text(
                input,
                store,
                self.cfg,
                self.cancel,
            )?)],
        )
        .map_err(|e| alloc::format!("{e}"))?;
        let (names, out_batches) = provider
            .eval_embed(&lang, &spec.body, &[make_batch(vec![in_col], 1)])
            .map_err(|e| alloc::format!("{e}"))?;
        project_embed_mode(
            spec.mode,
            &names,
            &out_batches,
            self.cfg,
            self.cancel,
            store,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::query::QueryOptions;

    #[test]
    fn nav_embed_surfaces_parse_error_honors_display_suffix_and_xpath_ns() {
        // 1. Corrupt document surfaces `QueryError::Embed` instead of silently returning empty.
        let bad_in = single_col_batch(
            LogicalType::Utf8,
            &[ScalarValue::Utf8(String::from("<<<not-json-or-xml>>>"))],
        )
        .unwrap();
        let err = eval_nav_on_batches("jsonpath", "$.a", &[], &bad_in).unwrap_err();
        assert!(matches!(err, QueryError::Embed(_)), "got {err:?}");

        // 2. DisplaySuffix `text{}` / `attr{}` / `html{}` / `json{}` honored on markup.
        #[cfg(feature = "fmt-xml")]
        {
            let xml = ScalarValue::Utf8(String::from(
                r#"<root><a href="https://stury.dev">hello</a></root>"#,
            ));
            let batch = single_col_batch(LogicalType::Utf8, &[xml]).unwrap();
            let (_, txt_b) = eval_nav_on_batches("css", "a text{}", &[], &batch).unwrap();
            assert_eq!(
                super::super::exec::batches_to_rows(&txt_b),
                vec![vec![ScalarValue::Utf8(String::from("hello"))]]
            );
            let (_, attr_b) = eval_nav_on_batches("css", "a attr{href}", &[], &batch).unwrap();
            assert_eq!(
                super::super::exec::batches_to_rows(&attr_b),
                vec![vec![ScalarValue::Utf8(String::from("https://stury.dev"))]]
            );

            // 3. `QueryOptions::xpath_ns` binds namespace prefixes in `~xpath{...}` (jq & batch).
            let ns_xml = ScalarValue::Utf8(String::from(
                r#"<root xmlns:ns="urn:test"><ns:item>42</ns:item></root>"#,
            ));
            let mut opts = QueryOptions::default();
            opts.xpath_ns
                .push((String::from("p"), String::from("urn:test")));
            let eng = QueryEngine::new().with_options(opts);
            let jq_c = eng.compile_jq("~xpath{string(//p:item)}").unwrap();
            let jq_res = eng.eval_jq_scalar(&jq_c, &ns_xml, JqRunConfig::default());
            assert_eq!(jq_res.values, vec![ScalarValue::Utf8(String::from("42"))]);
            let (_, xp_b) = eval_nav_on_batches(
                "xpath",
                "string(//p:item)",
                &eng.options_ref().xpath_ns,
                &single_col_batch(LogicalType::Utf8, &[ns_xml]).unwrap(),
            )
            .unwrap();
            assert_eq!(
                super::super::exec::batches_to_rows(&xp_b),
                vec![vec![ScalarValue::Utf8(String::from("42"))]]
            );
        }
    }

    #[test]
    fn registry_embed_hook_caches_across_rows() {
        let eng = QueryEngine::new();
        let compiled = eng.compile_jq(".[] | ~jq{. * 2}").unwrap();
        let arr = ScalarValue::List((1..=20i64).map(ScalarValue::Int64).collect());
        let res = eng.eval_jq_scalar(&compiled, &arr, JqRunConfig::default());
        assert!(res.error.is_none());
        assert_eq!(res.values.len(), 20);
        assert_eq!(res.values[0], ScalarValue::Int64(2));
        assert_eq!(res.values[19], ScalarValue::Int64(40));
    }
}
