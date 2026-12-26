//! JSON Schema Draft-04, Draft-07, Draft 2019-09, and Draft 2020-12 loader
//! (`#![no_std] + alloc`, `#![forbid(unsafe_code)]`).
//!
//! Parses JSON via [`crate::formats::json::build`], resolves RFC 3986 URIs, RFC 6901 JSON
//! Pointers, `$id`/`id`, `$anchor`, `$dynamicAnchor`, `$recursiveAnchor`, `$ref` sibling rules,
//! `$vocabulary`, and external schemas through a caller-supplied [`SchemaResolver`].

#![forbid(unsafe_code)]

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::formats::json;
use crate::model::{NodeKind as TapeKind, TreeTape};

use super::ir::{
    ArraySpec, CondSpec, Decimal128, DepRequiredEntry, DepSchemaEntry, DynRefSpec, NodeKind,
    NodeMeta, NumSpec, ObjectSpec, PatternPropEntry, PropEntry, RegexDialect, ResourceScope,
    SchemaDoc, SchemaLiteral, SchemaNode, SchemaNodeId, SchemaType, StrSpec, StringFormat,
    WhiteSpaceMode, node_flags, normalize_pattern,
};
use super::{SchemaDialect, SchemaError, SchemaLoadOptions, SchemaResolver};

const RECURSIVE_ANCHOR_NAME: &str = "__recursive_root__";
const DEFAULT_BASE_URI: &str = "urn:stury:root";
fn inv(path: &str, msg: impl Into<String>) -> SchemaError {
    SchemaError::InvalidSchema {
        path: String::from(path),
        message: msg.into(),
    }
}
fn opt_u32(val: &JVal, key: &str, ptr: &str) -> Result<Option<u32>, SchemaError> {
    val.get(key)
        .map(|v| {
            v.as_u32_nonneg()
                .ok_or_else(|| inv(ptr, format!("`{key}` must be a non-negative integer")))
        })
        .transpose()
}
fn req_obj<'a>(v: &'a JVal, key: &str, ptr: &str) -> Result<&'a [(String, JVal)], SchemaError> {
    v.as_object()
        .ok_or_else(|| inv(ptr, format!("`{key}` must be an object")))
}
fn req_arr<'a>(v: &'a JVal, key: &str, ptr: &str) -> Result<&'a [JVal], SchemaError> {
    v.as_array()
        .ok_or_else(|| inv(ptr, format!("`{key}` must be an array")))
}
fn intern_str_arr(
    doc: &mut SchemaDoc,
    arr: &[JVal],
    key: &str,
    ptr: &str,
) -> Result<Vec<super::SymbolId>, SchemaError> {
    arr.iter()
        .map(|item| {
            item.as_str()
                .map(|s| doc.intern(s))
                .ok_or_else(|| inv(ptr, format!("`{key}` entries must be strings")))
        })
        .collect()
}
#[derive(Clone, Debug)]
enum JVal {
    Null,
    Bool(bool),
    Number(Decimal128),
    String(String),
    Array(Vec<JVal>),
    Object(Vec<(String, JVal)>),
}
macro_rules! jval_as {
    ($fn_name:ident, $pat:pat => $ret:expr, $ty:ty) => {
        fn $fn_name(&self) -> Option<$ty> {
            match self {
                $pat => Some($ret),
                _ => None,
            }
        }
    };
}

impl JVal {
    jval_as!(as_object, Self::Object(e) => e, &[(String, JVal)]);
    jval_as!(as_str, Self::String(s) => s.as_str(), &str);
    jval_as!(as_bool, Self::Bool(b) => *b, bool);
    jval_as!(as_decimal, Self::Number(d) => *d, Decimal128);
    jval_as!(as_array, Self::Array(a) => a, &[JVal]);
    fn get(&self, key: &str) -> Option<&JVal> {
        self.as_object()?
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }
    fn as_u32_nonneg(&self) -> Option<u32> {
        let d = self.as_decimal()?.normalize();
        (d.scale == 0 && d.mantissa >= 0).then(|| u32::try_from(d.mantissa).ok())?
    }
    fn to_literal(&self) -> SchemaLiteral {
        match self {
            Self::Null => SchemaLiteral::Null,
            Self::Bool(b) => SchemaLiteral::Bool(*b),
            Self::Number(d) => SchemaLiteral::Number(d.normalize()),
            Self::String(s) => SchemaLiteral::String(s.clone()),
            Self::Array(a) => SchemaLiteral::Array(a.iter().map(Self::to_literal).collect()),
            Self::Object(e) => {
                SchemaLiteral::object(e.iter().map(|(k, v)| (k.clone(), v.to_literal())).collect())
            }
        }
    }
}
fn parse_json_ast(src: &[u8], max_depth: usize) -> Result<JVal, SchemaError> {
    let tape = json::build(src).map_err(|e| SchemaError::Syntax {
        dialect: SchemaDialect::JsonDraft202012,
        offset: usize::try_from(e.offset).unwrap_or(usize::MAX),
        message: format!("{e}"),
    })?;
    if tape.nodes().is_empty() {
        return Err(SchemaError::Syntax {
            dialect: SchemaDialect::JsonDraft202012,
            offset: 0,
            message: String::from("empty JSON schema document"),
        });
    }
    let mut scratch = Vec::new();
    tape_to_jval(&tape, 0, 0, max_depth, &mut scratch)
}
fn tape_to_jval(
    tape: &TreeTape<'_>,
    idx: usize,
    depth: usize,
    max_depth: usize,
    scratch: &mut Vec<u8>,
) -> Result<JVal, SchemaError> {
    if depth > max_depth {
        return Err(SchemaError::LimitExceeded {
            limit: "json schema nesting depth",
        });
    }
    let node = *tape.nodes().get(idx).ok_or_else(|| SchemaError::Syntax {
        dialect: SchemaDialect::JsonDraft202012,
        offset: 0,
        message: String::from("truncated JSON tape"),
    })?;
    match node.kind() {
        Some(TapeKind::Null) => Ok(JVal::Null),
        Some(TapeKind::False) => Ok(JVal::Bool(false)),
        Some(TapeKind::True) => Ok(JVal::Bool(true)),
        Some(TapeKind::String) => Ok(JVal::String(tape.decode_string_lossy(node, scratch))),
        Some(TapeKind::Number) => {
            let s = core::str::from_utf8(tape.raw_bytes(node).unwrap_or(&[])).map_err(|_| {
                SchemaError::Syntax {
                    dialect: SchemaDialect::JsonDraft202012,
                    offset: node.lo() as usize,
                    message: String::from("non-UTF-8 number token"),
                }
            })?;
            let d = Decimal128::from_str_exact(s).ok_or_else(|| {
                inv(
                    "#",
                    format!("numeric literal `{s}` out of Decimal128 range"),
                )
            })?;
            Ok(JVal::Number(d))
        }
        Some(TapeKind::Array) => {
            let (end, mut cur, mut items) = (idx + (node.n() as usize).max(1), idx + 1, Vec::new());
            while cur < end {
                items.push(tape_to_jval(tape, cur, depth + 1, max_depth, scratch)?);
                cur = tape.next_sibling(cur);
            }
            Ok(JVal::Array(items))
        }
        Some(TapeKind::Object) => {
            let (end, mut cur, mut entries) =
                (idx + (node.n() as usize).max(1), idx + 1, Vec::new());
            while cur + 1 < end {
                let k = tape.decode_string_lossy(tape.nodes()[cur], scratch);
                let v = tape_to_jval(tape, cur + 1, depth + 1, max_depth, scratch)?;
                entries.push((k, v));
                cur = tape.next_sibling(cur + 1);
            }
            Ok(JVal::Object(entries))
        }
        _ => Ok(JVal::Null),
    }
}
struct UriParts<'a> {
    scheme: Option<&'a str>,
    authority: Option<&'a str>,
    path: &'a str,
    query: Option<&'a str>,
    fragment: Option<&'a str>,
}
fn split_uri(uri: &str) -> UriParts<'_> {
    let (no_frag, fragment) = uri
        .split_once('#')
        .map_or((uri, None), |(a, b)| (a, Some(b)));
    let (no_q, query) = no_frag
        .split_once('?')
        .map_or((no_frag, None), |(a, b)| (a, Some(b)));
    let (scheme, rest) = match no_q.find(':') {
        Some(c) if c > 0 && is_valid_scheme(&no_q[..c]) => (Some(&no_q[..c]), &no_q[c + 1..]),
        _ => (None, no_q),
    };
    let (authority, path) = if let Some(s) = rest.strip_prefix("//") {
        s.find('/')
            .map_or((Some(s), ""), |i| (Some(&s[..i]), &s[i..]))
    } else {
        (None, rest)
    };
    UriParts {
        scheme,
        authority,
        path,
        query,
        fragment,
    }
}
fn is_valid_scheme(s: &str) -> bool {
    let mut b = s.bytes();
    b.next().is_some_and(|c| c.is_ascii_alphabetic())
        && b.all(|c| c.is_ascii_alphanumeric() || matches!(c, b'+' | b'-' | b'.'))
}
fn remove_dot_segments(path: &str) -> String {
    let leading = path.starts_with('/');
    let mut out: Vec<&str> = Vec::new();
    let mut trailing = path.ends_with('/')
        || path.ends_with("/.")
        || path.ends_with("/..")
        || path == "."
        || path == "..";
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                out.pop();
            }
            s => out.push(s),
        }
    }
    if out.is_empty() {
        trailing = false;
    }
    let mut res = String::from(if leading { "/" } else { "" });
    res.push_str(&out.join("/"));
    if trailing && !res.ends_with('/') {
        res.push('/');
    }
    res
}
/// Resolves a relative or absolute RFC 3986 URI reference against `base`.
#[must_use]
pub fn resolve_uri(base: &str, reference: &str) -> String {
    let (b, r) = (split_uri(base), split_uri(reference));
    let (scheme, authority, path, query) = if r.scheme.is_some() {
        (r.scheme, r.authority, remove_dot_segments(r.path), r.query)
    } else if r.authority.is_some() {
        (b.scheme, r.authority, remove_dot_segments(r.path), r.query)
    } else if r.path.is_empty() {
        (
            b.scheme,
            b.authority,
            String::from(b.path),
            r.query.or(b.query),
        )
    } else {
        let merged = if r.path.starts_with('/') {
            remove_dot_segments(r.path)
        } else {
            let pfx = if b.authority.is_some() && b.path.is_empty() {
                "/"
            } else if let Some(s) = b.path.rfind('/') {
                &b.path[..=s]
            } else {
                ""
            };
            remove_dot_segments(&format!("{pfx}{}", r.path))
        };
        (b.scheme, b.authority, merged, r.query)
    };
    let mut out = String::new();
    if let Some(s) = scheme {
        out.push_str(s);
        out.push(':');
    }
    if let Some(a) = authority {
        out.push_str("//");
        out.push_str(a);
    }
    out.push_str(&path);
    if let Some(q) = query {
        out.push('?');
        out.push_str(q);
    }
    if let Some(f) = r.fragment {
        out.push('#');
        out.push_str(f);
    }
    out
}
fn strip_fragment(uri: &str) -> (&str, Option<&str>) {
    uri.split_once('#')
        .map_or((uri, None), |(a, b)| (a, Some(b)))
}
fn percent_decode(s: &str) -> String {
    let (bytes, mut out, mut i) = (s.as_bytes(), Vec::with_capacity(s.len()), 0usize);
    let hex = |b: u8| match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    };
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex(bytes[i + 1]), hex(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}
fn decode_json_pointer_token(raw: &str) -> String {
    percent_decode(raw).replace("~1", "/").replace("~0", "~")
}
fn escape_json_pointer(seg: &str) -> String {
    seg.replace('~', "~0").replace('/', "~1")
}
#[derive(Clone, Debug)]
struct IndexedNode {
    resource_id: u32,
    dialect: SchemaDialect,
    assert_format: bool,
    name_hint: Option<String>,
    pointer: String,
    val: JVal,
}
struct LoadedDoc {
    root_resource_id: u32,
    root_idx: usize,
    nodes: Vec<IndexedNode>,
    by_pointer: BTreeMap<String, usize>,
}
struct ResourceIndex {
    doc_idx: usize,
    root_local_idx: usize,
    static_anchors: BTreeMap<String, usize>,
    dynamic_anchors: BTreeMap<String, usize>,
}
#[derive(Copy, Clone)]
struct CompileCtx {
    doc_idx: usize,
    res_id: u32,
    dialect: SchemaDialect,
    assert_format: bool,
    depth: usize,
}
struct JsonSchemaLoader<'a> {
    doc: SchemaDoc,
    opts: &'a SchemaLoadOptions,
    resolver: &'a dyn SchemaResolver,
    loaded_docs: Vec<LoadedDoc>,
    uri_to_resource: BTreeMap<String, u32>,
    resource_meta: Vec<ResourceIndex>,
    compiled_map: BTreeMap<(usize, usize), SchemaNodeId>,
    resolving_uris: BTreeSet<String>,
}
/// Parses and compiles a JSON Schema document (Draft-04, Draft-07, Draft 2019-09, or Draft 2020-12).
pub fn parse_json_schema(
    src: &[u8],
    opts: &SchemaLoadOptions,
    resolver: &dyn SchemaResolver,
) -> Result<SchemaDoc, SchemaError> {
    let root_val = parse_json_ast(src, opts.max_depth)?;
    let (dialect, assert_format) = detect_dialect_and_format(&root_val, opts);
    let base_uri = opts
        .base_uri
        .clone()
        .unwrap_or_else(|| String::from(DEFAULT_BASE_URI));
    let mut loader = JsonSchemaLoader {
        doc: SchemaDoc::new(dialect),
        opts,
        resolver,
        loaded_docs: Vec::new(),
        uri_to_resource: BTreeMap::new(),
        resource_meta: Vec::new(),
        compiled_map: BTreeMap::new(),
        resolving_uris: BTreeSet::new(),
    };
    let (root_doc_idx, root_local_idx) =
        loader.register_document(root_val, &base_uri, dialect, assert_format)?;
    loader.doc.root = loader.compile_ref_target(root_doc_idx, root_local_idx, 0)?;
    loader.doc.compile()?;
    Ok(loader.doc)
}
fn detect_dialect_and_format(val: &JVal, opts: &SchemaLoadOptions) -> (SchemaDialect, bool) {
    let detected = val
        .get("$schema")
        .and_then(JVal::as_str)
        .and_then(SchemaDialect::from_json_schema_uri);
    let dialect = opts
        .dialect
        .or(detected)
        .unwrap_or(SchemaDialect::JsonDraft202012);
    let vocab_fmt = val
        .get("$vocabulary")
        .and_then(JVal::as_object)
        .is_some_and(|e| {
            e.iter().any(|(k, v)| {
                v.as_bool() == Some(true)
                    && (k.contains("format-assertion") || k.ends_with("/vocab/format"))
            })
        });
    let assert_format = opts.assert_format.unwrap_or(
        matches!(
            dialect,
            SchemaDialect::JsonDraft04 | SchemaDialect::JsonDraft07
        ) || vocab_fmt,
    );
    (dialect, assert_format)
}

impl JsonSchemaLoader<'_> {
    fn register_document(
        &mut self,
        root_val: JVal,
        retrieval_uri: &str,
        dialect: SchemaDialect,
        assert_format: bool,
    ) -> Result<(usize, usize), SchemaError> {
        let doc_idx = self.loaded_docs.len();
        let initial_base = String::from(strip_fragment(retrieval_uri).0);
        let root_res_id = self.alloc_resource(&initial_base, doc_idx, 0);
        self.loaded_docs.push(LoadedDoc {
            root_resource_id: root_res_id,
            root_idx: 0,
            nodes: Vec::new(),
            by_pointer: BTreeMap::new(),
        });
        let ctx = CompileCtx {
            doc_idx,
            res_id: root_res_id,
            dialect,
            assert_format,
            depth: 0,
        };
        let root_local = self.index_value(ctx, &root_val, "", &initial_base, None, true)?;
        self.loaded_docs[doc_idx].root_idx = root_local;
        self.resource_meta[root_res_id as usize].root_local_idx = root_local;
        let eff_res = self.loaded_docs[doc_idx].nodes[root_local].resource_id;
        self.loaded_docs[doc_idx].root_resource_id = eff_res;
        self.uri_to_resource.entry(initial_base).or_insert(eff_res);
        Ok((doc_idx, root_local))
    }
    fn alloc_resource(&mut self, base_uri: &str, doc_idx: usize, root_local_idx: usize) -> u32 {
        let res_id = self.doc.resources.len() as u32;
        let sym = self.doc.intern(base_uri);
        self.doc.resources.push(ResourceScope {
            base_uri: sym,
            root_node: SchemaNodeId::NONE,
            static_anchors: Vec::new(),
            dynamic_anchors: Vec::new(),
        });
        self.resource_meta.push(ResourceIndex {
            doc_idx,
            root_local_idx,
            static_anchors: BTreeMap::new(),
            dynamic_anchors: BTreeMap::new(),
        });
        self.uri_to_resource.insert(String::from(base_uri), res_id);
        res_id
    }
    fn index_value(
        &mut self,
        mut ctx: CompileCtx,
        val: &JVal,
        pointer: &str,
        cur_base: &str,
        name_hint: Option<String>,
        is_schema_pos: bool,
    ) -> Result<usize, SchemaError> {
        if ctx.depth > self.opts.max_depth {
            return Err(SchemaError::LimitExceeded {
                limit: "json schema indexing depth",
            });
        }
        let mut active_base = String::from(cur_base);
        let (mut static_anc, mut dyn_anc) = (None, None);
        let local_idx = self.loaded_docs[ctx.doc_idx].nodes.len();
        if is_schema_pos && val.as_object().is_some() {
            if let Some(sv) = val.get("$schema").and_then(JVal::as_str)
                && let Some(d) = SchemaDialect::from_json_schema_uri(sv)
            {
                ctx.dialect = d;
                ctx.assert_format = detect_dialect_and_format(val, self.opts).1;
            }
            let ignore_siblings = matches!(
                ctx.dialect,
                SchemaDialect::JsonDraft04 | SchemaDialect::JsonDraft07
            ) && val.get("$ref").is_some();
            if !ignore_siblings {
                let id_key = if ctx.dialect == SchemaDialect::JsonDraft04 {
                    "id"
                } else {
                    "$id"
                };
                if let Some(raw_id) = val.get(id_key).and_then(JVal::as_str) {
                    if let Some(frag) = raw_id.strip_prefix('#') {
                        if !frag.is_empty() && !frag.starts_with('/') {
                            static_anc = Some(String::from(frag));
                        }
                    } else {
                        let resolved = resolve_uri(&active_base, raw_id);
                        let (base_only, frag_opt) = strip_fragment(&resolved);
                        if base_only != active_base {
                            active_base = String::from(base_only);
                            ctx.res_id = self.alloc_resource(&active_base, ctx.doc_idx, local_idx);
                        }
                        if let Some(frag) = frag_opt
                            && !frag.is_empty()
                            && !frag.starts_with('/')
                        {
                            static_anc = Some(String::from(frag));
                        }
                    }
                }
                if matches!(
                    ctx.dialect,
                    SchemaDialect::JsonDraft201909 | SchemaDialect::JsonDraft202012
                ) && let Some(anchor) = val.get("$anchor").and_then(JVal::as_str)
                {
                    if ctx.dialect == SchemaDialect::JsonDraft202012 && anchor.contains(':') {
                        return Err(inv(
                            pointer,
                            format!("Draft 2020-12 $anchor `{anchor}` cannot contain `:`"),
                        ));
                    }
                    static_anc = Some(String::from(anchor));
                }
                if ctx.dialect == SchemaDialect::JsonDraft202012
                    && let Some(da) = val.get("$dynamicAnchor").and_then(JVal::as_str)
                {
                    dyn_anc = Some(String::from(da));
                    static_anc = Some(String::from(da));
                }
                if ctx.dialect == SchemaDialect::JsonDraft201909
                    && val.get("$recursiveAnchor").and_then(JVal::as_bool) == Some(true)
                {
                    dyn_anc = Some(String::from(RECURSIVE_ANCHOR_NAME));
                }
            }
        }
        self.loaded_docs[ctx.doc_idx].nodes.push(IndexedNode {
            resource_id: ctx.res_id,
            dialect: ctx.dialect,
            assert_format: ctx.assert_format,
            name_hint,
            pointer: String::from(pointer),
            val: val.clone(),
        });
        self.loaded_docs[ctx.doc_idx]
            .by_pointer
            .insert(String::from(pointer), local_idx);
        if let Some(a) = static_anc {
            self.resource_meta[ctx.res_id as usize]
                .static_anchors
                .insert(a, local_idx);
        }
        if let Some(da) = dyn_anc {
            self.resource_meta[ctx.res_id as usize]
                .dynamic_anchors
                .insert(da, local_idx);
        }
        let child_ctx = CompileCtx {
            depth: ctx.depth + 1,
            ..ctx
        };
        match val {
            JVal::Object(entries) => {
                for (k, v) in entries {
                    let cp = format!("{pointer}/{}", escape_json_pointer(k));
                    let ks = k.as_str();
                    if !is_schema_pos {
                        continue;
                    }
                    match ks {
                        "$defs" | "definitions" | "properties" | "patternProperties"
                        | "dependentSchemas" | "dependencies"
                            if v.as_object().is_some() =>
                        {
                            let _ =
                                self.index_value(child_ctx, v, &cp, &active_base, None, false)?;
                            for (mk, mv) in v.as_object().unwrap() {
                                let ep = format!("{cp}/{}", escape_json_pointer(mk));
                                let is_s = !(ks == "dependencies" && mv.as_array().is_some());
                                let hint =
                                    matches!(ks, "$defs" | "definitions").then(|| mk.clone());
                                let _ =
                                    self.index_value(child_ctx, mv, &ep, &active_base, hint, is_s)?;
                            }
                        }
                        "allOf" | "anyOf" | "oneOf" | "prefixItems" | "items"
                            if v.as_array().is_some() =>
                        {
                            for (i, item) in v.as_array().unwrap().iter().enumerate() {
                                let _ = self.index_value(
                                    child_ctx,
                                    item,
                                    &format!("{cp}/{i}"),
                                    &active_base,
                                    None,
                                    true,
                                )?;
                            }
                        }
                        "additionalProperties"
                        | "additionalItems"
                        | "items"
                        | "contains"
                        | "propertyNames"
                        | "unevaluatedProperties"
                        | "unevaluatedItems"
                        | "not"
                        | "if"
                        | "then"
                        | "else" => {
                            let _ =
                                self.index_value(child_ctx, v, &cp, &active_base, None, true)?;
                        }
                        "const" | "enum" | "default" | "examples" => {}
                        _ if matches!(v, JVal::Object(_) | JVal::Array(_)) => {
                            let _ =
                                self.index_value(child_ctx, v, &cp, &active_base, None, false)?;
                        }
                        _ => {}
                    }
                }
            }
            JVal::Array(items) if !is_schema_pos => {
                for (i, item) in items.iter().enumerate() {
                    let _ = self.index_value(
                        child_ctx,
                        item,
                        &format!("{pointer}/{i}"),
                        &active_base,
                        None,
                        false,
                    )?;
                }
            }
            _ => {}
        }
        Ok(local_idx)
    }
    fn load_external_uri(&mut self, base_uri: &str) -> Result<u32, SchemaError> {
        if let Some(&res_id) = self.uri_to_resource.get(base_uri) {
            return Ok(res_id);
        }
        if !self.resolving_uris.insert(String::from(base_uri)) {
            return Err(SchemaError::CyclicInclude {
                uri: String::from(base_uri),
            });
        }
        let raw = self
            .resolver
            .resolve(base_uri)
            .ok_or_else(|| SchemaError::UnresolvedRef {
                uri: String::from(base_uri),
            })?;
        let val = parse_json_ast(raw.as_ref(), self.opts.max_depth)?;
        let (dialect, af) = detect_dialect_and_format(&val, self.opts);
        let (doc_idx, _) = self.register_document(val, base_uri, dialect, af)?;
        self.resolving_uris.remove(base_uri);
        Ok(self.loaded_docs[doc_idx].root_resource_id)
    }
    fn resolve_target(
        &mut self,
        cur_res: u32,
        uri_ref: &str,
    ) -> Result<(usize, usize, u32), SchemaError> {
        let cur_base = String::from(
            self.doc
                .sym(self.doc.resources[cur_res as usize].base_uri)
                .unwrap_or(DEFAULT_BASE_URI),
        );
        let full = resolve_uri(&cur_base, uri_ref);
        let (target_base, frag_opt) = strip_fragment(&full);
        let res_id = match self.uri_to_resource.get(target_base).copied() {
            Some(r) => r,
            None => self.load_external_uri(target_base)?,
        };
        let doc_idx = self.resource_meta[res_id as usize].doc_idx;
        let root_local = self.resource_meta[res_id as usize].root_local_idx;
        match frag_opt {
            None | Some("") => Ok((doc_idx, root_local, res_id)),
            Some(frag) if frag.starts_with('/') => {
                let segs: Vec<String> = frag
                    .split('/')
                    .skip(1)
                    .map(decode_json_pointer_token)
                    .collect();
                let mut target_ptr = self.loaded_docs[doc_idx].nodes[root_local].pointer.clone();
                for s in &segs {
                    target_ptr.push('/');
                    target_ptr.push_str(&escape_json_pointer(s));
                }
                if let Some(&local) = self.loaded_docs[doc_idx].by_pointer.get(&target_ptr) {
                    return Ok((
                        doc_idx,
                        local,
                        self.loaded_docs[doc_idx].nodes[local].resource_id,
                    ));
                }
                let found = {
                    let mut cur = &self.loaded_docs[doc_idx].nodes[root_local].val;
                    for s in &segs {
                        cur = match cur {
                            JVal::Object(_) => cur.get(s),
                            JVal::Array(a) => s.parse::<usize>().ok().and_then(|i| a.get(i)),
                            _ => None,
                        }
                        .ok_or_else(|| SchemaError::UnresolvedRef {
                            uri: String::from(uri_ref),
                        })?;
                    }
                    cur.clone()
                };
                let rn = &self.loaded_docs[doc_idx].nodes[root_local];
                let idx_ctx = CompileCtx {
                    doc_idx,
                    res_id,
                    dialect: rn.dialect,
                    assert_format: rn.assert_format,
                    depth: 0,
                };
                let local =
                    self.index_value(idx_ctx, &found, &target_ptr, target_base, None, true)?;
                Ok((doc_idx, local, res_id))
            }
            Some(anchor) => {
                let dec = percent_decode(anchor);
                let rm = &self.resource_meta[res_id as usize];
                let local = rm
                    .static_anchors
                    .get(&dec)
                    .or_else(|| rm.dynamic_anchors.get(&dec))
                    .copied()
                    .ok_or_else(|| SchemaError::UnresolvedRef {
                        uri: String::from(uri_ref),
                    })?;
                Ok((
                    doc_idx,
                    local,
                    self.loaded_docs[doc_idx].nodes[local].resource_id,
                ))
            }
        }
    }
    fn compile_ref_target(
        &mut self,
        doc_idx: usize,
        local_idx: usize,
        depth: usize,
    ) -> Result<SchemaNodeId, SchemaError> {
        if let Some(&id) = self.compiled_map.get(&(doc_idx, local_idx)) {
            return Ok(id);
        }
        if depth > self.opts.max_depth {
            return Err(SchemaError::LimitExceeded {
                limit: "json schema compilation depth",
            });
        }
        if self.doc.nodes.len() >= self.opts.max_nodes {
            return Err(SchemaError::LimitExceeded {
                limit: "max_nodes exceeded",
            });
        }
        let placeholder = self.doc.push_true()?;
        self.compiled_map.insert((doc_idx, local_idx), placeholder);
        let indexed = self.loaded_docs[doc_idx].nodes[local_idx].clone();
        let res_id = indexed.resource_id;
        let is_res_root = self.resource_meta[res_id as usize].root_local_idx == local_idx;
        if is_res_root {
            self.doc.resources[res_id as usize].root_node = placeholder;
        }
        let collect_anc = |m: &BTreeMap<String, usize>| -> Vec<String> {
            m.iter()
                .filter(|&(_, &v)| v == local_idx)
                .map(|(k, _)| k.clone())
                .collect()
        };
        let static_names = collect_anc(&self.resource_meta[res_id as usize].static_anchors);
        let dyn_names = collect_anc(&self.resource_meta[res_id as usize].dynamic_anchors);
        let has_dyn = !dyn_names.is_empty();
        for (names, is_dyn) in [(static_names, false), (dyn_names, true)] {
            for name in names {
                let sym = self.doc.intern(&name);
                let res = &mut self.doc.resources[res_id as usize];
                if is_dyn {
                    res.dynamic_anchors.push((sym, placeholder));
                } else {
                    res.static_anchors.push((sym, placeholder));
                }
            }
        }
        let ctx = CompileCtx {
            doc_idx,
            res_id,
            dialect: indexed.dialect,
            assert_format: indexed.assert_format,
            depth: depth + 1,
        };
        let mut compiled = self.compile_jval(
            ctx,
            &indexed.pointer,
            &indexed.val,
            indexed.name_hint.as_deref(),
        )?;
        if is_res_root {
            compiled.flags |= node_flags::IS_RESOURCE_ROOT;
        }
        if has_dyn {
            compiled.flags |= node_flags::HAS_DYNAMIC_ANCHOR;
        }
        self.doc.nodes[placeholder.0 as usize] = compiled;
        if is_res_root {
            let extras: Vec<usize> = self.resource_meta[res_id as usize]
                .dynamic_anchors
                .values()
                .copied()
                .collect();
            for anc_local in extras {
                if anc_local != local_idx {
                    let _ = self.compile_ref_target(doc_idx, anc_local, depth + 1)?;
                }
            }
        }
        Ok(placeholder)
    }
    fn compile_jval(
        &mut self,
        ctx: CompileCtx,
        pointer: &str,
        val: &JVal,
        name_hint: Option<&str>,
    ) -> Result<SchemaNode, SchemaError> {
        match val {
            JVal::Bool(true) => Ok(SchemaNode::new(NodeKind::True, SchemaType::ANY_JSON, 0, 0)),
            JVal::Bool(false) => Ok(SchemaNode::new(NodeKind::False, SchemaType::EMPTY, 0, 0)),
            JVal::Object(_) => self.compile_schema_object(ctx, pointer, val, name_hint),
            _ => Err(inv(pointer, "JSON Schema must be an object or boolean")),
        }
    }
    fn opt_child(
        &mut self,
        ctx: CompileCtx,
        ptr: &str,
        val: &JVal,
        kw: &str,
    ) -> Result<Option<SchemaNodeId>, SchemaError> {
        val.get(kw)
            .map(|v| self.compile_child(ctx, &format!("{ptr}/{kw}"), v))
            .transpose()
    }
    fn compile_child(
        &mut self,
        ctx: CompileCtx,
        cp: &str,
        val: &JVal,
    ) -> Result<SchemaNodeId, SchemaError> {
        if let Some(&local_idx) = self.loaded_docs[ctx.doc_idx].by_pointer.get(cp) {
            return self.compile_ref_target(ctx.doc_idx, local_idx, ctx.depth);
        }
        let node = self.compile_jval(
            CompileCtx {
                depth: ctx.depth + 1,
                ..ctx
            },
            cp,
            val,
            None,
        )?;
        self.doc.push_node(node)
    }
    fn compile_schema_object(
        &mut self,
        ctx: CompileCtx,
        pointer: &str,
        val: &JVal,
        name_hint: Option<&str>,
    ) -> Result<SchemaNode, SchemaError> {
        let mut parts: Vec<SchemaNodeId> = Vec::new();
        if let Some(ref_str) = val.get("$ref").and_then(JVal::as_str) {
            let (td, tl, tr) = self.resolve_target(ctx.res_id, ref_str)?;
            let target = self.compile_ref_target(td, tl, ctx.depth + 1)?;
            let sr = SchemaNode::new(NodeKind::StaticRef, SchemaType::ANY_JSON, target.0, tr);
            if matches!(
                ctx.dialect,
                SchemaDialect::JsonDraft04 | SchemaDialect::JsonDraft07
            ) {
                return Ok(sr);
            }
            parts.push(self.doc.push_node(sr)?);
        }
        if ctx.dialect == SchemaDialect::JsonDraft202012
            && let Some(dr) = val.get("$dynamicRef").and_then(JVal::as_str)
        {
            parts.push(self.compile_dynamic_ref(ctx.res_id, dr, ctx.depth + 1)?);
        } else if ctx.dialect == SchemaDialect::JsonDraft201909
            && let Some(rr) = val.get("$recursiveRef").and_then(JVal::as_str)
        {
            parts.push(self.compile_recursive_ref(ctx.res_id, rr, ctx.depth + 1)?);
        }
        let has_explicit_type = val.get("type").is_some();
        let type_mask = match val.get("type") {
            Some(tv) => parse_type_mask(tv, ctx.dialect, pointer)?,
            None => SchemaType::ANY_JSON,
        };
        if ctx.dialect != SchemaDialect::JsonDraft04
            && let Some(cv) = val.get("const")
        {
            parts.push(self.doc.push_const(type_mask, cv.to_literal())?);
        }
        if let Some(ev) = val.get("enum") {
            let lits = req_arr(ev, "enum", pointer)?
                .iter()
                .map(JVal::to_literal)
                .collect();
            parts.push(self.doc.push_enum(type_mask, lits)?);
        }
        if let Some(ns) = parse_num_spec(val, ctx.dialect, pointer)? {
            parts.push(self.doc.push_num(type_mask, ns)?);
        }
        if let Some(ss) = self.parse_str_spec(val, ctx.assert_format, pointer)? {
            parts.push(self.doc.push_str(type_mask, ss)?);
        }
        if let Some(os) = self.parse_obj_spec(ctx, pointer, val)? {
            parts.push(self.doc.push_obj(type_mask, os)?);
        }
        if let Some((ars, aflags)) = self.parse_arr_spec(ctx, pointer, val)? {
            parts.push(self.doc.push_arr(type_mask, ars, aflags)?);
        }
        for (kw, kind) in [
            ("allOf", NodeKind::AllOf),
            ("anyOf", NodeKind::AnyOf),
            ("oneOf", NodeKind::OneOf),
        ] {
            if let Some(av) = val.get(kw) {
                let ids = self.compile_child_list(ctx, pointer, kw, req_arr(av, kw, pointer)?)?;
                parts.push(self.doc.push_list_node(kind, SchemaType::ANY_JSON, &ids)?);
            }
        }
        if let Some(inner) = self.opt_child(ctx, pointer, val, "not")? {
            parts.push(self.doc.push_not(inner)?);
        }
        if ctx.dialect != SchemaDialect::JsonDraft04
            && let Some(cond) = self.opt_child(ctx, pointer, val, "if")?
        {
            let then_branch = self.opt_child(ctx, pointer, val, "then")?;
            let else_branch = self.opt_child(ctx, pointer, val, "else")?;
            if then_branch.is_some() || else_branch.is_some() {
                let cid = self.doc.cond_specs.len() as u32;
                self.doc.cond_specs.push(CondSpec {
                    cond,
                    then_branch,
                    else_branch,
                });
                parts.push(self.doc.push_node(SchemaNode::t2(
                    NodeKind::IfThenElse,
                    SchemaType::ANY_JSON,
                    cid,
                    0,
                ))?);
            }
        }
        let (meta, has_meta) = self.extract_meta(val, name_hint);
        let mut out_node = if parts.is_empty() {
            let kind = if has_explicit_type {
                NodeKind::TypeGuard
            } else {
                NodeKind::True
            };
            SchemaNode::new(kind, type_mask, 0, 0)
        } else if parts.len() == 1 {
            let only = self.doc.nodes[parts[0].0 as usize];
            if has_explicit_type
                && !matches!(
                    only.kind,
                    NodeKind::Numeric
                        | NodeKind::String
                        | NodeKind::Object
                        | NodeKind::Array
                        | NodeKind::Const
                        | NodeKind::Enum
                        | NodeKind::TypeGuard
                )
            {
                let tg = self.doc.push_type(type_mask)?;
                let (s, l) = self.doc.push_node_list(&[tg, parts[0]])?;
                SchemaNode::t2(NodeKind::AllOf, type_mask, s, l)
            } else {
                only
            }
        } else {
            if has_explicit_type {
                parts.insert(0, self.doc.push_type(type_mask)?);
            }
            let (s, l) = self.doc.push_node_list(&parts)?;
            SchemaNode::t2(NodeKind::AllOf, type_mask, s, l)
        };
        if has_meta {
            out_node.flags |= node_flags::HAS_META_ANNOT;
        }
        if (has_meta || meta.name_hint.is_some())
            && let Some(&li) = self.loaded_docs[ctx.doc_idx].by_pointer.get(pointer)
            && let Some(&nid) = self.compiled_map.get(&(ctx.doc_idx, li))
        {
            self.doc.meta.insert(nid, meta);
        }
        Ok(out_node)
    }
    fn extract_meta(&mut self, val: &JVal, name_hint: Option<&str>) -> (NodeMeta, bool) {
        let meta = NodeMeta {
            title: val
                .get("title")
                .and_then(JVal::as_str)
                .map(|s| self.doc.intern(s)),
            description: val
                .get("description")
                .and_then(JVal::as_str)
                .map(|s| self.doc.intern(s)),
            default_literal: val.get("default").map(|d| {
                let id = self.doc.literals.len() as u32;
                self.doc.literals.push(d.to_literal());
                id
            }),
            name_hint: name_hint.map(|h| self.doc.intern(h)),
            deprecated: val.get("deprecated").and_then(JVal::as_bool) == Some(true),
            read_only: val.get("readOnly").and_then(JVal::as_bool) == Some(true),
            write_only: val.get("writeOnly").and_then(JVal::as_bool) == Some(true),
        };
        let has = meta.title.is_some()
            || meta.description.is_some()
            || meta.default_literal.is_some()
            || meta.deprecated
            || meta.read_only
            || meta.write_only;
        (meta, has)
    }
    fn push_dyn_ref(
        &mut self,
        init_res: u32,
        fallback: SchemaNodeId,
        anchor: super::SymbolId,
        bookended: bool,
    ) -> Result<SchemaNodeId, SchemaError> {
        let idx = self.doc.dyn_refs.len() as u32;
        self.doc.dyn_refs.push(DynRefSpec {
            init_res,
            fallback,
            anchor,
            bookended,
        });
        self.doc.push_node(SchemaNode::t3(
            NodeKind::DynamicRef,
            SchemaType::ANY_JSON,
            idx,
            0,
        ))
    }
    fn compile_dynamic_ref(
        &mut self,
        res_id: u32,
        dref: &str,
        depth: usize,
    ) -> Result<SchemaNodeId, SchemaError> {
        let cur_base = String::from(
            self.doc
                .sym(self.doc.resources[res_id as usize].base_uri)
                .unwrap_or(DEFAULT_BASE_URI),
        );
        let full = resolve_uri(&cur_base, dref);
        let (target_base, frag_opt) = strip_fragment(&full);
        let init_res = match self.uri_to_resource.get(target_base).copied() {
            Some(r) => r,
            None => self.load_external_uri(target_base)?,
        };
        let (td, tl, _) = self.resolve_target(res_id, dref)?;
        let fallback = self.compile_ref_target(td, tl, depth + 1)?;
        let (anchor, bookended) = match frag_opt {
            Some(f) if !f.is_empty() && !f.starts_with('/') => {
                let dec = percent_decode(f);
                let has_da = self.resource_meta[init_res as usize]
                    .dynamic_anchors
                    .contains_key(&dec);
                (self.doc.intern(&dec), has_da)
            }
            _ => (self.doc.intern(""), false),
        };
        self.push_dyn_ref(init_res, fallback, anchor, bookended)
    }
    fn compile_recursive_ref(
        &mut self,
        res_id: u32,
        rref: &str,
        depth: usize,
    ) -> Result<SchemaNodeId, SchemaError> {
        if rref != "#" {
            return Err(inv(
                "$recursiveRef",
                format!("Draft 2019-09 $recursiveRef only permits `#`, got `{rref}`"),
            ));
        }
        let rm = &self.resource_meta[res_id as usize];
        let (doc_idx, root_local, bookended) = (
            rm.doc_idx,
            rm.root_local_idx,
            rm.dynamic_anchors.contains_key(RECURSIVE_ANCHOR_NAME),
        );
        let fallback = self.compile_ref_target(doc_idx, root_local, depth + 1)?;
        let anchor = self.doc.intern(RECURSIVE_ANCHOR_NAME);
        self.push_dyn_ref(res_id, fallback, anchor, bookended)
    }
    fn compile_child_list(
        &mut self,
        ctx: CompileCtx,
        ptr: &str,
        kw: &str,
        items: &[JVal],
    ) -> Result<Vec<SchemaNodeId>, SchemaError> {
        let mut ids = Vec::with_capacity(items.len());
        for (i, item) in items.iter().enumerate() {
            ids.push(self.compile_child(ctx, &format!("{ptr}/{kw}/{i}"), item)?);
        }
        Ok(ids)
    }
    fn parse_str_spec(
        &mut self,
        val: &JVal,
        assert_format: bool,
        ptr: &str,
    ) -> Result<Option<StrSpec>, SchemaError> {
        let (min_len, max_len) = (
            opt_u32(val, "minLength", ptr)?,
            opt_u32(val, "maxLength", ptr)?,
        );
        let regex_id = match val.get("pattern") {
            Some(v) => {
                let raw = v
                    .as_str()
                    .ok_or_else(|| inv(ptr, "`pattern` must be a string"))?;
                Some(
                    self.doc
                        .push_regex(normalize_pattern(raw, RegexDialect::Ecma262, None)?)?,
                )
            }
            None => None,
        };
        let format = match val.get("format") {
            Some(v) => Some(StringFormat::from_json_name(
                v.as_str()
                    .ok_or_else(|| inv(ptr, "`format` must be a string"))?,
            ) as u16),
            None => None,
        };
        if min_len.is_none() && max_len.is_none() && regex_id.is_none() && format.is_none() {
            return Ok(None);
        }
        Ok(Some(StrSpec {
            min_len_chars: min_len.unwrap_or(0),
            max_len_chars: max_len,
            regex_id,
            format,
            assert_format,
            whitespace: WhiteSpaceMode::Preserve,
        }))
    }
    fn push_dep_req(
        &mut self,
        spec: &mut ObjectSpec,
        tk: &str,
        arr: &[JVal],
        kw: &str,
        ptr: &str,
    ) -> Result<(), SchemaError> {
        let trigger = self.doc.intern(tk);
        let required = intern_str_arr(&mut self.doc, arr, kw, ptr)?;
        spec.dep_required.push(DepRequiredEntry {
            trigger,
            trigger_slot: u16::MAX,
            required,
            req_mask_offset: 0,
            req_mask_words: 0,
        });
        Ok(())
    }
    fn push_dep_schema(
        &mut self,
        spec: &mut ObjectSpec,
        ctx: CompileCtx,
        ptr: &str,
        kw: &str,
        tk: &str,
        v: &JVal,
    ) -> Result<(), SchemaError> {
        let trigger = self.doc.intern(tk);
        let schema =
            self.compile_child(ctx, &format!("{ptr}/{kw}/{}", escape_json_pointer(tk)), v)?;
        spec.dep_schemas.push(DepSchemaEntry { trigger, schema });
        Ok(())
    }
    fn parse_obj_spec(
        &mut self,
        ctx: CompileCtx,
        ptr: &str,
        val: &JVal,
    ) -> Result<Option<ObjectSpec>, SchemaError> {
        let (mut spec, mut active) = (ObjectSpec::default(), false);
        let is_2019_plus = matches!(
            ctx.dialect,
            SchemaDialect::JsonDraft201909 | SchemaDialect::JsonDraft202012
        );
        if let Some(pv) = val.get("properties") {
            active = true;
            for (k, sv) in req_obj(pv, "properties", ptr)? {
                let schema = self.compile_child(
                    ctx,
                    &format!("{ptr}/properties/{}", escape_json_pointer(k)),
                    sv,
                )?;
                let name = self.doc.intern(k);
                spec.props.push(PropEntry {
                    name,
                    schema,
                    bit_slot: 0,
                });
            }
        }
        if let Some(rv) = val.get("required") {
            active = true;
            spec.required.extend(intern_str_arr(
                &mut self.doc,
                req_arr(rv, "required", ptr)?,
                "required",
                ptr,
            )?);
        }
        if let Some(ppv) = val.get("patternProperties") {
            active = true;
            for (pat_str, sv) in req_obj(ppv, "patternProperties", ptr)? {
                let regex_id = self.doc.push_regex(normalize_pattern(
                    pat_str,
                    RegexDialect::Ecma262,
                    None,
                )?)?;
                let schema = self.compile_child(
                    ctx,
                    &format!("{ptr}/patternProperties/{}", escape_json_pointer(pat_str)),
                    sv,
                )?;
                spec.pattern_props
                    .push(PatternPropEntry { regex_id, schema });
            }
        }
        if ctx.dialect != SchemaDialect::JsonDraft04
            && let Some(id) = self.opt_child(ctx, ptr, val, "propertyNames")?
        {
            active = true;
            spec.property_names = Some(id);
        }
        if let Some(id) = self.opt_child(ctx, ptr, val, "additionalProperties")? {
            active = true;
            spec.additional_props = Some(id);
        }
        if is_2019_plus && let Some(id) = self.opt_child(ctx, ptr, val, "unevaluatedProperties")? {
            active = true;
            spec.unevaluated_props = Some(id);
        }
        if !is_2019_plus && let Some(dv) = val.get("dependencies") {
            active = true;
            for (tk, v) in req_obj(dv, "dependencies", ptr)? {
                if let Some(arr) = v.as_array() {
                    self.push_dep_req(&mut spec, tk, arr, "dependencies", ptr)?;
                } else {
                    self.push_dep_schema(&mut spec, ctx, ptr, "dependencies", tk, v)?;
                }
            }
        }
        if is_2019_plus {
            if let Some(drv) = val.get("dependentRequired") {
                active = true;
                for (tk, av) in req_obj(drv, "dependentRequired", ptr)? {
                    self.push_dep_req(
                        &mut spec,
                        tk,
                        req_arr(av, "dependentRequired", ptr)?,
                        "dependentRequired",
                        ptr,
                    )?;
                }
            }
            if let Some(dsv) = val.get("dependentSchemas") {
                active = true;
                for (tk, sv) in req_obj(dsv, "dependentSchemas", ptr)? {
                    self.push_dep_schema(&mut spec, ctx, ptr, "dependentSchemas", tk, sv)?;
                }
            }
        }
        if let Some(n) = opt_u32(val, "minProperties", ptr)? {
            spec.min_props = n;
            active = true;
        }
        if let Some(n) = opt_u32(val, "maxProperties", ptr)? {
            spec.max_props = Some(n);
            active = true;
        }
        Ok(active.then_some(spec))
    }
    fn parse_arr_spec(
        &mut self,
        ctx: CompileCtx,
        ptr: &str,
        val: &JVal,
    ) -> Result<Option<(ArraySpec, u32)>, SchemaError> {
        let (mut spec, mut active, mut flags) = (ArraySpec::default(), false, 0u32);
        let is_2019_plus = matches!(
            ctx.dialect,
            SchemaDialect::JsonDraft201909 | SchemaDialect::JsonDraft202012
        );
        if ctx.dialect == SchemaDialect::JsonDraft202012 {
            if let Some(piv) = val.get("prefixItems") {
                active = true;
                let ids = self.compile_child_list(
                    ctx,
                    ptr,
                    "prefixItems",
                    req_arr(piv, "prefixItems", ptr)?,
                )?;
                (spec.prefix_items_start, spec.prefix_items_len) = self.doc.push_node_list(&ids)?;
            }
            if let Some(id) = self.opt_child(ctx, ptr, val, "items")? {
                active = true;
                spec.items = Some(id);
            }
        } else if let Some(iv) = val.get("items") {
            active = true;
            if let Some(arr) = iv.as_array() {
                let ids = self.compile_child_list(ctx, ptr, "items", arr)?;
                (spec.prefix_items_start, spec.prefix_items_len) = self.doc.push_node_list(&ids)?;
                spec.items = self.opt_child(ctx, ptr, val, "additionalItems")?;
            } else {
                spec.items = Some(self.compile_child(ctx, &format!("{ptr}/items"), iv)?);
            }
        }
        if ctx.dialect != SchemaDialect::JsonDraft04
            && let Some(id) = self.opt_child(ctx, ptr, val, "contains")?
        {
            active = true;
            spec.contains = Some(id);
            spec.min_contains = 1;
            if is_2019_plus {
                if let Some(n) = opt_u32(val, "minContains", ptr)? {
                    spec.min_contains = n;
                }
                spec.max_contains = opt_u32(val, "maxContains", ptr)?;
            }
            if ctx.dialect == SchemaDialect::JsonDraft202012 {
                flags |= node_flags::CONTAINS_ANNOTATES;
            }
        }
        if is_2019_plus && let Some(id) = self.opt_child(ctx, ptr, val, "unevaluatedItems")? {
            active = true;
            spec.unevaluated_items = Some(id);
        }
        if let Some(n) = opt_u32(val, "minItems", ptr)? {
            spec.min_items = n;
            active = true;
        }
        if let Some(n) = opt_u32(val, "maxItems", ptr)? {
            spec.max_items = Some(n);
            active = true;
        }
        if let Some(v) = val.get("uniqueItems") {
            spec.unique_items = v
                .as_bool()
                .ok_or_else(|| inv(ptr, "`uniqueItems` must be a boolean"))?;
            active |= spec.unique_items;
        }
        Ok(active.then_some((spec, flags)))
    }
}
fn parse_type_mask(
    val: &JVal,
    dialect: SchemaDialect,
    ptr: &str,
) -> Result<SchemaType, SchemaError> {
    let one = |s: &str| match s {
        "null" => Ok(SchemaType::NULL),
        "boolean" => Ok(SchemaType::BOOL),
        "integer" => Ok(if dialect == SchemaDialect::JsonDraft04 {
            SchemaType::LEX_INT
        } else {
            SchemaType::SEMANTIC_INT
        }),
        "number" => Ok(SchemaType::JSON_NUM),
        "string" => Ok(SchemaType::STRING),
        "array" => Ok(SchemaType::ARRAY),
        "object" => Ok(SchemaType::OBJECT),
        _ => Err(inv(ptr, format!("unknown JSON Schema type `{s}`"))),
    };
    if let Some(s) = val.as_str() {
        one(s)
    } else if let Some(arr) = val.as_array() {
        let mut mask = SchemaType::EMPTY;
        for item in arr {
            mask = mask.union(one(item
                .as_str()
                .ok_or_else(|| inv(ptr, "`type` entries must be strings"))?)?);
        }
        Ok(mask)
    } else {
        Err(inv(ptr, "`type` must be a string or array of strings"))
    }
}
fn parse_num_spec(
    val: &JVal,
    dialect: SchemaDialect,
    ptr: &str,
) -> Result<Option<NumSpec>, SchemaError> {
    let dec = |k: &str| {
        val.get(k)
            .map(|v| {
                v.as_decimal()
                    .ok_or_else(|| inv(ptr, format!("`{k}` must be a number")))
            })
            .transpose()
    };
    let (mut spec, mut active) = (NumSpec::default(), false);
    if let Some(d) = dec("minimum")? {
        spec.min = Some(d);
        active = true;
    }
    if let Some(d) = dec("maximum")? {
        spec.max = Some(d);
        active = true;
    }
    if dialect == SchemaDialect::JsonDraft04 {
        for (k, bound, flag) in [
            (
                "exclusiveMinimum",
                spec.min.is_some(),
                &mut spec.min_exclusive,
            ),
            (
                "exclusiveMaximum",
                spec.max.is_some(),
                &mut spec.max_exclusive,
            ),
        ] {
            if let Some(v) = val.get(k) {
                let b = v
                    .as_bool()
                    .ok_or_else(|| inv(ptr, format!("Draft-04 `{k}` must be a boolean")))?;
                if bound {
                    *flag = b;
                }
            }
        }
    } else {
        if let Some(d) = dec("exclusiveMinimum")? {
            active = true;
            if spec.min.is_none_or(|c| d.cmp_exact(c) != Ordering::Less) {
                spec.min = Some(d);
                spec.min_exclusive = true;
            }
        }
        if let Some(d) = dec("exclusiveMaximum")? {
            active = true;
            if spec.max.is_none_or(|c| d.cmp_exact(c) != Ordering::Greater) {
                spec.max = Some(d);
                spec.max_exclusive = true;
            }
        }
    }
    if let Some(d) = dec("multipleOf")? {
        if d.mantissa <= 0 {
            return Err(inv(ptr, "`multipleOf` must be strictly greater than zero"));
        }
        spec.multiple_of = Some(d);
        active = true;
    }
    Ok(active.then_some(spec))
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::schema::{Constraint, EmptyResolver, ExecTier, MapResolver};

    #[test]
    fn draft04_lexical_int_boolean_exclusive_and_ref_ignores_siblings() {
        let src = br##"{
            "$schema": "http://json-schema.org/draft-04/schema#",
            "definitions": {
                "posInt": { "type": "integer", "minimum": 0, "exclusiveMinimum": true }
            },
            "$ref": "#/definitions/posInt",
            "maximum": 5
        }"##;
        let doc = parse_json_schema(src, &SchemaLoadOptions::default(), &EmptyResolver).unwrap();
        assert_eq!(doc.dialect, SchemaDialect::JsonDraft04);
        let Constraint::StaticRef { target, .. } = doc.constraint(doc.root) else {
            panic!("expected StaticRef");
        };
        assert_eq!(doc.node(target).unwrap().types, SchemaType::LEX_INT);
        let Constraint::Numeric(ns) = doc.constraint(target) else {
            panic!("expected Numeric");
        };
        assert_eq!(ns.min, Some(Decimal128::ZERO));
        assert!(ns.min_exclusive);
    }

    #[test]
    fn draft07_dependencies_tuple_items_and_semantic_integer() {
        let src = br##"{
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {
                "count": { "type": "integer", "exclusiveMinimum": 0 },
                "pair": { "type": "array", "items": [{"type": "string"}, {"type": "number"}], "additionalItems": false }
            },
            "dependencies": {
                "card": ["billing_address"],
                "extra": { "required": ["tag"] }
            }
        }"##;
        let doc = parse_json_schema(src, &SchemaLoadOptions::default(), &EmptyResolver).unwrap();
        assert_eq!(doc.dialect, SchemaDialect::JsonDraft07);
        assert_eq!(doc.node_tier(doc.root), ExecTier::Tier2TapeVec);
        let Constraint::Object(obj) = doc.constraint(doc.root) else {
            panic!("expected Object");
        };
        assert_eq!((obj.dep_required.len(), obj.dep_schemas.len()), (1, 1));
        let count_id = obj
            .find_prop(doc.symbols.lookup("count").unwrap())
            .unwrap()
            .schema;
        assert_eq!(doc.node(count_id).unwrap().types, SchemaType::SEMANTIC_INT);
        let pair_id = obj
            .find_prop(doc.symbols.lookup("pair").unwrap())
            .unwrap()
            .schema;
        let Constraint::Array(arr) = doc.constraint(pair_id) else {
            panic!("expected Array");
        };
        assert_eq!(doc.prefix_items(arr).len(), 2);
        assert!(matches!(
            doc.constraint(arr.items.unwrap()),
            Constraint::False
        ));
    }

    #[test]
    fn draft201909_recursive_anchor_and_contains_no_annotate() {
        let src = br##"{
            "$schema": "https://json-schema.org/draft/2019-09/schema",
            "$id": "https://example.com/tree",
            "$recursiveAnchor": true,
            "type": "array",
            "items": { "$recursiveRef": "#" },
            "contains": { "type": "string" },
            "minContains": 0
        }"##;
        let doc = parse_json_schema(src, &SchemaLoadOptions::default(), &EmptyResolver).unwrap();
        assert_eq!(doc.dialect, SchemaDialect::JsonDraft201909);
        assert_eq!(doc.max_tier(), ExecTier::Tier3Dynamic);
        assert!(doc.dyn_refs[0].bookended);
        assert_eq!(
            doc.node(doc.root).unwrap().flags & node_flags::CONTAINS_ANNOTATES,
            0
        );
    }

    #[test]
    fn draft202012_dynamic_anchor_bookending_plain_anchor_and_vocabulary() {
        let mut resolver = MapResolver::new();
        resolver.insert(
            "https://example.com/base.json",
            br##"{
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "$id": "https://example.com/base.json",
                "$defs": {
                    "node": {
                        "$dynamicAnchor": "node",
                        "type": "object",
                        "properties": {
                            "next": { "$dynamicRef": "#node" },
                            "plain": { "$dynamicRef": "#plainTarget" }
                        }
                    },
                    "plain": {
                        "$anchor": "plainTarget",
                        "type": "string",
                        "format": "uuid"
                    }
                },
                "$ref": "#/$defs/node",
                "required": ["id"]
            }"##
            .to_vec(),
        );
        let root_src = br##"{
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "https://example.com/ext.json",
            "$vocabulary": {
                "https://json-schema.org/draft/2020-12/vocab/format-assertion": true
            },
            "$defs": {
                "node": {
                    "$dynamicAnchor": "node",
                    "properties": {
                        "id": { "type": "integer" },
                        "arr": { "type": "array", "prefixItems": [{"type": "string"}], "contains": {"type": "string"} }
                    }
                }
            },
            "$ref": "https://example.com/base.json",
            "unevaluatedProperties": false
        }"##;
        let doc = parse_json_schema(root_src, &SchemaLoadOptions::default(), &resolver).unwrap();
        assert_eq!(doc.dialect, SchemaDialect::JsonDraft202012);
        assert!(matches!(doc.constraint(doc.root), Constraint::AllOf(_)));
        assert_eq!(doc.node_tier(doc.root), ExecTier::Tier3Dynamic);
        // `#node` is bookended (declared with `$dynamicAnchor`), whereas `#plainTarget` is NOT bookended (`$anchor` only).
        assert_eq!(doc.dyn_refs.len(), 2);
        assert!(doc.dyn_refs.iter().any(|d| d.bookended));
        assert!(doc.dyn_refs.iter().any(|d| !d.bookended));
        // Draft 2020-12 `contains` sets CONTAINS_ANNOTATES flag.
        assert!(
            doc.nodes
                .iter()
                .any(|n| (n.flags & node_flags::CONTAINS_ANNOTATES) != 0)
        );
    }

    #[test]
    fn rfc3986_uri_resolution_handles_dot_segments() {
        assert_eq!(
            resolve_uri("https://example.com/a/b/c.json", "../d/e.json#frag"),
            "https://example.com/a/d/e.json#frag"
        );
        assert_eq!(
            resolve_uri("https://example.com/a/b", "#/$defs/item"),
            "https://example.com/a/b#/$defs/item"
        );
    }
}
