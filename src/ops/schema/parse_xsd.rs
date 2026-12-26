//! W3C XML Schema (XSD) 1.0 core loader (`#![no_std] + alloc`, `#![forbid(unsafe_code)]`,
//! `#[cfg(feature = "fmt-xml")]`).
//!
//! Parses XSD documents via [`crate::formats::xml::parse_xml_to_tape`] + [`crate::model::TreeTape::ns_scopes`],
//! resolves `xs:include`/`xs:import`/`xs:redefine` through a caller-supplied [`SchemaResolver`],
//! lowers all 44 XSD 1.0 built-in datatypes & facets, compiles complex content models into
//! [`CountingAutomaton`] with compile-time Unique Particle Attribution (UPA) checking, and
//! explicitly rejects XSD 1.1 features (`xs:assert`, `xs:alternative`, `xs:override`,
//! `xs:openContent`) with [`SchemaError::UnsupportedDialectFeature`].

#![forbid(unsafe_code)]

use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::formats::xml::parse_xml_to_tape_with_depth;
use crate::model::{NodeKind as TapeKind, NodeRole as TapeRole, TreeTape};

use super::ir::{
    ArraySpec, BinSpec, BinaryEncoding, CounterBound, CounterOp, CountingAutomaton, Decimal128,
    GlushkovMatch, GlushkovTransition, NodeKind, NodeMeta, NumSpec, QNameId, RegexDialect,
    SchemaDoc, SchemaLiteral, SchemaNode, SchemaNodeId, SchemaType, StrSpec, StringFormat,
    SymbolId, WhiteSpaceMode, XsdAttrUse, XsdAttrUseKind, XsdComplexSpec, XsdContentModel,
    XsdElemSpec, XsdProcessContents, XsdSimpleSpec, XsdSimpleVariety, XsdWildcard, XsdWildcardNs,
    node_flags, normalize_pattern, to_u32,
};
use super::{SchemaDialect, SchemaError, SchemaLoadOptions, SchemaResolver};

/// W3C XML Schema namespace URI.
pub const XSD_NS: &str = "http://www.w3.org/2001/XMLSchema";
const XML_NS: &str = "http://www.w3.org/XML/1998/namespace";
const VC_NS: &str = "http://www.w3.org/2007/XMLSchema-versioning";
const MAX_UPA_STATES: usize = 65_536;
const MAX_GLUSHKOV_TRANSITIONS: usize = 65_536;
const MAX_COUNTERS: usize = 15;
fn xsd_inv(path: &str, msg: impl Into<String>) -> SchemaError {
    SchemaError::InvalidSchema {
        path: String::from(path),
        message: msg.into(),
    }
}
#[derive(Clone, Debug)]
struct XElem {
    ns: String,
    local: String,
    attrs: Vec<(String, String, String)>,
    ns_map: Arc<BTreeMap<String, String>>,
    children: Vec<XElem>,
}

impl XElem {
    fn is_xsd(&self, local: &str) -> bool {
        self.ns == XSD_NS && self.local == local
    }
    fn xsd_child(&self, local: &str) -> Option<&XElem> {
        self.children.iter().find(|c| c.is_xsd(local))
    }
    fn attr(&self, local: &str) -> Option<&str> {
        self.attr_ns("", local)
    }
    fn attr_ns(&self, ns_uri: &str, local: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(ns, l, _)| ns == ns_uri && l == local)
            .map(|(_, _, v)| v.as_str())
    }
    fn resolve_qname(&self, qname: &str) -> Result<(String, String), SchemaError> {
        let qn = qname.trim();
        if qn.is_empty() {
            return Err(xsd_inv("QName", "empty QName"));
        }
        match qn.split_once(':') {
            Some((pfx, local)) => {
                if pfx.is_empty() || local.is_empty() || local.contains(':') {
                    return Err(xsd_inv("QName", format!("invalid QName `{qn}`")));
                }
                let uri = if pfx == "xml" {
                    String::from(XML_NS)
                } else {
                    self.ns_map.get(pfx).cloned().ok_or_else(|| {
                        xsd_inv(
                            "QName",
                            format!("undeclared namespace prefix `{pfx}` in `{qn}`"),
                        )
                    })?
                };
                Ok((uri, String::from(local)))
            }
            None => Ok((
                self.ns_map.get("").cloned().unwrap_or_default(),
                String::from(qn),
            )),
        }
    }
}
fn parse_xml_elem_tree(src: &[u8], max_depth: usize) -> Result<XElem, SchemaError> {
    let (tape, _) =
        parse_xml_to_tape_with_depth(src, max_depth).map_err(|e| SchemaError::Syntax {
            dialect: SchemaDialect::Xsd10,
            offset: 0,
            message: format!("{e:?}"),
        })?;
    let root_idx = (0..tape.nodes().len())
        .find(|&i| tape.nodes()[i].kind() == Some(TapeKind::Element))
        .ok_or_else(|| SchemaError::Syntax {
            dialect: SchemaDialect::Xsd10,
            offset: 0,
            message: String::from("no root element in XSD document"),
        })?;
    let root_ns = Arc::new(BTreeMap::new());
    extract_elem(&tape, root_idx, &root_ns, 0, max_depth)
}
fn split_raw_qname(
    raw: &str,
    ns_map: &BTreeMap<String, String>,
    is_attr: bool,
) -> (String, String) {
    match raw.split_once(':') {
        Some((p, l)) => (
            if p == "xml" {
                String::from(XML_NS)
            } else {
                ns_map.get(p).cloned().unwrap_or_default()
            },
            String::from(l),
        ),
        None => (
            if is_attr {
                String::new()
            } else {
                ns_map.get("").cloned().unwrap_or_default()
            },
            String::from(raw),
        ),
    }
}
fn extract_elem(
    tape: &TreeTape<'_>,
    idx: usize,
    parent_ns: &Arc<BTreeMap<String, String>>,
    depth: usize,
    max_depth: usize,
) -> Result<XElem, SchemaError> {
    if depth > max_depth {
        return Err(SchemaError::LimitExceeded {
            limit: "XSD element nesting depth",
        });
    }
    let nodes = tape.nodes();
    let end = idx + (nodes[idx].n() as usize).max(1);
    let elem_u32 = u32::try_from(idx).map_err(|_| SchemaError::LimitExceeded {
        limit: "XSD tape node index",
    })?;
    let ns_map = match tape
        .ns_scopes()
        .map(|s| (s, s.declared_bindings(elem_u32)))
        .filter(|(_, b)| !b.is_empty())
    {
        Some((scopes, bindings)) => {
            let mut m = (**parent_ns).clone();
            for b in bindings {
                let pfx = scopes
                    .prefix_bytes(b.prefix)
                    .and_then(|s| core::str::from_utf8(s).ok())
                    .unwrap_or("");
                let uri = scopes
                    .uri_bytes(b.uri)
                    .and_then(|s| core::str::from_utf8(s).ok())
                    .unwrap_or("");
                if uri.is_empty() {
                    m.remove(pfx);
                } else {
                    m.insert(String::from(pfx), String::from(uri));
                }
            }
            Arc::new(m)
        }
        None => Arc::clone(parent_ns),
    };
    let node_str = |i: usize| {
        nodes
            .get(i)
            .and_then(|&n| tape.raw_bytes(n))
            .and_then(|b| core::str::from_utf8(b).ok())
            .unwrap_or("")
    };
    let (ns, local) = split_raw_qname(node_str(idx + 1), &ns_map, false);
    let first_content = tape.first_content(elem_u32);
    let (mut attrs, mut cur) = (Vec::new(), idx + 2);
    while cur + 1 < first_content && cur + 1 < end {
        if nodes[cur].role() == Some(TapeRole::Key) && nodes[cur + 1].kind() == Some(TapeKind::Attr)
        {
            let (ans, al) = split_raw_qname(node_str(cur), &ns_map, true);
            attrs.push((ans, al, String::from(node_str(cur + 1))));
            cur += 2;
        } else {
            break;
        }
    }
    let (mut children, mut c) = (Vec::new(), first_content);
    while c < end {
        if nodes[c].kind() == Some(TapeKind::Element) {
            children.push(extract_elem(tape, c, &ns_map, depth + 1, max_depth)?);
        }
        c = tape.next_sibling(c);
    }
    Ok(XElem {
        ns,
        local,
        attrs,
        ns_map,
        children,
    })
}
fn reject_xsd11_features(elem: &XElem) -> Result<(), SchemaError> {
    let unsupported = |feature: &'static str| SchemaError::UnsupportedDialectFeature {
        dialect: SchemaDialect::Xsd10,
        feature,
        detail: String::from("XSD 1.1 construct is not supported in XSD 1.0 core"),
    };
    if elem.is_xsd("schema")
        && elem
            .attr_ns(VC_NS, "minVersion")
            .is_some_and(|v| v.trim().starts_with("1.1"))
    {
        return Err(unsupported("vc:minVersion=1.1"));
    }
    if elem.ns == XSD_NS {
        let bad = match elem.local.as_str() {
            "assert" => Some("xs:assert"),
            "assertion" => Some("xs:assertion"),
            "alternative" => Some("xs:alternative"),
            "override" => Some("xs:override"),
            "openContent" => Some("xs:openContent"),
            "defaultOpenContent" => Some("xs:defaultOpenContent"),
            _ => None,
        };
        if let Some(f) = bad {
            return Err(unsupported(f));
        }
    }
    for ch in &elem.children {
        reject_xsd11_features(ch)?;
    }
    Ok(())
}
#[derive(Clone, Debug)]
struct SchemaUnit {
    target_ns: String,
    elem_qualified: bool,
    attr_qualified: bool,
}
#[derive(Default)]
struct XsdCatalog {
    global_elems: BTreeMap<(String, String), (SchemaUnit, XElem)>,
    global_attrs: BTreeMap<(String, String), (SchemaUnit, XElem)>,
    global_simple: BTreeMap<(String, String), Vec<(SchemaUnit, XElem)>>,
    global_complex: BTreeMap<(String, String), Vec<(SchemaUnit, XElem)>>,
    global_groups: BTreeMap<(String, String), Vec<(SchemaUnit, XElem)>>,
    global_attr_groups: BTreeMap<(String, String), Vec<(SchemaUnit, XElem)>>,
    top_elem_order: Vec<(String, String)>,
}
struct XsdAssembler<'a> {
    opts: &'a SchemaLoadOptions,
    resolver: &'a dyn SchemaResolver,
    cat: XsdCatalog,
    active: BTreeSet<String>,
    visited: BTreeSet<(String, String)>,
}
fn assemble_xsd(
    src: &[u8],
    opts: &SchemaLoadOptions,
    resolver: &dyn SchemaResolver,
) -> Result<XsdCatalog, SchemaError> {
    let root_uri = opts
        .base_uri
        .clone()
        .unwrap_or_else(|| String::from("urn:stury:xsd:root"));
    let mut a = XsdAssembler {
        opts,
        resolver,
        cat: XsdCatalog::default(),
        active: BTreeSet::from([root_uri.clone()]),
        visited: BTreeSet::from([(root_uri.clone(), String::new())]),
    };
    a.assemble_doc(src, &root_uri, None, false, 0)?;
    Ok(a.cat)
}

impl XsdAssembler<'_> {
    fn assemble_doc(
        &mut self,
        src: &[u8],
        doc_uri: &str,
        chameleon_ns: Option<&str>,
        check_include_ns: bool,
        depth: usize,
    ) -> Result<(), SchemaError> {
        if depth > self.opts.max_depth {
            return Err(SchemaError::LimitExceeded {
                limit: "XSD include/import depth",
            });
        }
        let root = parse_xml_elem_tree(src, self.opts.max_depth)?;
        if !root.is_xsd("schema") {
            return Err(xsd_inv(
                doc_uri,
                format!("expected root element <xs:schema>, found <{}>", root.local),
            ));
        }
        reject_xsd11_features(&root)?;
        let declared_ns = root.attr("targetNamespace").filter(|ns| !ns.is_empty());
        if check_include_ns
            && let (Some(decl), Some(expected)) = (declared_ns, chameleon_ns)
            && decl != expected
        {
            return Err(xsd_inv(
                doc_uri,
                format!("xs:include/redefine targetNamespace `{decl}` does not match `{expected}`"),
            ));
        }
        let target_ns = match declared_ns {
            Some(ns) => String::from(ns),
            None => chameleon_ns.map(String::from).unwrap_or_default(),
        };
        let unit = SchemaUnit {
            target_ns: target_ns.clone(),
            elem_qualified: root.attr("elementFormDefault") == Some("qualified"),
            attr_qualified: root.attr("attributeFormDefault") == Some("qualified"),
        };
        for ch in &root.children {
            if ch.is_xsd("include") || ch.is_xsd("redefine") || ch.is_xsd("import") {
                let Some(loc) = ch.attr("schemaLocation") else {
                    continue;
                };
                let resolved = super::parse_json::resolve_uri(doc_uri, loc);
                if self.active.contains(&resolved) {
                    return Err(SchemaError::CyclicInclude { uri: resolved });
                }
                let is_imp = ch.is_xsd("import");
                let cham = (!is_imp).then_some(target_ns.as_str());
                let visit_key = (resolved.clone(), String::from(cham.unwrap_or("")));
                if self.visited.insert(visit_key) {
                    let bytes = self
                        .resolver
                        .resolve(&resolved)
                        .or_else(|| self.resolver.resolve(loc))
                        .ok_or_else(|| SchemaError::UnresolvedRef {
                            uri: resolved.clone(),
                        })?;
                    self.active.insert(resolved.clone());
                    self.assemble_doc(bytes.as_ref(), &resolved, cham, !is_imp, depth + 1)?;
                    self.active.remove(&resolved);
                }
                if ch.is_xsd("redefine") {
                    for rch in &ch.children {
                        register_top_decl(&unit, rch, &mut self.cat, true);
                    }
                }
            } else {
                register_top_decl(&unit, ch, &mut self.cat, false);
            }
        }
        Ok(())
    }
}
fn register_top_decl(unit: &SchemaUnit, ch: &XElem, cat: &mut XsdCatalog, is_redefine: bool) {
    let Some(name) = ch.attr("name") else {
        return;
    };
    let key = (unit.target_ns.clone(), String::from(name));
    if ch.is_xsd("element") {
        if !cat.global_elems.contains_key(&key) {
            cat.top_elem_order.push(key.clone());
            cat.global_elems.insert(key, (unit.clone(), ch.clone()));
        }
        return;
    }
    if ch.is_xsd("attribute") {
        cat.global_attrs
            .entry(key)
            .or_insert_with(|| (unit.clone(), ch.clone()));
        return;
    }
    let map = if ch.is_xsd("simpleType") {
        &mut cat.global_simple
    } else if ch.is_xsd("complexType") {
        &mut cat.global_complex
    } else if ch.is_xsd("group") {
        &mut cat.global_groups
    } else if ch.is_xsd("attributeGroup") {
        &mut cat.global_attr_groups
    } else {
        return;
    };
    let entry = map.entry(key).or_default();
    if is_redefine || entry.is_empty() {
        entry.push((unit.clone(), ch.clone()));
    }
}
struct XsdCompiler<'a> {
    doc: SchemaDoc,
    cat: &'a XsdCatalog,
    opts: &'a SchemaLoadOptions,
    empty_sym: SymbolId,
    compiled_types: BTreeMap<(String, String, usize), SchemaNodeId>,
    compiled_elems: BTreeMap<(String, String), SchemaNodeId>,
    complex_particles: BTreeMap<SchemaNodeId, Particle>,
    builtin_cache: BTreeMap<String, SchemaNodeId>,
    active_derivation: BTreeSet<(String, String, usize)>,
    active_groups: BTreeSet<(String, String, usize)>,
    active_attr_groups: BTreeSet<(String, String, usize)>,
    particle_count: usize,
}
/// Parses and compiles a W3C XSD 1.0 schema document into a compiled [`SchemaDoc`].
pub fn parse_xsd_schema(
    src: &[u8],
    opts: &SchemaLoadOptions,
    resolver: &dyn SchemaResolver,
) -> Result<SchemaDoc, SchemaError> {
    let cat = assemble_xsd(src, opts, resolver)?;
    let mut doc = SchemaDoc::new(SchemaDialect::Xsd10);
    let empty_sym = doc.intern("");
    let mut c = XsdCompiler {
        doc,
        cat: &cat,
        opts,
        empty_sym,
        compiled_types: BTreeMap::new(),
        compiled_elems: BTreeMap::new(),
        complex_particles: BTreeMap::new(),
        builtin_cache: BTreeMap::new(),
        active_derivation: BTreeSet::new(),
        active_groups: BTreeSet::new(),
        active_attr_groups: BTreeSet::new(),
        particle_count: 0,
    };
    let mut top_nodes = Vec::new();
    for (ns, name) in &cat.top_elem_order {
        top_nodes.push(c.compile_global_elem(ns, name, 0)?);
    }
    for (ns, name) in cat.global_simple.keys().chain(cat.global_complex.keys()) {
        let _ = c.resolve_type_qname(ns, name, false, 0)?;
    }
    c.doc.root = match top_nodes.len() {
        0 => c.doc.push_true()?,
        1 => top_nodes[0],
        _ => c
            .doc
            .push_list_node(NodeKind::AnyOf, SchemaType::XML_ELEM, &top_nodes)?,
    };
    c.doc.compile()?;
    Ok(c.doc)
}
const XSD_INT_BUILTINS: &[(&str, Option<i128>, Option<i128>)] = &[
    ("integer", None, None),
    ("nonPositiveInteger", None, Some(0)),
    ("negativeInteger", None, Some(-1)),
    ("nonNegativeInteger", Some(0), None),
    ("positiveInteger", Some(1), None),
    ("long", Some(i64::MIN as i128), Some(i64::MAX as i128)),
    ("int", Some(i32::MIN as i128), Some(i32::MAX as i128)),
    ("short", Some(i16::MIN as i128), Some(i16::MAX as i128)),
    ("byte", Some(i8::MIN as i128), Some(i8::MAX as i128)),
    ("unsignedLong", Some(0), Some(u64::MAX as i128)),
    ("unsignedInt", Some(0), Some(u32::MAX as i128)),
    ("unsignedShort", Some(0), Some(u16::MAX as i128)),
    ("unsignedByte", Some(0), Some(u8::MAX as i128)),
];
const XSD_FMT_BUILTINS: &[(&str, StringFormat)] = &[
    ("dateTime", StringFormat::DateTime),
    ("date", StringFormat::Date),
    ("time", StringFormat::Time),
    ("duration", StringFormat::Duration),
    ("gYearMonth", StringFormat::GYearMonth),
    ("gYear", StringFormat::GYear),
    ("gMonthDay", StringFormat::GMonthDay),
    ("gDay", StringFormat::GDay),
    ("gMonth", StringFormat::GMonth),
    ("anyURI", StringFormat::AnyUri),
    ("QName", StringFormat::QName),
    ("NOTATION", StringFormat::QName),
    ("language", StringFormat::Language),
    ("Name", StringFormat::XmlName),
    ("NCName", StringFormat::XmlNCName),
    ("ID", StringFormat::XmlNCName),
    ("IDREF", StringFormat::XmlNCName),
    ("ENTITY", StringFormat::XmlNCName),
    ("NMTOKEN", StringFormat::XmlNMToken),
];

impl XsdCompiler<'_> {
    fn check_node_budget(&self) -> Result<(), SchemaError> {
        if self.doc.nodes.len() >= self.opts.max_nodes {
            return Err(SchemaError::LimitExceeded {
                limit: "max_nodes exceeded",
            });
        }
        Ok(())
    }
    fn pick_version(
        active: &BTreeSet<(String, String, usize)>,
        ns: &str,
        local: &str,
        versions_len: usize,
    ) -> Option<usize> {
        let mut ver = versions_len - 1;
        while active.contains(&(String::from(ns), String::from(local), ver)) {
            if ver == 0 {
                return None;
            }
            ver -= 1;
        }
        Some(ver)
    }
    fn compile_global_elem(
        &mut self,
        ns: &str,
        name: &str,
        depth: usize,
    ) -> Result<SchemaNodeId, SchemaError> {
        let key = (String::from(ns), String::from(name));
        if let Some(&id) = self.compiled_elems.get(&key) {
            return Ok(id);
        }
        if depth > self.opts.max_depth {
            return Err(SchemaError::LimitExceeded {
                limit: "XSD element compilation depth",
            });
        }
        self.check_node_budget()?;
        let (unit, elem) =
            self.cat
                .global_elems
                .get(&key)
                .cloned()
                .ok_or_else(|| SchemaError::UnresolvedRef {
                    uri: format!("{{{ns}}}{name}"),
                })?;
        let ph = self.doc.push_true()?;
        self.compiled_elems.insert(key, ph);
        let (node, _) = self.compile_elem_decl(&unit, &elem, true, depth + 1)?;
        self.doc.nodes[ph.0 as usize] = node;
        Ok(ph)
    }
    fn compile_elem_decl(
        &mut self,
        unit: &SchemaUnit,
        elem: &XElem,
        is_global: bool,
        depth: usize,
    ) -> Result<(SchemaNode, QNameId), SchemaError> {
        self.check_node_budget()?;
        if let Some(rqn) = elem.attr("ref") {
            let (rns, rloc) = elem.resolve_qname(rqn)?;
            let target = self.compile_global_elem(&rns, &rloc, depth + 1)?;
            let qn = self.doc.intern_qname(&rns, &rloc);
            return Ok((
                SchemaNode::new(
                    NodeKind::StaticRef,
                    SchemaType::XML_ELEM,
                    target.0,
                    u32::MAX,
                ),
                qn,
            ));
        }
        let local = elem
            .attr("name")
            .ok_or_else(|| xsd_inv("xs:element", "xs:element requires `name` or `ref`"))?;
        let elem_ns = if is_global
            || elem.attr("form") == Some("qualified")
            || (elem.attr("form").is_none() && unit.elem_qualified)
        {
            unit.target_ns.as_str()
        } else {
            ""
        };
        let qname = self.doc.intern_qname(elem_ns, local);
        let default_type = if let Some(tqn) = elem.attr("type") {
            let (tns, tloc) = elem.resolve_qname(tqn)?;
            self.resolve_type_qname(&tns, &tloc, false, depth + 1)?
        } else if let Some(cx) = elem.xsd_child("complexType") {
            self.compile_complex_type(unit, cx, local, depth + 1)?
        } else if let Some(st) = elem.xsd_child("simpleType") {
            self.compile_simple_type(unit, st, depth + 1)?
        } else {
            self.compile_builtin_type("anyType")?
        };
        let subst_head = elem
            .attr("substitutionGroup")
            .map(|sg| {
                let (sns, sloc) = elem.resolve_qname(sg)?;
                Ok(self.doc.intern_qname(&sns, &sloc))
            })
            .transpose()?;
        let nillable = elem.attr("nillable") == Some("true");
        let default_val = elem.attr("default").map(|s| self.doc.intern(s));
        let fixed_val = elem.attr("fixed").map(|s| self.doc.intern(s));
        let idx = to_u32(self.doc.xsd_elems.len(), "xsd_elems overflow")?;
        self.doc.xsd_elems.push(XsdElemSpec {
            qname,
            default_type,
            subst_head,
            default_val,
            fixed_val,
            nillable,
            abstract_elem: elem.attr("abstract") == Some("true"),
            block_flags: parse_block_flags(elem.attr("block")),
        });
        Ok((
            SchemaNode::new(NodeKind::XsdElement, SchemaType::XML_ELEM, idx, 0)
                .with_flags(if nillable { node_flags::NILLABLE } else { 0 }),
            qname,
        ))
    }
    fn resolve_type_qname(
        &mut self,
        ns: &str,
        local: &str,
        is_derivation: bool,
        depth: usize,
    ) -> Result<SchemaNodeId, SchemaError> {
        if ns == XSD_NS {
            return self.compile_builtin_type(local);
        }
        let base_key = (String::from(ns), String::from(local));
        let (is_simple, versions_len) = if let Some(v) = self.cat.global_simple.get(&base_key) {
            (true, v.len())
        } else if let Some(v) = self.cat.global_complex.get(&base_key) {
            (false, v.len())
        } else {
            return Err(SchemaError::UnresolvedRef {
                uri: format!("{{{ns}}}{local}"),
            });
        };
        let ver = if is_derivation {
            Self::pick_version(&self.active_derivation, ns, local, versions_len).ok_or_else(
                || {
                    xsd_inv(
                        local,
                        format!("cyclic type derivation involving `{{{ns}}}{local}`"),
                    )
                },
            )?
        } else {
            versions_len - 1
        };
        let vkey = (base_key.0.clone(), base_key.1.clone(), ver);
        if let Some(&id) = self.compiled_types.get(&vkey) {
            return Ok(id);
        }
        if depth > self.opts.max_depth {
            return Err(SchemaError::LimitExceeded {
                limit: "XSD type resolution depth",
            });
        }
        self.check_node_budget()?;
        let ph = self.doc.push_true()?;
        self.compiled_types.insert(vkey.clone(), ph);
        self.active_derivation.insert(vkey.clone());
        let res = if is_simple {
            let (u, st) = self.cat.global_simple[&base_key][ver].clone();
            self.compile_simple_type(&u, &st, depth + 1)
        } else {
            let (u, cx) = self.cat.global_complex[&base_key][ver].clone();
            self.compile_complex_type(&u, &cx, local, depth + 1)
        };
        self.active_derivation.remove(&vkey);
        let cid = res?;
        self.doc.nodes[ph.0 as usize] = self.doc.nodes[cid.0 as usize];
        if let Some(p) = self.complex_particles.get(&cid).cloned() {
            self.complex_particles.insert(ph, p);
        }
        let sym = self.doc.intern(local);
        self.doc.meta.insert(
            ph,
            NodeMeta {
                name_hint: Some(sym),
                ..NodeMeta::default()
            },
        );
        Ok(ph)
    }
    fn compile_builtin_type(&mut self, name: &str) -> Result<SchemaNodeId, SchemaError> {
        if let Some(&id) = self.builtin_cache.get(name) {
            return Ok(id);
        }
        let id = if matches!(name, "anyType" | "anySimpleType") {
            self.doc.push_true()?
        } else if let Some(&(_, min, max)) = XSD_INT_BUILTINS.iter().find(|&&(n, _, _)| n == name) {
            let f = self.doc.push_num(
                SchemaType::SEMANTIC_INT,
                NumSpec {
                    min: min.map(Decimal128::from_i128),
                    max: max.map(Decimal128::from_i128),
                    max_fraction_digits: Some(0),
                    ..NumSpec::default()
                },
            )?;
            self.push_builtin(
                name,
                WhiteSpaceMode::Collapse,
                SchemaType::SEMANTIC_INT,
                Some(f),
            )?
        } else if let Some(&(_, fmt)) = XSD_FMT_BUILTINS.iter().find(|&&(n, _)| n == name) {
            let f = self.doc.push_str(
                SchemaType::STRING,
                StrSpec {
                    format: Some(fmt as u16),
                    assert_format: true,
                    whitespace: WhiteSpaceMode::Collapse,
                    ..StrSpec::default()
                },
            )?;
            self.push_builtin(name, WhiteSpaceMode::Collapse, SchemaType::STRING, Some(f))?
        } else {
            match name {
                "string" => {
                    self.push_builtin(name, WhiteSpaceMode::Preserve, SchemaType::STRING, None)?
                }
                "normalizedString" => {
                    self.push_builtin(name, WhiteSpaceMode::Replace, SchemaType::STRING, None)?
                }
                "token" => {
                    self.push_builtin(name, WhiteSpaceMode::Collapse, SchemaType::STRING, None)?
                }
                "boolean" => {
                    self.push_builtin(name, WhiteSpaceMode::Collapse, SchemaType::BOOL, None)?
                }
                "decimal" | "float" | "double" => {
                    self.push_builtin(name, WhiteSpaceMode::Collapse, SchemaType::JSON_NUM, None)?
                }
                "hexBinary" | "base64Binary" => {
                    let encoding = if name == "hexBinary" {
                        BinaryEncoding::Hex
                    } else {
                        BinaryEncoding::Base64
                    };
                    let f = self.doc.push_bin(
                        SchemaType::BINARY,
                        BinSpec {
                            encoding,
                            ..BinSpec::default()
                        },
                    )?;
                    self.push_builtin(name, WhiteSpaceMode::Collapse, SchemaType::BINARY, Some(f))?
                }
                "NMTOKENS" | "IDREFS" | "ENTITIES" => {
                    let item = self.compile_builtin_type(if name == "ENTITIES" {
                        "ENTITY"
                    } else {
                        &name[..name.len() - 1]
                    })?;
                    let min_one = self.doc.push_arr(
                        SchemaType::ARRAY,
                        ArraySpec {
                            items: Some(item),
                            min_items: 1,
                            ..ArraySpec::default()
                        },
                        0,
                    )?;
                    let sym = self.doc.intern(name);
                    self.doc.push_xsd_simple(
                        SchemaType::STRING,
                        XsdSimpleSpec {
                            variety: XsdSimpleVariety::List,
                            whitespace: WhiteSpaceMode::Collapse,
                            item_type: Some(item),
                            facets: Some(min_one),
                            builtin: Some(sym),
                            ..XsdSimpleSpec::default()
                        },
                    )?
                }
                _ => {
                    return Err(SchemaError::UnresolvedRef {
                        uri: format!("{{{XSD_NS}}}{name}"),
                    });
                }
            }
        };
        self.builtin_cache.insert(String::from(name), id);
        Ok(id)
    }
    fn push_builtin(
        &mut self,
        name: &str,
        ws: WhiteSpaceMode,
        ty: SchemaType,
        facets: Option<SchemaNodeId>,
    ) -> Result<SchemaNodeId, SchemaError> {
        let sym = self.doc.intern(name);
        self.doc.push_xsd_simple(
            ty,
            XsdSimpleSpec {
                variety: XsdSimpleVariety::Atomic,
                whitespace: ws,
                facets,
                builtin: Some(sym),
                ..XsdSimpleSpec::default()
            },
        )
    }
    fn resolve_attr_or_inline_simple(
        &mut self,
        unit: &SchemaUnit,
        elem: &XElem,
        attr_name: &str,
        is_derivation: bool,
        depth: usize,
    ) -> Result<SchemaNodeId, SchemaError> {
        if let Some(qn) = elem.attr(attr_name) {
            let (ns, loc) = elem.resolve_qname(qn)?;
            self.resolve_type_qname(&ns, &loc, is_derivation, depth + 1)
        } else if let Some(st) = elem.xsd_child("simpleType") {
            self.compile_simple_type(unit, st, depth + 1)
        } else {
            self.compile_builtin_type("anySimpleType")
        }
    }
    fn inspect_simple_base(
        &self,
        mut id: SchemaNodeId,
    ) -> (
        WhiteSpaceMode,
        XsdSimpleVariety,
        Option<SchemaNodeId>,
        Vec<SchemaNodeId>,
        Option<BinaryEncoding>,
    ) {
        let (mut ws, mut var, mut item, mut members, mut bin_enc) = (
            WhiteSpaceMode::Preserve,
            XsdSimpleVariety::Atomic,
            None,
            Vec::new(),
            None,
        );
        let mut first = true;
        for _ in 0..64 {
            let super::Constraint::XsdSimple(s) = self.doc.constraint(id) else {
                break;
            };
            if first {
                ws = s.whitespace;
                var = s.variety;
                item = s.item_type;
                members = s.member_types.clone();
                first = false;
            }
            if bin_enc.is_none()
                && let Some(fid) = s.facets
            {
                bin_enc = self.find_bin_encoding(fid);
            }
            match s.base {
                Some(b) => id = b,
                None => break,
            }
        }
        (ws, var, item, members, bin_enc)
    }
    fn find_bin_encoding(&self, id: SchemaNodeId) -> Option<BinaryEncoding> {
        match self.doc.constraint(id) {
            super::Constraint::Binary(b) => Some(b.encoding),
            super::Constraint::AllOf(cs) => cs.iter().find_map(|&c| self.find_bin_encoding(c)),
            _ => None,
        }
    }
    fn compile_simple_type(
        &mut self,
        unit: &SchemaUnit,
        st: &XElem,
        depth: usize,
    ) -> Result<SchemaNodeId, SchemaError> {
        self.check_node_budget()?;
        if let Some(r) = st.xsd_child("restriction") {
            return self.compile_simple_restriction(unit, r, depth + 1);
        }
        if let Some(list) = st.xsd_child("list") {
            let item = self.resolve_attr_or_inline_simple(unit, list, "itemType", true, depth)?;
            return self.doc.push_xsd_simple(
                SchemaType::STRING,
                XsdSimpleSpec {
                    variety: XsdSimpleVariety::List,
                    whitespace: WhiteSpaceMode::Collapse,
                    item_type: Some(item),
                    ..XsdSimpleSpec::default()
                },
            );
        }
        if let Some(union) = st.xsd_child("union") {
            let mut members = Vec::new();
            for tok in union.attr("memberTypes").unwrap_or("").split_whitespace() {
                let (mns, mloc) = union.resolve_qname(tok)?;
                members.push(self.resolve_type_qname(&mns, &mloc, true, depth + 1)?);
            }
            for ch in union.children.iter().filter(|c| c.is_xsd("simpleType")) {
                members.push(self.compile_simple_type(unit, ch, depth + 1)?);
            }
            return self.doc.push_xsd_simple(
                SchemaType::STRING,
                XsdSimpleSpec {
                    variety: XsdSimpleVariety::Union,
                    member_types: members,
                    ..XsdSimpleSpec::default()
                },
            );
        }
        self.compile_builtin_type("anySimpleType")
    }
    fn compile_simple_restriction(
        &mut self,
        unit: &SchemaUnit,
        restr: &XElem,
        depth: usize,
    ) -> Result<SchemaNodeId, SchemaError> {
        let base_id = self.resolve_attr_or_inline_simple(unit, restr, "base", true, depth)?;
        let (inherited_ws, base_variety, base_item, base_members, base_bin_enc) =
            self.inspect_simple_base(base_id);
        let base_ty = self
            .doc
            .node(base_id)
            .map_or(SchemaType::STRING, |n| n.types);
        let (mut ws, mut num, mut has_num) = (inherited_ws, NumSpec::default(), false);
        let (mut min_len, mut max_len, mut has_len) = (0u32, None::<u32>, false);
        let (mut patterns, mut enums) = (Vec::new(), Vec::new());
        for f in restr.children.iter().filter(|c| c.ns == XSD_NS) {
            let Some(val) = f.attr("value") else {
                continue;
            };
            match f.local.as_str() {
                "whiteSpace" => {
                    ws = match val {
                        "preserve" => WhiteSpaceMode::Preserve,
                        "replace" => WhiteSpaceMode::Replace,
                        "collapse" => WhiteSpaceMode::Collapse,
                        _ => inherited_ws,
                    };
                }
                "minInclusive" | "minExclusive" => {
                    if let Some(d) = Decimal128::from_str_exact(val) {
                        num.min = Some(d);
                        num.min_exclusive = f.local == "minExclusive";
                        has_num = true;
                    }
                }
                "maxInclusive" | "maxExclusive" => {
                    if let Some(d) = Decimal128::from_str_exact(val) {
                        num.max = Some(d);
                        num.max_exclusive = f.local == "maxExclusive";
                        has_num = true;
                    }
                }
                "totalDigits" => {
                    if let Ok(d) = val.parse::<u8>() {
                        num.max_total_digits = Some(d);
                        has_num = true;
                    }
                }
                "fractionDigits" => {
                    if let Ok(d) = val.parse::<u8>() {
                        num.max_fraction_digits = Some(d);
                        has_num = true;
                    }
                }
                "length" => {
                    if let Ok(n) = val.parse::<u32>() {
                        min_len = min_len.max(n);
                        max_len = Some(max_len.map_or(n, |c| c.min(n)));
                        has_len = true;
                    }
                }
                "minLength" => {
                    if let Ok(n) = val.parse::<u32>() {
                        min_len = min_len.max(n);
                        has_len = true;
                    }
                }
                "maxLength" => {
                    if let Ok(n) = val.parse::<u32>() {
                        max_len = Some(max_len.map_or(n, |c| c.min(n)));
                        has_len = true;
                    }
                }
                "pattern" => patterns.push(String::from(val)),
                "enumeration" => {
                    let is_num = base_ty.intersects(SchemaType::JSON_NUM)
                        && !base_ty.intersects(SchemaType::STRING);
                    enums.push(if is_num && let Some(d) = Decimal128::from_str_exact(val) {
                        SchemaLiteral::Number(d)
                    } else {
                        SchemaLiteral::String(String::from(val))
                    });
                }
                _ => {}
            }
        }
        let mut f_nodes = Vec::new();
        if has_num {
            f_nodes.push(self.doc.push_num(base_ty, num)?);
        }
        let mut str_spec = StrSpec {
            whitespace: ws,
            ..StrSpec::default()
        };
        let mut has_str = false;
        if has_len {
            if base_variety == XsdSimpleVariety::List {
                f_nodes.push(self.doc.push_arr(
                    SchemaType::ARRAY,
                    ArraySpec {
                        items: base_item,
                        min_items: min_len,
                        max_items: max_len,
                        ..ArraySpec::default()
                    },
                    0,
                )?);
            } else if let Some(encoding) = base_bin_enc {
                f_nodes.push(self.doc.push_bin(
                    base_ty,
                    BinSpec {
                        min_bytes: min_len,
                        max_bytes: max_len,
                        encoding,
                    },
                )?);
            } else {
                str_spec.min_len_chars = min_len;
                str_spec.max_len_chars = max_len;
                has_str = true;
            }
        }
        if !patterns.is_empty() {
            let combined = if patterns.len() == 1 {
                patterns.remove(0)
            } else {
                patterns
                    .iter()
                    .map(|p| format!("({p})"))
                    .collect::<Vec<_>>()
                    .join("|")
            };
            str_spec.regex_id = Some(self.doc.push_regex(normalize_pattern(
                &combined,
                RegexDialect::Xsd10,
                None,
            )?)?);
            has_str = true;
        }
        if has_str {
            f_nodes.push(self.doc.push_str(base_ty, str_spec)?);
        }
        if !enums.is_empty() {
            f_nodes.push(self.doc.push_enum(base_ty, enums)?);
        }
        let facets = match f_nodes.len() {
            0 => None,
            1 => Some(f_nodes[0]),
            _ => Some(
                self.doc
                    .push_list_node(NodeKind::AllOf, base_ty, &f_nodes)?,
            ),
        };
        self.doc.push_xsd_simple(
            base_ty,
            XsdSimpleSpec {
                variety: base_variety,
                whitespace: ws,
                base: Some(base_id),
                item_type: base_item,
                member_types: base_members,
                facets,
                ..XsdSimpleSpec::default()
            },
        )
    }
    fn compile_complex_type(
        &mut self,
        unit: &SchemaUnit,
        cx: &XElem,
        owner: &str,
        depth: usize,
    ) -> Result<SchemaNodeId, SchemaError> {
        self.check_node_budget()?;
        let mut spec = XsdComplexSpec {
            target_ns: (!unit.target_ns.is_empty()).then(|| self.doc.intern(&unit.target_ns)),
            is_mixed: cx.attr("mixed") == Some("true"),
            ..XsdComplexSpec::default()
        };
        let mut combined_particle: Option<Particle> = None;
        if let Some(sc) = cx.xsd_child("simpleContent") {
            spec.content_kind = XsdContentModel::Simple;
            if let Some(ext) = sc.xsd_child("extension") {
                if let Some(bqn) = ext.attr("base") {
                    let (bns, bloc) = ext.resolve_qname(bqn)?;
                    let bid = self.resolve_type_qname(&bns, &bloc, true, depth + 1)?;
                    spec.base_type = Some(bid);
                    spec.content_target = bid.0;
                }
                self.collect_attrs(unit, ext, &mut spec, depth + 1)?;
            } else if let Some(r) = sc.xsd_child("restriction") {
                spec.content_target = self.compile_simple_restriction(unit, r, depth + 1)?.0;
                self.collect_attrs(unit, r, &mut spec, depth + 1)?;
            }
        } else if let Some(cc) = cx.xsd_child("complexContent") {
            spec.is_mixed |= cc.attr("mixed") == Some("true");
            if let Some(body) = cc
                .xsd_child("extension")
                .or_else(|| cc.xsd_child("restriction"))
            {
                let mut base_particle = None;
                if let Some(bqn) = body.attr("base") {
                    let (bns, bloc) = body.resolve_qname(bqn)?;
                    let bid = self.resolve_type_qname(&bns, &bloc, true, depth + 1)?;
                    spec.base_type = Some(bid);
                    if body.is_xsd("extension") {
                        if let super::Constraint::XsdComplex(bcx) = self.doc.constraint(bid) {
                            spec.attrs.extend(bcx.attrs.iter().copied());
                            spec.is_mixed |= bcx.is_mixed;
                            if spec.attr_wildcard.is_none() {
                                spec.attr_wildcard = bcx.attr_wildcard.clone();
                            }
                        }
                        base_particle = self.complex_particles.get(&bid).cloned();
                    }
                }
                combined_particle = self.compile_complex_body(
                    unit,
                    body,
                    owner,
                    base_particle,
                    &mut spec,
                    depth + 1,
                )?;
            }
        } else {
            combined_particle =
                self.compile_complex_body(unit, cx, owner, None, &mut spec, depth + 1)?;
        }
        let nid = self.doc.push_xsd_complex(SchemaType::XML_ELEM, spec)?;
        if let Some(p) = combined_particle {
            self.complex_particles.insert(nid, p);
        }
        Ok(nid)
    }
    fn compile_complex_body(
        &mut self,
        unit: &SchemaUnit,
        container: &XElem,
        owner: &str,
        base_particle: Option<Particle>,
        spec: &mut XsdComplexSpec,
        depth: usize,
    ) -> Result<Option<Particle>, SchemaError> {
        self.collect_attrs(unit, container, spec, depth)?;
        let own_particle = container
            .children
            .iter()
            .find(|c| {
                c.is_xsd("sequence") || c.is_xsd("choice") || c.is_xsd("all") || c.is_xsd("group")
            })
            .map(|pe| self.parse_particle(unit, pe, depth + 1))
            .transpose()?;
        let effective = match (base_particle, own_particle) {
            (Some(bp), Some(ep)) => Some(Particle {
                min: 1,
                max: Some(1),
                kind: ParticleKind::Sequence(vec![bp, ep]),
            }),
            (Some(bp), None) => Some(bp),
            (None, Some(ep)) => Some(ep),
            (None, None) => None,
        };
        if let Some(ref p) = effective {
            let auto = self.compile_counting_automaton(p, owner)?;
            spec.content_target = to_u32(self.doc.automata.len(), "automata overflow")?;
            self.doc.automata.push(auto);
            spec.content_kind = if spec.is_mixed {
                XsdContentModel::Mixed
            } else {
                XsdContentModel::ElementOnly
            };
        } else {
            spec.content_kind = if spec.is_mixed {
                XsdContentModel::Mixed
            } else {
                XsdContentModel::Empty
            };
        }
        Ok(effective)
    }
    fn collect_attrs(
        &mut self,
        unit: &SchemaUnit,
        container: &XElem,
        spec: &mut XsdComplexSpec,
        depth: usize,
    ) -> Result<(), SchemaError> {
        if depth > self.opts.max_depth {
            return Err(SchemaError::LimitExceeded {
                limit: "XSD attributeGroup nesting depth",
            });
        }
        for ch in &container.children {
            if ch.is_xsd("attribute") {
                spec.attrs.push(self.compile_attr_use(unit, ch, depth + 1)?);
            } else if ch.is_xsd("attributeGroup")
                && let Some(rqn) = ch.attr("ref")
            {
                let (gns, gloc) = ch.resolve_qname(rqn)?;
                let gkey = (gns.clone(), gloc.clone());
                let Some(versions) = self.cat.global_attr_groups.get(&gkey) else {
                    return Err(SchemaError::UnresolvedRef {
                        uri: format!("{{{gns}}}{gloc}"),
                    });
                };
                let ver = Self::pick_version(&self.active_attr_groups, &gns, &gloc, versions.len())
                    .ok_or_else(|| SchemaError::CyclicInclude {
                        uri: format!("{{{gns}}}{gloc}"),
                    })?;
                let vkey = (gns, gloc, ver);
                let (gu, ge) = versions[ver].clone();
                self.active_attr_groups.insert(vkey.clone());
                let res = self.collect_attrs(&gu, &ge, spec, depth + 1);
                self.active_attr_groups.remove(&vkey);
                res?;
            } else if ch.is_xsd("anyAttribute") {
                spec.attr_wildcard = Some(self.parse_wildcard(unit, ch));
            }
        }
        Ok(())
    }
    fn compile_attr_use(
        &mut self,
        unit: &SchemaUnit,
        attr: &XElem,
        depth: usize,
    ) -> Result<XsdAttrUse, SchemaError> {
        let use_kind = match attr.attr("use") {
            Some("required") => XsdAttrUseKind::Required,
            Some("prohibited") => XsdAttrUseKind::Prohibited,
            _ => XsdAttrUseKind::Optional,
        };
        let default_val = attr.attr("default").map(|s| self.doc.intern(s));
        let fixed_val = attr.attr("fixed").map(|s| self.doc.intern(s));
        let (qname, ty) = if let Some(rqn) = attr.attr("ref") {
            let (ans, aloc) = attr.resolve_qname(rqn)?;
            let qn = self.doc.intern_qname(&ans, &aloc);
            let (gu, ge) = self
                .cat
                .global_attrs
                .get(&(ans.clone(), aloc.clone()))
                .cloned()
                .ok_or_else(|| SchemaError::UnresolvedRef {
                    uri: format!("{{{ans}}}{aloc}"),
                })?;
            let ty = self.resolve_attr_or_inline_simple(&gu, &ge, "type", false, depth)?;
            (qn, ty)
        } else {
            let ans = if attr.attr("form") == Some("qualified")
                || (attr.attr("form").is_none() && unit.attr_qualified)
            {
                unit.target_ns.as_str()
            } else {
                ""
            };
            (
                self.doc.intern_qname(ans, attr.attr("name").unwrap_or("")),
                self.resolve_attr_or_inline_simple(unit, attr, "type", false, depth)?,
            )
        };
        Ok(XsdAttrUse {
            qname,
            ty,
            use_kind,
            default_val,
            fixed_val,
        })
    }
    fn parse_wildcard(&mut self, unit: &SchemaUnit, elem: &XElem) -> XsdWildcard {
        let ns = match elem.attr("namespace").unwrap_or("##any").trim() {
            "##any" => XsdWildcardNs::Any,
            "##other" => XsdWildcardNs::Other {
                target_ns: self.doc.intern(&unit.target_ns),
            },
            other => {
                let mut list = Vec::new();
                for tok in other.split_whitespace() {
                    let sym = match tok {
                        "##local" => self.empty_sym,
                        "##targetNamespace" => self.doc.intern(&unit.target_ns),
                        u => self.doc.intern(u),
                    };
                    if !list.contains(&sym) {
                        list.push(sym);
                    }
                }
                XsdWildcardNs::List(list)
            }
        };
        let process = match elem.attr("processContents") {
            Some("lax") => XsdProcessContents::Lax,
            Some("skip") => XsdProcessContents::Skip,
            _ => XsdProcessContents::Strict,
        };
        XsdWildcard { ns, process }
    }
    fn parse_particle(
        &mut self,
        unit: &SchemaUnit,
        elem: &XElem,
        depth: usize,
    ) -> Result<Particle, SchemaError> {
        if depth > self.opts.max_depth {
            return Err(SchemaError::LimitExceeded {
                limit: "XSD content model nesting depth",
            });
        }
        self.particle_count += 1;
        if self.particle_count > self.opts.max_nodes {
            return Err(SchemaError::LimitExceeded {
                limit: "XSD max_nodes particle limit",
            });
        }
        let (min, max) = (
            parse_min_occurs(elem.attr("minOccurs"))?,
            parse_max_occurs(elem.attr("maxOccurs"))?,
        );
        if max.is_some_and(|m| m < min) {
            return Err(xsd_inv(
                &elem.local,
                format!("maxOccurs < minOccurs ({min})"),
            ));
        }
        let kind = if elem.is_xsd("element") {
            let (decl, qname) = self.compile_elem_decl(unit, elem, false, depth + 1)?;
            let nid = self.doc.push_node(decl)?;
            ParticleKind::Elem { qname, node: nid }
        } else if elem.is_xsd("any") {
            ParticleKind::Wildcard(self.parse_wildcard(unit, elem))
        } else if elem.is_xsd("sequence") || elem.is_xsd("choice") || elem.is_xsd("all") {
            let mut items = Vec::new();
            for ch in &elem.children {
                if (elem.is_xsd("all") && ch.is_xsd("element"))
                    || (!elem.is_xsd("all") && is_particle_elem(ch))
                {
                    items.push(self.parse_particle(unit, ch, depth + 1)?);
                }
            }
            if elem.is_xsd("sequence") {
                ParticleKind::Sequence(items)
            } else if elem.is_xsd("choice") {
                ParticleKind::Choice(items)
            } else {
                ParticleKind::All(items)
            }
        } else if elem.is_xsd("group") {
            let rqn = elem
                .attr("ref")
                .ok_or_else(|| xsd_inv("xs:group", "local xs:group requires `ref`"))?;
            let (gns, gloc) = elem.resolve_qname(rqn)?;
            let gkey = (gns.clone(), gloc.clone());
            let Some(versions) = self.cat.global_groups.get(&gkey) else {
                return Err(SchemaError::UnresolvedRef {
                    uri: format!("{{{gns}}}{gloc}"),
                });
            };
            let ver = Self::pick_version(&self.active_groups, &gns, &gloc, versions.len())
                .ok_or_else(|| SchemaError::CyclicInclude {
                    uri: format!("{{{gns}}}{gloc}"),
                })?;
            let vkey = (gns, gloc.clone(), ver);
            let (gu, ge) = versions[ver].clone();
            let inner = ge
                .children
                .iter()
                .find(|c| c.is_xsd("sequence") || c.is_xsd("choice") || c.is_xsd("all"))
                .ok_or_else(|| xsd_inv(&gloc, "global xs:group missing model group"))?;
            self.active_groups.insert(vkey.clone());
            let res = self.parse_particle(&gu, inner, depth + 1);
            self.active_groups.remove(&vkey);
            let ip = res?;
            return Ok(Particle {
                min: min.saturating_mul(ip.min),
                max: match (max, ip.max) {
                    (Some(a), Some(b)) => Some(a.saturating_mul(b)),
                    (Some(0), _) | (_, Some(0)) => Some(0),
                    _ => None,
                },
                kind: ip.kind,
            });
        } else {
            ParticleKind::Sequence(Vec::new())
        };
        Ok(Particle { min, max, kind })
    }
    fn compile_counting_automaton(
        &self,
        root_p: &Particle,
        owner: &str,
    ) -> Result<CountingAutomaton, SchemaError> {
        if let ParticleKind::All(items) = &root_p.kind {
            let (mut seen, mut all_items) = (BTreeSet::new(), Vec::with_capacity(items.len()));
            for item in items {
                let ParticleKind::Elem { qname, node } = item.kind else {
                    continue;
                };
                if item.max.is_none_or(|m| m > 1) {
                    return Err(xsd_inv(owner, "XSD 1.0 xs:all requires maxOccurs <= 1"));
                }
                if !seen.insert(qname) {
                    return Err(SchemaError::UpaViolation {
                        element: String::from(owner),
                        detail: String::from("duplicate element QName inside xs:all"),
                    });
                }
                all_items.push((qname, node, item.min, item.max));
            }
            let num_positions =
                u16::try_from(all_items.len()).map_err(|_| SchemaError::LimitExceeded {
                    limit: "XSD xs:all items",
                })?;
            return Ok(CountingAutomaton {
                num_positions,
                is_all_group: true,
                nullable: root_p.min == 0 || all_items.iter().all(|i| i.2 == 0),
                all_items,
                ..CountingAutomaton::default()
            });
        }
        let mut b = GlushkovBuilder::default();
        let frag = b.build(root_p)?;
        let total_tr = frag
            .first
            .len()
            .checked_add(b.follow.len())
            .filter(|&n| n <= MAX_GLUSHKOV_TRANSITIONS)
            .ok_or(SchemaError::LimitExceeded {
                limit: "XSD content model transitions",
            })?;
        let mut transitions: Vec<GlushkovTransition> = Vec::new();
        transitions
            .try_reserve(total_tr)
            .map_err(|_| SchemaError::OutOfMemory)?;
        transitions.extend(frag.first.iter().map(|(pos, ops)| GlushkovTransition {
            from_pos: 0,
            to_pos: *pos,
            matcher: b.leaves[(*pos - 1) as usize].clone(),
            counter_ops: ops.clone(),
        }));
        transitions.extend(
            b.follow
                .into_iter()
                .map(|((fp, tp), ops)| GlushkovTransition {
                    from_pos: fp,
                    to_pos: tp,
                    matcher: b.leaves[(tp - 1) as usize].clone(),
                    counter_ops: ops,
                }),
        );
        let mut accept_ops = frag.last;
        accept_ops.sort_by_key(|&(p, _)| p);
        accept_ops.dedup();
        let mut accept_positions: Vec<u16> = accept_ops.iter().map(|&(p, _)| p).collect();
        accept_positions.dedup();
        let auto = CountingAutomaton {
            num_positions: b.leaves.len() as u16,
            num_counters: b.counters.len() as u8,
            is_all_group: false,
            nullable: frag.nullable,
            accept_positions,
            accept_ops,
            counters: b.counters,
            transitions,
            all_items: Vec::new(),
        };
        self.check_upa(&auto, owner)?;
        Ok(auto)
    }
    fn check_upa(&self, auto: &CountingAutomaton, owner: &str) -> Result<(), SchemaError> {
        let init = [0u8; MAX_COUNTERS];
        let (mut visited, mut queue) = (
            BTreeSet::from([(0u16, init)]),
            VecDeque::from([(0u16, init)]),
        );
        let mut by_from: Vec<Vec<usize>> = vec![Vec::new(); usize::from(auto.num_positions) + 1];
        for (ti, tr) in auto.transitions.iter().enumerate() {
            if let Some(slot) = by_from.get_mut(usize::from(tr.from_pos)) {
                slot.push(ti);
            }
        }
        while let Some((pos, classes)) = queue.pop_front() {
            let enabled: Vec<&GlushkovTransition> = by_from[usize::from(pos)]
                .iter()
                .map(|&ti| &auto.transitions[ti])
                .filter(|tr| transition_enabled(tr, &classes, &auto.counters))
                .collect();
            for i in 0..enabled.len() {
                for j in (i + 1)..enabled.len() {
                    if (enabled[i].to_pos != enabled[j].to_pos
                        || enabled[i].counter_ops != enabled[j].counter_ops)
                        && self.matchers_overlap(&enabled[i].matcher, &enabled[j].matcher)
                    {
                        return Err(SchemaError::UpaViolation {
                            element: String::from(owner),
                            detail: format!(
                                "ambiguous transition from position {pos} to {} and {}",
                                enabled[i].to_pos, enabled[j].to_pos
                            ),
                        });
                    }
                }
            }
            for tr in enabled {
                for nc in step_counter_classes(&classes, tr, &auto.counters) {
                    if visited.insert((tr.to_pos, nc)) {
                        if visited.len() > MAX_UPA_STATES {
                            return Err(SchemaError::LimitExceeded {
                                limit: "XSD UPA state limit",
                            });
                        }
                        queue.push_back((tr.to_pos, nc));
                    }
                }
            }
        }
        Ok(())
    }
    fn matchers_overlap(&self, a: &GlushkovMatch, b: &GlushkovMatch) -> bool {
        match (a, b) {
            (
                GlushkovMatch::Element { qname: qa, .. },
                GlushkovMatch::Element { qname: qb, .. },
            ) => qa == qb,
            (GlushkovMatch::Element { qname, .. }, GlushkovMatch::Wildcard(w))
            | (GlushkovMatch::Wildcard(w), GlushkovMatch::Element { qname, .. }) => w.ns.matches(
                self.doc
                    .qnames
                    .get(qname.0 as usize)
                    .map_or(self.empty_sym, |&(ns, _)| ns),
                self.empty_sym,
            ),
            (GlushkovMatch::Wildcard(wa), GlushkovMatch::Wildcard(wb)) => {
                wa.ns.overlaps(&wb.ns, self.empty_sym)
            }
        }
    }
}
const CC_INACTIVE: u8 = 0;
const CC_LOW: u8 = 1;
const CC_AT_MIN_M1: u8 = 2;
const CC_MID: u8 = 3;
const CC_AT_MAX_M1: u8 = 4;
const CC_AT_MAX: u8 = 5;
fn transition_enabled(
    tr: &GlushkovTransition,
    classes: &[u8; MAX_COUNTERS],
    bounds: &[CounterBound],
) -> bool {
    tr.counter_ops.iter().all(|&(cid, op)| {
        let (c, b) = (classes[usize::from(cid)], bounds[usize::from(cid)]);
        match op {
            CounterOp::Inc => c != CC_AT_MAX,
            CounterOp::CheckRange => b.min == 0 || !matches!(c, CC_LOW | CC_AT_MIN_M1),
            CounterOp::Reset | CounterOp::None => true,
        }
    })
}
fn step_counter_classes(
    cur: &[u8; MAX_COUNTERS],
    tr: &GlushkovTransition,
    bounds: &[CounterBound],
) -> Vec<[u8; MAX_COUNTERS]> {
    let mut states = vec![*cur];
    for &(cid, op) in &tr.counter_ops {
        let (idx, b) = (usize::from(cid), bounds[usize::from(cid)]);
        let mut next = Vec::with_capacity(states.len());
        for st in states {
            let mut push = |cls: u8| {
                let mut ns = st;
                ns[idx] = cls;
                next.push(ns);
            };
            match op {
                CounterOp::None => next.push(st),
                CounterOp::Reset => push(match (b.min, b.max) {
                    (_, Some(1)) => CC_AT_MAX,
                    (0 | 1, Some(2)) => CC_AT_MAX_M1,
                    (0 | 1, _) => CC_MID,
                    (2, _) => CC_AT_MIN_M1,
                    _ => CC_LOW,
                }),
                CounterOp::CheckRange => push(CC_INACTIVE),
                CounterOp::Inc => match st[idx] {
                    CC_LOW => {
                        push(CC_LOW);
                        push(CC_AT_MIN_M1);
                    }
                    CC_AT_MIN_M1 => push(if b.max == Some(b.min) {
                        CC_AT_MAX
                    } else if b.max == Some(b.min.saturating_add(1)) {
                        CC_AT_MAX_M1
                    } else {
                        CC_MID
                    }),
                    CC_MID => {
                        push(CC_MID);
                        if b.max.is_some() {
                            push(CC_AT_MAX_M1);
                        }
                    }
                    CC_AT_MAX_M1 => push(CC_AT_MAX),
                    _ => {}
                },
            }
        }
        states = next;
    }
    states
}
#[derive(Clone, Debug)]
struct Particle {
    min: u32,
    max: Option<u32>,
    kind: ParticleKind,
}
#[derive(Clone, Debug)]
enum ParticleKind {
    Elem { qname: QNameId, node: SchemaNodeId },
    Wildcard(XsdWildcard),
    Sequence(Vec<Particle>),
    Choice(Vec<Particle>),
    All(Vec<Particle>),
}
type CounterOps = Vec<(u8, CounterOp)>;
#[derive(Default)]
struct GlushkovFrag {
    nullable: bool,
    first: Vec<(u16, CounterOps)>,
    last: Vec<(u16, CounterOps)>,
}
#[derive(Default)]
struct GlushkovBuilder {
    leaves: Vec<GlushkovMatch>,
    counters: Vec<CounterBound>,
    follow: Vec<((u16, u16), CounterOps)>,
}

impl GlushkovBuilder {
    fn push_leaf(&mut self, m: GlushkovMatch) -> Result<GlushkovFrag, SchemaError> {
        let pos = u16::try_from(self.leaves.len() + 1).map_err(|_| SchemaError::LimitExceeded {
            limit: "XSD content model positions",
        })?;
        self.leaves.push(m);
        Ok(GlushkovFrag {
            nullable: false,
            first: vec![(pos, Vec::new())],
            last: vec![(pos, Vec::new())],
        })
    }
    fn add_follow(
        &mut self,
        from: &[(u16, CounterOps)],
        to: &[(u16, CounterOps)],
        mid: Option<(u8, CounterOp)>,
    ) -> Result<(), SchemaError> {
        let add = from
            .len()
            .checked_mul(to.len())
            .ok_or(SchemaError::LimitExceeded {
                limit: "XSD content model transitions",
            })?;
        if self.follow.len().saturating_add(add) > MAX_GLUSHKOV_TRANSITIONS {
            return Err(SchemaError::LimitExceeded {
                limit: "XSD content model transitions",
            });
        }
        self.follow
            .try_reserve(add)
            .map_err(|_| SchemaError::OutOfMemory)?;
        for &(lp, ref l_ops) in from {
            for &(fp, ref f_ops) in to {
                let mut ops =
                    Vec::with_capacity(l_ops.len() + usize::from(mid.is_some()) + f_ops.len());
                ops.extend_from_slice(l_ops);
                if let Some(m) = mid {
                    ops.push(m);
                }
                ops.extend_from_slice(f_ops);
                self.follow.push(((lp, fp), ops));
            }
        }
        Ok(())
    }
    fn build(&mut self, p: &Particle) -> Result<GlushkovFrag, SchemaError> {
        if p.max == Some(0) {
            return Ok(GlushkovFrag {
                nullable: true,
                ..GlushkovFrag::default()
            });
        }
        let mut base = match &p.kind {
            ParticleKind::Elem { qname, node } => self.push_leaf(GlushkovMatch::Element {
                qname: *qname,
                elem_node: *node,
            })?,
            ParticleKind::Wildcard(w) => self.push_leaf(GlushkovMatch::Wildcard(w.clone()))?,
            ParticleKind::Sequence(items) => {
                let mut acc = GlushkovFrag {
                    nullable: true,
                    ..GlushkovFrag::default()
                };
                for item in items {
                    let next = self.build(item)?;
                    self.add_follow(&acc.last, &next.first, None)?;
                    if acc.nullable {
                        acc.first.extend(next.first.clone());
                    }
                    if next.nullable {
                        acc.last.extend(next.last);
                    } else {
                        acc.last = next.last;
                    }
                    acc.nullable &= next.nullable;
                }
                acc
            }
            ParticleKind::Choice(items) => {
                let mut acc = GlushkovFrag::default();
                for item in items {
                    let sub = self.build(item)?;
                    acc.nullable |= sub.nullable;
                    acc.first.extend(sub.first);
                    acc.last.extend(sub.last);
                }
                acc
            }
            ParticleKind::All(_) => {
                return Err(xsd_inv(
                    "xs:all",
                    "XSD 1.0 forbids nested xs:all inside sequence/choice",
                ));
            }
        };
        if p.min > 1 || p.max.is_some_and(|m| m > 1) {
            if self.counters.len() >= MAX_COUNTERS {
                return Err(SchemaError::LimitExceeded {
                    limit: "XSD nested counters (>15)",
                });
            }
            let cid = self.counters.len() as u8;
            self.counters.push(CounterBound {
                min: p.min,
                max: p.max,
            });
            self.add_follow(&base.last, &base.first, Some((cid, CounterOp::Inc)))?;
            for (_, ops) in &mut base.first {
                ops.insert(0, (cid, CounterOp::Reset));
            }
            for (_, ops) in &mut base.last {
                ops.push((cid, CounterOp::CheckRange));
            }
        } else if p.max.is_none() {
            self.add_follow(&base.last, &base.first, None)?;
        }
        if p.min == 0 {
            base.nullable = true;
        }
        Ok(base)
    }
}
fn is_particle_elem(ch: &XElem) -> bool {
    ch.ns == XSD_NS
        && matches!(
            ch.local.as_str(),
            "element" | "any" | "sequence" | "choice" | "all" | "group"
        )
}
fn parse_min_occurs(v: Option<&str>) -> Result<u32, SchemaError> {
    v.map_or(Ok(1), |s| {
        s.trim()
            .parse::<u32>()
            .map_err(|_| xsd_inv("minOccurs", format!("invalid minOccurs `{s}`")))
    })
}
fn parse_max_occurs(v: Option<&str>) -> Result<Option<u32>, SchemaError> {
    match v {
        None => Ok(Some(1)),
        Some(s) if s.trim() == "unbounded" => Ok(None),
        Some(s) => s
            .trim()
            .parse::<u32>()
            .map(Some)
            .map_err(|_| xsd_inv("maxOccurs", format!("invalid maxOccurs `{s}`"))),
    }
}
fn parse_block_flags(v: Option<&str>) -> u8 {
    v.unwrap_or("")
        .split_whitespace()
        .fold(0u8, |acc, t| match t {
            "#all" => acc | 0b111,
            "extension" => acc | 1,
            "restriction" => acc | 2,
            "substitution" => acc | 4,
            _ => acc,
        })
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::schema::{Constraint, EmptyResolver, MapResolver};

    #[test]
    fn xsd10_builtins_facets_large_counter_and_group() {
        let xsd = br#"<?xml version="1.0" encoding="UTF-8"?>
        <xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"
                   targetNamespace="urn:orders" xmlns:tns="urn:orders"
                   elementFormDefault="qualified">
            <xs:simpleType name="SkuType">
                <xs:restriction base="xs:token">
                    <xs:pattern value="[A-Z]{2}-[0-9]{4}"/>
                    <xs:minLength value="7"/>
                    <xs:maxLength value="7"/>
                </xs:restriction>
            </xs:simpleType>
            <xs:simpleType name="TagList"><xs:list itemType="xs:token"/></xs:simpleType>
            <xs:simpleType name="IntOrStr"><xs:union memberTypes="xs:int xs:string"/></xs:simpleType>
            <xs:group name="TailGroup"><xs:sequence><xs:element name="note" type="tns:IntOrStr" minOccurs="0"/></xs:sequence></xs:group>
            <xs:element name="order">
                <xs:complexType>
                    <xs:sequence>
                        <xs:element name="sku" type="tns:SkuType" minOccurs="1000" maxOccurs="5000"/>
                        <xs:element name="qty" type="xs:positiveInteger"/>
                        <xs:group ref="tns:TailGroup"/>
                    </xs:sequence>
                    <xs:attribute name="id" type="xs:int" use="required"/>
                    <xs:attribute name="tags" type="tns:TagList"/>
                </xs:complexType>
            </xs:element>
        </xs:schema>"#;
        let doc = parse_xsd_schema(xsd, &SchemaLoadOptions::default(), &EmptyResolver).unwrap();
        assert_eq!(doc.dialect, SchemaDialect::Xsd10);
        let Constraint::XsdElement(root_el) = doc.constraint(doc.root) else {
            panic!("expected XsdElement");
        };
        assert_eq!(doc.qname(root_el.qname), Some(("urn:orders", "order")));
        let Constraint::XsdComplex(cx) = doc.constraint(root_el.default_type) else {
            panic!("expected XsdComplex");
        };
        assert_eq!(cx.content_kind, XsdContentModel::ElementOnly);
        assert_eq!(cx.attrs.len(), 2);
        let auto = &doc.automata[cx.content_target as usize];
        assert_eq!((auto.num_positions, auto.num_counters), (3, 1));
        assert_eq!(
            auto.counters[0],
            CounterBound {
                min: 1000,
                max: Some(5000)
            }
        );
    }

    #[test]
    fn xsd10_upa_violation_choice_wildcard_and_all() {
        let bad_choice = br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
            <xs:element name="root"><xs:complexType><xs:choice>
                <xs:sequence><xs:element name="a" type="xs:string"/><xs:element name="b" type="xs:string"/></xs:sequence>
                <xs:sequence><xs:element name="a" type="xs:string"/><xs:element name="c" type="xs:string"/></xs:sequence>
            </xs:choice></xs:complexType></xs:element></xs:schema>"#;
        assert!(matches!(
            parse_xsd_schema(bad_choice, &SchemaLoadOptions::default(), &EmptyResolver),
            Err(SchemaError::UpaViolation { .. })
        ));

        let bad_wild = br###"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
            <xs:element name="root"><xs:complexType><xs:sequence>
                <xs:any namespace="##any" minOccurs="0"/>
                <xs:element name="x" type="xs:int"/>
            </xs:sequence></xs:complexType></xs:element></xs:schema>"###;
        assert!(matches!(
            parse_xsd_schema(bad_wild, &SchemaLoadOptions::default(), &EmptyResolver),
            Err(SchemaError::UpaViolation { .. })
        ));

        let bad_all = br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
            <xs:element name="root"><xs:complexType><xs:all>
                <xs:element name="x" type="xs:int"/>
                <xs:element name="x" type="xs:string"/>
            </xs:all></xs:complexType></xs:element></xs:schema>"#;
        assert!(matches!(
            parse_xsd_schema(bad_all, &SchemaLoadOptions::default(), &EmptyResolver),
            Err(SchemaError::UpaViolation { .. })
        ));
    }

    #[test]
    fn xsd11_features_are_explicitly_rejected() {
        for (snippet, expected_feat) in [
            (
                r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:complexType><xs:assert test="@a &gt; 0"/></xs:complexType></xs:element></xs:schema>"#,
                "xs:assert",
            ),
            (
                r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:alternative test="@k='1'" type="xs:int"/></xs:element></xs:schema>"#,
                "xs:alternative",
            ),
            (
                r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:override schemaLocation="a.xsd"/></xs:schema>"#,
                "xs:override",
            ),
            (
                r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:complexType><xs:openContent mode="interleave"><xs:any/></xs:openContent></xs:complexType></xs:element></xs:schema>"#,
                "xs:openContent",
            ),
        ] {
            let err = parse_xsd_schema(
                snippet.as_bytes(),
                &SchemaLoadOptions::default(),
                &EmptyResolver,
            )
            .unwrap_err();
            assert!(
                matches!(err, SchemaError::UnsupportedDialectFeature { dialect: SchemaDialect::Xsd10, feature, .. } if feature == expected_feat)
            );
        }
    }

    #[test]
    fn xsd10_import_and_redefine_via_resolver() {
        let mut resolver = MapResolver::new();
        resolver.insert(
            "https://example.com/types.xsd",
            br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema" targetNamespace="urn:common">
                <xs:simpleType name="Code"><xs:restriction base="xs:string"><xs:minLength value="3"/></xs:restriction></xs:simpleType>
            </xs:schema>"#.to_vec(),
        );
        let main_xsd = br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema" targetNamespace="urn:app" xmlns:c="urn:common">
            <xs:import namespace="urn:common" schemaLocation="types.xsd"/>
            <xs:element name="item" type="c:Code"/>
        </xs:schema>"#;
        let opts = SchemaLoadOptions {
            base_uri: Some(String::from("https://example.com/main.xsd")),
            ..SchemaLoadOptions::default()
        };
        let doc = parse_xsd_schema(main_xsd, &opts, &resolver).unwrap();
        let Constraint::XsdElement(el) = doc.constraint(doc.root) else {
            panic!("expected XsdElement");
        };
        assert!(matches!(
            doc.constraint(el.default_type),
            Constraint::XsdSimple(_)
        ));
    }

    #[test]
    fn xsd10_cyclic_attr_group_group_dag_and_transition_cap_p0_1_p0_3_p0_6() {
        // P0-1: cyclic xs:attributeGroup
        let cyc_ag = br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
            <xs:attributeGroup name="A"><xs:attributeGroup ref="A"/></xs:attributeGroup>
            <xs:element name="r"><xs:complexType><xs:attributeGroup ref="A"/></xs:complexType></xs:element>
        </xs:schema>"#;
        assert!(matches!(
            parse_xsd_schema(cyc_ag, &SchemaLoadOptions::default(), &EmptyResolver),
            Err(SchemaError::CyclicInclude { .. })
        ));

        // P0-3: cyclic xs:group with 2 self-refs
        let cyc_g = br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
            <xs:group name="G"><xs:sequence><xs:group ref="G"/><xs:group ref="G"/></xs:sequence></xs:group>
            <xs:element name="r"><xs:complexType><xs:group ref="G"/></xs:complexType></xs:element>
        </xs:schema>"#;
        assert!(matches!(
            parse_xsd_schema(cyc_g, &SchemaLoadOptions::default(), &EmptyResolver),
            Err(SchemaError::CyclicInclude { .. })
        ));

        // P0-3: acyclic 25-level DAG billion-laughs hits max_nodes cleanly
        let mut dag = String::from(r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">"#);
        for i in 0..25 {
            dag.push_str(&format!(
                r#"<xs:group name="G{i}"><xs:sequence><xs:group ref="G{n}"/><xs:group ref="G{n}"/></xs:sequence></xs:group>"#,
                n = i + 1
            ));
        }
        dag.push_str(
            r#"<xs:group name="G25"><xs:sequence><xs:element name="x" type="xs:int"/></xs:sequence></xs:group>
            <xs:element name="r"><xs:complexType><xs:group ref="G0"/></xs:complexType></xs:element></xs:schema>"#,
        );
        let opts = SchemaLoadOptions {
            max_nodes: 2_000,
            ..SchemaLoadOptions::default()
        };
        assert!(matches!(
            parse_xsd_schema(dag.as_bytes(), &opts, &EmptyResolver),
            Err(SchemaError::LimitExceeded { .. })
        ));

        // P0-6: quadratic Glushkov transitions capped cleanly
        let mut wide = String::from(
            r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:complexType><xs:sequence>"#,
        );
        for i in 0..400 {
            wide.push_str(&format!(
                r#"<xs:element name="e{i}" type="xs:int" minOccurs="0"/>"#
            ));
        }
        wide.push_str("</xs:sequence></xs:complexType></xs:element></xs:schema>");
        assert!(matches!(
            parse_xsd_schema(
                wide.as_bytes(),
                &SchemaLoadOptions::default(),
                &EmptyResolver
            ),
            Err(SchemaError::LimitExceeded { .. })
        ));
    }

    #[test]
    fn xsd10_upa_same_to_pos_counter_ambiguity_and_accept_ops_p0_7_p0_8() {
        // P0-7: same to_pos with different counter_ops is a UPA violation
        let amb = br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
            <xs:element name="r"><xs:complexType>
                <xs:sequence maxOccurs="3">
                    <xs:element name="a" type="xs:string" minOccurs="0" maxOccurs="2"/>
                </xs:sequence>
            </xs:complexType></xs:element>
        </xs:schema>"#;
        assert!(matches!(
            parse_xsd_schema(amb, &SchemaLoadOptions::default(), &EmptyResolver),
            Err(SchemaError::UpaViolation { .. })
        ));

        // P0-8: accept_ops preserves CheckRange on end-of-sequence minOccurs="2"
        let seq = br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
            <xs:element name="r"><xs:complexType><xs:sequence>
                <xs:element name="a" type="xs:string"/>
                <xs:element name="b" type="xs:string" minOccurs="2" maxOccurs="4"/>
            </xs:sequence></xs:complexType></xs:element>
        </xs:schema>"#;
        let doc = parse_xsd_schema(seq, &SchemaLoadOptions::default(), &EmptyResolver).unwrap();
        let Constraint::XsdElement(el) = doc.constraint(doc.root) else {
            panic!("expected XsdElement");
        };
        let Constraint::XsdComplex(cx) = doc.constraint(el.default_type) else {
            panic!("expected XsdComplex");
        };
        let auto = &doc.automata[cx.content_target as usize];
        assert_eq!(auto.accept_positions, vec![2]);
        assert_eq!(auto.accept_ops, vec![(2, vec![(0, CounterOp::CheckRange)])]);
    }

    #[test]
    fn xsd10_complex_extension_preserves_base_particles_p1_18() {
        let xsd = br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"
            targetNamespace="urn:ext" xmlns:tns="urn:ext" elementFormDefault="qualified">
            <xs:complexType name="Base">
                <xs:sequence><xs:element name="a" type="xs:string"/></xs:sequence>
            </xs:complexType>
            <xs:complexType name="AttrOnlyExt">
                <xs:complexContent><xs:extension base="tns:Base">
                    <xs:attribute name="id" type="xs:int"/>
                </xs:extension></xs:complexContent>
            </xs:complexType>
            <xs:complexType name="SeqExt">
                <xs:complexContent><xs:extension base="tns:Base">
                    <xs:sequence><xs:element name="b" type="xs:int"/></xs:sequence>
                </xs:extension></xs:complexContent>
            </xs:complexType>
            <xs:element name="r1" type="tns:AttrOnlyExt"/>
            <xs:element name="r2" type="tns:SeqExt"/>
        </xs:schema>"#;
        let doc = parse_xsd_schema(xsd, &SchemaLoadOptions::default(), &EmptyResolver).unwrap();
        let Constraint::AnyOf(roots) = doc.constraint(doc.root) else {
            panic!("expected AnyOf");
        };
        let Constraint::XsdElement(e1) = doc.constraint(roots[0]) else {
            panic!("expected XsdElement");
        };
        let Constraint::XsdComplex(c1) = doc.constraint(e1.default_type) else {
            panic!("expected XsdComplex");
        };
        assert_eq!(c1.content_kind, XsdContentModel::ElementOnly);
        assert_eq!(doc.automata[c1.content_target as usize].num_positions, 1);

        let Constraint::XsdElement(e2) = doc.constraint(roots[1]) else {
            panic!("expected XsdElement");
        };
        let Constraint::XsdComplex(c2) = doc.constraint(e2.default_type) else {
            panic!("expected XsdComplex");
        };
        assert_eq!(c2.content_kind, XsdContentModel::ElementOnly);
        assert_eq!(doc.automata[c2.content_target as usize].num_positions, 2);
    }

    #[test]
    fn xsd10_qname_redefine_simple_list_binary_cycles_and_unresolved_refs_p1_19() {
        // Undeclared prefix rejected
        let bad_pfx =
            br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema" targetNamespace="urn:a">
            <xs:element name="x" type="bogus:Foo"/>
        </xs:schema>"#;
        assert!(parse_xsd_schema(bad_pfx, &SchemaLoadOptions::default(), &EmptyResolver).is_err());

        // Self-deriving xs:redefine works cleanly
        let mut res = MapResolver::new();
        res.insert(
            "https://example.com/base.xsd",
            br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema" targetNamespace="urn:r">
                <xs:simpleType name="Code"><xs:restriction base="xs:string"><xs:minLength value="3"/></xs:restriction></xs:simpleType>
            </xs:schema>"#
                .to_vec(),
        );
        let redef = br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"
            targetNamespace="urn:r" xmlns:tns="urn:r">
            <xs:redefine schemaLocation="https://example.com/base.xsd">
                <xs:simpleType name="Code">
                    <xs:restriction base="tns:Code"><xs:maxLength value="10"/></xs:restriction>
                </xs:simpleType>
            </xs:redefine>
            <xs:element name="c" type="tns:Code"/>
        </xs:schema>"#;
        let rdoc = parse_xsd_schema(redef, &SchemaLoadOptions::default(), &res).unwrap();
        let Constraint::XsdElement(cel) = rdoc.constraint(rdoc.root) else {
            panic!("expected XsdElement");
        };
        let Constraint::XsdSimple(cs) = rdoc.constraint(cel.default_type) else {
            panic!("expected XsdSimple");
        };
        assert!(cs.base.is_some());
        assert_ne!(cs.base, Some(cel.default_type));

        // Cyclic global simpleType derivation rejected
        let cyc_st = br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"
            targetNamespace="urn:c" xmlns:tns="urn:c">
            <xs:simpleType name="A"><xs:restriction base="tns:B"/></xs:simpleType>
            <xs:simpleType name="B"><xs:restriction base="tns:A"/></xs:simpleType>
            <xs:element name="x" type="tns:A"/>
        </xs:schema>"#;
        assert!(parse_xsd_schema(cyc_st, &SchemaLoadOptions::default(), &EmptyResolver).is_err());

        // Valid recursive element complexType still succeeds
        let rec_cx = br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"
            targetNamespace="urn:rec" xmlns:tns="urn:rec">
            <xs:complexType name="Node">
                <xs:sequence><xs:element name="child" type="tns:Node" minOccurs="0"/></xs:sequence>
            </xs:complexType>
            <xs:element name="root" type="tns:Node"/>
        </xs:schema>"#;
        assert!(parse_xsd_schema(rec_cx, &SchemaLoadOptions::default(), &EmptyResolver).is_ok());

        // NMTOKENS minLength=1, list restriction preserves variety/ArraySpec, hexBinary uses BinSpec
        let facets_xsd = br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"
            targetNamespace="urn:f" xmlns:tns="urn:f">
            <xs:simpleType name="L"><xs:list itemType="xs:int"/></xs:simpleType>
            <xs:simpleType name="LR">
                <xs:restriction base="tns:L"><xs:minLength value="2"/><xs:maxLength value="5"/></xs:restriction>
            </xs:simpleType>
            <xs:simpleType name="Hex16">
                <xs:restriction base="xs:hexBinary"><xs:length value="16"/></xs:restriction>
            </xs:simpleType>
            <xs:element name="a" type="xs:NMTOKENS"/>
            <xs:element name="b" type="tns:LR"/>
            <xs:element name="c" type="tns:Hex16"/>
        </xs:schema>"#;
        let fdoc =
            parse_xsd_schema(facets_xsd, &SchemaLoadOptions::default(), &EmptyResolver).unwrap();
        let Constraint::AnyOf(els) = fdoc.constraint(fdoc.root) else {
            panic!("expected AnyOf");
        };
        let simple_of = |nid| {
            let Constraint::XsdElement(e) = fdoc.constraint(nid) else {
                panic!();
            };
            let Constraint::XsdSimple(s) = fdoc.constraint(e.default_type) else {
                panic!();
            };
            s
        };
        let nm = simple_of(els[0]);
        assert_eq!(nm.variety, XsdSimpleVariety::List);
        let Constraint::Array(nm_arr) = fdoc.constraint(nm.facets.unwrap()) else {
            panic!("expected Array facet on NMTOKENS");
        };
        assert_eq!(nm_arr.min_items, 1);

        let lr = simple_of(els[1]);
        assert_eq!(lr.variety, XsdSimpleVariety::List);
        assert!(lr.item_type.is_some());
        let Constraint::Array(lr_arr) = fdoc.constraint(lr.facets.unwrap()) else {
            panic!("expected Array facet on list restriction");
        };
        assert_eq!((lr_arr.min_items, lr_arr.max_items), (2, Some(5)));

        let hx = simple_of(els[2]);
        let Constraint::Binary(bs) = fdoc.constraint(hx.facets.unwrap()) else {
            panic!("expected Binary facet on hexBinary restriction");
        };
        assert_eq!(
            (bs.min_bytes, bs.max_bytes, bs.encoding),
            (16, Some(16), BinaryEncoding::Hex)
        );

        // Unresolved attributeGroup ref and attribute ref return UnresolvedRef
        let bad_ag = br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
            <xs:element name="r"><xs:complexType><xs:attributeGroup ref="Missing"/></xs:complexType></xs:element>
        </xs:schema>"#;
        assert!(matches!(
            parse_xsd_schema(bad_ag, &SchemaLoadOptions::default(), &EmptyResolver),
            Err(SchemaError::UnresolvedRef { .. })
        ));
        let bad_attr = br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
            <xs:element name="r"><xs:complexType><xs:attribute ref="Missing"/></xs:complexType></xs:element>
        </xs:schema>"#;
        assert!(matches!(
            parse_xsd_schema(bad_attr, &SchemaLoadOptions::default(), &EmptyResolver),
            Err(SchemaError::UnresolvedRef { .. })
        ));
    }
}
