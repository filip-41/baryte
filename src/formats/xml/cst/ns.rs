//! W3C Namespaces in XML 1.0 validator, effective scope resolver, and mandatory namespace fixup
//! pass for subtree moves.

#![forbid(unsafe_code)]

use alloc::{
    collections::{BTreeMap, BTreeSet},
    vec,
    vec::Vec,
};

use super::layout::XmlElement;
use super::{
    MAX_XML_DEPTH, attr_name_bytes, attr_raw_value_bytes, decode_xml_attr, element_attrs,
    element_tag_name, is_valid_ncname, is_valid_qname,
};
use crate::model::cst::layout::EditError as EE;
use crate::model::cst::tree::{CstTree, NodeId};
use crate::model::cst::{CstLimitError, SyntaxKind as SK};
use crate::model::facts::{NamespaceTable, XML_NAMESPACE_URI};

pub(crate) const XML_URI: &[u8] = XML_NAMESPACE_URI;
pub(crate) const XMLNS_URI: &[u8] = b"http://www.w3.org/2000/xmlns/";

/// Interns an optional namespace URI into `facts`, returning its compact `node_ns` u8 id.
#[inline]
pub(crate) fn intern_ns_uri(facts: &mut crate::model::facts::TreeFacts, uri: Option<&[u8]>) -> u8 {
    uri.map_or(crate::model::node_ns::NONE, |u| {
        facts.namespaces_mut().intern_uri(u).compact_u8()
    })
}

/// Finalizes XML namespace scopes and finishes a [`TapeSink`] + optional [`TreeFacts`].
pub(crate) fn finalize_xml_tape<'a>(
    mut sink: crate::model::TapeSink<'a>,
    regs: <crate::model::TapeSink<'a> as crate::model::DemandSink>::Regs,
    mut facts: crate::model::facts::TreeFacts,
    mut pending_scopes: Vec<(u32, u32, Vec<crate::model::facts::NsBinding>)>,
    end_off: u64,
) -> Result<
    (
        crate::model::TreeTape<'a>,
        Option<crate::model::facts::TreeFacts>,
    ),
    EE,
> {
    use crate::model::DemandSink as _;
    sink.finish_regs(regs);
    if !pending_scopes.is_empty() {
        pending_scopes.sort_by_key(|(node, _, _)| *node);
        for (node, end, bindings) in pending_scopes {
            facts.push_namespace_scope(
                node,
                end,
                crate::model::facts::NsScope::NO_PARENT,
                &bindings,
            );
        }
        facts.namespaces_mut().recompute_parents();
    }
    if let Some(scopes) = facts.share_ns_scopes() {
        sink.set_ns_scopes(scopes);
    }
    let tape = sink
        .finish(end_off)
        .map_err(|_| EE::Limit(CstLimitError::NodeLimitExceeded))?;
    facts.finalize();
    Ok((tape, (!facts.is_empty()).then_some(facts)))
}

const ATTR_LINEAR_THRESHOLD: usize = 16;

#[derive(Debug, Clone, Default)]
struct NsFrame {
    depth: usize,
    default_ns: Option<Option<Vec<u8>>>,
    bindings: Vec<(Vec<u8>, Vec<u8>)>,
    bindings_map: Option<BTreeMap<Vec<u8>, Vec<u8>>>,
}

impl NsFrame {
    fn insert_binding(&mut self, prefix: Vec<u8>, uri: Vec<u8>) {
        if let Some(map) = self.bindings_map.as_mut() {
            map.insert(prefix, uri);
        } else if self.bindings.len() >= ATTR_LINEAR_THRESHOLD {
            let mut map = BTreeMap::new();
            for (p, u) in self.bindings.drain(..) {
                map.insert(p, u);
            }
            map.insert(prefix, uri);
            self.bindings_map = Some(map);
        } else {
            self.bindings.push((prefix, uri));
        }
    }
}

/// Lexical XML 1.0 namespace scope stack; elements without `xmlns` declarations push nothing.
#[derive(Debug, Clone, Default)]
pub(crate) struct NsScopeStack {
    cur_depth: usize,
    frames: Vec<NsFrame>,
}

impl NsScopeStack {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            cur_depth: 0,
            frames: Vec::new(),
        }
    }
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }
    #[inline]
    pub(crate) fn enter_plain(&mut self) {
        self.cur_depth += 1;
    }

    pub(crate) fn from_effective(scope: &EffectiveNsScope) -> Self {
        if scope.default_ns.is_none() && scope.prefixes.is_empty() {
            return Self::new();
        }
        let (bindings, bindings_map) = if scope.prefixes.len() > ATTR_LINEAR_THRESHOLD {
            (Vec::new(), Some(scope.prefixes.clone()))
        } else {
            (
                scope
                    .prefixes
                    .iter()
                    .map(|(p, u)| (p.clone(), u.clone()))
                    .collect(),
                None,
            )
        };
        Self {
            cur_depth: 0,
            frames: vec![NsFrame {
                depth: 0,
                default_ns: scope.default_ns.clone().map(Some),
                bindings,
                bindings_map,
            }],
        }
    }

    #[inline]
    pub(crate) fn resolve_prefix(&self, prefix: &[u8]) -> Option<&[u8]> {
        if prefix == b"xml" {
            return Some(XML_URI);
        }
        for f in self.frames.iter().rev() {
            if let Some(map) = &f.bindings_map {
                if let Some(u) = map.get(prefix) {
                    return Some(u.as_slice());
                }
            } else if let Some((_, u)) = f
                .bindings
                .iter()
                .rev()
                .find(|(p, _)| p.as_slice() == prefix)
            {
                return Some(u.as_slice());
            }
        }
        None
    }

    #[inline]
    pub(crate) fn resolve_default(&self) -> Option<&[u8]> {
        self.frames
            .iter()
            .rev()
            .find_map(|f| f.default_ns.as_ref())
            .and_then(|opt| opt.as_deref())
    }

    pub(crate) fn push_and_validate_tag(
        &mut self,
        tag: &[u8],
        attrs: &[(&[u8], &[u8])],
    ) -> Result<(), EE> {
        self.push_and_validate_tag_inner(tag, attrs, true)
    }

    #[inline]
    pub(crate) fn push_and_validate_tag_parsed(
        &mut self,
        tag: &[u8],
        attrs: &[(&[u8], &[u8])],
    ) -> Result<(), EE> {
        self.push_and_validate_tag_inner(tag, attrs, false)
    }

    fn push_and_validate_tag_inner(
        &mut self,
        tag_name: &[u8],
        attrs: &[(&[u8], &[u8])],
        validate_qnames: bool,
    ) -> Result<(), EE> {
        self.cur_depth += 1;
        if attrs.is_empty() {
            return self
                .validate_tag_name_only(tag_name, validate_qnames)
                .inspect_err(|_| {
                    self.cur_depth -= 1;
                });
        }
        let (mut frame, mut non_xmlns) = (None::<NsFrame>, 0usize);
        let mut seen_raw = (attrs.len() > ATTR_LINEAR_THRESHOLD).then(BTreeSet::new);
        for (i, &(name, val)) in attrs.iter().enumerate() {
            let dup = if let Some(seen) = seen_raw.as_mut() {
                !seen.insert(name)
            } else {
                attrs[..i].iter().any(|&(prev, _)| prev == name)
            };
            if dup {
                self.cur_depth -= 1;
                return Err(EE::SyntaxError);
            }
            if name.starts_with(b"xmlns") {
                if let Some(decl_prefix) = NamespaceTable::xmlns_prefix(name) {
                    if let Err(e) = validate_ns_decl_bytes(decl_prefix, val) {
                        self.cur_depth -= 1;
                        return Err(e);
                    }
                    let f = frame.get_or_insert_with(|| NsFrame {
                        depth: self.cur_depth,
                        default_ns: None,
                        bindings: Vec::new(),
                        bindings_map: None,
                    });
                    if decl_prefix.is_empty() {
                        f.default_ns = Some((!val.is_empty()).then(|| val.to_vec()));
                    } else if decl_prefix != b"xml" {
                        f.insert_binding(decl_prefix.to_vec(), val.to_vec());
                    }
                    continue;
                } else if name.starts_with(b"xmlns:") {
                    self.cur_depth -= 1;
                    return Err(EE::SyntaxError);
                }
            }
            non_xmlns += 1;
        }
        let pushed = frame.is_some();
        if let Some(f) = frame {
            self.frames.push(f);
        }
        self.validate_tag_names(tag_name, attrs, non_xmlns, validate_qnames)
            .inspect_err(|_| {
                if pushed {
                    self.frames.pop();
                }
                self.cur_depth -= 1;
            })
    }

    #[inline]
    fn validate_tag_name_only(&self, tag_name: &[u8], validate_qnames: bool) -> Result<(), EE> {
        if validate_qnames && !core::str::from_utf8(tag_name).is_ok_and(is_valid_qname) {
            return Err(EE::SyntaxError);
        }
        if tag_name.contains(&b':') {
            let (e_pfx, _) = NamespaceTable::split_qname(tag_name);
            if !e_pfx.is_empty() && (e_pfx == b"xmlns" || self.resolve_prefix(e_pfx).is_none()) {
                return Err(EE::SyntaxError);
            }
        }
        Ok(())
    }

    fn validate_tag_names(
        &self,
        tag_name: &[u8],
        attrs: &[(&[u8], &[u8])],
        non_xmlns: usize,
        validate_qnames: bool,
    ) -> Result<(), EE> {
        self.validate_tag_name_only(tag_name, validate_qnames)?;
        if non_xmlns == 0 {
            return Ok(());
        }
        if non_xmlns == 1 {
            for &(name, _) in attrs {
                if !(name.starts_with(b"xmlns") && NamespaceTable::xmlns_prefix(name).is_some()) {
                    return self.validate_tag_name_only(name, validate_qnames);
                }
            }
            return Ok(());
        }
        let (mut seen_stack, mut seen_len, mut seen_set) = (
            [(None::<&[u8]>, b"".as_slice()); ATTR_LINEAR_THRESHOLD],
            0usize,
            (non_xmlns > ATTR_LINEAR_THRESHOLD).then(BTreeSet::new),
        );
        for &(name, _) in attrs {
            if name.starts_with(b"xmlns") && NamespaceTable::xmlns_prefix(name).is_some() {
                continue;
            }
            if validate_qnames && !core::str::from_utf8(name).is_ok_and(is_valid_qname) {
                return Err(EE::SyntaxError);
            }
            let pair = if name.contains(&b':') {
                let (pfx, local) = NamespaceTable::split_qname(name);
                if pfx == b"xmlns" {
                    return Err(EE::SyntaxError);
                }
                (
                    Some(self.resolve_prefix(pfx).ok_or(EE::SyntaxError)?),
                    local,
                )
            } else {
                (None, name)
            };
            if let Some(seen) = seen_set.as_mut() {
                if !seen.insert(pair) {
                    return Err(EE::SyntaxError);
                }
            } else {
                if seen_stack[..seen_len].contains(&pair) {
                    return Err(EE::SyntaxError);
                }
                seen_stack[seen_len] = pair;
                seen_len += 1;
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn pop(&mut self) {
        if self
            .frames
            .last()
            .is_some_and(|f| f.depth == self.cur_depth)
        {
            self.frames.pop();
        }
        self.cur_depth = self.cur_depth.saturating_sub(1);
    }
}

pub(crate) fn validate_ns_decl_bytes(prefix: &[u8], uri: &[u8]) -> Result<(), EE> {
    if !core::str::from_utf8(uri)
        .map_err(|_| EE::SyntaxError)?
        .chars()
        .all(super::is_xml_char)
    {
        return Err(EE::UnspellableValue);
    }
    let reserved = uri == XML_URI || uri == XMLNS_URI;
    if prefix.is_empty() {
        return (!reserved).then_some(()).ok_or(EE::SyntaxError);
    }
    if !core::str::from_utf8(prefix).is_ok_and(is_valid_ncname) || prefix == b"xmlns" {
        return Err(EE::SyntaxError);
    }
    let ok = if prefix == b"xml" {
        uri == XML_URI
    } else {
        !reserved && !uri.is_empty()
    };
    ok.then_some(()).ok_or(EE::SyntaxError)
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct EffectiveNsScope {
    pub default_ns: Option<Vec<u8>>,
    pub prefixes: BTreeMap<Vec<u8>, Vec<u8>>,
}

impl EffectiveNsScope {
    pub(crate) fn resolve_prefix(&self, prefix: &[u8]) -> Option<&[u8]> {
        if prefix == b"xml" {
            Some(XML_URI)
        } else {
            self.prefixes.get(prefix).map(Vec::as_slice)
        }
    }

    fn apply_element_decls(&mut self, tree: &CstTree, elem: NodeId) -> Result<(), EE> {
        for attr in element_attrs(tree, elem) {
            let Some(pfx) = attr_name_bytes(tree, attr).and_then(NamespaceTable::xmlns_prefix)
            else {
                continue;
            };
            let dec = decode_xml_attr(attr_raw_value_bytes(tree, attr).ok_or(EE::InvalidTarget)?)?
                .into_owned();
            if pfx.is_empty() {
                self.default_ns = (!dec.is_empty()).then_some(dec);
            } else if pfx != b"xml" {
                self.prefixes.insert(pfx.to_vec(), dec);
            }
        }
        Ok(())
    }
}

pub(crate) fn effective_scope_at(
    tree: &CstTree,
    elem: NodeId,
    include_self: bool,
) -> Result<EffectiveNsScope, EE> {
    let (mut chain, mut cur) = (
        Vec::new(),
        if include_self {
            elem
        } else {
            tree.parent_of(elem)
        },
    );
    while !cur.is_none() {
        if tree.is_kind(cur, SK::XML_ELEMENT) {
            chain.push(cur);
        }
        cur = tree.parent_of(cur);
    }
    let mut scope = EffectiveNsScope::default();
    for &anc in chain.iter().rev() {
        scope.apply_element_decls(tree, anc)?;
    }
    Ok(scope)
}

pub(crate) fn expand_element_with_parent_scope(
    tree: &CstTree,
    elem: NodeId,
    parent_scope: &EffectiveNsScope,
) -> Result<(Option<Vec<u8>>, Vec<u8>), EE> {
    let (pfx, local) =
        NamespaceTable::split_qname(element_tag_name(tree, elem).ok_or(EE::InvalidTarget)?);
    for attr in element_attrs(tree, elem) {
        if attr_name_bytes(tree, attr).and_then(NamespaceTable::xmlns_prefix) == Some(pfx) {
            let dec = decode_xml_attr(attr_raw_value_bytes(tree, attr).ok_or(EE::InvalidTarget)?)?
                .into_owned();
            let uri = if pfx.is_empty() {
                (!dec.is_empty()).then_some(dec)
            } else {
                Some(dec)
            };
            return Ok((uri, local.to_vec()));
        }
    }
    let uri = if pfx.is_empty() {
        parent_scope.default_ns.clone()
    } else {
        parent_scope.resolve_prefix(pfx).map(<[u8]>::to_vec)
    };
    Ok((uri, local.to_vec()))
}

pub(crate) fn expand_element_in_tree(
    tree: &CstTree,
    elem: NodeId,
) -> Result<(Option<Vec<u8>>, Vec<u8>), EE> {
    expand_element_with_parent_scope(tree, elem, &effective_scope_at(tree, elem, false)?)
}

pub(crate) type OwnedAttrList = Vec<(Vec<u8>, Vec<u8>)>;

pub(crate) fn extract_element_attrs(tree: &CstTree, elem: NodeId) -> Result<OwnedAttrList, EE> {
    element_attrs(tree, elem)
        .into_iter()
        .map(|attr| {
            let an = attr_name_bytes(tree, attr)
                .ok_or(EE::InvalidTarget)?
                .to_vec();
            let av = decode_xml_attr(attr_raw_value_bytes(tree, attr).ok_or(EE::InvalidTarget)?)?
                .into_owned();
            Ok((an, av))
        })
        .collect()
}

pub(crate) fn validate_tag_with_attrs(
    ancestor_scope: &EffectiveNsScope,
    tag_name: &[u8],
    attrs: &[(Vec<u8>, Vec<u8>)],
) -> Result<(), EE> {
    let refs: Vec<(&[u8], &[u8])> = attrs
        .iter()
        .map(|(n, v)| (n.as_slice(), v.as_slice()))
        .collect();
    NsScopeStack::from_effective(ancestor_scope).push_and_validate_tag(tag_name, &refs)
}

pub(crate) fn validate_subtree_namespaces(
    tree: &CstTree,
    root: NodeId,
    ancestor_scope: &EffectiveNsScope,
    base_depth: usize,
) -> Result<(), EE> {
    validate_subtree_namespaces_override(tree, root, ancestor_scope, base_depth, None)
}

pub(crate) fn validate_subtree_namespaces_override(
    tree: &CstTree,
    root: NodeId,
    ancestor_scope: &EffectiveNsScope,
    base_depth: usize,
    root_override: Option<(&[u8], Option<&[u8]>)>,
) -> Result<(), EE> {
    let (mut ns, mut stack) = (
        NsScopeStack::from_effective(ancestor_scope),
        vec![Some((root, base_depth))],
    );
    while let Some(item) = stack.pop() {
        let Some((elem, depth)) = item else {
            ns.pop();
            continue;
        };
        if depth > MAX_XML_DEPTH {
            return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
        }
        let tag_name = element_tag_name(tree, elem).ok_or(EE::InvalidTarget)?;
        let mut attrs = extract_element_attrs(tree, elem)?;
        if elem == root
            && let Some((ov_name, ov_val)) = root_override
        {
            if let Some(pos) = attrs.iter().position(|(n, _)| n.as_slice() == ov_name) {
                match ov_val {
                    Some(v) => attrs[pos].1 = v.to_vec(),
                    None => {
                        attrs.remove(pos);
                    }
                }
            } else if let Some(v) = ov_val {
                attrs.push((ov_name.to_vec(), v.to_vec()));
            }
        }
        let refs: Vec<(&[u8], &[u8])> = attrs
            .iter()
            .map(|(n, v)| (n.as_slice(), v.as_slice()))
            .collect();
        ns.push_and_validate_tag(tag_name, &refs)?;
        stack.push(None);
        let mark = stack.len();
        stack.extend(XmlElement::child_elements(tree, elem).map(|(_, c)| Some((c, depth + 1))));
        stack[mark..].reverse();
    }
    Ok(())
}

#[derive(Debug, Clone, Default)]
pub(crate) struct SubtreeNsNeeds {
    pub required_prefixes: BTreeMap<Vec<u8>, Vec<u8>>,
    pub inherited_default: Option<Option<Vec<u8>>>,
}

pub(crate) fn snapshot_subtree_ns_needs(
    tree: &CstTree,
    elem: NodeId,
) -> Result<SubtreeNsNeeds, EE> {
    let src_anc = effective_scope_at(tree, elem, false)?;
    let (mut needs, mut local_prefixes, mut local_def_depth) = (
        SubtreeNsNeeds::default(),
        BTreeMap::<Vec<u8>, usize>::new(),
        0usize,
    );
    type WalkItem = Result<NodeId, (Vec<Vec<u8>>, bool)>;
    let mut stack: Vec<WalkItem> = vec![Ok(elem)];

    while let Some(act) = stack.pop() {
        let cur = match act {
            Err((declared, had_def)) => {
                for p in declared {
                    if let Some(cnt) = local_prefixes.get_mut(&p) {
                        if *cnt <= 1 {
                            local_prefixes.remove(&p);
                        } else {
                            *cnt -= 1;
                        }
                    }
                }
                local_def_depth -= usize::from(had_def);
                continue;
            }
            Ok(id) => id,
        };
        let (mut declared, mut declared_def) = (Vec::new(), false);
        let attrs = element_attrs(tree, cur);
        for &attr in &attrs {
            if let Some(dp) = attr_name_bytes(tree, attr).and_then(NamespaceTable::xmlns_prefix) {
                if dp.is_empty() {
                    declared_def = true;
                } else if dp != b"xml" {
                    let owned = dp.to_vec();
                    *local_prefixes.entry(owned.clone()).or_insert(0) += 1;
                    declared.push(owned);
                }
            }
        }
        local_def_depth += usize::from(declared_def);
        let mut require = |pfx: &[u8]| {
            if !pfx.is_empty()
                && pfx != b"xml"
                && !local_prefixes.contains_key(pfx)
                && let Some(uri) = src_anc.prefixes.get(pfx)
            {
                needs
                    .required_prefixes
                    .entry(pfx.to_vec())
                    .or_insert_with(|| uri.clone());
            }
        };
        let (e_pfx, _) =
            NamespaceTable::split_qname(element_tag_name(tree, cur).ok_or(EE::InvalidTarget)?);
        if e_pfx.is_empty() {
            if local_def_depth == 0 {
                needs.inherited_default = Some(src_anc.default_ns.clone());
            }
        } else {
            require(e_pfx);
        }
        for &attr in &attrs {
            if let Some(name) = attr_name_bytes(tree, attr)
                && NamespaceTable::xmlns_prefix(name).is_none()
            {
                require(NamespaceTable::split_qname(name).0);
            }
        }
        stack.push(Err((declared, declared_def)));
        let mark = stack.len();
        stack.extend(XmlElement::child_elements(tree, cur).map(|(_, c)| Ok(c)));
        stack[mark..].reverse();
    }
    Ok(needs)
}

pub(crate) fn compute_ns_fixup_decls(
    needs: &SubtreeNsNeeds,
    dst_scope: &EffectiveNsScope,
) -> OwnedAttrList {
    let mut fixups = Vec::new();
    if let Some(exp) = &needs.inherited_default
        && &dst_scope.default_ns != exp
    {
        fixups.push((b"xmlns".to_vec(), exp.clone().unwrap_or_default()));
    }
    for (prefix, exp_uri) in &needs.required_prefixes {
        if dst_scope.prefixes.get(prefix) != Some(exp_uri) {
            let mut name = Vec::with_capacity(6 + prefix.len());
            name.extend_from_slice(b"xmlns:");
            name.extend_from_slice(prefix);
            fixups.push((name, exp_uri.clone()));
        }
    }
    fixups
}
