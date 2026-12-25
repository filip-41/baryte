//! W3C Namespaces in XML 1.0 validator, effective scope resolver, and mandatory namespace fixup
//! pass for subtree moves.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use super::layout::XmlElement;
use super::{
    MAX_XML_DEPTH, attr_name_bytes, attr_raw_value_bytes, decode_xml_attr, element_attrs,
    element_tag_name, is_valid_ncname, is_valid_qname,
};
use crate::model::cst::layout::EditError;
use crate::model::cst::tree::{CstTree, NodeId};
use crate::model::cst::{CstLimitError, SyntaxKind};
use crate::model::facts::{NamespaceTable, XML_NAMESPACE_URI};

pub(crate) const XML_URI: &[u8] = XML_NAMESPACE_URI;
pub(crate) const XMLNS_URI: &[u8] = b"http://www.w3.org/2000/xmlns/";

#[derive(Debug, Clone, Default)]
struct NsFrame {
    depth: usize,
    default_ns: Option<Option<Vec<u8>>>,
    bindings: Vec<(Vec<u8>, Vec<u8>)>,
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

    pub(crate) fn from_effective(scope: &EffectiveNsScope) -> Self {
        if scope.default_ns.is_none() && scope.prefixes.is_empty() {
            return Self::new();
        }
        Self {
            cur_depth: 0,
            frames: vec![NsFrame {
                depth: 0,
                default_ns: scope.default_ns.clone().map(Some),
                bindings: scope
                    .prefixes
                    .iter()
                    .map(|(p, u)| (p.clone(), u.clone()))
                    .collect(),
            }],
        }
    }

    #[inline]
    pub(crate) fn resolve_prefix(&self, prefix: &[u8]) -> Option<&[u8]> {
        if prefix == b"xml" {
            return Some(XML_URI);
        }
        self.frames
            .iter()
            .rev()
            .flat_map(|f| f.bindings.iter().rev())
            .find_map(|(p, u)| (p.as_slice() == prefix).then_some(u.as_slice()))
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
        tag_name: &[u8],
        attrs: &[(&[u8], &[u8])],
    ) -> Result<(), EditError> {
        self.push_and_validate_tag_inner(tag_name, attrs, true)
    }

    #[inline]
    pub(crate) fn push_and_validate_tag_parsed(
        &mut self,
        tag_name: &[u8],
        attrs: &[(&[u8], &[u8])],
    ) -> Result<(), EditError> {
        self.push_and_validate_tag_inner(tag_name, attrs, false)
    }

    fn push_and_validate_tag_inner(
        &mut self,
        tag_name: &[u8],
        attrs: &[(&[u8], &[u8])],
        validate_qnames: bool,
    ) -> Result<(), EditError> {
        self.cur_depth += 1;
        if attrs.is_empty() {
            if let Err(e) = self.validate_tag_name_only(tag_name, validate_qnames) {
                self.cur_depth -= 1;
                return Err(e);
            }
            return Ok(());
        }

        let (mut frame, mut non_xmlns_count) = (None::<NsFrame>, 0usize);
        for (i, &(name, val)) in attrs.iter().enumerate() {
            if attrs[..i].iter().any(|&(prev, _)| prev == name) {
                self.cur_depth -= 1;
                return Err(EditError::SyntaxError);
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
                    });
                    if decl_prefix.is_empty() {
                        f.default_ns = Some((!val.is_empty()).then(|| val.to_vec()));
                    } else if decl_prefix != b"xml" {
                        f.bindings.push((decl_prefix.to_vec(), val.to_vec()));
                    }
                    continue;
                } else if name.starts_with(b"xmlns:") {
                    self.cur_depth -= 1;
                    return Err(EditError::SyntaxError);
                }
            }
            non_xmlns_count += 1;
        }
        let pushed = frame.is_some();
        if let Some(f) = frame {
            self.frames.push(f);
        }
        let check = self.validate_tag_names(tag_name, attrs, non_xmlns_count, validate_qnames);
        if check.is_err() {
            if pushed {
                self.frames.pop();
            }
            self.cur_depth -= 1;
        }
        check
    }

    #[inline]
    fn validate_tag_name_only(
        &self,
        tag_name: &[u8],
        validate_qnames: bool,
    ) -> Result<(), EditError> {
        if validate_qnames && !core::str::from_utf8(tag_name).is_ok_and(is_valid_qname) {
            return Err(EditError::SyntaxError);
        }
        if tag_name.contains(&b':') {
            let (e_pfx, _) = NamespaceTable::split_qname(tag_name);
            if !e_pfx.is_empty() && (e_pfx == b"xmlns" || self.resolve_prefix(e_pfx).is_none()) {
                return Err(EditError::SyntaxError);
            }
        }
        Ok(())
    }

    fn validate_tag_names(
        &self,
        tag_name: &[u8],
        attrs: &[(&[u8], &[u8])],
        non_xmlns_count: usize,
        validate_qnames: bool,
    ) -> Result<(), EditError> {
        self.validate_tag_name_only(tag_name, validate_qnames)?;
        if non_xmlns_count == 0 {
            return Ok(());
        }
        if non_xmlns_count == 1 {
            for &(name, _) in attrs {
                if !(name.starts_with(b"xmlns") && NamespaceTable::xmlns_prefix(name).is_some()) {
                    return self.validate_tag_name_only(name, validate_qnames);
                }
            }
            return Ok(());
        }
        let mut stack_exp: [(Option<&[u8]>, &[u8]); 8] = [(None, b""); 8];
        let mut stack_len = 0usize;
        let mut heap_exp = if non_xmlns_count > 8 {
            Vec::with_capacity(non_xmlns_count)
        } else {
            Vec::new()
        };

        for &(name, _) in attrs {
            if name.starts_with(b"xmlns") && NamespaceTable::xmlns_prefix(name).is_some() {
                continue;
            }
            if validate_qnames && !core::str::from_utf8(name).is_ok_and(is_valid_qname) {
                return Err(EditError::SyntaxError);
            }
            let (uri, a_local) = if name.contains(&b':') {
                let (a_pfx, a_local) = NamespaceTable::split_qname(name);
                if a_pfx == b"xmlns" {
                    return Err(EditError::SyntaxError);
                }
                (
                    Some(self.resolve_prefix(a_pfx).ok_or(EditError::SyntaxError)?),
                    a_local,
                )
            } else {
                (None, name)
            };
            if non_xmlns_count <= 8 {
                if stack_exp[..stack_len].contains(&(uri, a_local)) {
                    return Err(EditError::SyntaxError);
                }
                stack_exp[stack_len] = (uri, a_local);
                stack_len += 1;
            } else {
                if heap_exp.contains(&(uri, a_local)) {
                    return Err(EditError::SyntaxError);
                }
                heap_exp.push((uri, a_local));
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

pub(crate) fn validate_ns_decl_bytes(prefix: &[u8], uri: &[u8]) -> Result<(), EditError> {
    if !core::str::from_utf8(uri)
        .map_err(|_| EditError::SyntaxError)?
        .chars()
        .all(super::is_xml_char)
    {
        return Err(EditError::UnspellableValue);
    }
    let reserved = uri == XML_URI || uri == XMLNS_URI;
    if prefix.is_empty() {
        return (!reserved).then_some(()).ok_or(EditError::SyntaxError);
    }
    if !core::str::from_utf8(prefix).is_ok_and(is_valid_ncname) || prefix == b"xmlns" {
        return Err(EditError::SyntaxError);
    }
    let ok = if prefix == b"xml" {
        uri == XML_URI
    } else {
        !reserved && !uri.is_empty()
    };
    ok.then_some(()).ok_or(EditError::SyntaxError)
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

    fn apply_element_decls(&mut self, tree: &CstTree, elem: NodeId) -> Result<(), EditError> {
        for attr in element_attrs(tree, elem) {
            let Some(decl_pfx) = attr_name_bytes(tree, attr).and_then(NamespaceTable::xmlns_prefix)
            else {
                continue;
            };
            let decoded =
                decode_xml_attr(attr_raw_value_bytes(tree, attr).ok_or(EditError::InvalidTarget)?)?
                    .into_owned();
            if decl_pfx.is_empty() {
                self.default_ns = (!decoded.is_empty()).then_some(decoded);
            } else if decl_pfx != b"xml" {
                self.prefixes.insert(decl_pfx.to_vec(), decoded);
            }
        }
        Ok(())
    }
}

pub(crate) fn effective_scope_at(
    tree: &CstTree,
    elem: NodeId,
    include_self: bool,
) -> Result<EffectiveNsScope, EditError> {
    let mut chain = Vec::new();
    let mut cur = if include_self {
        elem
    } else {
        tree.parent_of(elem)
    };
    while !cur.is_none() {
        if tree.is_kind(cur, SyntaxKind::XML_ELEMENT) {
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
) -> Result<(Option<Vec<u8>>, Vec<u8>), EditError> {
    let (pfx, local) =
        NamespaceTable::split_qname(element_tag_name(tree, elem).ok_or(EditError::InvalidTarget)?);
    for attr in element_attrs(tree, elem) {
        if attr_name_bytes(tree, attr).and_then(NamespaceTable::xmlns_prefix) == Some(pfx) {
            let decoded =
                decode_xml_attr(attr_raw_value_bytes(tree, attr).ok_or(EditError::InvalidTarget)?)?
                    .into_owned();
            let uri = if pfx.is_empty() {
                (!decoded.is_empty()).then_some(decoded)
            } else {
                Some(decoded)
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
) -> Result<(Option<Vec<u8>>, Vec<u8>), EditError> {
    let parent_scope = effective_scope_at(tree, elem, false)?;
    expand_element_with_parent_scope(tree, elem, &parent_scope)
}

pub(crate) type OwnedAttrList = Vec<(Vec<u8>, Vec<u8>)>;

pub(crate) fn extract_element_attrs(
    tree: &CstTree,
    elem: NodeId,
) -> Result<OwnedAttrList, EditError> {
    element_attrs(tree, elem)
        .into_iter()
        .map(|attr| {
            let an = attr_name_bytes(tree, attr)
                .ok_or(EditError::InvalidTarget)?
                .to_vec();
            let av =
                decode_xml_attr(attr_raw_value_bytes(tree, attr).ok_or(EditError::InvalidTarget)?)?
                    .into_owned();
            Ok((an, av))
        })
        .collect()
}

pub(crate) fn validate_tag_with_attrs(
    ancestor_scope: &EffectiveNsScope,
    tag_name: &[u8],
    attrs: &[(Vec<u8>, Vec<u8>)],
) -> Result<(), EditError> {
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
) -> Result<(), EditError> {
    validate_subtree_namespaces_override(tree, root, ancestor_scope, base_depth, None)
}

pub(crate) fn validate_subtree_namespaces_override(
    tree: &CstTree,
    root: NodeId,
    ancestor_scope: &EffectiveNsScope,
    base_depth: usize,
    root_override: Option<(&[u8], Option<&[u8]>)>,
) -> Result<(), EditError> {
    let mut ns = NsScopeStack::from_effective(ancestor_scope);
    let mut stack = vec![Some((root, base_depth))];
    while let Some(item) = stack.pop() {
        let Some((elem, depth)) = item else {
            ns.pop();
            continue;
        };
        if depth > MAX_XML_DEPTH {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        let tag_name = element_tag_name(tree, elem).ok_or(EditError::InvalidTarget)?;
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
) -> Result<SubtreeNsNeeds, EditError> {
    let src_anc = effective_scope_at(tree, elem, false)?;
    let (mut needs, mut local_prefixes, mut local_default_depth) =
        (SubtreeNsNeeds::default(), Vec::<Vec<u8>>::new(), 0usize);
    let mut stack: Vec<Result<NodeId, (usize, bool)>> = vec![Ok(elem)];

    while let Some(act) = stack.pop() {
        let cur = match act {
            Err((prev_len, had_def)) => {
                local_prefixes.truncate(prev_len);
                local_default_depth -= usize::from(had_def);
                continue;
            }
            Ok(id) => id,
        };
        let (prev_pfx_len, mut declared_default) = (local_prefixes.len(), false);
        let attrs = element_attrs(tree, cur);
        for &attr in &attrs {
            if let Some(decl_pfx) =
                attr_name_bytes(tree, attr).and_then(NamespaceTable::xmlns_prefix)
            {
                if decl_pfx.is_empty() {
                    declared_default = true;
                } else if decl_pfx != b"xml" {
                    local_prefixes.push(decl_pfx.to_vec());
                }
            }
        }
        local_default_depth += usize::from(declared_default);

        let mut require_pfx = |pfx: &[u8]| {
            if !pfx.is_empty()
                && pfx != b"xml"
                && !local_prefixes.iter().any(|p| p.as_slice() == pfx)
                && let Some(uri) = src_anc.prefixes.get(pfx)
            {
                needs
                    .required_prefixes
                    .entry(pfx.to_vec())
                    .or_insert_with(|| uri.clone());
            }
        };
        let (e_pfx, _) = NamespaceTable::split_qname(
            element_tag_name(tree, cur).ok_or(EditError::InvalidTarget)?,
        );
        if e_pfx.is_empty() {
            if local_default_depth == 0 {
                needs.inherited_default = Some(src_anc.default_ns.clone());
            }
        } else {
            require_pfx(e_pfx);
        }
        for &attr in &attrs {
            if let Some(name) = attr_name_bytes(tree, attr)
                && NamespaceTable::xmlns_prefix(name).is_none()
            {
                require_pfx(NamespaceTable::split_qname(name).0);
            }
        }

        stack.push(Err((prev_pfx_len, declared_default)));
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
    if let Some(expected_default) = &needs.inherited_default
        && &dst_scope.default_ns != expected_default
    {
        fixups.push((
            b"xmlns".to_vec(),
            expected_default.clone().unwrap_or_default(),
        ));
    }
    for (prefix, expected_uri) in &needs.required_prefixes {
        if dst_scope.prefixes.get(prefix) != Some(expected_uri) {
            let mut attr_name = Vec::with_capacity(6 + prefix.len());
            attr_name.extend_from_slice(b"xmlns:");
            attr_name.extend_from_slice(prefix);
            fixups.push((attr_name, expected_uri.clone()));
        }
    }
    fixups
}
