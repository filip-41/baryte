//! W3C Namespaces in XML 1.0 validator, effective scope resolver, and mandatory namespace fixup
//! pass for subtree moves.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use super::{
    MAX_XML_DEPTH, attr_name_bytes, attr_raw_value_bytes, decode_xml_attr, element_attrs,
    element_tag_name, is_valid_ncname, is_valid_qname,
};
use crate::model::cst::layout::{EditError, XmlElement};
use crate::model::cst::tree::{CstTree, NodeId};
use crate::model::cst::{CstLimitError, SyntaxKind};
use crate::model::facts::{NamespaceTable, XML_NAMESPACE_URI};

/// Canonical URI permanently bound to the reserved `xml` prefix.
pub(crate) const XML_URI: &[u8] = XML_NAMESPACE_URI;

/// Canonical URI permanently bound to the reserved `xmlns` prefix.
pub(crate) const XMLNS_URI: &[u8] = b"http://www.w3.org/2000/xmlns/";

#[derive(Debug, Clone, Default)]
struct NsFrame {
    default_ns: Option<Option<Vec<u8>>>,
    bindings: Vec<(Vec<u8>, Vec<u8>)>,
}

/// Lexical XML 1.0 namespace scope stack used during parsing and subtree validation.
#[derive(Debug, Clone, Default)]
pub(crate) struct NsScopeStack {
    frames: Vec<NsFrame>,
}

impl NsScopeStack {
    #[inline]
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self { frames: Vec::new() }
    }

    /// Initializes a stack seeded with an existing [`EffectiveNsScope`].
    #[must_use]
    pub(crate) fn from_effective(scope: &EffectiveNsScope) -> Self {
        let mut frame = NsFrame {
            default_ns: scope.default_ns.clone().map(Some),
            bindings: Vec::with_capacity(scope.prefixes.len()),
        };
        for (p, u) in &scope.prefixes {
            frame.bindings.push((p.clone(), u.clone()));
        }
        Self {
            frames: vec![frame],
        }
    }

    /// Resolves a non-empty namespace prefix (`xml` always maps to [`XML_URI`]).
    #[must_use]
    pub(crate) fn resolve_prefix(&self, prefix: &[u8]) -> Option<&[u8]> {
        if prefix == b"xml" {
            return Some(XML_URI);
        }
        for f in self.frames.iter().rev() {
            for (p, u) in f.bindings.iter().rev() {
                if p.as_slice() == prefix {
                    return Some(u.as_slice());
                }
            }
        }
        None
    }

    /// Pushes a new scope frame, validates all `xmlns` declarations, element QName, attribute
    /// QNames, raw duplicate attributes, and §6.3 expanded-QName duplicate attributes (strictly
    /// preserving §6.2 element-vs-attribute defaulting asymmetry).
    pub(crate) fn push_and_validate_tag(
        &mut self,
        tag_name: &[u8],
        attrs: &[(&[u8], &[u8])],
    ) -> Result<(), EditError> {
        let mut frame = NsFrame::default();
        // 1. Check raw duplicate attribute names and collect/validate namespace declarations.
        for (i, &(name, val)) in attrs.iter().enumerate() {
            if attrs[..i].iter().any(|&(prev, _)| prev == name) {
                return Err(EditError::SyntaxError);
            }
            if let Some(decl_prefix) = NamespaceTable::xmlns_prefix(name) {
                validate_ns_decl_bytes(decl_prefix, val)?;
                if decl_prefix.is_empty() {
                    frame.default_ns = Some((!val.is_empty()).then(|| val.to_vec()));
                } else if decl_prefix != b"xml" {
                    frame.bindings.push((decl_prefix.to_vec(), val.to_vec()));
                }
            } else if name.starts_with(b"xmlns:") {
                // Empty prefix after `xmlns:` (e.g. `xmlns:=""`).
                return Err(EditError::SyntaxError);
            }
        }
        self.frames.push(frame);

        // 2. Validate element QName against the newly active scope.
        let check = self.validate_tag_names(tag_name, attrs);
        if check.is_err() {
            self.frames.pop();
        }
        check
    }

    fn validate_tag_names(
        &self,
        tag_name: &[u8],
        attrs: &[(&[u8], &[u8])],
    ) -> Result<(), EditError> {
        let tag_str = core::str::from_utf8(tag_name).map_err(|_| EditError::SyntaxError)?;
        if !is_valid_qname(tag_str) {
            return Err(EditError::SyntaxError);
        }
        let (e_pfx, _) = NamespaceTable::split_qname(tag_name);
        if !e_pfx.is_empty() && (e_pfx == b"xmlns" || self.resolve_prefix(e_pfx).is_none()) {
            return Err(EditError::SyntaxError);
        }

        // 3. Validate attribute QNames and §6.3 expanded-QName uniqueness.
        // §6.2: default `xmlns` NEVER applies to unprefixed attributes -> `(None, local)`.
        let mut expanded: Vec<(Option<&[u8]>, &[u8])> = Vec::with_capacity(attrs.len());
        for &(name, _) in attrs {
            if NamespaceTable::xmlns_prefix(name).is_some() {
                continue;
            }
            let name_str = core::str::from_utf8(name).map_err(|_| EditError::SyntaxError)?;
            if !is_valid_qname(name_str) {
                return Err(EditError::SyntaxError);
            }
            let (a_pfx, a_local) = NamespaceTable::split_qname(name);
            let uri = if a_pfx.is_empty() {
                None
            } else {
                if a_pfx == b"xmlns" {
                    return Err(EditError::SyntaxError);
                }
                Some(self.resolve_prefix(a_pfx).ok_or(EditError::SyntaxError)?)
            };
            if expanded.contains(&(uri, a_local)) {
                return Err(EditError::SyntaxError);
            }
            expanded.push((uri, a_local));
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn pop(&mut self) {
        self.frames.pop();
    }
}

/// Validates a single W3C Namespaces in XML 1.0 declaration (`xmlns` or `xmlns:<prefix>`).
pub(crate) fn validate_ns_decl_bytes(prefix: &[u8], uri: &[u8]) -> Result<(), EditError> {
    let uri_str = core::str::from_utf8(uri).map_err(|_| EditError::SyntaxError)?;
    if !uri_str.chars().all(super::is_xml_char) {
        return Err(EditError::UnspellableValue);
    }
    let reserved_uri = uri == XML_URI || uri == XMLNS_URI;
    if prefix.is_empty() {
        if reserved_uri {
            return Err(EditError::SyntaxError);
        }
        return Ok(());
    }
    let pfx_str = core::str::from_utf8(prefix).map_err(|_| EditError::SyntaxError)?;
    if !is_valid_ncname(pfx_str) || prefix == b"xmlns" {
        return Err(EditError::SyntaxError);
    }
    if prefix == b"xml" {
        return if uri == XML_URI {
            Ok(())
        } else {
            Err(EditError::SyntaxError)
        };
    }
    if reserved_uri || uri.is_empty() {
        return Err(EditError::SyntaxError);
    }
    Ok(())
}

/// Flattened effective namespace scope at a point in the document.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct EffectiveNsScope {
    /// Active default namespace URI (`None` when unnamespaced).
    pub default_ns: Option<Vec<u8>>,
    /// Active non-empty prefix bindings (excluding built-in `xml`).
    pub prefixes: BTreeMap<Vec<u8>, Vec<u8>>,
}

impl EffectiveNsScope {
    /// Resolves a prefix (`xml` resolves to [`XML_URI`]).
    #[must_use]
    pub(crate) fn resolve_prefix(&self, prefix: &[u8]) -> Option<&[u8]> {
        if prefix == b"xml" {
            Some(XML_URI)
        } else {
            self.prefixes.get(prefix).map(Vec::as_slice)
        }
    }

    fn apply_element_decls(&mut self, tree: &CstTree, elem: NodeId) -> Result<(), EditError> {
        for attr in element_attrs(tree, elem) {
            let Some(name) = attr_name_bytes(tree, attr) else {
                continue;
            };
            let Some(decl_pfx) = NamespaceTable::xmlns_prefix(name) else {
                continue;
            };
            let raw_val = attr_raw_value_bytes(tree, attr).ok_or(EditError::InvalidTarget)?;
            let decoded = decode_xml_attr(raw_val)?;
            if decl_pfx.is_empty() {
                self.default_ns = (!decoded.is_empty()).then_some(decoded);
            } else if decl_pfx != b"xml" {
                self.prefixes.insert(decl_pfx.to_vec(), decoded);
            }
        }
        Ok(())
    }
}

/// Computes the effective in-scope namespace bindings at `elem` (or `XML_DOCUMENT` = empty scope).
/// When `include_self` is `true`, includes `xmlns`/`xmlns:*` declared on `elem` itself.
pub(crate) fn effective_scope_at(
    tree: &CstTree,
    elem: NodeId,
    include_self: bool,
) -> Result<EffectiveNsScope, EditError> {
    let mut chain = Vec::new();
    let mut cur = if include_self {
        elem
    } else {
        tree.node(elem).map_or(NodeId::NONE, |n| NodeId(n.parent))
    };
    while let Some(n) = tree.node(cur) {
        if n.syntax_kind() == SyntaxKind::XML_ELEMENT {
            chain.push(cur);
        }
        let p = NodeId(n.parent);
        if p.is_none() {
            break;
        }
        cur = p;
    }
    let mut scope = EffectiveNsScope::default();
    for &anc in chain.iter().rev() {
        scope.apply_element_decls(tree, anc)?;
    }
    Ok(scope)
}

/// Returns the expanded `(Option<uri>, local_name)` of `elem` given its parent's effective scope.
pub(crate) fn expand_element_with_parent_scope(
    tree: &CstTree,
    elem: NodeId,
    parent_scope: &EffectiveNsScope,
) -> Result<(Option<Vec<u8>>, Vec<u8>), EditError> {
    let name = element_tag_name(tree, elem).ok_or(EditError::InvalidTarget)?;
    let (pfx, local) = NamespaceTable::split_qname(name);
    for attr in element_attrs(tree, elem) {
        let Some(an) = attr_name_bytes(tree, attr) else {
            continue;
        };
        if let Some(decl_pfx) = NamespaceTable::xmlns_prefix(an)
            && decl_pfx == pfx
        {
            let raw_val = attr_raw_value_bytes(tree, attr).ok_or(EditError::InvalidTarget)?;
            let decoded = decode_xml_attr(raw_val)?;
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

/// Returns the expanded `(Option<uri>, local_name)` of `elem` in `tree`.
pub(crate) fn expand_element_in_tree(
    tree: &CstTree,
    elem: NodeId,
) -> Result<(Option<Vec<u8>>, Vec<u8>), EditError> {
    let parent_scope = effective_scope_at(tree, elem, false)?;
    expand_element_with_parent_scope(tree, elem, &parent_scope)
}

/// Owned `(raw_attr_name, decoded_value)` pairs extracted from an XML tag.
pub(crate) type OwnedAttrList = Vec<(Vec<u8>, Vec<u8>)>;

/// Extracts `(raw_attr_name, decoded_value)` pairs from `elem`'s start or empty tag.
pub(crate) fn extract_element_attrs(
    tree: &CstTree,
    elem: NodeId,
) -> Result<OwnedAttrList, EditError> {
    let mut attrs = Vec::new();
    for attr in element_attrs(tree, elem) {
        let an = attr_name_bytes(tree, attr)
            .ok_or(EditError::InvalidTarget)?
            .to_vec();
        let av =
            decode_xml_attr(attr_raw_value_bytes(tree, attr).ok_or(EditError::InvalidTarget)?)?;
        attrs.push((an, av));
    }
    Ok(attrs)
}

/// Validates a single tag QName and candidate attributes against `ancestor_scope`.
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

/// Iteratively validates W3C Namespaces 1.0 across `root` and all its descendants under
/// `ancestor_scope` (also enforcing [`MAX_XML_DEPTH`]).
pub(crate) fn validate_subtree_namespaces(
    tree: &CstTree,
    root: NodeId,
    ancestor_scope: &EffectiveNsScope,
    base_depth: usize,
) -> Result<(), EditError> {
    validate_subtree_namespaces_override(tree, root, ancestor_scope, base_depth, None)
}

/// Like [`validate_subtree_namespaces`], tentatively overriding (`Some(new_val)`) or deleting
/// (`None`) a single raw attribute name on `root` without cloning [`CstTree`].
pub(crate) fn validate_subtree_namespaces_override(
    tree: &CstTree,
    root: NodeId,
    ancestor_scope: &EffectiveNsScope,
    base_depth: usize,
    root_override: Option<(&[u8], Option<&[u8]>)>,
) -> Result<(), EditError> {
    enum Action {
        Enter(NodeId, usize),
        Leave,
    }
    let mut ns = NsScopeStack::from_effective(ancestor_scope);
    let mut stack = vec![Action::Enter(root, base_depth)];
    while let Some(act) = stack.pop() {
        match act {
            Action::Leave => ns.pop(),
            Action::Enter(elem, depth) => {
                if depth > MAX_XML_DEPTH {
                    return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
                }
                let tag_name = element_tag_name(tree, elem).ok_or(EditError::InvalidTarget)?;
                let mut attrs = extract_element_attrs(tree, elem)?;
                if elem == root
                    && let Some((ov_name, ov_val)) = root_override
                {
                    if let Some(pos) = attrs.iter().position(|(n, _)| n.as_slice() == ov_name) {
                        if let Some(val) = ov_val {
                            attrs[pos].1 = val.to_vec();
                        } else {
                            attrs.remove(pos);
                        }
                    } else if let Some(val) = ov_val {
                        attrs.push((ov_name.to_vec(), val.to_vec()));
                    }
                }
                let refs: Vec<(&[u8], &[u8])> = attrs
                    .iter()
                    .map(|(n, v)| (n.as_slice(), v.as_slice()))
                    .collect();
                ns.push_and_validate_tag(tag_name, &refs)?;
                stack.push(Action::Leave);
                let children: Vec<NodeId> = XmlElement::child_elements(tree, elem)
                    .map(|(_, c)| c)
                    .collect();
                for c in children.into_iter().rev() {
                    stack.push(Action::Enter(c, depth + 1));
                }
            }
        }
    }
    Ok(())
}

/// External namespace bindings inherited from ancestors that a moved subtree relies upon.
#[derive(Debug, Clone, Default)]
pub(crate) struct SubtreeNsNeeds {
    /// Prefixes (`prefix -> expected_uri`) used inside the subtree without an internal declaration.
    pub required_prefixes: BTreeMap<Vec<u8>, Vec<u8>>,
    /// `Some(expected_default_uri)` if any unprefixed element in the subtree inherits the
    /// enclosing default namespace from outside the subtree.
    pub inherited_default: Option<Option<Vec<u8>>>,
}

/// Snapshots all ancestor-inherited namespace bindings required by `elem` and its descendants
/// BEFORE `elem` is detached from its source position.
pub(crate) fn snapshot_subtree_ns_needs(
    tree: &CstTree,
    elem: NodeId,
) -> Result<SubtreeNsNeeds, EditError> {
    let src_anc = effective_scope_at(tree, elem, false)?;
    let mut needs = SubtreeNsNeeds::default();

    enum Action {
        Enter(NodeId),
        Leave(usize, bool),
    }
    let mut local_prefixes: Vec<Vec<u8>> = Vec::new();
    let mut local_default_depth = 0usize;
    let mut stack = vec![Action::Enter(elem)];

    while let Some(act) = stack.pop() {
        match act {
            Action::Leave(prev_pfx_len, had_default) => {
                local_prefixes.truncate(prev_pfx_len);
                if had_default {
                    local_default_depth -= 1;
                }
            }
            Action::Enter(cur) => {
                let prev_pfx_len = local_prefixes.len();
                let mut declared_default = false;
                let attrs = element_attrs(tree, cur);
                for &attr in &attrs {
                    if let Some(name) = attr_name_bytes(tree, attr)
                        && let Some(decl_pfx) = NamespaceTable::xmlns_prefix(name)
                    {
                        if decl_pfx.is_empty() {
                            declared_default = true;
                        } else if decl_pfx != b"xml" {
                            local_prefixes.push(decl_pfx.to_vec());
                        }
                    }
                }
                if declared_default {
                    local_default_depth += 1;
                }

                // Check element QName dependency on external scope.
                let tag = element_tag_name(tree, cur).ok_or(EditError::InvalidTarget)?;
                let (e_pfx, _) = NamespaceTable::split_qname(tag);
                if e_pfx.is_empty() {
                    if local_default_depth == 0 {
                        needs.inherited_default = Some(src_anc.default_ns.clone());
                    }
                } else if e_pfx != b"xml"
                    && !local_prefixes.iter().any(|p| p.as_slice() == e_pfx)
                    && let Some(uri) = src_anc.prefixes.get(e_pfx)
                {
                    needs
                        .required_prefixes
                        .entry(e_pfx.to_vec())
                        .or_insert_with(|| uri.clone());
                }

                // Check prefixed attribute QName dependencies (unprefixed attrs never use default ns).
                for &attr in &attrs {
                    let Some(name) = attr_name_bytes(tree, attr) else {
                        continue;
                    };
                    if NamespaceTable::xmlns_prefix(name).is_some() {
                        continue;
                    }
                    let (a_pfx, _) = NamespaceTable::split_qname(name);
                    if !a_pfx.is_empty()
                        && a_pfx != b"xml"
                        && !local_prefixes.iter().any(|p| p.as_slice() == a_pfx)
                        && let Some(uri) = src_anc.prefixes.get(a_pfx)
                    {
                        needs
                            .required_prefixes
                            .entry(a_pfx.to_vec())
                            .or_insert_with(|| uri.clone());
                    }
                }

                stack.push(Action::Leave(prev_pfx_len, declared_default));
                let children: Vec<NodeId> = XmlElement::child_elements(tree, cur)
                    .map(|(_, c)| c)
                    .collect();
                for c in children.into_iter().rev() {
                    stack.push(Action::Enter(c));
                }
            }
        }
    }
    Ok(needs)
}

/// Computes the exact `(xmlns_attr_name, uri)` fixup declarations required on a moved subtree's
/// root element when placed inside `dst_scope`.
#[must_use]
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
