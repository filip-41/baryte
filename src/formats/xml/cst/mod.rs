//! Lossless XML 1.0 + Namespaces Concrete Syntax Tree (CST) parser, document-order markup
//! `TreeTape` projector, namespace fixup pass, and byte-preserving edit driver.

#![forbid(unsafe_code)]

mod build;
mod edit;
mod facts;
mod format;
mod layout;
mod ns;
mod parse;
mod project;

use alloc::borrow::Cow;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::cst::driver::CstEditDriver;
use crate::model::cst::layout::{EditError, QuoteStyle};
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TokenId};
use crate::model::cst::trivia::{detect_indent, leading_indent_bytes};
use crate::model::cst::{SyntaxKind, TokenKind};

pub use format::convert_xml_to_json;
pub use layout::{XmlAttrList, XmlElement};
pub use parse::{parse_xml_cst, parse_xml_cst_with_depth};
pub use project::{project_xml_tape, xml_tape_to_json_bytes};

/// Maximum XML element nesting depth enforced across parser, projector, builder, and editor.
pub const MAX_XML_DEPTH: usize = 256;

/// XML 1.0 + Namespaces format adapter providing lossless CST parsing, projection, and editing
/// support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct XmlCstAdapter;

const XML_DRIVER: XmlCstAdapter = XmlCstAdapter;

#[inline]
pub(crate) fn xml_driver() -> &'static dyn CstEditDriver {
    &XML_DRIVER
}

/// Returns `true` if `c` is a legal XML 1.0 Fifth Edition `Char` (§2.2).
#[inline]
#[must_use]
pub(crate) const fn is_xml_char(c: char) -> bool {
    let u = c as u32;
    matches!(
        u,
        0x09 | 0x0A | 0x0D | 0x20..=0xD7FF | 0xE000..=0xFFFD | 0x10000..=0x10FFFF
    )
}

/// Returns `true` if `c` is a valid XML 1.0 Fifth Edition `NameStartChar` excluding `:` (NCName start).
#[inline]
#[must_use]
pub(crate) const fn is_ncname_start_char(c: char) -> bool {
    let u = c as u32;
    matches!(
        u,
        0x41..=0x5A
            | 0x5F
            | 0x61..=0x7A
            | 0xC0..=0xD6
            | 0xD8..=0xF6
            | 0xF8..=0x2FF
            | 0x370..=0x37D
            | 0x37F..=0x1FFF
            | 0x200C..=0x200D
            | 0x2070..=0x218F
            | 0x2C00..=0x2FEF
            | 0x3001..=0xD7FF
            | 0xF900..=0xFDCF
            | 0xFDF0..=0xFFFD
            | 0x10000..=0xEFFFF
    )
}

/// Returns `true` if `c` is a valid XML 1.0 Fifth Edition `NameChar` excluding `:`.
#[inline]
#[must_use]
pub(crate) const fn is_ncname_char(c: char) -> bool {
    let u = c as u32;
    is_ncname_start_char(c)
        || matches!(
            u,
            0x2D | 0x2E | 0x30..=0x39 | 0xB7 | 0x0300..=0x036F | 0x203F..=0x2040
        )
}

/// Returns `true` if `s` is a valid W3C Namespaces in XML 1.0 `NCName` (non-empty, no `:`).
#[must_use]
pub(crate) fn is_valid_ncname(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    is_ncname_start_char(first) && chars.all(is_ncname_char)
}

/// Returns `true` if `s` is a valid W3C Namespaces in XML 1.0 `QName` (`NCName` or `NCName:NCName`).
#[must_use]
pub(crate) fn is_valid_qname(s: &str) -> bool {
    match s.split_once(':') {
        Some((prefix, local)) => is_valid_ncname(prefix) && is_valid_ncname(local),
        None => is_valid_ncname(s),
    }
}

/// Validates an XML 1.0 comment body (`<!-- body -->`), forbidding `--`, trailing `-`, and
/// illegal XML 1.0 characters.
pub(crate) fn validate_xml_comment(body: &str) -> Result<(), EditError> {
    if body.contains("--") || body.ends_with('-') || !body.chars().all(is_xml_char) {
        return Err(EditError::BadXmlComment);
    }
    Ok(())
}

/// Validates an XML 1.0 processing instruction target and payload (`<?target data?>`).
pub(crate) fn validate_xml_pi(target: &str, data: &str) -> Result<(), EditError> {
    if !is_valid_ncname(target) || target.eq_ignore_ascii_case("xml") {
        return Err(EditError::BadName);
    }
    if data.contains("?>") || !data.chars().all(is_xml_char) {
        return Err(EditError::UnspellableValue);
    }
    Ok(())
}

/// Returns `true` if `b` is XML 1.0 whitespace (`S`: `#x20 | #x9 | #xD | #xA`).
#[inline]
#[must_use]
pub(crate) const fn is_xml_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

/// Decodes an XML reference starting at `bytes[0] == b'&'`, returning `(char, byte_len)`.
pub(crate) fn decode_xml_ref(bytes: &[u8]) -> Result<(char, usize), EditError> {
    if bytes.first() != Some(&b'&') {
        return Err(EditError::SyntaxError);
    }
    let semi = bytes[1..]
        .iter()
        .position(|&b| b == b';')
        .ok_or(EditError::SyntaxError)?
        + 1;
    let body = &bytes[1..semi];
    let ch = match body {
        b"lt" => '<',
        b"gt" => '>',
        b"amp" => '&',
        b"apos" => '\'',
        b"quot" => '"',
        _ if body.starts_with(b"#x") => {
            let digits = &body[2..];
            if digits.is_empty() {
                return Err(EditError::SyntaxError);
            }
            let mut val = 0u32;
            for &b in digits {
                let d = match b {
                    b'0'..=b'9' => u32::from(b - b'0'),
                    b'a'..=b'f' => u32::from(b - b'a' + 10),
                    b'A'..=b'F' => u32::from(b - b'A' + 10),
                    _ => return Err(EditError::SyntaxError),
                };
                val = val
                    .checked_mul(16)
                    .and_then(|v| v.checked_add(d))
                    .ok_or(EditError::SyntaxError)?;
                if val > 0x10_FFFF {
                    return Err(EditError::SyntaxError);
                }
            }
            let c = char::from_u32(val).ok_or(EditError::SyntaxError)?;
            if !is_xml_char(c) {
                return Err(EditError::SyntaxError);
            }
            c
        }
        _ if body.starts_with(b"#") => {
            let digits = &body[1..];
            if digits.is_empty() {
                return Err(EditError::SyntaxError);
            }
            let mut val = 0u32;
            for &b in digits {
                if !b.is_ascii_digit() {
                    return Err(EditError::SyntaxError);
                }
                val = val
                    .checked_mul(10)
                    .and_then(|v| v.checked_add(u32::from(b - b'0')))
                    .ok_or(EditError::SyntaxError)?;
                if val > 0x10_FFFF {
                    return Err(EditError::SyntaxError);
                }
            }
            let c = char::from_u32(val).ok_or(EditError::SyntaxError)?;
            if !is_xml_char(c) {
                return Err(EditError::SyntaxError);
            }
            c
        }
        _ => return Err(EditError::SyntaxError),
    };
    Ok((ch, semi + 1))
}

pub(crate) fn decode_xml_text_into(raw: &[u8], out: &mut Vec<u8>) -> Result<(), EditError> {
    let mut i = 0;
    while i < raw.len() {
        match raw[i] {
            b'&' => {
                let (ch, len) = decode_xml_ref(&raw[i..])?;
                let mut tmp = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                i += len;
            }
            b'\r' => {
                out.push(b'\n');
                i += if raw.get(i + 1) == Some(&b'\n') { 2 } else { 1 };
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    Ok(())
}

/// Decodes a raw XML CDATA section payload (normalizing `\r\n` and `\r` to `\n`).
pub(crate) fn decode_xml_cdata_into(inner: &[u8], out: &mut Vec<u8>) {
    let mut i = 0;
    while i < inner.len() {
        if inner[i] == b'\r' {
            out.push(b'\n');
            i += if inner.get(i + 1) == Some(&b'\n') {
                2
            } else {
                1
            };
        } else {
            out.push(inner[i]);
            i += 1;
        }
    }
}

/// Decodes an XML attribute value (without outer quotes) per XML 1.0 §3.3.3 attribute-value
/// normalization and reference expansion, borrowing directly when no `&`/`\r`/`\n`/`\t` appears.
#[inline]
pub(crate) fn decode_xml_attr(raw: &[u8]) -> Result<Cow<'_, [u8]>, EditError> {
    if !raw
        .iter()
        .any(|&b| matches!(b, b'&' | b'\r' | b'\n' | b'\t'))
    {
        return Ok(Cow::Borrowed(raw));
    }
    decode_xml_attr_slow(raw).map(Cow::Owned)
}

#[cold]
fn decode_xml_attr_slow(raw: &[u8]) -> Result<Vec<u8>, EditError> {
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        match raw[i] {
            b'&' => {
                let (ch, len) = decode_xml_ref(&raw[i..])?;
                let mut tmp = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                i += len;
            }
            b'\r' => {
                out.push(b' ');
                i += if raw.get(i + 1) == Some(&b'\n') { 2 } else { 1 };
            }
            b'\n' | b'\t' => {
                out.push(b' ');
                i += 1;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    Ok(out)
}

/// Escapes logical UTF-8 element text for XML 1.0, validating every character.
pub(crate) fn escape_xml_text(s: &str, out: &mut Vec<u8>) -> Result<(), EditError> {
    for ch in s.chars() {
        if !is_xml_char(ch) {
            return Err(EditError::UnspellableValue);
        }
        match ch {
            '&' => out.extend_from_slice(b"&amp;"),
            '<' => out.extend_from_slice(b"&lt;"),
            '>' => out.extend_from_slice(b"&gt;"),
            '\r' => out.extend_from_slice(b"&#13;"),
            _ => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    Ok(())
}

/// Escapes and quotes a logical UTF-8 XML attribute value using `quote`, validating XML 1.0 chars.
pub(crate) fn escape_xml_attr(
    s: &str,
    quote: QuoteStyle,
    out: &mut Vec<u8>,
) -> Result<(), EditError> {
    let q = quote.byte();
    out.push(q);
    for ch in s.chars() {
        if !is_xml_char(ch) {
            return Err(EditError::UnspellableValue);
        }
        match ch {
            '&' => out.extend_from_slice(b"&amp;"),
            '<' => out.extend_from_slice(b"&lt;"),
            '>' => out.extend_from_slice(b"&gt;"),
            '"' if q == b'"' => out.extend_from_slice(b"&quot;"),
            '\'' if q == b'\'' => out.extend_from_slice(b"&apos;"),
            '\r' => out.extend_from_slice(b"&#13;"),
            '\n' => out.extend_from_slice(b"&#10;"),
            '\t' => out.extend_from_slice(b"&#9;"),
            _ => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    out.push(q);
    Ok(())
}

/// Returns the unique root [`SyntaxKind::XML_ELEMENT`] node of an XML CST.
#[must_use]
pub fn root_element(tree: &CstTree) -> Option<NodeId> {
    let root = tree.root();
    match tree.node(root)?.syntax_kind() {
        SyntaxKind::XML_DOCUMENT => tree.children_of(root).iter().find_map(|c| {
            let nid = c.as_node()?;
            (tree.node(nid)?.syntax_kind() == SyntaxKind::XML_ELEMENT).then_some(nid)
        }),
        SyntaxKind::XML_ELEMENT => Some(root),
        _ => None,
    }
}

/// Returns the `IDENT` tag-name token inside `elem`'s `XML_OPEN_TAG` or `XML_EMPTY_TAG`.
#[must_use]
pub(crate) fn element_open_name_token(tree: &CstTree, elem: NodeId) -> Option<TokenId> {
    let tag = XmlElement::tag_node(tree, elem)?;
    tree.children_of(tag).iter().find_map(|c| {
        let tid = c.as_token()?;
        (tree.token(tid)?.token_kind() == TokenKind::IDENT).then_some(tid)
    })
}

/// Returns the raw tag QName bytes of `elem`.
#[must_use]
pub(crate) fn element_tag_name(tree: &CstTree, elem: NodeId) -> Option<&[u8]> {
    Some(tree.token_bytes(element_open_name_token(tree, elem)?))
}

/// Returns the `XML_CLOSE_TAG` child of `elem`, if present.
#[must_use]
pub(crate) fn element_close_tag(tree: &CstTree, elem: NodeId) -> Option<NodeId> {
    tree.children_of(elem).iter().rev().find_map(|c| {
        let nid = c.as_node()?;
        (tree.node(nid)?.syntax_kind() == SyntaxKind::XML_CLOSE_TAG).then_some(nid)
    })
}

/// Returns the `IDENT` tag-name token inside `elem`'s `XML_CLOSE_TAG`, if present.
#[must_use]
pub(crate) fn element_close_name_token(tree: &CstTree, elem: NodeId) -> Option<TokenId> {
    let close = element_close_tag(tree, elem)?;
    tree.children_of(close).iter().find_map(|c| {
        let tid = c.as_token()?;
        (tree.token(tid)?.token_kind() == TokenKind::IDENT).then_some(tid)
    })
}

/// Returns the raw attribute name bytes of an `XML_ATTR` node.
#[must_use]
pub(crate) fn attr_name_bytes(tree: &CstTree, attr: NodeId) -> Option<&[u8]> {
    (tree.node(attr)?.syntax_kind() == SyntaxKind::XML_ATTR).then_some(())?;
    Some(tree.token_bytes(tree.first_token(attr)?))
}

/// Returns the quoted `STRING` value token of an `XML_ATTR` node.
#[must_use]
pub(crate) fn attr_value_token(tree: &CstTree, attr: NodeId) -> Option<TokenId> {
    (tree.node(attr)?.syntax_kind() == SyntaxKind::XML_ATTR).then_some(())?;
    let tid = tree.last_token(attr)?;
    (tree.token(tid)?.token_kind() == TokenKind::STRING).then_some(tid)
}

/// Returns the unquoted raw attribute value bytes of an `XML_ATTR` node.
#[must_use]
pub(crate) fn attr_raw_value_bytes(tree: &CstTree, attr: NodeId) -> Option<&[u8]> {
    let raw = tree.token_bytes(attr_value_token(tree, attr)?);
    if raw.len() >= 2 && (raw[0] == b'"' || raw[0] == b'\'') && raw[0] == raw[raw.len() - 1] {
        Some(&raw[1..raw.len() - 1])
    } else {
        None
    }
}

/// Collects all direct `XML_ATTR` node IDs on `elem`'s open or empty tag in document order.
#[must_use]
pub(crate) fn element_attrs(tree: &CstTree, elem: NodeId) -> Vec<NodeId> {
    let Some(tag) = XmlElement::tag_node(tree, elem) else {
        return Vec::new();
    };
    tree.children_of(tag)
        .iter()
        .filter_map(|c| {
            let nid = c.as_node()?;
            (tree.node(nid)?.syntax_kind() == SyntaxKind::XML_ATTR).then_some(nid)
        })
        .collect()
}

/// Returns `(parent_elem, Vec<(child_idx, sibling_elem)>)` for all siblings in `elem`'s parent
/// element sharing `elem`'s raw tag name, or `None` if `elem` is the root element.
pub(crate) fn same_name_siblings(
    tree: &CstTree,
    elem: NodeId,
) -> Option<(NodeId, Vec<(usize, NodeId)>)> {
    let parent = NodeId(tree.node(elem)?.parent);
    if tree.node(parent)?.syntax_kind() != SyntaxKind::XML_ELEMENT {
        return None;
    }
    let name = element_tag_name(tree, elem)?;
    let list = XmlElement::child_elements(tree, parent)
        .filter(|&(_, cid)| element_tag_name(tree, cid) == Some(name))
        .collect();
    Some((parent, list))
}

/// Returns the element nesting depth of `elem` (root element = 1).
#[must_use]
pub(crate) fn element_depth(tree: &CstTree, mut elem: NodeId) -> usize {
    let mut depth = 0usize;
    while let Some(n) = tree.node(elem) {
        if n.syntax_kind() == SyntaxKind::XML_ELEMENT {
            depth += 1;
        }
        let p = NodeId(n.parent);
        if p.is_none() {
            break;
        }
        elem = p;
    }
    depth
}

/// Computes the maximum element depth within `elem`'s subtree (leaf element = 1) iteratively.
#[must_use]
pub(crate) fn subtree_height(tree: &CstTree, elem: NodeId) -> usize {
    let mut max_h = 0usize;
    let mut stack = vec![(elem, 1usize)];
    while let Some((nid, h)) = stack.pop() {
        max_h = max_h.max(h);
        for (_, child) in XmlElement::child_elements(tree, nid) {
            stack.push((child, h + 1));
        }
    }
    max_h
}

/// Detects one indentation step (e.g. `b"  "`, `b"    "`, `b"\t"`) from `elem` or ancestors.
#[must_use]
pub(crate) fn detect_indent_step(tree: &CstTree, mut elem: NodeId) -> Vec<u8> {
    while let Some(n) = tree.node(elem) {
        if n.syntax_kind() == SyntaxKind::XML_ELEMENT
            && let Some(ci) = detect_indent(tree, elem)
        {
            let own = leading_indent_bytes(tree, elem);
            if let Some(step) = ci.strip_prefix(own.as_slice())
                && !step.is_empty()
            {
                return step.to_vec();
            }
            if !ci.is_empty() {
                return ci;
            }
        }
        let p = NodeId(n.parent);
        if p.is_none() {
            break;
        }
        elem = p;
    }
    b"  ".to_vec()
}

/// Detects the indentation prefix for direct child elements of `elem`.
#[must_use]
pub(crate) fn detect_child_indent(tree: &CstTree, elem: NodeId) -> Vec<u8> {
    if let Some((_, first_child)) = XmlElement::child_elements(tree, elem).next() {
        let ind = leading_indent_bytes(tree, first_child);
        if !ind.is_empty() {
            return ind;
        }
    }
    if let Some(ci) = detect_indent(tree, elem) {
        return ci;
    }
    let mut base = leading_indent_bytes(tree, elem);
    base.extend_from_slice(&detect_indent_step(tree, elem));
    base
}

/// Extracts `(target, data)` byte slices from an `XML_PI` token (`<?target data?>` or `<?target?>`).
pub(crate) fn split_pi_token(raw: &[u8]) -> Option<(&[u8], &[u8])> {
    let inner = raw.strip_prefix(b"<?")?.strip_suffix(b"?>")?;
    let t_end = inner
        .iter()
        .position(|&b| is_xml_ws(b))
        .unwrap_or(inner.len());
    let target = &inner[..t_end];
    let rest = &inner[t_end..];
    let d_start = rest
        .iter()
        .position(|&b| !is_xml_ws(b))
        .unwrap_or(rest.len());
    Some((target, &rest[d_start..]))
}

/// Resolves a CST child handle (element node or open-tag name token) to its `XML_ELEMENT` node.
pub(crate) fn resolve_element_node(tree: &CstTree, cid: ChildId) -> Result<NodeId, EditError> {
    if let Some(nid) = cid.as_node() {
        return match tree
            .node(nid)
            .ok_or(EditError::InvalidTarget)?
            .syntax_kind()
        {
            SyntaxKind::XML_ELEMENT => Ok(nid),
            SyntaxKind::XML_OPEN_TAG | SyntaxKind::XML_EMPTY_TAG | SyntaxKind::XML_CLOSE_TAG => {
                let p = NodeId(tree.node(nid).ok_or(EditError::InvalidTarget)?.parent);
                tree.node(p)
                    .filter(|n| n.syntax_kind() == SyntaxKind::XML_ELEMENT)
                    .map(|_| p)
                    .ok_or(EditError::InvalidTarget)
            }
            _ => Err(EditError::InvalidTarget),
        };
    }
    if let Some(tid) = cid.as_token()
        && let Some(owner) = tree.find_token_parent(tid)
    {
        return resolve_element_node(tree, ChildId::node(owner)?);
    }
    Err(EditError::InvalidTarget)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::NodeKind;
    use crate::model::cst::source::SourceBuf;
    use crate::model::facts::FactMask;

    #[test]
    fn xml_lib_roundtrip_ns_and_ordered_markup_tape() {
        let raw = b"<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!-- prolog -->\n<root xmlns=\"http://d\" xmlns:a=\"http://u\" x=\"1\" a:x=\"2\">\n  <item id='1'>a &amp; b</item>\n  <item id='2'><![CDATA[x < y]]></item>\n</root>\n";
        let tree = parse_xml_cst(SourceBuf::from_utf8(raw.to_vec()).unwrap()).unwrap();
        assert_eq!(tree.render(), raw);
        let (tape, facts, prov) = project_xml_tape(&tree).unwrap();
        assert_eq!(tape.nodes().len(), prov.len());
        let facts = facts.expect("xml facts");
        assert!(
            facts
                .mask()
                .contains(FactMask::XML_ATTR | FactMask::XML_NAMESPACE | FactMask::XML_CDATA)
        );
        assert_eq!(tape.nodes()[0].kind(), Some(NodeKind::Element));
        assert!(
            tape.nodes()
                .iter()
                .any(|n| n.kind() == Some(NodeKind::Attr))
        );
        assert!(
            tape.nodes()
                .iter()
                .any(|n| n.kind() == Some(NodeKind::Text))
        );
        let (json, dropped) = convert_xml_to_json(&tree).unwrap();
        assert!(dropped.contains(FactMask::XML_ATTR | FactMask::XML_NAMESPACE));
        let json_s = core::str::from_utf8(&json).unwrap();
        assert!(json_s.contains("\"item\": [\"a & b\", \"x < y\"]"));
    }

    #[test]
    fn xml_lib_namespace_fixup_move() {
        let raw = b"<root xmlns:a=\"http://a\">\n  <src xmlns:b=\"http://b\">\n    <b:item a:k=\"1\"/>\n  </src>\n  <dst xmlns=\"http://d\" xmlns:b=\"http://other\"/>\n</root>\n";
        let drv = xml_driver();
        let mut tree = drv
            .parse(SourceBuf::from_utf8(raw.to_vec()).unwrap())
            .unwrap();
        let doc = drv.root_value_node(&tree).unwrap();
        let root = drv
            .resolve_step(
                &mut tree,
                doc,
                crate::model::cst::driver::EditStep::Key("root"),
            )
            .unwrap();
        let src = drv
            .resolve_step(
                &mut tree,
                root,
                crate::model::cst::driver::EditStep::Key("src"),
            )
            .unwrap();
        let item = drv
            .resolve_step(
                &mut tree,
                src,
                crate::model::cst::driver::EditStep::Key("b:item"),
            )
            .unwrap();
        let dst = drv
            .resolve_step(
                &mut tree,
                root,
                crate::model::cst::driver::EditStep::Key("dst"),
            )
            .unwrap();
        drv.move_node(
            &mut tree,
            ChildId::node(item).unwrap(),
            ChildId::node(dst).unwrap(),
            crate::model::cst::driver::Position::Last,
            crate::model::cst::trivia::CommentPolicy::PreserveDetached,
        )
        .unwrap();
        let out = alloc::string::String::from_utf8(tree.render()).unwrap();
        assert!(out.contains("xmlns:b=\"http://b\""), "{out}");
        let reparsed = parse_xml_cst(SourceBuf::from_utf8(out.into_bytes()).unwrap()).unwrap();
        assert_eq!(reparsed.render(), tree.render());
    }
}
