//! Lossless XML 1.0 + Namespaces CST parser, document-order markup `TreeTape` projector,
//! namespace fixup pass, and byte-preserving edit driver.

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
use crate::model::cst::helpers::{detect_indent_step_in, eol_len};
use crate::model::cst::layout::{EditError, QuoteStyle};
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TokenId};
use crate::model::cst::trivia::{detect_indent, leading_indent_bytes};
use crate::model::cst::{SyntaxKind, TokenKind};
use crate::model::hex_nibble;

pub use format::convert_xml_to_json;
pub use layout::{XmlAttrList, XmlElement};
pub use parse::{parse_xml_cst, parse_xml_cst_with_depth};
pub use project::{project_xml_tape, xml_tape_to_json_bytes};

/// Maximum XML element nesting depth enforced across parser, projector, builder, and editor.
pub const MAX_XML_DEPTH: usize = 256;

/// XML 1.0 + Namespaces format adapter for lossless CST parsing, projection, and editing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct XmlCstAdapter;

const XML_DRIVER: XmlCstAdapter = XmlCstAdapter;

#[inline]
pub(crate) fn xml_driver() -> &'static dyn CstEditDriver {
    &XML_DRIVER
}

#[inline]
pub(crate) const fn is_xml_char(c: char) -> bool {
    matches!(c as u32, 0x09 | 0x0A | 0x0D | 0x20..=0xD7FF | 0xE000..=0xFFFD | 0x10000..=0x10FFFF)
}

#[inline]
pub(crate) const fn is_ncname_start_char(c: char) -> bool {
    matches!(
        c as u32,
        0x41..=0x5A | 0x5F | 0x61..=0x7A | 0xC0..=0xD6 | 0xD8..=0xF6 | 0xF8..=0x2FF
            | 0x370..=0x37D | 0x37F..=0x1FFF | 0x200C..=0x200D | 0x2070..=0x218F
            | 0x2C00..=0x2FEF | 0x3001..=0xD7FF | 0xF900..=0xFDCF | 0xFDF0..=0xFFFD
            | 0x10000..=0xEFFFF
    )
}

#[inline]
pub(crate) const fn is_ncname_char(c: char) -> bool {
    is_ncname_start_char(c)
        || matches!(c as u32, 0x2D | 0x2E | 0x30..=0x39 | 0xB7 | 0x0300..=0x036F | 0x203F..=0x2040)
}

pub(crate) fn is_valid_ncname(s: &str) -> bool {
    let mut chars = s.chars();
    chars.next().is_some_and(is_ncname_start_char) && chars.all(is_ncname_char)
}

pub(crate) fn is_valid_qname(s: &str) -> bool {
    match s.split_once(':') {
        Some((p, l)) => is_valid_ncname(p) && is_valid_ncname(l),
        None => is_valid_ncname(s),
    }
}

pub(crate) fn validate_xml_comment(body: &str) -> Result<(), EditError> {
    if body.contains("--") || body.ends_with('-') || !body.chars().all(is_xml_char) {
        return Err(EditError::BadXmlComment);
    }
    Ok(())
}

pub(crate) fn validate_xml_pi(target: &str, data: &str) -> Result<(), EditError> {
    if !is_valid_ncname(target) || target.eq_ignore_ascii_case("xml") {
        return Err(EditError::BadName);
    }
    if data.contains("?>") || !data.chars().all(is_xml_char) {
        return Err(EditError::UnspellableValue);
    }
    Ok(())
}

#[inline]
pub(crate) const fn is_xml_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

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
        _ if body.starts_with(b"#") => {
            let (digits, radix) = match body.strip_prefix(b"#x") {
                Some(d) => (d, 16u32),
                None => (&body[1..], 10u32),
            };
            if digits.is_empty() {
                return Err(EditError::SyntaxError);
            }
            let mut val = 0u32;
            for &b in digits {
                let d = u32::from(hex_nibble(b));
                if d >= radix {
                    return Err(EditError::SyntaxError);
                }
                val = val
                    .checked_mul(radix)
                    .and_then(|v| v.checked_add(d))
                    .filter(|&v| v <= 0x10_FFFF)
                    .ok_or(EditError::SyntaxError)?;
            }
            char::from_u32(val)
                .filter(|&c| is_xml_char(c))
                .ok_or(EditError::SyntaxError)?
        }
        _ => return Err(EditError::SyntaxError),
    };
    Ok((ch, semi + 1))
}

fn decode_xml_into(raw: &[u8], is_attr: bool, out: &mut Vec<u8>) -> Result<(), EditError> {
    let (mut i, mut tmp) = (0, [0u8; 4]);
    while i < raw.len() {
        match raw[i] {
            b'&' => {
                let (ch, len) = decode_xml_ref(&raw[i..])?;
                out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                i += len;
            }
            b'\r' => {
                out.push(if is_attr { b' ' } else { b'\n' });
                i += eol_len(raw, i);
            }
            b'\n' | b'\t' if is_attr => {
                out.push(b' ');
                i += 1;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    Ok(())
}

pub(crate) fn decode_xml_text_into(raw: &[u8], out: &mut Vec<u8>) -> Result<(), EditError> {
    decode_xml_into(raw, false, out)
}

pub(crate) fn decode_xml_cdata_into(inner: &[u8], out: &mut Vec<u8>) {
    let mut i = 0;
    while i < inner.len() {
        if inner[i] == b'\r' {
            out.push(b'\n');
            i += eol_len(inner, i);
        } else {
            out.push(inner[i]);
            i += 1;
        }
    }
}

#[inline]
pub(crate) fn decode_xml_attr(raw: &[u8]) -> Result<Cow<'_, [u8]>, EditError> {
    if !raw
        .iter()
        .any(|&b| matches!(b, b'&' | b'\r' | b'\n' | b'\t'))
    {
        return Ok(Cow::Borrowed(raw));
    }
    let mut out = Vec::with_capacity(raw.len());
    decode_xml_into(raw, true, &mut out)?;
    Ok(Cow::Owned(out))
}

fn escape_xml_chars(s: &str, quote: Option<u8>, out: &mut Vec<u8>) -> Result<(), EditError> {
    let mut buf = [0u8; 4];
    for ch in s.chars() {
        if !is_xml_char(ch) {
            return Err(EditError::UnspellableValue);
        }
        let esc: Option<&[u8]> = match ch {
            '&' => Some(b"&amp;"),
            '<' => Some(b"&lt;"),
            '>' => Some(b"&gt;"),
            '\r' => Some(b"&#13;"),
            '"' if quote == Some(b'"') => Some(b"&quot;"),
            '\'' if quote == Some(b'\'') => Some(b"&apos;"),
            '\n' if quote.is_some() => Some(b"&#10;"),
            '\t' if quote.is_some() => Some(b"&#9;"),
            _ => None,
        };
        if let Some(e) = esc {
            out.extend_from_slice(e);
        } else {
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    Ok(())
}

pub(crate) fn escape_xml_text(s: &str, out: &mut Vec<u8>) -> Result<(), EditError> {
    escape_xml_chars(s, None, out)
}

pub(crate) fn escape_xml_attr(
    s: &str,
    quote: QuoteStyle,
    out: &mut Vec<u8>,
) -> Result<(), EditError> {
    let q = quote.byte();
    out.push(q);
    escape_xml_chars(s, Some(q), out)?;
    out.push(q);
    Ok(())
}

/// Returns the unique root [`SyntaxKind::XML_ELEMENT`] node of an XML CST.
#[must_use]
pub fn root_element(tree: &CstTree) -> Option<NodeId> {
    let root = tree.root();
    match tree.kind_of(root)? {
        SyntaxKind::XML_DOCUMENT => tree.children_of(root).iter().find_map(|c| {
            c.as_node()
                .filter(|&n| tree.is_kind(n, SyntaxKind::XML_ELEMENT))
        }),
        SyntaxKind::XML_ELEMENT => Some(root),
        _ => None,
    }
}

fn tag_ident_token(tree: &CstTree, tag: NodeId) -> Option<TokenId> {
    tree.children_of(tag).iter().find_map(|c| {
        c.as_token()
            .filter(|&t| tree.is_tok_kind(t, TokenKind::IDENT))
    })
}

pub(crate) fn element_open_name_token(tree: &CstTree, elem: NodeId) -> Option<TokenId> {
    tag_ident_token(tree, XmlElement::tag_node(tree, elem)?)
}

pub(crate) fn element_tag_name(tree: &CstTree, elem: NodeId) -> Option<&[u8]> {
    Some(tree.token_bytes(element_open_name_token(tree, elem)?))
}

pub(crate) fn element_close_tag(tree: &CstTree, elem: NodeId) -> Option<NodeId> {
    tree.children_of(elem).iter().rev().find_map(|c| {
        c.as_node()
            .filter(|&n| tree.is_kind(n, SyntaxKind::XML_CLOSE_TAG))
    })
}

pub(crate) fn element_close_name_token(tree: &CstTree, elem: NodeId) -> Option<TokenId> {
    tag_ident_token(tree, element_close_tag(tree, elem)?)
}

pub(crate) fn attr_name_bytes(tree: &CstTree, attr: NodeId) -> Option<&[u8]> {
    tree.is_kind(attr, SyntaxKind::XML_ATTR)
        .then(|| tree.first_token(attr))
        .flatten()
        .map(|t| tree.token_bytes(t))
}

pub(crate) fn attr_value_token(tree: &CstTree, attr: NodeId) -> Option<TokenId> {
    tree.is_kind(attr, SyntaxKind::XML_ATTR)
        .then(|| {
            tree.last_token(attr)
                .filter(|&t| tree.is_tok_kind(t, TokenKind::STRING))
        })
        .flatten()
}

pub(crate) fn attr_raw_value_bytes(tree: &CstTree, attr: NodeId) -> Option<&[u8]> {
    let raw = tree.token_bytes(attr_value_token(tree, attr)?);
    (raw.len() >= 2 && matches!(raw[0], b'"' | b'\'') && raw[0] == raw[raw.len() - 1])
        .then(|| &raw[1..raw.len() - 1])
}

pub(crate) fn element_attrs(tree: &CstTree, elem: NodeId) -> Vec<NodeId> {
    let Some(tag) = XmlElement::tag_node(tree, elem) else {
        return Vec::new();
    };
    tree.children_of(tag)
        .iter()
        .filter_map(|c| {
            c.as_node()
                .filter(|&n| tree.is_kind(n, SyntaxKind::XML_ATTR))
        })
        .collect()
}

pub(crate) fn same_name_siblings(
    tree: &CstTree,
    elem: NodeId,
) -> Option<(NodeId, Vec<(usize, NodeId)>)> {
    let parent = tree.parent_of(elem);
    if !tree.is_kind(parent, SyntaxKind::XML_ELEMENT) {
        return None;
    }
    let name = element_tag_name(tree, elem)?;
    let list = XmlElement::child_elements(tree, parent)
        .filter(|&(_, cid)| element_tag_name(tree, cid) == Some(name))
        .collect();
    Some((parent, list))
}

pub(crate) fn element_depth(tree: &CstTree, mut elem: NodeId) -> usize {
    let mut depth = 0usize;
    while !elem.is_none() {
        if tree.is_kind(elem, SyntaxKind::XML_ELEMENT) {
            depth += 1;
        }
        elem = tree.parent_of(elem);
    }
    depth
}

pub(crate) fn subtree_height(tree: &CstTree, elem: NodeId) -> usize {
    let (mut max_h, mut stack) = (0usize, vec![(elem, 1usize)]);
    while let Some((nid, h)) = stack.pop() {
        max_h = max_h.max(h);
        stack.extend(XmlElement::child_elements(tree, nid).map(|(_, c)| (c, h + 1)));
    }
    max_h
}

pub(crate) fn detect_indent_step(tree: &CstTree, elem: NodeId) -> Vec<u8> {
    detect_indent_step_in(
        tree,
        elem,
        |t, n| t.is_kind(n, SyntaxKind::XML_ELEMENT),
        leading_indent_bytes,
    )
}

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

pub(crate) fn split_pi_token(raw: &[u8]) -> Option<(&[u8], &[u8])> {
    let inner = raw.strip_prefix(b"<?")?.strip_suffix(b"?>")?;
    let t_end = inner
        .iter()
        .position(|&b| is_xml_ws(b))
        .unwrap_or(inner.len());
    let rest = &inner[t_end..];
    let d_start = rest
        .iter()
        .position(|&b| !is_xml_ws(b))
        .unwrap_or(rest.len());
    Some((&inner[..t_end], &rest[d_start..]))
}

pub(crate) fn resolve_element_node(tree: &CstTree, cid: ChildId) -> Result<NodeId, EditError> {
    let nid = match (
        cid.as_node(),
        cid.as_token().and_then(|t| tree.find_token_parent(t)),
    ) {
        (Some(n), _) | (None, Some(n)) => n,
        _ => return Err(EditError::InvalidTarget),
    };
    match tree.kind_of(nid).ok_or(EditError::InvalidTarget)? {
        SyntaxKind::XML_ELEMENT => Ok(nid),
        SyntaxKind::XML_OPEN_TAG | SyntaxKind::XML_EMPTY_TAG | SyntaxKind::XML_CLOSE_TAG => {
            let p = tree.parent_of(nid);
            tree.is_kind(p, SyntaxKind::XML_ELEMENT)
                .then_some(p)
                .ok_or(EditError::InvalidTarget)
        }
        _ => Err(EditError::InvalidTarget),
    }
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
                .contains(FactMask::XML_NAMESPACE | FactMask::XML_CDATA)
        );
        assert!(
            !facts
                .mask()
                .intersects(FactMask::XML_ATTR | FactMask::COMMENT | FactMask::XML_PI)
        );
        assert_eq!(tape.nodes()[0].kind(), Some(NodeKind::Document));
        assert_eq!(tape.nodes()[1].kind(), Some(NodeKind::Comment));
        assert_eq!(
            tape.raw_bytes(tape.nodes()[1]),
            Some(b" prolog ".as_slice())
        );
        assert_eq!(tape.nodes()[2].kind(), Some(NodeKind::Element));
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
        assert!(dropped.contains(FactMask::XML_ATTR | FactMask::XML_NAMESPACE | FactMask::COMMENT));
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
