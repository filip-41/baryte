//! Constant-RAM streaming token-level HTML rewriter (`lol_html`-style) with CSS-like element
//! selector matching and byte-exact preservation of untouched regions (`no_std + alloc`, zero
//! `unsafe`).

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use super::arena::NameIndex;
use super::atoms::{
    Namespace, TagAtom, is_mathml_text_integration_point, is_special_foreign, meta,
};
use super::entities::decode_entities_into;
use super::tokenizer::{is_html_ws, is_script_delim_tag, is_tag_delimiter};
use super::write::{
    is_valid_html_attr_name, is_valid_html_tag_name, write_html_escaped, write_html_escaped_all,
};
use crate::host::{ByteWrite, IoError};

/// Default maximum open-element nesting depth tracked by [`HtmlRewriter`].
pub const DEFAULT_REWRITER_MAX_DEPTH: usize = 512;

/// Default maximum unclosed-token carry buffer size (`1 MiB`) for [`HtmlRewriter`].
pub const DEFAULT_REWRITER_MAX_BUFFER_BYTES: usize = 1024 * 1024;

const MAX_SELECTOR_PARTS: usize = 64;

/// Content insertion mode for [`RewriterElement`] mutation methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentType {
    /// Insert bytes as raw HTML markup without escaping.
    Html,
    /// Escape `&`, `<`, and `>` so the inserted string renders as literal text.
    Text,
}

/// Error returned by [`HtmlRewriter`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum RewriterError {
    /// Invalid CSS selector syntax in a handler registration.
    InvalidSelector(String),
    /// Element nesting exceeded `max_depth`.
    DepthExceeded,
    /// An unclosed tag/comment/DOCTYPE exceeded `max_buffer_bytes`.
    BufferExceeded,
    /// Output sink I/O error.
    Io(IoError),
    /// A user element callback returned an error message.
    Handler(String),
    /// Rewriter already finished via [`HtmlRewriter::end`].
    AlreadyEnded,
}

impl fmt::Display for RewriterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSelector(msg) => write!(f, "invalid rewriter selector: {msg}"),
            Self::DepthExceeded => f.write_str("HTML rewriter nesting depth limit exceeded"),
            Self::BufferExceeded => f.write_str("HTML rewriter token buffer limit exceeded"),
            Self::Io(e) => write!(f, "HTML rewriter I/O error: {e}"),
            Self::Handler(msg) => write!(f, "HTML rewriter handler error: {msg}"),
            Self::AlreadyEnded => f.write_str("HTML rewriter already ended"),
        }
    }
}

impl core::error::Error for RewriterError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<IoError> for RewriterError {
    #[inline]
    fn from(err: IoError) -> Self {
        Self::Io(err)
    }
}

/// Element callback type invoked whenever a start tag matches a registered selector.
pub type ElementHandler<'h> =
    Box<dyn FnMut(&mut RewriterElement) -> Result<(), RewriterError> + 'h>;

/// Configuration for [`HtmlRewriter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RewriterConfig {
    /// Maximum element stack depth (default [`DEFAULT_REWRITER_MAX_DEPTH`]).
    pub max_depth: usize,
    /// Maximum buffered bytes for an incomplete streaming token (default [`DEFAULT_REWRITER_MAX_BUFFER_BYTES`]).
    pub max_buffer_bytes: usize,
}

impl Default for RewriterConfig {
    #[inline]
    fn default() -> Self {
        Self {
            max_depth: DEFAULT_REWRITER_MAX_DEPTH,
            max_buffer_bytes: DEFAULT_REWRITER_MAX_BUFFER_BYTES,
        }
    }
}

// ================================================================================================
// Compact Streaming CSS Selector Compiler & O(P * D) Matcher
// ================================================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AttrOp {
    Exists,
    Exact,
    Word,
    DashPrefix,
    Prefix,
    Suffix,
    Substring,
}

const ATTR_OPS: &[(&str, AttrOp)] = &[
    ("~=", AttrOp::Word),
    ("|=", AttrOp::DashPrefix),
    ("^=", AttrOp::Prefix),
    ("$=", AttrOp::Suffix),
    ("*=", AttrOp::Substring),
    ("=", AttrOp::Exact),
];

#[derive(Debug, Clone)]
struct AttrMatch {
    name_lower: String,
    op: AttrOp,
    value: String,
    case_insensitive: bool,
}

#[derive(Debug, Clone, Default)]
struct CompoundSelector {
    tag_lower: Option<String>,
    id: Option<String>,
    classes: Vec<String>,
    attrs: Vec<AttrMatch>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Combinator {
    Descendant,
    Child,
}

#[derive(Debug, Clone)]
struct ComplexSelector(Vec<(Option<Combinator>, CompoundSelector)>);

#[derive(Debug, Clone)]
struct SelectorList(Vec<ComplexSelector>);

#[inline]
fn bad_sel(msg: impl Into<String>) -> RewriterError {
    RewriterError::InvalidSelector(msg.into())
}

fn skip_css_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
}

fn take_css_ident(s: &str, pos: &mut usize) -> String {
    let (bytes, start) = (s.as_bytes(), *pos);
    while *pos < bytes.len()
        && (bytes[*pos].is_ascii_alphanumeric()
            || matches!(bytes[*pos], b'-' | b'_' | b':')
            || bytes[*pos] >= 0x80)
    {
        *pos += 1;
    }
    String::from(&s[start..*pos])
}

fn parse_selector_list(input: &str) -> Result<SelectorList, RewriterError> {
    let (bytes, mut list, mut pos) = (input.as_bytes(), Vec::new(), 0);
    loop {
        skip_css_ws(bytes, &mut pos);
        if pos >= bytes.len() {
            return (!list.is_empty())
                .then_some(SelectorList(list))
                .ok_or_else(|| bad_sel("empty selector"));
        }
        list.push(parse_complex_selector(input, &mut pos)?);
        skip_css_ws(bytes, &mut pos);
        if pos < bytes.len() {
            if bytes[pos] != b',' {
                return Err(bad_sel(alloc::format!(
                    "unexpected '{}' at byte {pos}",
                    bytes[pos] as char
                )));
            }
            pos += 1;
            skip_css_ws(bytes, &mut pos);
            if pos >= bytes.len() {
                return Err(bad_sel("trailing comma"));
            }
        }
    }
}

fn parse_complex_selector(s: &str, pos: &mut usize) -> Result<ComplexSelector, RewriterError> {
    let bytes = s.as_bytes();
    let mut parts = alloc::vec![(None, parse_compound_selector(s, pos)?)];
    loop {
        let before = *pos;
        skip_css_ws(bytes, pos);
        if *pos >= bytes.len() || bytes[*pos] == b',' {
            break;
        }
        let comb = if bytes[*pos] == b'>' {
            *pos += 1;
            skip_css_ws(bytes, pos);
            Combinator::Child
        } else if *pos > before {
            Combinator::Descendant
        } else {
            return Err(bad_sel(alloc::format!("unexpected token at byte {}", *pos)));
        };
        if parts.len() >= MAX_SELECTOR_PARTS {
            return Err(bad_sel("selector exceeds maximum depth"));
        }
        parts.push((Some(comb), parse_compound_selector(s, pos)?));
    }
    Ok(ComplexSelector(parts))
}

fn parse_compound_selector(s: &str, pos: &mut usize) -> Result<CompoundSelector, RewriterError> {
    let (bytes, mut c, mut any) = (s.as_bytes(), CompoundSelector::default(), false);
    if let Some(&b) = bytes.get(*pos)
        && (b == b'*' || b.is_ascii_alphabetic() || b == b'_')
    {
        if b == b'*' {
            *pos += 1;
        } else {
            c.tag_lower = Some(take_css_ident(s, pos).to_ascii_lowercase());
        }
        any = true;
    }
    while let Some(&b) = bytes.get(*pos) {
        match b {
            b'#' | b'.' => {
                *pos += 1;
                let ident = take_css_ident(s, pos);
                if ident.is_empty() {
                    return Err(bad_sel(if b == b'#' {
                        "expected id"
                    } else {
                        "expected class"
                    }));
                }
                if b == b'#' {
                    c.id = Some(ident);
                } else {
                    c.classes.push(ident);
                }
            }
            b'[' => c.attrs.push(parse_attr_selector(s, pos)?),
            _ => break,
        }
        any = true;
    }
    any.then_some(c)
        .ok_or_else(|| bad_sel(alloc::format!("expected simple selector at byte {}", *pos)))
}

fn parse_attr_selector(s: &str, pos: &mut usize) -> Result<AttrMatch, RewriterError> {
    let bytes = s.as_bytes();
    *pos += 1;
    skip_css_ws(bytes, pos);
    let name = take_css_ident(s, pos);
    if name.is_empty() {
        return Err(bad_sel("expected attr name"));
    }
    let name_lower = name.to_ascii_lowercase();
    skip_css_ws(bytes, pos);
    if bytes.get(*pos) == Some(&b']') {
        *pos += 1;
        return Ok(AttrMatch {
            name_lower,
            op: AttrOp::Exists,
            value: String::new(),
            case_insensitive: false,
        });
    }
    let Some(&(tok, op)) = ATTR_OPS.iter().find(|&&(t, _)| s[*pos..].starts_with(t)) else {
        return Err(bad_sel("expected attr op"));
    };
    *pos += tok.len();
    skip_css_ws(bytes, pos);
    if let Some(q @ (b'"' | b'\'')) = bytes.get(*pos).copied() {
        *pos += 1;
        let mut out = String::new();
        while *pos < bytes.len() {
            if bytes[*pos] == q {
                *pos += 1;
                return finish_attr(bytes, pos, name_lower, op, out);
            }
            if bytes[*pos] == b'\\' && *pos + 1 < bytes.len() {
                *pos += 1;
            }
            let ch = s[*pos..].chars().next().expect("utf8");
            out.push(ch);
            *pos += ch.len_utf8();
        }
        return Err(bad_sel("unterminated quote"));
    }
    let start = *pos;
    while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() && bytes[*pos] != b']' {
        *pos += 1;
    }
    finish_attr(bytes, pos, name_lower, op, String::from(&s[start..*pos]))
}

fn finish_attr(
    bytes: &[u8],
    pos: &mut usize,
    name_lower: String,
    op: AttrOp,
    value: String,
) -> Result<AttrMatch, RewriterError> {
    skip_css_ws(bytes, pos);
    let mut case_insensitive = false;
    if matches!(bytes.get(*pos), Some(b'i' | b'I' | b's' | b'S')) {
        case_insensitive = matches!(bytes[*pos], b'i' | b'I');
        *pos += 1;
        skip_css_ws(bytes, pos);
    }
    if bytes.get(*pos) != Some(&b']') {
        return Err(bad_sel("expected ']'"));
    }
    *pos += 1;
    Ok(AttrMatch {
        name_lower,
        op,
        value,
        case_insensitive,
    })
}

#[inline]
fn bytes_eq(a: &[u8], b: &[u8], ci: bool) -> bool {
    if ci {
        a.eq_ignore_ascii_case(b)
    } else {
        a == b
    }
}

#[inline]
fn find_attr<'a>(attrs: &'a [(String, String)], name: &str) -> Option<&'a str> {
    attrs
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

fn match_compound(sel: &CompoundSelector, tag_lower: &str, attrs: &[(String, String)]) -> bool {
    if sel.tag_lower.as_deref().is_some_and(|w| w != tag_lower) {
        return false;
    }
    if let Some(ref want_id) = sel.id
        && find_attr(attrs, "id") != Some(want_id.as_str())
    {
        return false;
    }
    if !sel.classes.is_empty() {
        let Some(cls) = find_attr(attrs, "class") else {
            return false;
        };
        if sel
            .classes
            .iter()
            .any(|w| !cls.split_ascii_whitespace().any(|t| t == w))
        {
            return false;
        }
    }
    for am in &sel.attrs {
        let Some(v) = find_attr(attrs, &am.name_lower) else {
            return false;
        };
        let (vb, nb, ci) = (v.as_bytes(), am.value.as_bytes(), am.case_insensitive);
        let ok = match am.op {
            AttrOp::Exists => true,
            AttrOp::Exact => bytes_eq(vb, nb, ci),
            AttrOp::Word => {
                !nb.is_empty()
                    && v.split_ascii_whitespace()
                        .any(|w| bytes_eq(w.as_bytes(), nb, ci))
            }
            AttrOp::DashPrefix => {
                bytes_eq(vb, nb, ci)
                    || (vb.len() > nb.len()
                        && vb[nb.len()] == b'-'
                        && bytes_eq(&vb[..nb.len()], nb, ci))
            }
            AttrOp::Prefix => {
                !nb.is_empty() && vb.len() >= nb.len() && bytes_eq(&vb[..nb.len()], nb, ci)
            }
            AttrOp::Suffix => {
                !nb.is_empty()
                    && vb.len() >= nb.len()
                    && bytes_eq(&vb[vb.len() - nb.len()..], nb, ci)
            }
            AttrOp::Substring => {
                !nb.is_empty() && vb.windows(nb.len()).any(|w| bytes_eq(w, nb, ci))
            }
        };
        if !ok {
            return false;
        }
    }
    true
}

/// Iterative O(P * D) ancestor matcher: splits the selector into maximal `>` child-chains
/// separated by ` ` descendant combinators and greedily matches each chain at its rightmost
/// valid position (monotonicity guarantees optimality with zero backtracking or allocation).
fn match_ancestors(sel: &ComplexSelector, ancestors: &[OpenFrame]) -> bool {
    let parts = &sel.0;
    let (mut part_idx, mut limit) = (parts.len() - 1, ancestors.len());
    while part_idx > 0 {
        let comb = parts[part_idx].0.expect("combinator");
        let seg_end = part_idx - 1;
        let mut seg_start = seg_end;
        while seg_start > 0 && parts[seg_start].0 == Some(Combinator::Child) {
            seg_start -= 1;
        }
        let seg_len = seg_end - seg_start + 1;
        if limit < seg_len {
            return false;
        }
        let matches_at = |end_excl: usize| -> bool {
            (0..seg_len).all(|k| {
                let f = &ancestors[end_excl - seg_len + k];
                match_compound(&parts[seg_start + k].1, &f.tag_lower, &f.attrs)
            })
        };
        match comb {
            Combinator::Child => {
                if !matches_at(limit) {
                    return false;
                }
                limit -= seg_len;
            }
            Combinator::Descendant => {
                let Some(found_end) = (seg_len..=limit).rev().find(|&e| matches_at(e)) else {
                    return false;
                };
                limit = found_end - seg_len;
            }
        }
        part_idx = seg_start;
    }
    true
}

impl SelectorList {
    fn matches(
        &self,
        ancestors: &[OpenFrame],
        cur_tag: &str,
        cur_attrs: &[(String, String)],
    ) -> bool {
        self.0.iter().any(|c| {
            let last = c.0.len() - 1;
            match_compound(&c.0[last].1, cur_tag, cur_attrs) && match_ancestors(c, ancestors)
        })
    }
}

// ================================================================================================
// Element Handle & Mutation Buffer
// ================================================================================================

macro_rules! push_ins_methods {
    ($($(#[$doc:meta])* $name:ident),* $(,)?) => {$(
        $(#[$doc])*
        pub fn $name(&mut self, content: &str, kind: ContentType) {
            self.$name.push((String::from(content), kind));
        }
    )*};
}

type Insertion = (String, ContentType);

/// Mutable view of a matched HTML element inside an [`HtmlRewriter`] callback.
#[derive(Debug, Default)]
pub struct RewriterElement {
    tag_name: String,
    attrs: Vec<(String, String)>,
    is_void: bool,
    self_closing: bool,
    in_foreign: bool,
    dirty_tag: bool,
    before: Vec<Insertion>,
    after: Vec<Insertion>,
    prepend: Vec<Insertion>,
    append: Vec<Insertion>,
    inner_override: Option<Insertion>,
    replace_override: Option<Insertion>,
    removed: bool,
    remove_keep_content: bool,
    invalid_mutation: Option<&'static str>,
}

impl RewriterElement {
    crate::model::ref_getters! {
        /// Returns the element's current lowercased tag name.
        fn tag_name -> &str = |s| &s.tag_name;
        /// Returns `true` if this element is a standard HTML5 void element.
        fn is_void -> bool = |s| s.is_void;
        /// Returns `true` if the start tag ended with `/>`.
        fn is_self_closing -> bool = |s| s.self_closing;
        /// Returns all current `(name, value)` attribute pairs.
        fn attributes -> &[(String, String)] = |s| &s.attrs;
    }

    /// Renames this element's start and matching end tags.
    pub fn set_tag_name(&mut self, name: &str) {
        if !is_valid_html_tag_name(name.as_bytes()) {
            self.invalid_mutation = Some("invalid HTML tag name in rewriter");
            return;
        }
        self.tag_name = String::from(name);
        self.dirty_tag = true;
    }

    /// Returns the decoded value of attribute `name` (ASCII case-insensitive), if present.
    #[must_use]
    pub fn get_attribute(&self, name: &str) -> Option<&str> {
        find_attr(&self.attrs, name)
    }

    /// Returns `true` if attribute `name` (ASCII case-insensitive) is present.
    #[must_use]
    pub fn has_attribute(&self, name: &str) -> bool {
        self.get_attribute(name).is_some()
    }

    /// Sets attribute `name` to `value`, preserving camelCase inside foreign SVG/MathML elements.
    pub fn set_attribute(&mut self, name: &str, value: &str) {
        if !is_valid_html_attr_name(name.as_bytes()) {
            self.invalid_mutation = Some("invalid HTML attribute name in rewriter");
            return;
        }
        self.dirty_tag = true;
        let key = if self.in_foreign {
            String::from(name)
        } else {
            name.to_ascii_lowercase()
        };
        if let Some((k, v)) = self
            .attrs
            .iter_mut()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
        {
            if self.in_foreign {
                *k = key;
            }
            *v = String::from(value);
        } else {
            self.attrs.push((key, String::from(value)));
        }
    }

    /// Removes attribute `name` (ASCII case-insensitive) if present.
    pub fn remove_attribute(&mut self, name: &str) {
        let before = self.attrs.len();
        self.attrs.retain(|(k, _)| !k.eq_ignore_ascii_case(name));
        self.dirty_tag |= self.attrs.len() != before;
    }

    push_ins_methods!(
        /// Inserts `content` immediately before the element's start tag.
        before,
        /// Inserts `content` immediately after the element's end tag (or after a void start tag).
        after,
        /// Inserts `content` immediately after the element's start tag (before existing children).
        prepend,
        /// Inserts `content` immediately before the element's closing tag (after existing children).
        append,
    );

    /// Replaces the element's inner children with `content`, preserving its start and end tags.
    pub fn set_inner_content(&mut self, content: &str, kind: ContentType) {
        self.inner_override = Some((String::from(content), kind));
    }

    /// Replaces the entire element (start tag, children, and end tag) with `content`.
    pub fn replace(&mut self, content: &str, kind: ContentType) {
        self.replace_override = Some((String::from(content), kind));
        self.removed = true;
        self.remove_keep_content = false;
    }

    /// Removes the entire element and all of its descendant content.
    pub fn remove(&mut self) {
        self.removed = true;
        self.remove_keep_content = false;
        self.replace_override = None;
    }

    /// Removes the element's start and end tags while preserving its inner content verbatim.
    pub fn remove_and_keep_content(&mut self) {
        self.removed = true;
        self.remove_keep_content = true;
        self.replace_override = None;
    }
}

// ================================================================================================
// Streaming Rewriter State Machine
// ================================================================================================

struct RegisteredHandler<'h> {
    selector: SelectorList,
    handler: ElementHandler<'h>,
}

struct OpenFrame {
    atom: TagAtom,
    tag_lower: String,
    attrs: Vec<(String, String)>,
    ns: Namespace,
    html_integration: bool,
    renamed_tag: Option<String>,
    append: Vec<Insertion>,
    after: Vec<Insertion>,
    suppress_inner: bool,
    suppress_end_tag: bool,
}

impl OpenFrame {
    fn plain(
        atom: TagAtom,
        tag_lower: String,
        attrs: Vec<(String, String)>,
        ns: Namespace,
        html_integration: bool,
    ) -> Self {
        Self {
            atom,
            tag_lower,
            attrs,
            ns,
            html_integration,
            renamed_tag: None,
            append: Vec::new(),
            after: Vec::new(),
            suppress_inner: false,
            suppress_end_tag: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawScanMode {
    Data,
    Rawtext,
    ScriptData,
    Rcdata,
    Plaintext,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TagScanState {
    TagName,
    BeforeName,
    Name,
    AfterName,
    BeforeVal,
    UnquotedVal,
    QuotedVal(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PendingScan {
    None,
    Start,
    BangPrefix,
    Gt(usize),
    Comment(usize),
    Cdata(usize),
    Tag {
        is_end: bool,
        offset: usize,
        state: TagScanState,
    },
    RawPrefix,
    RawEndTag {
        offset: usize,
        state: TagScanState,
    },
}

/// Constant-RAM streaming token-level HTML rewriter.
pub struct HtmlRewriter<'h, W: ByteWrite> {
    config: RewriterConfig,
    scripting: bool,
    sink: W,
    handlers: Vec<RegisteredHandler<'h>>,
    carry: Vec<u8>,
    pending: PendingScan,
    stack: Vec<OpenFrame>,
    suppress_depth: usize,
    raw_mode: RawScanMode,
    raw_end_tag: Vec<u8>,
    script_escaped: bool,
    script_double_escaped: bool,
    ended: bool,
}

impl<'h, W: ByteWrite> HtmlRewriter<'h, W> {
    /// Creates a new [`HtmlRewriter`] writing rewritten HTML bytes to `sink`.
    ///
    /// Scripting is enabled by default so `<noscript>` is scanned as rawtext, matching browsers
    /// and preventing sanitizer/browser parser differentials.
    #[must_use]
    pub fn new(config: RewriterConfig, sink: W) -> Self {
        Self {
            config,
            scripting: true,
            sink,
            handlers: Vec::new(),
            carry: Vec::new(),
            pending: PendingScan::None,
            stack: Vec::with_capacity(32),
            suppress_depth: 0,
            raw_mode: RawScanMode::Data,
            raw_end_tag: Vec::new(),
            script_escaped: false,
            script_double_escaped: false,
            ended: false,
        }
    }

    /// Configures whether `<noscript>` is parsed as rawtext (`true` by default, matching
    /// scripting-enabled browsers).
    #[must_use]
    pub fn with_scripting(mut self, enabled: bool) -> Self {
        self.scripting = enabled;
        self
    }

    /// Sets whether `<noscript>` is parsed as rawtext (`true` by default).
    pub fn set_scripting(&mut self, enabled: bool) -> &mut Self {
        self.scripting = enabled;
        self
    }

    /// Registers an element handler for a CSS-like selector.
    pub fn on_element<F>(&mut self, selector: &str, handler: F) -> Result<&mut Self, RewriterError>
    where
        F: FnMut(&mut RewriterElement) -> Result<(), RewriterError> + 'h,
    {
        self.handlers.push(RegisteredHandler {
            selector: parse_selector_list(selector)?,
            handler: Box::new(handler),
        });
        Ok(self)
    }

    /// Feeds the next chunk of HTML bytes into the streaming rewriter.
    pub fn write(&mut self, mut chunk: &[u8]) -> Result<(), RewriterError> {
        if self.ended {
            return Err(RewriterError::AlreadyEnded);
        }
        if chunk.is_empty() {
            return Ok(());
        }
        while !self.carry.is_empty() && !chunk.is_empty() {
            let old_len = self.carry.len();
            let max_carry = self.config.max_buffer_bytes.saturating_add(1);
            let room = max_carry.saturating_sub(old_len);
            if room == 0 {
                self.carry.clear();
                self.pending = PendingScan::None;
                return Err(RewriterError::BufferExceeded);
            }
            let take = match self.pending {
                PendingScan::RawPrefix => chunk.len().min(32).min(room),
                _ => chunk.len().min(room),
            };
            self.carry
                .try_reserve(take)
                .map_err(|_| RewriterError::BufferExceeded)?;
            self.carry.extend_from_slice(&chunk[..take]);
            let Some(consumed) = self.step_pending_carry(false)? else {
                if self.carry.len() > self.config.max_buffer_bytes {
                    self.carry.clear();
                    self.pending = PendingScan::None;
                    return Err(RewriterError::BufferExceeded);
                }
                chunk = &chunk[take..];
                if chunk.is_empty() {
                    return Ok(());
                }
                continue;
            };
            if consumed >= old_len {
                let used = consumed - old_len;
                self.carry.clear();
                self.pending = PendingScan::None;
                chunk = &chunk[used..];
            } else {
                self.carry.drain(..consumed);
                self.shift_pending(consumed);
                chunk = &chunk[take..];
            }
        }
        if chunk.is_empty() {
            return Ok(());
        }
        let (consumed, pending) = self.process_buffer(chunk, false)?;
        let rem = chunk.len() - consumed;
        if rem > self.config.max_buffer_bytes {
            return Err(RewriterError::BufferExceeded);
        }
        if rem > 0 {
            self.carry
                .try_reserve(rem)
                .map_err(|_| RewriterError::BufferExceeded)?;
            self.carry.extend_from_slice(&chunk[consumed..]);
            self.pending = pending;
        }
        Ok(())
    }

    /// Flushes remaining buffered bytes and returns the underlying sink.
    pub fn end(mut self) -> Result<W, RewriterError> {
        if self.ended {
            return Err(RewriterError::AlreadyEnded);
        }
        self.ended = true;
        if !self.carry.is_empty() {
            if let Some(consumed) = self.step_pending_carry(true)? {
                let tail = core::mem::take(&mut self.carry);
                self.pending = PendingScan::None;
                if consumed < tail.len() {
                    let (more, _) = self.process_buffer(&tail[consumed..], true)?;
                    self.emit_raw(&tail[consumed + more..])?;
                }
            } else {
                let tail = core::mem::take(&mut self.carry);
                self.pending = PendingScan::None;
                self.emit_raw(&tail)?;
            }
        }
        while let Some(frame) = self.stack.pop() {
            self.finish_frame_unclosed(frame)?;
        }
        self.sink.flush()?;
        Ok(self.sink)
    }

    #[inline]
    fn in_noscript_html(&self) -> bool {
        self.stack
            .iter()
            .any(|f| f.ns == Namespace::Html && f.atom == TagAtom::Noscript)
    }

    fn shift_pending(&mut self, consumed: usize) {
        match &mut self.pending {
            PendingScan::Gt(off) | PendingScan::Comment(off) | PendingScan::Cdata(off) => {
                *off = off.saturating_sub(consumed);
            }
            PendingScan::Tag { offset, .. } | PendingScan::RawEndTag { offset, .. } => {
                *offset = offset.saturating_sub(consumed);
            }
            PendingScan::None
            | PendingScan::Start
            | PendingScan::BangPrefix
            | PendingScan::RawPrefix => {}
        }
    }

    fn step_pending_carry(&mut self, is_eof: bool) -> Result<Option<usize>, RewriterError> {
        let carry = core::mem::take(&mut self.carry);
        let res = self.resume_pending(&carry, 0, is_eof);
        self.carry = carry;
        res
    }

    fn pause_prefix(
        &mut self,
        buf: &[u8],
        pos: usize,
        limit: usize,
        is_eof: bool,
        pend: PendingScan,
    ) -> Result<Option<usize>, RewriterError> {
        if is_eof && limit == buf.len() {
            self.emit_raw(&buf[pos..limit])?;
            self.pending = PendingScan::None;
            return Ok(Some(limit));
        }
        if limit < buf.len() {
            return Err(RewriterError::BufferExceeded);
        }
        self.pending = pend;
        Ok(None)
    }

    fn resume_pending(
        &mut self,
        buf: &[u8],
        pos: usize,
        is_eof: bool,
    ) -> Result<Option<usize>, RewriterError> {
        let limit = buf
            .len()
            .min(pos.saturating_add(self.config.max_buffer_bytes));
        let capped_eof = is_eof && limit == buf.len();
        match self.pending {
            PendingScan::None | PendingScan::Start | PendingScan::BangPrefix => {
                self.dispatch_one_data_token(buf, pos, is_eof)
            }
            PendingScan::Gt(rel) => {
                let mut off = pos + rel;
                if let Some(end) = scan_gt_inc(&buf[..limit], &mut off, capped_eof) {
                    self.emit_raw(&buf[pos..end])?;
                    self.pending = PendingScan::None;
                    Ok(Some(end))
                } else if limit < buf.len() {
                    Err(RewriterError::BufferExceeded)
                } else {
                    self.pending = PendingScan::Gt(off - pos);
                    Ok(None)
                }
            }
            PendingScan::Comment(rel) | PendingScan::Cdata(rel) => {
                let is_comment = matches!(self.pending, PendingScan::Comment(_));
                let mut off = pos + rel;
                let found = if is_comment {
                    scan_delim_inc(
                        &buf[..limit],
                        &mut off,
                        b'-',
                        b"-->",
                        Some(b"--!>"),
                        capped_eof,
                    )
                } else {
                    scan_delim_inc(&buf[..limit], &mut off, b']', b"]]>", None, capped_eof)
                };
                if let Some(end) = found {
                    self.emit_raw(&buf[pos..end])?;
                    self.pending = PendingScan::None;
                    Ok(Some(end))
                } else if limit < buf.len() {
                    Err(RewriterError::BufferExceeded)
                } else {
                    self.pending = if is_comment {
                        PendingScan::Comment(off - pos)
                    } else {
                        PendingScan::Cdata(off - pos)
                    };
                    Ok(None)
                }
            }
            PendingScan::Tag {
                is_end,
                offset,
                mut state,
            } => {
                let mut off = pos + offset;
                if let Some(end) = step_tag_scan(&buf[..limit], &mut off, &mut state) {
                    if is_end {
                        self.handle_end_tag(&buf[pos..end])?;
                    } else {
                        self.handle_start_tag(&buf[pos..end])?;
                    }
                    self.pending = PendingScan::None;
                    Ok(Some(end))
                } else if limit < buf.len() {
                    Err(RewriterError::BufferExceeded)
                } else if is_eof {
                    self.emit_raw(&buf[pos..])?;
                    self.pending = PendingScan::None;
                    Ok(Some(buf.len()))
                } else {
                    self.pending = PendingScan::Tag {
                        is_end,
                        offset: off - pos,
                        state,
                    };
                    Ok(None)
                }
            }
            PendingScan::RawEndTag { offset, mut state } => {
                let mut off = pos + offset;
                let end_opt = step_tag_scan(&buf[..limit], &mut off, &mut state)
                    .or_else(|| (limit == buf.len() && is_eof).then_some(buf.len()));
                if let Some(end) = end_opt {
                    self.raw_mode = RawScanMode::Data;
                    (self.script_escaped, self.script_double_escaped) = (false, false);
                    self.handle_end_tag(&buf[pos..end])?;
                    self.pending = PendingScan::None;
                    Ok(Some(end))
                } else if limit < buf.len() {
                    Err(RewriterError::BufferExceeded)
                } else {
                    self.pending = PendingScan::RawEndTag {
                        offset: off - pos,
                        state,
                    };
                    Ok(None)
                }
            }
            PendingScan::RawPrefix => {
                let (next, pend) = self.step_raw_mode(buf, pos, is_eof)?;
                self.pending = pend;
                Ok(next)
            }
        }
    }

    #[inline]
    fn in_foreign(&self) -> bool {
        self.stack.last().is_some_and(|f| f.ns != Namespace::Html)
    }

    fn should_use_foreign_start(&self, atom: TagAtom) -> bool {
        let Some(top) = self.stack.last() else {
            return false;
        };
        if top.ns == Namespace::Html {
            return false;
        }
        if is_mathml_text_integration_point(top.ns, top.atom)
            && !matches!(atom, TagAtom::Mglyph | TagAtom::Malignmark)
        {
            return false;
        }
        if top.ns == Namespace::MathMl && top.atom == TagAtom::AnnotationXml && atom == TagAtom::Svg
        {
            return false;
        }
        !top.html_integration
    }

    fn pop_to_html_or_integration(&mut self) -> Result<(), RewriterError> {
        while let Some(top) = self.stack.last() {
            if top.ns == Namespace::Html
                || top.html_integration
                || is_mathml_text_integration_point(top.ns, top.atom)
            {
                break;
            }
            let frame = self.stack.pop().expect("frame");
            self.finish_frame_unclosed(frame)?;
        }
        Ok(())
    }

    #[inline]
    fn emit_raw(&mut self, slice: &[u8]) -> Result<(), RewriterError> {
        if !slice.is_empty() && self.suppress_depth == 0 {
            self.sink.write_all(slice)?;
        }
        Ok(())
    }

    fn finish_frame_unclosed(&mut self, frame: OpenFrame) -> Result<(), RewriterError> {
        if frame.suppress_inner {
            self.suppress_depth = self.suppress_depth.saturating_sub(1);
        }
        if self.suppress_depth == 0 {
            write_insertions(&mut self.sink, &frame.append)?;
            write_insertions(&mut self.sink, &frame.after)?;
        }
        Ok(())
    }

    fn enter_raw_if_needed(&mut self, atom: TagAtom) {
        let next = match atom {
            TagAtom::Script => RawScanMode::ScriptData,
            TagAtom::Style
            | TagAtom::Xmp
            | TagAtom::Iframe
            | TagAtom::Noembed
            | TagAtom::Noframes => RawScanMode::Rawtext,
            TagAtom::Noscript if self.scripting => RawScanMode::Rawtext,
            TagAtom::Title | TagAtom::Textarea => RawScanMode::Rcdata,
            TagAtom::Plaintext => RawScanMode::Plaintext,
            _ => return,
        };
        self.raw_mode = next;
        self.raw_end_tag.clear();
        self.raw_end_tag.extend_from_slice(atom.as_bytes());
        self.script_escaped = false;
        self.script_double_escaped = false;
    }

    fn push_frame(&mut self, frame: OpenFrame) -> Result<(), RewriterError> {
        if self.stack.len() >= self.config.max_depth {
            return Err(RewriterError::DepthExceeded);
        }
        let (atom, is_html) = (frame.atom, frame.ns == Namespace::Html);
        if frame.suppress_inner {
            self.suppress_depth += 1;
        }
        self.stack.push(frame);
        if is_html {
            self.enter_raw_if_needed(atom);
        }
        Ok(())
    }

    fn close_in_scope(
        &mut self,
        targets: &[TagAtom],
        barriers: &[TagAtom],
    ) -> Result<(), RewriterError> {
        for (i, f) in self.stack.iter().enumerate().rev() {
            if f.ns != Namespace::Html || barriers.contains(&f.atom) {
                return Ok(());
            }
            if targets.contains(&f.atom) {
                while self.stack.len() > i {
                    let frame = self.stack.pop().expect("frame");
                    self.finish_frame_unclosed(frame)?;
                }
                return Ok(());
            }
        }
        Ok(())
    }

    fn auto_close_for_start_tag(&mut self, atom: TagAtom) -> Result<(), RewriterError> {
        use TagAtom::*;
        if (atom.flags() & meta::P_CLOSER) != 0 || matches!(atom, Table | Form | Xmp | Li | Dt | Dd)
        {
            self.close_in_scope(
                &[P],
                &[
                    Button, Table, Td, Th, Caption, Template, Object, Applet, Marquee, Html,
                ],
            )?;
        }
        if matches!(
            atom,
            Caption | Colgroup | Col | Thead | Tbody | Tfoot | Tr | Td | Th
        ) {
            self.close_in_scope(&[Caption], &[Table, Template, Html])?;
        }
        let (targets, barriers): (&[TagAtom], &[TagAtom]) = match atom {
            Li => (&[Li], &[Ul, Ol, Menu, Dir, Table, Td, Th, Template, Html]),
            Dt | Dd => (&[Dt, Dd], &[Dl, Table, Td, Th, Template, Html]),
            Option => (
                &[Option],
                &[Select, Optgroup, Table, Td, Th, Template, Html],
            ),
            Optgroup => (
                &[Option, Optgroup],
                &[Select, Table, Td, Th, Template, Html],
            ),
            Select => (&[Select], &[Table, Td, Th, Caption, Template, Html]),
            Td | Th => (&[Td, Th], &[Tr, Table, Thead, Tbody, Tfoot, Template, Html]),
            Tr => (&[Tr], &[Table, Thead, Tbody, Tfoot, Template, Html]),
            Thead | Tbody | Tfoot => (&[Thead, Tbody, Tfoot], &[Table, Template, Html]),
            _ => return Ok(()),
        };
        self.close_in_scope(targets, barriers)
    }

    fn dispatch_one_data_token(
        &mut self,
        buf: &[u8],
        pos: usize,
        is_eof: bool,
    ) -> Result<Option<usize>, RewriterError> {
        let limit = buf
            .len()
            .min(pos.saturating_add(self.config.max_buffer_bytes));
        let Some(&next) = buf.get(pos + 1) else {
            return self.pause_prefix(buf, pos, limit, is_eof, PendingScan::Start);
        };
        let pend = match next {
            b'!' => {
                let rem = &buf[pos..limit];
                if rem.len() < 4 {
                    return self.pause_prefix(buf, pos, limit, is_eof, PendingScan::BangPrefix);
                }
                if rem.starts_with(b"<!--") {
                    if rem.len() == 4 || (rem.len() == 5 && rem[4] == b'-') {
                        return self.pause_prefix(buf, pos, limit, is_eof, PendingScan::BangPrefix);
                    }
                    if rem.starts_with(b"<!-->") || rem.starts_with(b"<!--->") {
                        let end = pos + 5 + usize::from(rem[4] == b'-');
                        self.emit_raw(&buf[pos..end])?;
                        self.pending = PendingScan::None;
                        return Ok(Some(end));
                    }
                    PendingScan::Comment(4)
                } else if self.in_foreign() && rem.len() < 9 && b"<![CDATA[".starts_with(rem) {
                    return self.pause_prefix(buf, pos, limit, is_eof, PendingScan::BangPrefix);
                } else if self.in_foreign() && rem.starts_with(b"<![CDATA[") {
                    PendingScan::Cdata(9)
                } else {
                    PendingScan::Gt(2)
                }
            }
            b'?' => PendingScan::Gt(2),
            b'/' => {
                let Some(&b) = buf.get(pos + 2) else {
                    return self.pause_prefix(buf, pos, limit, is_eof, PendingScan::Start);
                };
                if b.is_ascii_alphabetic() {
                    PendingScan::Tag {
                        is_end: true,
                        offset: 2,
                        state: TagScanState::TagName,
                    }
                } else {
                    PendingScan::Gt(2)
                }
            }
            b if b.is_ascii_alphabetic() => PendingScan::Tag {
                is_end: false,
                offset: 1,
                state: TagScanState::TagName,
            },
            _ => {
                self.emit_raw(b"<")?;
                self.pending = PendingScan::None;
                return Ok(Some(pos + 1));
            }
        };
        self.pending = pend;
        self.resume_pending(buf, pos, is_eof)
    }

    fn process_buffer(
        &mut self,
        buf: &[u8],
        is_eof: bool,
    ) -> Result<(usize, PendingScan), RewriterError> {
        let mut pos = 0;
        while pos < buf.len() {
            if self.raw_mode != RawScanMode::Data {
                let (next, pend) = self.step_raw_mode(buf, pos, is_eof)?;
                match next {
                    Some(n) => {
                        pos = n;
                        if pend != PendingScan::None {
                            return Ok((pos, pend));
                        }
                        continue;
                    }
                    None => return Ok((pos, pend)),
                }
            }
            if buf[pos] != b'<' {
                let stop = memchr::memchr(b'<', &buf[pos..]).map_or(buf.len(), |o| pos + o);
                self.emit_raw(&buf[pos..stop])?;
                pos = stop;
                continue;
            }
            match self.dispatch_one_data_token(buf, pos, is_eof)? {
                Some(next) => pos = next,
                None => return Ok((pos, self.pending)),
            }
        }
        Ok((pos, PendingScan::None))
    }

    fn pause_raw(
        &mut self,
        buf: &[u8],
        pos: usize,
        emit_from: usize,
        cur: usize,
    ) -> Result<(Option<usize>, PendingScan), RewriterError> {
        self.emit_raw(&buf[emit_from..cur])?;
        Ok(((cur > pos).then_some(cur), PendingScan::RawPrefix))
    }

    fn commit_raw(
        &mut self,
        buf: &[u8],
        emit_from: &mut usize,
        cur: usize,
    ) -> Result<(), RewriterError> {
        self.emit_raw(&buf[*emit_from..cur])?;
        *emit_from = cur;
        Ok(())
    }

    fn step_raw_mode(
        &mut self,
        buf: &[u8],
        pos: usize,
        is_eof: bool,
    ) -> Result<(Option<usize>, PendingScan), RewriterError> {
        if self.raw_mode == RawScanMode::Plaintext {
            self.emit_raw(&buf[pos..])?;
            return Ok((Some(buf.len()), PendingScan::None));
        }
        let end_len = self.raw_end_tag.len();
        let (mut emit_from, mut cur) = (pos, pos);
        while cur < buf.len() {
            let next_off = if self.raw_mode == RawScanMode::ScriptData
                && (self.script_escaped || self.script_double_escaped)
            {
                memchr::memchr2(b'<', b'-', &buf[cur..])
            } else {
                memchr::memchr(b'<', &buf[cur..])
            };
            let Some(off) = next_off else {
                self.emit_raw(&buf[emit_from..])?;
                return Ok((Some(buf.len()), PendingScan::None));
            };
            cur += off;
            if buf[cur] == b'-' {
                if cur + 3 > buf.len() && !is_eof {
                    return self.pause_raw(buf, pos, emit_from, cur);
                }
                if buf[cur..].starts_with(b"-->") {
                    (self.script_escaped, self.script_double_escaped) = (false, false);
                    cur += 3;
                    self.commit_raw(buf, &mut emit_from, cur)?;
                } else {
                    cur += 1;
                }
                continue;
            }
            if self.raw_mode == RawScanMode::ScriptData {
                let rem = &buf[cur..];
                if !self.script_escaped {
                    if rem.len() < 4 && !is_eof {
                        return self.pause_raw(buf, pos, emit_from, cur);
                    }
                    if rem.starts_with(b"<!--") {
                        self.script_escaped = true;
                        cur += 2;
                        self.commit_raw(buf, &mut emit_from, cur)?;
                        continue;
                    }
                } else {
                    let need = 8 + usize::from(self.script_double_escaped);
                    if rem.len() < need && !is_eof {
                        return self.pause_raw(buf, pos, emit_from, cur);
                    }
                    if is_script_delim_tag(rem, self.script_double_escaped) {
                        self.script_double_escaped = !self.script_double_escaped;
                        cur += need - 1;
                        self.commit_raw(buf, &mut emit_from, cur)?;
                        continue;
                    }
                }
            }
            if cur + 2 + end_len >= buf.len() {
                if !is_eof {
                    return self.pause_raw(buf, pos, emit_from, cur);
                }
                cur += 1;
                continue;
            }
            if !self.script_double_escaped
                && buf[cur + 1] == b'/'
                && buf[cur + 2..cur + 2 + end_len].eq_ignore_ascii_case(&self.raw_end_tag)
                && is_tag_delimiter(buf[cur + 2 + end_len])
            {
                self.emit_raw(&buf[emit_from..cur])?;
                let limit = buf
                    .len()
                    .min(cur.saturating_add(self.config.max_buffer_bytes));
                let (mut off, mut st) = (cur + 2, TagScanState::TagName);
                if let Some(end) = step_tag_scan(&buf[..limit], &mut off, &mut st) {
                    self.raw_mode = RawScanMode::Data;
                    (self.script_escaped, self.script_double_escaped) = (false, false);
                    self.handle_end_tag(&buf[cur..end])?;
                    return Ok((Some(end), PendingScan::None));
                }
                if limit < buf.len() {
                    return Err(RewriterError::BufferExceeded);
                }
                if is_eof {
                    self.raw_mode = RawScanMode::Data;
                    (self.script_escaped, self.script_double_escaped) = (false, false);
                    self.handle_end_tag(&buf[cur..])?;
                    return Ok((Some(buf.len()), PendingScan::None));
                }
                return Ok((
                    (cur > pos).then_some(cur),
                    PendingScan::RawEndTag {
                        offset: off - cur,
                        state: st,
                    },
                ));
            }
            cur += 1;
        }
        self.emit_raw(&buf[emit_from..])?;
        Ok((Some(buf.len()), PendingScan::None))
    }

    fn handle_start_tag(&mut self, raw: &[u8]) -> Result<(), RewriterError> {
        let (tag_lower, attr_start) = parse_raw_start_tag_name(raw);
        let atom = TagAtom::from_lower(tag_lower.as_bytes());
        let mut use_foreign = self.should_use_foreign_start(atom);
        let mut breakout = use_foreign && (atom.flags() & meta::FOREIGN_BREAKOUT) != 0;
        let preserve_case = if breakout {
            false
        } else {
            use_foreign || matches!(atom, TagAtom::Svg | TagAtom::Math)
        };
        let (mut attrs, self_closing) = parse_raw_start_attrs(raw, attr_start, preserve_case);
        if use_foreign
            && !breakout
            && atom == TagAtom::Font
            && attrs.iter().any(|(k, _)| {
                k.eq_ignore_ascii_case("color")
                    || k.eq_ignore_ascii_case("face")
                    || k.eq_ignore_ascii_case("size")
            })
        {
            breakout = true;
            (attrs, _) = parse_raw_start_attrs(raw, attr_start, false);
        }
        if breakout {
            self.pop_to_html_or_integration()?;
            use_foreign = false;
        }
        let elem_ns = if use_foreign {
            self.stack.last().expect("foreign parent").ns
        } else {
            match atom {
                TagAtom::Svg => Namespace::Svg,
                TagAtom::Math => Namespace::MathMl,
                _ => Namespace::Html,
            }
        };
        let is_foreign_elem = elem_ns != Namespace::Html;
        let html_integration = match elem_ns {
            Namespace::Svg => matches!(
                atom,
                TagAtom::ForeignObject | TagAtom::Desc | TagAtom::Title
            ),
            Namespace::MathMl if atom == TagAtom::AnnotationXml => attrs.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("encoding")
                    && (v.eq_ignore_ascii_case("text/html")
                        || v.eq_ignore_ascii_case("application/xhtml+xml"))
            }),
            _ => false,
        };
        if !is_foreign_elem {
            self.auto_close_for_start_tag(atom)?;
        }
        let is_void = !is_foreign_elem && atom.is_void();
        let closes =
            (!is_foreign_elem && atom.is_serialize_void()) || (is_foreign_elem && self_closing);

        let matched: Vec<usize> = if self.suppress_depth > 0 {
            Vec::new()
        } else {
            self.handlers
                .iter()
                .enumerate()
                .filter_map(|(i, h)| {
                    h.selector
                        .matches(&self.stack, &tag_lower, &attrs)
                        .then_some(i)
                })
                .collect()
        };
        if matched.is_empty() {
            self.emit_raw(raw)?;
            if !closes {
                self.push_frame(OpenFrame::plain(
                    atom,
                    tag_lower,
                    attrs,
                    elem_ns,
                    html_integration,
                ))?;
            }
            return Ok(());
        }

        let orig_tag = tag_lower.clone();
        let mut el = RewriterElement {
            tag_name: tag_lower,
            attrs,
            is_void,
            self_closing,
            in_foreign: is_foreign_elem,
            ..Default::default()
        };
        for idx in matched {
            (self.handlers[idx].handler)(&mut el)?;
        }
        if let Some(msg) = el.invalid_mutation {
            return Err(RewriterError::Handler(String::from(msg)));
        }
        write_insertions(&mut self.sink, &el.before)?;
        let suppress_inner = el.inner_override.is_some() || (el.removed && !el.remove_keep_content);
        let escape_attr_angle =
            self.in_noscript_html() || (!is_foreign_elem && atom == TagAtom::Noscript);
        if let Some(ref rep) = el.replace_override {
            write_insertions(&mut self.sink, core::slice::from_ref(rep))?;
        } else if !el.removed {
            if !el.dirty_tag {
                self.sink.write_all(raw)?;
            } else {
                write_rebuilt_start_tag(&mut self.sink, &el, escape_attr_angle)?;
            }
            write_insertions(&mut self.sink, &el.prepend)?;
            if let Some(ref inner) = el.inner_override {
                write_insertions(&mut self.sink, core::slice::from_ref(inner))?;
            }
        } else if el.remove_keep_content {
            write_insertions(&mut self.sink, &el.prepend)?;
            if let Some(ref inner) = el.inner_override {
                write_insertions(&mut self.sink, core::slice::from_ref(inner))?;
            }
        }
        if closes {
            write_insertions(&mut self.sink, &el.after)?;
        } else {
            let mut frame = OpenFrame::plain(atom, orig_tag, el.attrs, elem_ns, html_integration);
            frame.renamed_tag =
                (el.dirty_tag && el.tag_name != frame.tag_lower).then_some(el.tag_name);
            frame.append = if el.removed && !el.remove_keep_content {
                Vec::new()
            } else {
                el.append
            };
            frame.after = el.after;
            frame.suppress_inner = suppress_inner;
            frame.suppress_end_tag = el.removed;
            self.push_frame(frame)?;
        }
        Ok(())
    }

    fn find_end_tag_target(&self, name_lower: &str) -> Option<usize> {
        if self.in_foreign() {
            for i in (0..self.stack.len()).rev() {
                if self.stack[i].ns != Namespace::Html && self.stack[i].tag_lower == name_lower {
                    return Some(i);
                }
                if i > 0 && self.stack[i - 1].ns == Namespace::Html {
                    break;
                }
                if i == 0 {
                    return None;
                }
            }
        }
        for i in (0..self.stack.len()).rev() {
            let f = &self.stack[i];
            if f.ns == Namespace::Html && f.tag_lower == name_lower {
                return Some(i);
            }
            if is_special_foreign(f.ns, f.atom) {
                return None;
            }
        }
        None
    }

    fn handle_end_tag(&mut self, raw: &[u8]) -> Result<(), RewriterError> {
        let name_lower = parse_raw_end_tag_name(raw);
        let atom = TagAtom::from_lower(name_lower.as_bytes());
        if self.in_foreign() && matches!(atom, TagAtom::Br | TagAtom::P) {
            self.pop_to_html_or_integration()?;
        }
        let Some(pos) = self.find_end_tag_target(&name_lower) else {
            return self.emit_raw(raw);
        };
        while self.stack.len() > pos + 1 {
            let inner = self.stack.pop().expect("frame");
            self.finish_frame_unclosed(inner)?;
        }
        let frame = self.stack.pop().expect("frame");
        if frame.suppress_inner {
            self.suppress_depth = self.suppress_depth.saturating_sub(1);
        }
        if self.suppress_depth == 0 {
            write_insertions(&mut self.sink, &frame.append)?;
            if !frame.suppress_end_tag {
                if let Some(ref renamed) = frame.renamed_tag {
                    self.sink.write_all(b"</")?;
                    self.sink.write_all(renamed.as_bytes())?;
                    self.sink.write_all(b">")?;
                } else {
                    self.sink.write_all(raw)?;
                }
            }
            write_insertions(&mut self.sink, &frame.after)?;
        }
        Ok(())
    }
}

/// Convenience one-shot helper rewriting `html` into a [`Vec<u8>`].
pub fn rewrite_html<F>(
    html: &[u8],
    config: RewriterConfig,
    setup: F,
) -> Result<Vec<u8>, RewriterError>
where
    F: FnOnce(&mut HtmlRewriter<'_, Vec<u8>>) -> Result<(), RewriterError>,
{
    let mut rw = HtmlRewriter::new(config, Vec::with_capacity(html.len()));
    setup(&mut rw)?;
    rw.write(html)?;
    rw.end()
}

fn write_insertions(sink: &mut impl ByteWrite, list: &[Insertion]) -> Result<(), RewriterError> {
    for (content, kind) in list {
        match kind {
            ContentType::Html => sink.write_all(content.as_bytes())?,
            ContentType::Text => write_html_escaped(sink, content.as_bytes(), false, false)?,
        }
    }
    Ok(())
}

fn write_rebuilt_start_tag(
    sink: &mut impl ByteWrite,
    el: &RewriterElement,
    escape_attr_angle: bool,
) -> Result<(), RewriterError> {
    sink.write_all(b"<")?;
    sink.write_all(el.tag_name.as_bytes())?;
    for (k, v) in &el.attrs {
        sink.write_all(b" ")?;
        sink.write_all(k.as_bytes())?;
        sink.write_all(b"=\"")?;
        if escape_attr_angle {
            write_html_escaped_all(sink, v.as_bytes(), false)?;
        } else {
            write_html_escaped(sink, v.as_bytes(), true, false)?;
        }
        sink.write_all(b"\"")?;
    }
    sink.write_all(if el.self_closing { b" />" } else { b">" })?;
    Ok(())
}

// ================================================================================================
// Streaming Raw Token Boundary Scanners
// ================================================================================================

fn scan_gt_inc(buf: &[u8], off: &mut usize, is_eof: bool) -> Option<usize> {
    if let Some(rel) = memchr::memchr(b'>', &buf[*off..]) {
        let end = *off + rel + 1;
        *off = end;
        return Some(end);
    }
    *off = buf.len();
    is_eof.then_some(buf.len())
}

fn scan_delim_inc(
    buf: &[u8],
    off: &mut usize,
    needle: u8,
    d1: &[u8],
    d2: Option<&[u8]>,
    is_eof: bool,
) -> Option<usize> {
    let max_len = d2.map_or(d1.len(), |b| d1.len().max(b.len()));
    let mut cur = *off;
    while let Some(rel) = memchr::memchr(needle, &buf[cur..]) {
        cur += rel;
        if buf[cur..].starts_with(d1) {
            *off = cur + d1.len();
            return Some(*off);
        }
        if let Some(alt) = d2
            && buf[cur..].starts_with(alt)
        {
            *off = cur + alt.len();
            return Some(*off);
        }
        if cur + max_len > buf.len() && !is_eof {
            *off = cur;
            return None;
        }
        cur += 1;
    }
    *off = buf.len();
    is_eof.then_some(buf.len())
}

/// Incrementally advances a start or end tag scan across chunk boundaries using the WHATWG
/// §13.2.5.32–39 attribute state machine so quotes inside attribute names or unquoted values stay
/// literal and previously scanned bytes are never re-examined.
fn step_tag_scan(buf: &[u8], i: &mut usize, st: &mut TagScanState) -> Option<usize> {
    while *i < buf.len() {
        let b = buf[*i];
        match *st {
            TagScanState::TagName => {
                if is_tag_delimiter(b) {
                    *st = TagScanState::BeforeName;
                    continue;
                }
            }
            TagScanState::QuotedVal(q) => {
                if let Some(rel) = memchr::memchr(q, &buf[*i..]) {
                    *i += rel + 1;
                    *st = TagScanState::BeforeName;
                    continue;
                }
                *i = buf.len();
                return None;
            }
            TagScanState::BeforeName if b == b'>' => {
                *i += 1;
                return Some(*i);
            }
            TagScanState::BeforeName if !is_html_ws(b) && b != b'/' => *st = TagScanState::Name,
            TagScanState::Name | TagScanState::AfterName => match b {
                b'>' => {
                    *i += 1;
                    return Some(*i);
                }
                b'=' => *st = TagScanState::BeforeVal,
                b'/' => *st = TagScanState::BeforeName,
                c if is_html_ws(c) => *st = TagScanState::AfterName,
                _ => *st = TagScanState::Name,
            },
            TagScanState::BeforeVal => match b {
                b'>' => {
                    *i += 1;
                    return Some(*i);
                }
                b'"' | b'\'' => *st = TagScanState::QuotedVal(b),
                c if is_html_ws(c) => {}
                _ => *st = TagScanState::UnquotedVal,
            },
            TagScanState::UnquotedVal if b == b'>' => {
                *i += 1;
                return Some(*i);
            }
            TagScanState::UnquotedVal if is_html_ws(b) => *st = TagScanState::BeforeName,
            _ => {}
        }
        *i += 1;
    }
    None
}

#[inline]
fn skip_raw_ws(raw: &[u8], i: &mut usize, end: usize) {
    while *i < end && is_html_ws(raw[*i]) {
        *i += 1;
    }
}

#[inline]
fn take_while_raw<'a>(
    raw: &'a [u8],
    i: &mut usize,
    end: usize,
    pred: impl Fn(u8) -> bool,
) -> &'a [u8] {
    let start = *i;
    while *i < end && pred(raw[*i]) {
        *i += 1;
    }
    &raw[start..*i]
}

fn parse_raw_start_tag_name(raw: &[u8]) -> (String, usize) {
    let end = raw.len() - usize::from(raw.ends_with(b">"));
    let mut i = 1;
    let tag_lower = String::from_utf8_lossy(take_while_raw(raw, &mut i, end, |b| {
        !is_html_ws(b) && b != b'/'
    }))
    .to_ascii_lowercase();
    (tag_lower, i)
}

fn parse_raw_start_attrs(
    raw: &[u8],
    mut i: usize,
    preserve_case: bool,
) -> (Vec<(String, String)>, bool) {
    let end = raw.len() - usize::from(raw.ends_with(b">"));
    let (mut attrs, mut seen, mut self_closing, mut dec_buf) = (
        Vec::<(String, String)>::new(),
        NameIndex::default(),
        false,
        Vec::new(),
    );

    while i < end {
        skip_raw_ws(raw, &mut i, end);
        if i >= end {
            break;
        }
        if raw[i] == b'/' {
            self_closing |= i + 1 == end;
            i += 1;
            continue;
        }
        // WHATWG §13.2.5.32: a leading `=` in the Before attribute name state becomes the first
        // character of the attribute name rather than being skipped.
        let nstart = i;
        if raw[i] == b'=' {
            i += 1;
        }
        while i < end && !is_html_ws(raw[i]) && raw[i] != b'=' && raw[i] != b'/' {
            i += 1;
        }
        let nslice = &raw[nstart..i];
        if nslice.is_empty() {
            i += 1;
            continue;
        }
        let raw_name = String::from_utf8_lossy(nslice);
        let name = if preserve_case {
            raw_name.into_owned()
        } else {
            raw_name.to_ascii_lowercase()
        };
        skip_raw_ws(raw, &mut i, end);
        let val = if i < end && raw[i] == b'=' {
            i += 1;
            skip_raw_ws(raw, &mut i, end);
            let slice = if i < end && matches!(raw[i], b'"' | b'\'') {
                let q = raw[i];
                i += 1;
                let s = take_while_raw(raw, &mut i, end, |b| b != q);
                i += usize::from(i < end && raw[i] == q);
                s
            } else {
                take_while_raw(raw, &mut i, end, |b| !is_html_ws(b))
            };
            decode_attr_str(slice, &mut dec_buf)
        } else {
            String::new()
        };
        if seen
            .insert_if_absent(attrs.len() as u32, name.as_bytes(), |idx| {
                attrs[idx as usize].0.as_bytes()
            })
            .unwrap_or(false)
        {
            attrs.push((name, val));
        }
    }
    (attrs, self_closing)
}

fn decode_attr_str(raw: &[u8], buf: &mut Vec<u8>) -> String {
    if memchr::memchr3(b'&', b'\r', 0, raw).is_none() {
        return String::from_utf8_lossy(raw).into_owned();
    }
    buf.clear();
    decode_entities_into(raw, true, buf);
    String::from_utf8_lossy(buf).into_owned()
}

fn parse_raw_end_tag_name(raw: &[u8]) -> String {
    let end = raw.len() - usize::from(raw.ends_with(b">"));
    let mut i = 2;
    skip_raw_ws(raw, &mut i, end);
    String::from_utf8_lossy(take_while_raw(raw, &mut i, end, |b| {
        !is_html_ws(b) && b != b'/'
    }))
    .to_ascii_lowercase()
}
