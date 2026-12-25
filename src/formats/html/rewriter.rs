//! Constant-RAM streaming token-level HTML rewriter (`lol_html`-style) with CSS-like element
//! selector matching and byte-exact preservation of untouched regions (`no_std + alloc`, zero
//! `unsafe`).

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use super::atoms::TagAtom;
use super::entities::decode_entities_into;
use super::tokenizer::is_html_ws;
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
// Compact Streaming CSS Selector Compiler & Matcher (tag, #id, .class, [attr...], ` `, `>`, `,`)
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
struct ComplexSelector {
    parts: Vec<(Option<Combinator>, CompoundSelector)>,
}

#[derive(Debug, Clone)]
struct SelectorList(Vec<ComplexSelector>);

fn skip_css_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
}

fn take_css_ident(s: &str, pos: &mut usize) -> String {
    let bytes = s.as_bytes();
    let start = *pos;
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b':') || b >= 0x80 {
            *pos += 1;
        } else {
            break;
        }
    }
    String::from(&s[start..*pos])
}

fn parse_selector_list(input: &str) -> Result<SelectorList, RewriterError> {
    let bytes = input.as_bytes();
    let (mut list, mut pos) = (Vec::new(), 0);
    loop {
        skip_css_ws(bytes, &mut pos);
        if pos >= bytes.len() {
            if list.is_empty() {
                return Err(RewriterError::InvalidSelector(String::from(
                    "empty selector",
                )));
            }
            return Ok(SelectorList(list));
        }
        list.push(parse_complex_selector(input, &mut pos)?);
        skip_css_ws(bytes, &mut pos);
        if pos < bytes.len() {
            if bytes[pos] == b',' {
                pos += 1;
                skip_css_ws(bytes, &mut pos);
                if pos >= bytes.len() {
                    return Err(RewriterError::InvalidSelector(String::from(
                        "trailing comma",
                    )));
                }
            } else {
                return Err(RewriterError::InvalidSelector(alloc::format!(
                    "unexpected '{}' at byte {pos}",
                    bytes[pos] as char
                )));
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
        let saw_ws = *pos > before;
        if *pos >= bytes.len() || bytes[*pos] == b',' {
            break;
        }
        let comb = if bytes[*pos] == b'>' {
            *pos += 1;
            skip_css_ws(bytes, pos);
            Combinator::Child
        } else if saw_ws {
            Combinator::Descendant
        } else {
            return Err(RewriterError::InvalidSelector(alloc::format!(
                "unexpected token at byte {}",
                *pos
            )));
        };
        if parts.len() >= MAX_SELECTOR_PARTS {
            return Err(RewriterError::InvalidSelector(String::from(
                "selector exceeds maximum depth",
            )));
        }
        parts.push((Some(comb), parse_compound_selector(s, pos)?));
    }
    Ok(ComplexSelector { parts })
}

fn parse_compound_selector(s: &str, pos: &mut usize) -> Result<CompoundSelector, RewriterError> {
    let bytes = s.as_bytes();
    let (mut c, mut any) = (CompoundSelector::default(), false);
    if *pos < bytes.len() {
        if bytes[*pos] == b'*' {
            *pos += 1;
            any = true;
        } else if bytes[*pos].is_ascii_alphabetic() || bytes[*pos] == b'_' {
            c.tag_lower = Some(take_css_ident(s, pos).to_ascii_lowercase());
            any = true;
        }
    }
    while *pos < bytes.len() {
        match bytes[*pos] {
            b'#' => {
                *pos += 1;
                let id = take_css_ident(s, pos);
                if id.is_empty() {
                    return Err(RewriterError::InvalidSelector(String::from("expected id")));
                }
                c.id = Some(id);
                any = true;
            }
            b'.' => {
                *pos += 1;
                let cls = take_css_ident(s, pos);
                if cls.is_empty() {
                    return Err(RewriterError::InvalidSelector(String::from(
                        "expected class",
                    )));
                }
                c.classes.push(cls);
                any = true;
            }
            b'[' => {
                c.attrs.push(parse_attr_selector(s, pos)?);
                any = true;
            }
            _ => break,
        }
    }
    if !any {
        return Err(RewriterError::InvalidSelector(alloc::format!(
            "expected simple selector at byte {}",
            *pos
        )));
    }
    Ok(c)
}

fn parse_attr_selector(s: &str, pos: &mut usize) -> Result<AttrMatch, RewriterError> {
    let bytes = s.as_bytes();
    *pos += 1; // skip '['
    skip_css_ws(bytes, pos);
    let name = take_css_ident(s, pos);
    if name.is_empty() {
        return Err(RewriterError::InvalidSelector(String::from(
            "expected attr name",
        )));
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
    let (op, step) = if s[*pos..].starts_with("~=") {
        (AttrOp::Word, 2)
    } else if s[*pos..].starts_with("|=") {
        (AttrOp::DashPrefix, 2)
    } else if s[*pos..].starts_with("^=") {
        (AttrOp::Prefix, 2)
    } else if s[*pos..].starts_with("$=") {
        (AttrOp::Suffix, 2)
    } else if s[*pos..].starts_with("*=") {
        (AttrOp::Substring, 2)
    } else if s[*pos..].starts_with('=') {
        (AttrOp::Exact, 1)
    } else {
        return Err(RewriterError::InvalidSelector(String::from(
            "expected attr op",
        )));
    };
    *pos += step;
    skip_css_ws(bytes, pos);
    let value = if matches!(bytes.get(*pos), Some(b'"' | b'\'')) {
        let q = bytes[*pos];
        *pos += 1;
        let (mut out, mut closed) = (String::new(), false);
        while *pos < bytes.len() {
            if bytes[*pos] == b'\\' && *pos + 1 < bytes.len() {
                *pos += 1;
                let ch = s[*pos..].chars().next().expect("utf8");
                out.push(ch);
                *pos += ch.len_utf8();
            } else if bytes[*pos] == q {
                *pos += 1;
                closed = true;
                break;
            } else {
                let ch = s[*pos..].chars().next().expect("utf8");
                out.push(ch);
                *pos += ch.len_utf8();
            }
        }
        if !closed {
            return Err(RewriterError::InvalidSelector(String::from(
                "unterminated quote",
            )));
        }
        out
    } else {
        let start = *pos;
        while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() && bytes[*pos] != b']' {
            *pos += 1;
        }
        String::from(&s[start..*pos])
    };
    skip_css_ws(bytes, pos);
    let mut case_insensitive = false;
    if matches!(bytes.get(*pos), Some(b'i' | b'I' | b's' | b'S')) {
        case_insensitive = matches!(bytes[*pos], b'i' | b'I');
        *pos += 1;
        skip_css_ws(bytes, pos);
    }
    if bytes.get(*pos) != Some(&b']') {
        return Err(RewriterError::InvalidSelector(String::from("expected ']'")));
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

fn match_compound(sel: &CompoundSelector, tag_lower: &str, attrs: &[(String, String)]) -> bool {
    if sel.tag_lower.as_deref().is_some_and(|w| w != tag_lower) {
        return false;
    }
    if let Some(ref want_id) = sel.id
        && !attrs.iter().any(|(k, v)| k == "id" && v == want_id)
    {
        return false;
    }
    if !sel.classes.is_empty() {
        let Some((_, cls)) = attrs.iter().find(|(k, _)| k == "class") else {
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
        let Some((_, v)) = attrs.iter().find(|(k, _)| k == &am.name_lower) else {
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

fn match_ancestors(sel: &ComplexSelector, part_idx: usize, ancestors: &[OpenFrame]) -> bool {
    if part_idx == 0 {
        return true;
    }
    let comb = sel.parts[part_idx].0.expect("combinator");
    let target = &sel.parts[part_idx - 1].1;
    match comb {
        Combinator::Child => {
            let Some(p) = ancestors.last() else {
                return false;
            };
            match_compound(target, &p.tag_lower, &p.attrs)
                && match_ancestors(sel, part_idx - 1, &ancestors[..ancestors.len() - 1])
        }
        Combinator::Descendant => (0..ancestors.len()).rev().any(|i| {
            match_compound(target, &ancestors[i].tag_lower, &ancestors[i].attrs)
                && match_ancestors(sel, part_idx - 1, &ancestors[..i])
        }),
    }
}

impl SelectorList {
    fn matches(
        &self,
        ancestors: &[OpenFrame],
        cur_tag: &str,
        cur_attrs: &[(String, String)],
    ) -> bool {
        self.0.iter().any(|c| {
            let last = c.parts.len() - 1;
            match_compound(&c.parts[last].1, cur_tag, cur_attrs)
                && match_ancestors(c, last, ancestors)
        })
    }
}

// ================================================================================================
// Element Handle & Mutation Buffer
// ================================================================================================

#[derive(Debug, Clone)]
struct Insertion {
    content: String,
    kind: ContentType,
}

/// Mutable view of a matched HTML element inside an [`HtmlRewriter`] callback.
///
/// Leaving the start tag unmodified (no `set_attribute`, `remove_attribute`, or `set_tag_name`)
/// preserves the exact original start-tag bytes verbatim.
#[derive(Debug)]
pub struct RewriterElement {
    tag_name: String,
    attrs: Vec<(String, String)>,
    is_void: bool,
    self_closing: bool,
    dirty_tag: bool,
    before: Vec<Insertion>,
    after: Vec<Insertion>,
    prepend: Vec<Insertion>,
    append: Vec<Insertion>,
    inner_override: Option<Insertion>,
    replace_override: Option<Insertion>,
    removed: bool,
    remove_keep_content: bool,
}

impl RewriterElement {
    /// Returns the element's current lowercased tag name.
    #[inline]
    #[must_use]
    pub fn tag_name(&self) -> &str {
        &self.tag_name
    }

    /// Renames this element's start and matching end tags.
    pub fn set_tag_name(&mut self, name: &str) {
        self.tag_name = String::from(name);
        self.dirty_tag = true;
    }

    /// Returns `true` if this element is a standard HTML5 void element.
    #[inline]
    #[must_use]
    pub const fn is_void(&self) -> bool {
        self.is_void
    }

    /// Returns `true` if the start tag ended with `/>`.
    #[inline]
    #[must_use]
    pub const fn is_self_closing(&self) -> bool {
        self.self_closing
    }

    /// Returns the decoded value of attribute `name` (ASCII case-insensitive), if present.
    #[must_use]
    pub fn get_attribute(&self, name: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// Returns `true` if attribute `name` (ASCII case-insensitive) is present.
    #[must_use]
    pub fn has_attribute(&self, name: &str) -> bool {
        self.get_attribute(name).is_some()
    }

    /// Returns all current `(name, value)` attribute pairs.
    #[inline]
    #[must_use]
    pub fn attributes(&self) -> &[(String, String)] {
        &self.attrs
    }

    /// Sets attribute `name` to `value` (updating in place if present, appending otherwise).
    pub fn set_attribute(&mut self, name: &str, value: &str) {
        self.dirty_tag = true;
        if let Some((_, v)) = self
            .attrs
            .iter_mut()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
        {
            v.clear();
            v.push_str(value);
        } else {
            self.attrs
                .push((name.to_ascii_lowercase(), String::from(value)));
        }
    }

    /// Removes attribute `name` (ASCII case-insensitive) if present.
    pub fn remove_attribute(&mut self, name: &str) {
        let before = self.attrs.len();
        self.attrs.retain(|(k, _)| !k.eq_ignore_ascii_case(name));
        self.dirty_tag |= self.attrs.len() != before;
    }

    /// Inserts `content` immediately before the element's start tag.
    pub fn before(&mut self, content: &str, kind: ContentType) {
        self.before.push(Insertion {
            content: String::from(content),
            kind,
        });
    }

    /// Inserts `content` immediately after the element's end tag (or after a void start tag).
    pub fn after(&mut self, content: &str, kind: ContentType) {
        self.after.push(Insertion {
            content: String::from(content),
            kind,
        });
    }

    /// Inserts `content` immediately after the element's start tag (before existing children).
    pub fn prepend(&mut self, content: &str, kind: ContentType) {
        self.prepend.push(Insertion {
            content: String::from(content),
            kind,
        });
    }

    /// Inserts `content` immediately before the element's closing tag (after existing children).
    pub fn append(&mut self, content: &str, kind: ContentType) {
        self.append.push(Insertion {
            content: String::from(content),
            kind,
        });
    }

    /// Replaces the element's inner children with `content`, preserving its start and end tags.
    pub fn set_inner_content(&mut self, content: &str, kind: ContentType) {
        self.inner_override = Some(Insertion {
            content: String::from(content),
            kind,
        });
    }

    /// Replaces the entire element (start tag, children, and end tag) with `content`.
    pub fn replace(&mut self, content: &str, kind: ContentType) {
        self.replace_override = Some(Insertion {
            content: String::from(content),
            kind,
        });
        self.removed = true;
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
    tag_lower: String,
    attrs: Vec<(String, String)>,
    renamed_tag: Option<String>,
    append: Vec<Insertion>,
    after: Vec<Insertion>,
    suppress_inner: bool,
    suppress_end_tag: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawScanMode {
    Data,
    Rawtext,
    ScriptData,
    Rcdata,
}

/// Constant-RAM streaming token-level HTML rewriter.
pub struct HtmlRewriter<'h, W: ByteWrite> {
    config: RewriterConfig,
    sink: W,
    handlers: Vec<RegisteredHandler<'h>>,
    carry: Vec<u8>,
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
    #[must_use]
    pub fn new(config: RewriterConfig, sink: W) -> Self {
        Self {
            config,
            sink,
            handlers: Vec::new(),
            carry: Vec::new(),
            stack: Vec::with_capacity(32),
            suppress_depth: 0,
            raw_mode: RawScanMode::Data,
            raw_end_tag: Vec::new(),
            script_escaped: false,
            script_double_escaped: false,
            ended: false,
        }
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
    pub fn write(&mut self, chunk: &[u8]) -> Result<(), RewriterError> {
        if self.ended {
            return Err(RewriterError::AlreadyEnded);
        }
        if chunk.is_empty() {
            return Ok(());
        }
        if self.carry.is_empty() {
            let consumed = self.process_buffer(chunk, false)?;
            let rem = chunk.len() - consumed;
            if rem > self.config.max_buffer_bytes {
                return Err(RewriterError::BufferExceeded);
            }
            if rem > 0 {
                self.carry.extend_from_slice(&chunk[consumed..]);
            }
        } else {
            self.carry.extend_from_slice(chunk);
            let buf = core::mem::take(&mut self.carry);
            let consumed = self.process_buffer(&buf, false)?;
            let rem = buf.len() - consumed;
            if rem > self.config.max_buffer_bytes {
                return Err(RewriterError::BufferExceeded);
            }
            if rem > 0 {
                self.carry.extend_from_slice(&buf[consumed..]);
            }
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
            let buf = core::mem::take(&mut self.carry);
            let consumed = self.process_buffer(&buf, true)?;
            if consumed < buf.len() && self.suppress_depth == 0 {
                self.sink.write_all(&buf[consumed..])?;
            }
        }
        while let Some(frame) = self.stack.pop() {
            self.finish_frame_unclosed(frame)?;
        }
        self.sink.flush()?;
        Ok(self.sink)
    }

    fn finish_frame_unclosed(&mut self, frame: OpenFrame) -> Result<(), RewriterError> {
        if frame.suppress_inner {
            self.suppress_depth = self.suppress_depth.saturating_sub(1);
        }
        if self.suppress_depth == 0 {
            for ins in &frame.append {
                write_insertion(&mut self.sink, ins)?;
            }
            for ins in &frame.after {
                write_insertion(&mut self.sink, ins)?;
            }
        }
        Ok(())
    }

    fn enter_raw_if_needed(&mut self, atom: TagAtom, self_closing: bool) {
        if self_closing {
            return;
        }
        let next = match atom {
            TagAtom::Script => RawScanMode::ScriptData,
            TagAtom::Style
            | TagAtom::Xmp
            | TagAtom::Iframe
            | TagAtom::Noembed
            | TagAtom::Noframes => RawScanMode::Rawtext,
            TagAtom::Title | TagAtom::Textarea => RawScanMode::Rcdata,
            _ => return,
        };
        self.raw_mode = next;
        self.raw_end_tag.clear();
        self.raw_end_tag.extend_from_slice(atom.as_bytes());
        self.script_escaped = false;
        self.script_double_escaped = false;
    }

    fn push_plain_frame(
        &mut self,
        tag_lower: String,
        attrs: Vec<(String, String)>,
    ) -> Result<(), RewriterError> {
        if self.stack.len() >= self.config.max_depth {
            return Err(RewriterError::DepthExceeded);
        }
        self.stack.push(OpenFrame {
            tag_lower,
            attrs,
            renamed_tag: None,
            append: Vec::new(),
            after: Vec::new(),
            suppress_inner: false,
            suppress_end_tag: false,
        });
        Ok(())
    }

    fn process_buffer(&mut self, buf: &[u8], is_eof: bool) -> Result<usize, RewriterError> {
        let mut pos = 0;
        while pos < buf.len() {
            if self.raw_mode != RawScanMode::Data {
                match self.step_raw_mode(buf, pos, is_eof)? {
                    Some(next) => {
                        pos = next;
                        continue;
                    }
                    None => break,
                }
            }
            if buf[pos] != b'<' {
                let stop = memchr::memchr(b'<', &buf[pos..]).map_or(buf.len(), |o| pos + o);
                if self.suppress_depth == 0 {
                    self.sink.write_all(&buf[pos..stop])?;
                }
                pos = stop;
                continue;
            }
            let Some(&next) = buf.get(pos + 1) else {
                if is_eof {
                    if self.suppress_depth == 0 {
                        self.sink.write_all(&buf[pos..])?;
                    }
                    pos = buf.len();
                }
                break;
            };
            match next {
                b'!' => {
                    let Some(end) = find_bang_token_end(buf, pos, is_eof) else {
                        break;
                    };
                    if self.suppress_depth == 0 {
                        self.sink.write_all(&buf[pos..end])?;
                    }
                    pos = end;
                }
                b'?' => {
                    let Some(end) = find_gt_end(buf, pos + 2, is_eof) else {
                        break;
                    };
                    if self.suppress_depth == 0 {
                        self.sink.write_all(&buf[pos..end])?;
                    }
                    pos = end;
                }
                b'/' => {
                    let Some(end) = find_gt_end(buf, pos + 2, is_eof) else {
                        break;
                    };
                    self.handle_end_tag(&buf[pos..end])?;
                    pos = end;
                }
                b if b.is_ascii_alphabetic() => {
                    let Some(end) = find_start_tag_end(buf, pos + 1) else {
                        if is_eof {
                            if self.suppress_depth == 0 {
                                self.sink.write_all(&buf[pos..])?;
                            }
                            pos = buf.len();
                        }
                        break;
                    };
                    self.handle_start_tag(&buf[pos..end])?;
                    pos = end;
                }
                _ => {
                    if self.suppress_depth == 0 {
                        self.sink.write_all(b"<")?;
                    }
                    pos += 1;
                }
            }
        }
        Ok(pos)
    }

    fn flush_raw_prefix(
        &mut self,
        buf: &[u8],
        from: usize,
        to: usize,
    ) -> Result<Option<usize>, RewriterError> {
        if to > from {
            if self.suppress_depth == 0 {
                self.sink.write_all(&buf[from..to])?;
            }
            Ok(Some(to))
        } else {
            Ok(None)
        }
    }

    fn step_raw_mode(
        &mut self,
        buf: &[u8],
        pos: usize,
        is_eof: bool,
    ) -> Result<Option<usize>, RewriterError> {
        let end_len = self.raw_end_tag.len();
        let need_tail = end_len.max(8) + 4;
        let mut cur = pos;
        while cur < buf.len() {
            let next_off = if self.raw_mode == RawScanMode::ScriptData
                && (self.script_escaped || self.script_double_escaped)
            {
                memchr::memchr2(b'<', b'-', &buf[cur..])
            } else {
                memchr::memchr(b'<', &buf[cur..])
            };
            let Some(off) = next_off else {
                let emit = if is_eof {
                    buf.len()
                } else {
                    buf.len().saturating_sub(need_tail)
                };
                return self.flush_raw_prefix(buf, pos, emit);
            };
            cur += off;
            if buf[cur] == b'-' {
                if cur + 3 > buf.len() && !is_eof {
                    return self.flush_raw_prefix(buf, pos, cur);
                }
                if buf[cur..].starts_with(b"-->") {
                    self.script_escaped = false;
                    self.script_double_escaped = false;
                    cur += 3;
                } else {
                    cur += 1;
                }
                continue;
            }
            if self.raw_mode == RawScanMode::ScriptData {
                if cur + 9 > buf.len() && !is_eof {
                    return self.flush_raw_prefix(buf, pos, cur);
                }
                let rem = &buf[cur..];
                if !self.script_escaped && rem.starts_with(b"<!--") {
                    self.script_escaped = true;
                    cur += 4;
                    continue;
                }
                if self.script_escaped
                    && !self.script_double_escaped
                    && rem.len() >= 8
                    && rem[1..7].eq_ignore_ascii_case(b"script")
                    && matches!(rem[7], b' ' | b'\t' | b'\n' | b'\r' | 0x0C | b'/' | b'>')
                {
                    self.script_double_escaped = true;
                    cur += 7;
                    continue;
                }
                if self.script_double_escaped
                    && rem.len() >= 9
                    && rem[1] == b'/'
                    && rem[2..8].eq_ignore_ascii_case(b"script")
                    && matches!(rem[8], b' ' | b'\t' | b'\n' | b'\r' | 0x0C | b'/' | b'>')
                {
                    self.script_double_escaped = false;
                    cur += 8;
                    continue;
                }
            }
            if cur + 2 + end_len >= buf.len() {
                if !is_eof {
                    return self.flush_raw_prefix(buf, pos, cur);
                }
                cur += 1;
                continue;
            }
            if !self.script_double_escaped
                && buf[cur + 1] == b'/'
                && buf[cur + 2..cur + 2 + end_len].eq_ignore_ascii_case(&self.raw_end_tag)
                && matches!(
                    buf[cur + 2 + end_len],
                    b' ' | b'\t' | b'\n' | b'\r' | 0x0C | b'/' | b'>'
                )
            {
                if cur > pos && self.suppress_depth == 0 {
                    self.sink.write_all(&buf[pos..cur])?;
                }
                let Some(end) = find_gt_end(buf, cur + 2 + end_len, is_eof) else {
                    return Ok((cur > pos).then_some(cur));
                };
                self.raw_mode = RawScanMode::Data;
                self.script_escaped = false;
                self.script_double_escaped = false;
                self.handle_end_tag(&buf[cur..end])?;
                return Ok(Some(end));
            }
            cur += 1;
        }
        if is_eof {
            self.flush_raw_prefix(buf, pos, buf.len())
        } else {
            Ok(None)
        }
    }

    fn handle_start_tag(&mut self, raw: &[u8]) -> Result<(), RewriterError> {
        let (tag_lower, attrs, self_closing) = parse_raw_start_tag(raw);
        let atom = TagAtom::from_lower(tag_lower.as_bytes());
        let is_void = atom.is_void();

        if self.suppress_depth > 0 {
            if !is_void && !self_closing {
                self.push_plain_frame(tag_lower, attrs)?;
            }
            self.enter_raw_if_needed(atom, self_closing);
            return Ok(());
        }

        let matched: Vec<usize> = self
            .handlers
            .iter()
            .enumerate()
            .filter_map(|(i, h)| {
                h.selector
                    .matches(&self.stack, &tag_lower, &attrs)
                    .then_some(i)
            })
            .collect();

        if matched.is_empty() {
            self.sink.write_all(raw)?;
            if !is_void && !self_closing {
                self.push_plain_frame(tag_lower, attrs)?;
            }
            self.enter_raw_if_needed(atom, self_closing);
            return Ok(());
        }

        let orig_tag = tag_lower.clone();
        let mut el = RewriterElement {
            tag_name: tag_lower,
            attrs,
            is_void,
            self_closing,
            dirty_tag: false,
            before: Vec::new(),
            after: Vec::new(),
            prepend: Vec::new(),
            append: Vec::new(),
            inner_override: None,
            replace_override: None,
            removed: false,
            remove_keep_content: false,
        };
        for idx in matched {
            (self.handlers[idx].handler)(&mut el)?;
        }
        for ins in &el.before {
            write_insertion(&mut self.sink, ins)?;
        }
        let suppress_inner = el.inner_override.is_some() || (el.removed && !el.remove_keep_content);
        if let Some(ref rep) = el.replace_override {
            write_insertion(&mut self.sink, rep)?;
        } else if !el.removed {
            if !el.dirty_tag {
                self.sink.write_all(raw)?;
            } else {
                write_rebuilt_start_tag(&mut self.sink, &el)?;
            }
            for ins in &el.prepend {
                write_insertion(&mut self.sink, ins)?;
            }
            if let Some(ref inner) = el.inner_override {
                write_insertion(&mut self.sink, inner)?;
            }
        }
        if is_void || self_closing {
            for ins in &el.after {
                write_insertion(&mut self.sink, ins)?;
            }
        } else {
            if self.stack.len() >= self.config.max_depth {
                return Err(RewriterError::DepthExceeded);
            }
            if suppress_inner {
                self.suppress_depth += 1;
            }
            let renamed = (el.dirty_tag && el.tag_name != orig_tag).then_some(el.tag_name);
            self.stack.push(OpenFrame {
                tag_lower: orig_tag,
                attrs: el.attrs,
                renamed_tag: renamed,
                append: if el.removed && !el.remove_keep_content {
                    Vec::new()
                } else {
                    el.append
                },
                after: el.after,
                suppress_inner,
                suppress_end_tag: el.removed,
            });
            self.enter_raw_if_needed(atom, self_closing);
        }
        Ok(())
    }

    fn handle_end_tag(&mut self, raw: &[u8]) -> Result<(), RewriterError> {
        let name_lower = parse_raw_end_tag_name(raw);
        let Some(pos) = self.stack.iter().rposition(|f| f.tag_lower == name_lower) else {
            if self.suppress_depth == 0 {
                self.sink.write_all(raw)?;
            }
            return Ok(());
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
            for ins in &frame.append {
                write_insertion(&mut self.sink, ins)?;
            }
            if !frame.suppress_end_tag {
                if let Some(ref renamed) = frame.renamed_tag {
                    self.sink.write_all(b"</")?;
                    self.sink.write_all(renamed.as_bytes())?;
                    self.sink.write_all(b">")?;
                } else {
                    self.sink.write_all(raw)?;
                }
            }
            for ins in &frame.after {
                write_insertion(&mut self.sink, ins)?;
            }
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

fn write_insertion(sink: &mut impl ByteWrite, ins: &Insertion) -> Result<(), RewriterError> {
    match ins.kind {
        ContentType::Html => sink.write_all(ins.content.as_bytes())?,
        ContentType::Text => write_escaped(sink, ins.content.as_bytes(), false)?,
    }
    Ok(())
}

fn write_escaped(
    sink: &mut impl ByteWrite,
    bytes: &[u8],
    is_attr: bool,
) -> Result<(), RewriterError> {
    let mut i = 0;
    while i < bytes.len() {
        let stop = if is_attr {
            memchr::memchr2(b'&', b'"', &bytes[i..])
        } else {
            memchr::memchr3(b'&', b'<', b'>', &bytes[i..])
        }
        .map_or(bytes.len(), |o| i + o);
        if stop > i {
            sink.write_all(&bytes[i..stop])?;
            i = stop;
            if i >= bytes.len() {
                break;
            }
        }
        let rep: &[u8] = match bytes[i] {
            b'&' => b"&amp;",
            b'<' => b"&lt;",
            b'>' => b"&gt;",
            b'"' => b"&quot;",
            _ => unreachable!(),
        };
        sink.write_all(rep)?;
        i += 1;
    }
    Ok(())
}

fn write_rebuilt_start_tag(
    sink: &mut impl ByteWrite,
    el: &RewriterElement,
) -> Result<(), RewriterError> {
    sink.write_all(b"<")?;
    sink.write_all(el.tag_name.as_bytes())?;
    for (k, v) in &el.attrs {
        sink.write_all(b" ")?;
        sink.write_all(k.as_bytes())?;
        sink.write_all(b"=\"")?;
        write_escaped(sink, v.as_bytes(), true)?;
        sink.write_all(b"\"")?;
    }
    sink.write_all(if el.self_closing { b" />" } else { b">" })?;
    Ok(())
}

// ================================================================================================
// Streaming Raw Token Boundary Scanners
// ================================================================================================

fn find_gt_end(buf: &[u8], start: usize, is_eof: bool) -> Option<usize> {
    memchr::memchr(b'>', &buf[start..])
        .map(|o| start + o + 1)
        .or_else(|| is_eof.then_some(buf.len()))
}

fn find_bang_token_end(buf: &[u8], pos: usize, is_eof: bool) -> Option<usize> {
    let rem = &buf[pos..];
    if rem.len() < 4 && !is_eof {
        return None;
    }
    if rem.starts_with(b"<!--") {
        if rem.starts_with(b"<!-->") {
            return Some(pos + 5);
        }
        if rem.starts_with(b"<!--->") {
            return Some(pos + 6);
        }
        let mut cur = pos + 4;
        while let Some(off) = memchr::memchr(b'-', &buf[cur..]) {
            cur += off;
            if buf[cur..].starts_with(b"-->") {
                return Some(cur + 3);
            }
            if buf[cur..].starts_with(b"--!>") {
                return Some(cur + 4);
            }
            if cur + 4 > buf.len() && !is_eof {
                return None;
            }
            cur += 1;
        }
        return is_eof.then_some(buf.len());
    }
    if rem.starts_with(b"<![CDATA[") {
        let mut cur = pos + 9;
        while let Some(off) = memchr::memchr(b']', &buf[cur..]) {
            cur += off;
            if buf[cur..].starts_with(b"]]>") {
                return Some(cur + 3);
            }
            if cur + 3 > buf.len() && !is_eof {
                return None;
            }
            cur += 1;
        }
        return is_eof.then_some(buf.len());
    }
    find_gt_end(buf, pos + 2, is_eof)
}

fn find_start_tag_end(buf: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    while i < buf.len() && !is_html_ws(buf[i]) && buf[i] != b'/' && buf[i] != b'>' {
        i += 1;
    }
    let mut quote = 0u8;
    while i < buf.len() {
        if quote != 0 {
            let off = memchr::memchr(quote, &buf[i..])?;
            i += off + 1;
            quote = 0;
            continue;
        }
        match buf[i] {
            b'>' => return Some(i + 1),
            b'"' | b'\'' => {
                quote = buf[i];
                i += 1;
            }
            _ => i += 1,
        }
    }
    None
}

fn parse_raw_start_tag(raw: &[u8]) -> (String, Vec<(String, String)>, bool) {
    let end = raw.len() - usize::from(raw.ends_with(b">"));
    let mut i = 1;
    while i < end && !is_html_ws(raw[i]) && raw[i] != b'/' {
        i += 1;
    }
    let tag_lower = String::from_utf8_lossy(&raw[1..i]).to_ascii_lowercase();
    let (mut attrs, mut self_closing, mut dec_buf) =
        (Vec::<(String, String)>::new(), false, Vec::new());

    while i < end {
        while i < end && is_html_ws(raw[i]) {
            i += 1;
        }
        if i >= end {
            break;
        }
        if raw[i] == b'/' {
            if i + 1 == end {
                self_closing = true;
                break;
            }
            i += 1;
            continue;
        }
        let nstart = i;
        while i < end && !is_html_ws(raw[i]) && raw[i] != b'=' && raw[i] != b'/' {
            i += 1;
        }
        if i == nstart {
            i += 1;
            continue;
        }
        let name = String::from_utf8_lossy(&raw[nstart..i]).to_ascii_lowercase();
        while i < end && is_html_ws(raw[i]) {
            i += 1;
        }
        let val = if i < end && raw[i] == b'=' {
            i += 1;
            while i < end && is_html_ws(raw[i]) {
                i += 1;
            }
            if i < end && matches!(raw[i], b'"' | b'\'') {
                let q = raw[i];
                i += 1;
                let vs = i;
                while i < end && raw[i] != q {
                    i += 1;
                }
                let s = &raw[vs..i];
                i += usize::from(i < end && raw[i] == q);
                decode_attr_str(s, &mut dec_buf)
            } else {
                let vs = i;
                while i < end && !is_html_ws(raw[i]) {
                    i += 1;
                }
                decode_attr_str(&raw[vs..i], &mut dec_buf)
            }
        } else {
            String::new()
        };
        if !attrs.iter().any(|(k, _)| k == &name) {
            attrs.push((name, val));
        }
    }
    (tag_lower, attrs, self_closing)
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
    while i < end && is_html_ws(raw[i]) {
        i += 1;
    }
    let start = i;
    while i < end && !is_html_ws(raw[i]) && raw[i] != b'/' {
        i += 1;
    }
    String::from_utf8_lossy(&raw[start..i]).to_ascii_lowercase()
}
