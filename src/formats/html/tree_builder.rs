//! WHATWG HTML5 tree construction (§13.2.6) with O(1) inherited scope bitmasks, bounded
//! Adoption Agency Algorithm, foster parenting, foreign content (`<svg>`/`<math>`), quirks mode,
//! and strict depth/node-count DoS caps (`no_std + alloc`, zero `unsafe`).

#![forbid(unsafe_code)]

use alloc::collections::VecDeque;
use alloc::vec::Vec;

use super::arena::{NONE, NameIndex, StagingArena, StagingAttr, StagingKind, StrSpan};
use super::atoms::{
    AttrNs, Namespace, TagAtom, adjust_foreign_attr, adjust_mathml_attr_name, adjust_svg_attr_name,
    adjust_svg_tag_name, is_mathml_text_integration_point, is_special_foreign, meta,
};
use super::tokenizer::{
    DoctypeToken, RawAttr, StartTag, TextMode, TokSpan, Token, Tokenizer, is_html_ws,
};
use super::{HtmlError, HtmlParseOptions, QuirksMode, SpecMode};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Initial,
    BeforeHtml,
    BeforeHead,
    InHead,
    InHeadNoscript,
    AfterHead,
    InBody,
    Text,
    InTable,
    InTableText,
    InCaption,
    InColumnGroup,
    InTableBody,
    InRow,
    InCell,
    InSelect,
    InSelectInTable,
    InTemplate,
    AfterBody,
    InFrameset,
    AfterFrameset,
    AfterAfterBody,
    AfterAfterFrameset,
}

#[inline(always)]
const fn is_head_start_tag(a: TagAtom) -> bool {
    use TagAtom::*;
    matches!(
        a,
        Base | Basefont | Bgsound | Link | Meta | Noframes | Script | Style | Template | Title
    )
}

#[inline(always)]
const fn is_table_struct_tag(a: TagAtom) -> bool {
    use TagAtom::*;
    matches!(
        a,
        Caption | Col | Colgroup | Tbody | Td | Tfoot | Th | Thead | Tr
    )
}

#[inline(always)]
const fn is_table_section(a: TagAtom) -> bool {
    matches!(a, TagAtom::Tbody | TagAtom::Tfoot | TagAtom::Thead)
}

#[inline(always)]
const fn is_table_ignorable_end(a: TagAtom) -> bool {
    use TagAtom::*;
    matches!(
        a,
        Body | Caption | Col | Colgroup | Html | Tbody | Td | Tfoot | Th | Thead | Tr
    )
}

#[inline(always)]
fn is_hidden_input(t: StartTag, tok: &Tokenizer<'_>) -> bool {
    t.atom == TagAtom::Input
        && tok.attrs.iter().any(|a| {
            tok.bytes(a.name) == b"type" && tok.bytes(a.value).eq_ignore_ascii_case(b"hidden")
        })
}

#[inline(always)]
const fn is_default_barrier(e: StackEntry) -> bool {
    (matches!(e.ns, Namespace::Html) && (e.atom.flags() & meta::BARRIER_DEFAULT) != 0)
        || is_special_foreign(e.ns, e.atom)
}

// `1..=11` = table-scoped tags (`Html..=Caption`); `10..=70` = default-scoped tags (`Table..=Xmp`, 61 bits).
const _: () = {
    assert!(TagAtom::Html as u16 == 1);
    assert!(TagAtom::Table as u16 == 10);
    assert!(TagAtom::Caption as u16 == 11);
    assert!(TagAtom::Xmp as u16 == 70);
};

#[inline(always)]
const fn scope_bit(atom: TagAtom) -> u64 {
    let id = atom as u16;
    if id >= 10 && id <= 70 {
        1u64 << (id - 10)
    } else {
        0
    }
}

const HEADING_SCOPE_MASK: u64 = scope_bit(TagAtom::H1)
    | scope_bit(TagAtom::H2)
    | scope_bit(TagAtom::H3)
    | scope_bit(TagAtom::H4)
    | scope_bit(TagAtom::H5)
    | scope_bit(TagAtom::H6);

#[inline(always)]
const fn table_scope_bit(atom: TagAtom) -> u16 {
    let id = atom as u16;
    if id >= 1 && id <= 11 {
        1u16 << (id - 1)
    } else {
        0
    }
}

#[derive(Debug, Clone, Copy)]
struct StackEntry {
    node: u32,
    atom: TagAtom,
    ns: Namespace,
    scope_default: u64,
    scope_button: u64,
    scope_list: u64,
    scope_table: u16,
    in_select_scope: bool,
    html_integration: bool,
    has_afe_marker: bool,
}

#[derive(Debug, Clone, Copy)]
enum AfeEntry {
    Marker(u32),
    Elem(u32, TagAtom, u64),
}

const MAX_AFE_ENTRIES: usize = 128;

pub(crate) struct BuiltHtml {
    pub(crate) arena: StagingArena,
    pub(crate) root_id: u32,
    pub(crate) quirks_mode: QuirksMode,
}

pub(crate) fn parse_document(src: &[u8], opts: &HtmlParseOptions) -> Result<BuiltHtml, HtmlError> {
    let mut tb = TreeBuilder::new(src, opts, None)?;
    tb.run()?;
    Ok(BuiltHtml {
        arena: tb.arena,
        root_id: 0,
        quirks_mode: tb.quirks_mode,
    })
}

pub(crate) fn parse_fragment(
    src: &[u8],
    context_tag: &str,
    opts: &HtmlParseOptions,
) -> Result<BuiltHtml, HtmlError> {
    let ctx_lower = context_tag.to_ascii_lowercase();
    let ctx_atom = TagAtom::from_lower(ctx_lower.as_bytes());
    let mut tb = TreeBuilder::new(src, opts, Some(ctx_atom))?;
    tb.run()?;
    Ok(BuiltHtml {
        arena: tb.arena,
        root_id: tb.fragment_root.unwrap_or(0),
        quirks_mode: tb.quirks_mode,
    })
}

struct TreeBuilder<'a> {
    src: &'a [u8],
    tok: Tokenizer<'a>,
    arena: StagingArena,
    stack: Vec<StackEntry>,
    afe: VecDeque<AfeEntry>,
    mode: Mode,
    orig_mode: Mode,
    template_modes: Vec<Mode>,
    quirks_mode: QuirksMode,
    head_elem: u32,
    form_elem: u32,
    frameset_ok: bool,
    foster_parenting: bool,
    pending_table_text: Vec<u8>,
    pending_table_has_non_ws: bool,
    skip_leading_lf: bool,
    last_pushed: bool,
    text_mode_folded: Option<u32>,
    max_depth: usize,
    opts: HtmlParseOptions,
    context_atom: Option<TagAtom>,
    fragment_root: Option<u32>,
}

impl<'a> TreeBuilder<'a> {
    fn new(
        src: &'a [u8],
        opts: &HtmlParseOptions,
        fragment_ctx: Option<TagAtom>,
    ) -> Result<Self, HtmlError> {
        let mut tb = Self {
            src,
            tok: Tokenizer::new(src, opts.spec_mode),
            arena: StagingArena::new(src.len(), opts.max_nodes),
            stack: Vec::with_capacity(32),
            afe: VecDeque::with_capacity(16),
            mode: Mode::Initial,
            orig_mode: Mode::Initial,
            template_modes: Vec::new(),
            quirks_mode: QuirksMode::NoQuirks,
            head_elem: NONE,
            form_elem: NONE,
            frameset_ok: true,
            foster_parenting: false,
            pending_table_text: Vec::new(),
            pending_table_has_non_ws: false,
            skip_leading_lf: false,
            last_pushed: true,
            text_mode_folded: None,
            max_depth: opts.max_depth.max(4),
            opts: *opts,
            context_atom: fragment_ctx,
            fragment_root: None,
        };
        if let Some(ctx_atom) = fragment_ctx {
            // WHATWG §13.4: switch tokenizer state for rawtext/RCDATA/script/plaintext context
            // elements without setting a last emitted start tag so `</context>` stays literal text.
            let tm = match ctx_atom {
                TagAtom::Title | TagAtom::Textarea => Some(TextMode::Rcdata),
                TagAtom::Style
                | TagAtom::Xmp
                | TagAtom::Iframe
                | TagAtom::Noembed
                | TagAtom::Noframes => Some(TextMode::Rawtext),
                TagAtom::Script => Some(TextMode::ScriptData),
                TagAtom::Noscript if tb.opts.scripting => Some(TextMode::Rawtext),
                TagAtom::Plaintext => Some(TextMode::Plaintext),
                _ => None,
            };
            if let Some(m) = tm {
                tb.tok.mode = m;
            }
            let root = tb.insert_implied(TagAtom::Html, true)?;
            tb.fragment_root = Some(root);
            if ctx_atom == TagAtom::Template {
                tb.template_modes.push(Mode::InTemplate);
            }
            tb.reset_insertion_mode();
        }
        Ok(tb)
    }

    fn run(&mut self) -> Result<(), HtmlError> {
        loop {
            let fast = self.mode == Mode::InBody
                && self.stack.last().is_some_and(|e| e.ns == Namespace::Html);
            self.tok.allow_cdata = !fast && self.adjusted_current_ns_atom().0 != Namespace::Html;
            let token = self.tok.next_token();
            if self.tok.attr_limit_exceeded {
                return Err(HtmlError::NodeLimitExceeded);
            }
            if fast {
                self.mode_in_body(token)?;
            } else {
                self.process_token(token)?;
            }
            if matches!(token, Token::Eof) {
                self.arena.any_attr_colon |= self.tok.any_attr_colon;
                return Ok(());
            }
        }
    }

    #[inline]
    fn cur_atom(&self) -> Option<TagAtom> {
        self.stack.last().map(|e| e.atom)
    }

    #[inline]
    fn is_ws_text(&self, t: TokSpan) -> bool {
        self.tok.bytes(t).iter().all(|&b| is_html_ws(b))
    }

    #[inline]
    fn adjusted_current_ns_atom(&self) -> (Namespace, TagAtom, bool) {
        if let Some(e) = self.stack.last() {
            if self.stack.len() == 1
                && let Some(ctx) = self.context_atom
            {
                return (Namespace::Html, ctx, false);
            }
            return (e.ns, e.atom, e.html_integration);
        }
        (Namespace::Html, TagAtom::Other, false)
    }

    fn should_use_foreign_rules(&self, token: &Token) -> bool {
        if self.stack.is_empty() || matches!(token, Token::Eof) {
            return false;
        }
        let (ns, atom, html_int) = self.adjusted_current_ns_atom();
        if ns == Namespace::Html {
            return false;
        }
        if is_mathml_text_integration_point(ns, atom)
            && (matches!(token, Token::Text(_))
                || matches!(
                    token,
                    Token::StartTag(t) if !matches!(t.atom, TagAtom::Mglyph | TagAtom::Malignmark)
                ))
        {
            return false;
        }
        if ns == Namespace::MathMl
            && atom == TagAtom::AnnotationXml
            && matches!(token, Token::StartTag(t) if t.atom == TagAtom::Svg)
        {
            return false;
        }
        !(html_int && matches!(token, Token::StartTag(_) | Token::Text(_)))
    }

    // -------------------------------------------------------------------------
    // Open Element Stack & O(1) Inherited Scope Bitmasks
    // -------------------------------------------------------------------------

    fn compute_entry(
        prev: Option<&StackEntry>,
        node: u32,
        atom: TagAtom,
        ns: Namespace,
        html_integration: bool,
    ) -> StackEntry {
        let flags = if ns == Namespace::Html {
            atom.flags()
        } else {
            0
        };
        let (mut sd, mut sb, mut sl, mut st, mut in_sel) = prev.map_or((0, 0, 0, 0, false), |p| {
            (
                p.scope_default,
                p.scope_button,
                p.scope_list,
                p.scope_table,
                p.in_select_scope,
            )
        });
        if is_special_foreign(ns, atom) || (flags & meta::BARRIER_DEFAULT) != 0 {
            (sd, sb, sl) = (0, 0, 0);
        }
        if (flags & meta::BARRIER_BUTTON) != 0 {
            sb = 0;
        }
        if (flags & meta::BARRIER_LIST) != 0 {
            sl = 0;
        }
        if (flags & meta::BARRIER_TABLE) != 0 {
            st = 0;
        }
        if ns != Namespace::Html || !matches!(atom, TagAtom::Optgroup | TagAtom::Option) {
            in_sel = false;
        }
        if ns == Namespace::Html {
            let b = scope_bit(atom);
            (sd, sb, sl) = (sd | b, sb | b, sl | b);
            st |= table_scope_bit(atom);
            in_sel |= atom == TagAtom::Select;
        }
        StackEntry {
            node,
            atom,
            ns,
            scope_default: sd,
            scope_button: sb,
            scope_list: sl,
            scope_table: st,
            in_select_scope: in_sel,
            html_integration,
            has_afe_marker: false,
        }
    }

    #[inline(always)]
    fn push_stack(
        &mut self,
        node: u32,
        atom: TagAtom,
        ns: Namespace,
        html_int: bool,
    ) -> Result<bool, HtmlError> {
        if self.stack.len() >= self.max_depth {
            return if self.opts.strict_depth {
                Err(HtmlError::DepthExceeded)
            } else {
                self.last_pushed = false;
                Ok(false)
            };
        }
        self.stack
            .try_reserve(1)
            .map_err(|_| HtmlError::OutOfMemory)?;
        self.stack.push(Self::compute_entry(
            self.stack.last(),
            node,
            atom,
            ns,
            html_int,
        ));
        self.last_pushed = true;
        Ok(true)
    }

    #[inline(always)]
    fn pop_stack(&mut self) -> Option<StackEntry> {
        let e = self.stack.pop()?;
        if e.has_afe_marker {
            self.clear_afe_to_marker_of(e.node);
        }
        Some(e)
    }

    #[inline(always)]
    fn truncate_stack(&mut self, len: usize) {
        while self.stack.len() > len {
            self.pop_stack();
        }
    }

    #[inline(always)]
    fn remove_stack_at(&mut self, idx: usize) -> StackEntry {
        let e = self.stack.remove(idx);
        if e.has_afe_marker {
            self.clear_afe_to_marker_of(e.node);
        }
        e
    }

    fn recompute_scopes_from(&mut self, start: usize) {
        for i in start..self.stack.len() {
            let c = self.stack[i];
            let prev = i.checked_sub(1).map(|p| &self.stack[p]);
            let mut next = Self::compute_entry(prev, c.node, c.atom, c.ns, c.html_integration);
            next.has_afe_marker = c.has_afe_marker;
            self.stack[i] = next;
        }
    }

    #[inline(always)]
    fn in_scope_mask(&self, atom: TagAtom, get: impl Fn(&StackEntry) -> u64) -> bool {
        let bit = scope_bit(atom);
        bit != 0 && self.stack.last().is_some_and(|e| (get(e) & bit) != 0)
    }

    #[inline(always)]
    fn in_scope(&self, a: TagAtom) -> bool {
        self.in_scope_mask(a, |e| e.scope_default)
    }

    fn in_scope_dyn(&self, target: TagAtom) -> bool {
        for &e in self.stack.iter().rev() {
            if e.ns == Namespace::Html && e.atom == target {
                return true;
            }
            if is_default_barrier(e) {
                return false;
            }
        }
        false
    }

    #[inline(always)]
    fn in_table_scope(&self, atom: TagAtom) -> bool {
        let bit = table_scope_bit(atom);
        bit != 0
            && self
                .stack
                .last()
                .is_some_and(|e| (e.scope_table & bit) != 0)
    }

    #[inline(always)]
    fn has_on_stack(&self, atom: TagAtom) -> bool {
        self.stack
            .iter()
            .rev()
            .any(|e| e.ns == Namespace::Html && e.atom == atom)
    }

    #[inline]
    fn pop_if(&mut self, atom: TagAtom) -> bool {
        if self.cur_atom() == Some(atom) {
            self.pop_stack();
            true
        } else {
            false
        }
    }

    fn pop_until(&mut self, atom: TagAtom) {
        while let Some(e) = self.pop_stack() {
            if e.ns == Namespace::Html && e.atom == atom {
                break;
            }
        }
    }

    fn remove_stack_node(&mut self, node: u32) {
        if let Some(p) = self.stack.iter().rposition(|e| e.node == node) {
            self.remove_stack_at(p);
            self.recompute_scopes_from(p);
        }
    }

    fn generate_implied(&mut self, mask: u32, except: Option<TagAtom>) {
        while let Some(e) = self.stack.last() {
            if e.ns == Namespace::Html && (e.atom.flags() & mask) != 0 && Some(e.atom) != except {
                self.pop_stack();
            } else {
                break;
            }
        }
    }

    #[inline]
    fn generate_implied_end_tags(&mut self, except: Option<TagAtom>) {
        self.generate_implied(meta::IMPLIED_END, except);
    }

    fn close_in_scope(&mut self, atom: TagAtom, except: Option<TagAtom>) -> bool {
        if self.in_scope(atom) {
            self.generate_implied_end_tags(except);
            self.pop_until(atom);
            true
        } else {
            false
        }
    }

    fn close_p_in_button_scope(&mut self) {
        if self.in_scope_mask(TagAtom::P, |e| e.scope_button) {
            self.generate_implied_end_tags(Some(TagAtom::P));
            self.pop_until(TagAtom::P);
        }
    }

    fn close_template(&mut self, thorough: bool) {
        if thorough {
            self.generate_implied(meta::IMPLIED_END | meta::THOROUGH_IMPLIED, None);
        }
        self.pop_until(TagAtom::Template);
        self.template_modes.pop();
        self.reset_insertion_mode();
    }

    fn leave_select(&mut self) {
        self.pop_until(TagAtom::Select);
        self.reset_insertion_mode();
    }

    fn elem_matches(&self, e: StackEntry, atom: TagAtom, name: &[u8], ci: bool) -> bool {
        if atom != TagAtom::Other {
            return e.atom == atom;
        }
        let StagingKind::Element { name: en, .. } = self.arena.nodes[e.node as usize].kind else {
            return false;
        };
        let b = en.as_bytes(self.src, &self.arena.utf8);
        if ci {
            b.eq_ignore_ascii_case(name)
        } else {
            b == name
        }
    }

    fn clear_stack_until(&mut self, pred: impl Fn(TagAtom) -> bool) {
        while let Some(e) = self.stack.last() {
            if e.ns == Namespace::Html && pred(e.atom) {
                break;
            }
            self.pop_stack();
        }
    }

    fn reset_insertion_mode(&mut self) {
        for idx in (0..self.stack.len()).rev() {
            let last = idx == 0;
            let atom = if last {
                self.context_atom.unwrap_or(self.stack[0].atom)
            } else {
                self.stack[idx].atom
            };
            if self.stack[idx].ns != Namespace::Html {
                if last {
                    self.mode = Mode::InBody;
                    return;
                }
                continue;
            }
            self.mode = match atom {
                TagAtom::Select if self.opts.spec_mode == SpecMode::Html5LibLegacy => {
                    let in_tbl = !last
                        && self.stack[..idx]
                            .iter()
                            .rev()
                            .take_while(|e| {
                                !(e.ns == Namespace::Html && e.atom == TagAtom::Template)
                            })
                            .any(|e| e.ns == Namespace::Html && e.atom == TagAtom::Table);
                    if in_tbl {
                        Mode::InSelectInTable
                    } else {
                        Mode::InSelect
                    }
                }
                TagAtom::Select | TagAtom::Body => Mode::InBody,
                TagAtom::Td | TagAtom::Th if !last => Mode::InCell,
                TagAtom::Tr => Mode::InRow,
                a if is_table_section(a) => Mode::InTableBody,
                TagAtom::Caption => Mode::InCaption,
                TagAtom::Colgroup => Mode::InColumnGroup,
                TagAtom::Table => Mode::InTable,
                TagAtom::Template => self
                    .template_modes
                    .last()
                    .copied()
                    .unwrap_or(Mode::InTemplate),
                TagAtom::Head if !last => Mode::InHead,
                TagAtom::Frameset => Mode::InFrameset,
                TagAtom::Html => {
                    if self.head_elem == NONE {
                        Mode::BeforeHead
                    } else {
                        Mode::AfterHead
                    }
                }
                _ if last => Mode::InBody,
                _ => continue,
            };
            return;
        }
        self.mode = Mode::InBody;
    }

    // -------------------------------------------------------------------------
    // Node Insertion & Foster Parenting
    // -------------------------------------------------------------------------

    #[inline(always)]
    fn appropriate_insertion_place(&self, override_target: Option<u32>) -> (u32, u32) {
        let target = override_target.unwrap_or_else(|| self.stack.last().map_or(0, |e| e.node));
        if self.foster_parenting
            && matches!(
                self.arena.nodes[target as usize].kind,
                StagingKind::Element { ns: Namespace::Html, atom, .. }
                    if (atom.flags() & meta::FOSTER_HOST) != 0
            )
        {
            let last_tmpl = self
                .stack
                .iter()
                .rposition(|e| e.ns == Namespace::Html && e.atom == TagAtom::Template);
            let last_tbl = self
                .stack
                .iter()
                .rposition(|e| e.ns == Namespace::Html && e.atom == TagAtom::Table);
            if let Some(ti) = last_tmpl
                && last_tbl.is_none_or(|tbl| ti > tbl)
            {
                return (self.stack[ti].node, NONE);
            }
            if let Some(tbl_idx) = last_tbl {
                let tbl_node = self.stack[tbl_idx].node;
                let tbl_parent = self.arena.nodes[tbl_node as usize].parent;
                if tbl_parent != NONE {
                    return (tbl_parent, tbl_node);
                }
                if tbl_idx > 0 {
                    return (self.stack[tbl_idx - 1].node, NONE);
                }
            }
            return (self.stack.first().map_or(0, |e| e.node), NONE);
        }
        (target, NONE)
    }

    #[inline(always)]
    fn intern_tok_span(&mut self, span: TokSpan) -> Result<StrSpan, HtmlError> {
        match span {
            TokSpan::Src(lo, len)
                if len < (1 << 29)
                    && lo.checked_add(len).is_some_and(|e| e <= u32::MAX as usize) =>
            {
                Ok(StrSpan::src(lo, len))
            }
            _ => self.arena.push_utf8(self.tok.bytes(span)),
        }
    }

    #[inline(always)]
    fn intern_raw_attr(&mut self, ra: RawAttr, ns: Namespace) -> Result<StagingAttr, HtmlError> {
        let (name, attr_ns) = if ns == Namespace::Html {
            (self.intern_tok_span(ra.name)?, AttrNs::None)
        } else if let Some((adj, ans)) = adjust_foreign_attr(self.tok.bytes(ra.name)) {
            self.arena.any_attr_colon = true;
            (self.arena.push_utf8(adj.as_bytes())?, ans)
        } else {
            let rn = self.tok.bytes(ra.name);
            let adj = if ns == Namespace::Svg {
                adjust_svg_attr_name(rn)
            } else {
                adjust_mathml_attr_name(rn)
            };
            let span = match adj {
                Some(s) => self.arena.push_utf8(s.as_bytes())?,
                None => self.intern_tok_span(ra.name)?,
            };
            (span, AttrNs::None)
        };
        Ok(StagingAttr {
            name: name.with_ns(attr_ns),
            value: self.intern_tok_span(ra.value)?,
        })
    }

    fn intern_tok_attrs(&mut self, ns: Namespace) -> Result<(u32, u16), HtmlError> {
        let count = self.tok.attrs.len().min(u16::MAX as usize);
        if count == 0 {
            return Ok((0, 0));
        }
        self.arena
            .check_additional_tape_nodes(2usize.saturating_add(count.saturating_mul(2)))?;
        let lo = self.arena.attrs.len();
        if lo.checked_add(count).is_none_or(|e| e > u32::MAX as usize) {
            return Err(HtmlError::NodeLimitExceeded);
        }
        if self.arena.attrs.capacity() - lo < count && self.arena.attrs.try_reserve(count).is_err()
        {
            return Err(HtmlError::OutOfMemory);
        }
        for i in 0..count {
            let attr = self.intern_raw_attr(self.tok.attrs[i], ns)?;
            self.arena.attrs.push(attr);
        }
        Ok((lo as u32, count as u16))
    }

    fn insert_tag(&mut self, t: StartTag, ns: Namespace, push: bool) -> Result<u32, HtmlError> {
        let name_span = if ns == Namespace::Svg
            && let Some(adj) = adjust_svg_tag_name(self.tok.bytes(t.name))
        {
            self.arena.push_utf8(adj.as_bytes())?
        } else {
            self.intern_tok_span(t.name)?
        };
        let (attr_lo, attr_len) = self.intern_tok_attrs(ns)?;
        let nid = self.attach_node(
            StagingKind::Element {
                atom: t.atom,
                ns,
                name: name_span,
                attr_lo,
                attr_len,
            },
            None,
        )?;
        if push {
            let html_int = match ns {
                Namespace::Svg => matches!(
                    t.atom,
                    TagAtom::ForeignObject | TagAtom::Desc | TagAtom::Title
                ),
                Namespace::MathMl if t.atom == TagAtom::AnnotationXml => self
                    .arena
                    .attr_value(nid, b"encoding", self.src)
                    .is_some_and(|v| {
                        v.eq_ignore_ascii_case(b"text/html")
                            || v.eq_ignore_ascii_case(b"application/xhtml+xml")
                    }),
                _ => false,
            };
            self.push_stack(nid, t.atom, ns, html_int)?;
        }
        Ok(nid)
    }

    #[inline]
    fn insert_html(&mut self, t: StartTag, push: bool) -> Result<u32, HtmlError> {
        self.insert_tag(t, Namespace::Html, push)
    }

    fn insert_raw(&mut self, t: StartTag, tm: TextMode) -> Result<(), HtmlError> {
        let nid = self.insert_html(t, true)?;
        self.tok.set_last_start_tag(t.atom.as_bytes());
        self.tok.mode = tm;
        self.orig_mode = self.mode;
        self.text_mode_folded = (!self.last_pushed).then_some(nid);
        self.mode = Mode::Text;
        Ok(())
    }

    #[inline(always)]
    fn attach_node(
        &mut self,
        kind: StagingKind,
        parent_override: Option<u32>,
    ) -> Result<u32, HtmlError> {
        let nid = self.arena.alloc_node(kind)?;
        let (parent, before) =
            parent_override.map_or_else(|| self.appropriate_insertion_place(None), |p| (p, NONE));
        self.arena.insert_before(parent, before, nid);
        Ok(nid)
    }

    fn insert_implied(&mut self, atom: TagAtom, push: bool) -> Result<u32, HtmlError> {
        let name = self.arena.push_utf8(atom.as_bytes())?;
        let nid = self.attach_node(
            StagingKind::Element {
                atom,
                ns: Namespace::Html,
                name,
                attr_lo: 0,
                attr_len: 0,
            },
            None,
        )?;
        if push {
            self.push_stack(nid, atom, Namespace::Html, false)?;
        }
        Ok(nid)
    }

    fn insert_comment(
        &mut self,
        c: TokSpan,
        parent_override: Option<u32>,
    ) -> Result<(), HtmlError> {
        let span = self.intern_tok_span(c)?;
        self.attach_node(StagingKind::Comment(span), parent_override)
            .map(|_| ())
    }

    fn insert_pi(
        &mut self,
        target: TokSpan,
        data: TokSpan,
        parent_override: Option<u32>,
    ) -> Result<(), HtmlError> {
        let (t, d) = (
            self.arena.push_utf8(self.tok.bytes(target))?,
            self.arena.push_utf8(self.tok.bytes(data))?,
        );
        self.attach_node(StagingKind::Pi(t, d), parent_override)
            .map(|_| ())
    }

    #[inline]
    fn strip_lf(&mut self, t: TokSpan) -> TokSpan {
        if core::mem::replace(&mut self.skip_leading_lf, false)
            && self.tok.bytes(t).starts_with(b"\n")
        {
            match t {
                TokSpan::Src(lo, len) => TokSpan::Src(lo + 1, len - 1),
                TokSpan::Scratch(lo, len) => TokSpan::Scratch(lo + 1, len - 1),
            }
        } else {
            t
        }
    }

    fn insert_fmt(&mut self, t: StartTag, atom: TagAtom) -> Result<(), HtmlError> {
        let nid = self.insert_html(t, true)?;
        if self.last_pushed {
            self.push_afe(nid, atom);
        }
        Ok(())
    }

    #[inline(always)]
    fn insert_text_span(&mut self, span: TokSpan) -> Result<(), HtmlError> {
        let bytes = span.as_bytes(self.src, &self.tok.scratch);
        if !bytes.is_empty()
            && let (p, b) = self.appropriate_insertion_place(None)
            && (p != 0 || self.fragment_root.is_some())
        {
            self.arena.append_text(p, b, bytes, span.src_span())?;
        }
        Ok(())
    }

    fn insert_filtered_text(
        &mut self,
        span: TokSpan,
        keep: fn(u8) -> bool,
    ) -> Result<(), HtmlError> {
        let buf: Vec<u8> = self
            .tok
            .bytes(span)
            .iter()
            .copied()
            .filter(|&b| keep(b))
            .collect();
        if !buf.is_empty()
            && let (p, b) = self.appropriate_insertion_place(None)
            && (p != 0 || self.fragment_root.is_some())
        {
            self.arena.append_text(p, b, &buf, None)?;
        }
        Ok(())
    }

    fn insert_text_strip_nul(&mut self, span: TokSpan) -> Result<(), HtmlError> {
        let bytes = span.as_bytes(self.src, &self.tok.scratch);
        if (!self.tok.src_has_nul && span.src_span().is_some())
            || memchr::memchr(0, bytes).is_none()
        {
            return self.insert_text_span(span);
        }
        self.insert_filtered_text(span, |b| b != 0)
    }

    #[inline(always)]
    fn handle_trivia(
        &mut self,
        token: Token,
        parent_override: Option<u32>,
    ) -> Result<Option<Token>, HtmlError> {
        match token {
            Token::Comment(c) => {
                self.insert_comment(c, parent_override)?;
                Ok(None)
            }
            Token::Pi(target, data) => {
                self.insert_pi(target, data, parent_override)?;
                Ok(None)
            }
            Token::Doctype(_) => Ok(None),
            other => Ok(Some(other)),
        }
    }

    fn foster_in_body(&mut self, token: Token) -> Result<(), HtmlError> {
        self.foster_parenting = true;
        let r = self.mode_in_body(token);
        self.foster_parenting = false;
        r
    }

    // -------------------------------------------------------------------------
    // Active Formatting Elements & Bounded Adoption Agency Algorithm (8 x 3)
    // -------------------------------------------------------------------------

    fn elem_attrs(&self, node: u32) -> &[StagingAttr] {
        match self.arena.nodes[node as usize].kind {
            StagingKind::Element {
                attr_lo, attr_len, ..
            } => &self.arena.attrs[attr_lo as usize..attr_lo as usize + attr_len as usize],
            _ => &[],
        }
    }

    fn compute_attr_hash(&self, node: u32) -> u64 {
        let (sa, src, utf8) = (self.elem_attrs(node), self.src, &self.arena.utf8);
        let fnv = |h: u64, bytes: &[u8]| {
            bytes
                .iter()
                .fold(h, |a, &b| (a ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
        };
        sa.iter()
            .fold(0x517c_c1b7_2722_0a95u64 ^ (sa.len() as u64), |acc, a| {
                let h = fnv(0xcbf2_9ce4_8422_2325u64, a.name.as_bytes(src, utf8)) ^ 0xFF;
                acc ^ fnv(h, a.value.as_bytes(src, utf8))
            })
    }

    fn attrs_equal(&self, a: u32, b: u32) -> bool {
        let (sa, sb) = (self.elem_attrs(a), self.elem_attrs(b));
        if sa.len() != sb.len() {
            return false;
        }
        let (src, utf8) = (self.src, &self.arena.utf8);
        if sa.len() < 16 {
            return sa.iter().all(|aa| {
                let (an, av) = (aa.name.as_bytes(src, utf8), aa.value.as_bytes(src, utf8));
                sb.iter().any(|ba| {
                    ba.name.as_bytes(src, utf8) == an && ba.value.as_bytes(src, utf8) == av
                })
            });
        }
        let mut idx = NameIndex::default();
        for (i, ba) in sb.iter().enumerate() {
            if idx
                .insert_if_absent(i as u32, ba.name.as_bytes(src, utf8), |j| {
                    sb[j as usize].name.as_bytes(src, utf8)
                })
                .is_err()
            {
                return false;
            }
        }
        sa.iter().all(|aa| {
            let (an, av) = (aa.name.as_bytes(src, utf8), aa.value.as_bytes(src, utf8));
            idx.find(an, |j| sb[j as usize].name.as_bytes(src, utf8))
                .is_some_and(|j| {
                    let ba = sb[j as usize];
                    ba.name.as_bytes(src, utf8) == an && ba.value.as_bytes(src, utf8) == av
                })
        })
    }

    fn push_afe_marker(&mut self) {
        let Some(top) = self.stack.last_mut() else {
            return;
        };
        top.has_afe_marker = true;
        let owner = top.node;
        if self.afe.len() >= MAX_AFE_ENTRIES {
            self.afe.pop_front();
        }
        self.afe.push_back(AfeEntry::Marker(owner));
    }

    fn push_afe(&mut self, node: u32, atom: TagAtom) {
        let attr_hash = self.compute_attr_hash(node);
        let (mut matches, mut earliest) = (0usize, None);
        for (i, &entry) in self.afe.iter().enumerate().rev() {
            match entry {
                AfeEntry::Marker(_) => break,
                AfeEntry::Elem(en, ea, eh)
                    if ea == atom && eh == attr_hash && self.attrs_equal(en, node) =>
                {
                    matches += 1;
                    earliest = Some(i);
                }
                _ => {}
            }
        }
        if matches >= 3
            && let Some(idx) = earliest
        {
            self.afe.remove(idx);
        }
        if self.afe.len() >= MAX_AFE_ENTRIES {
            self.afe.pop_front();
        }
        self.afe.push_back(AfeEntry::Elem(node, atom, attr_hash));
    }

    #[cold]
    fn clear_afe_to_marker_of(&mut self, owner_node: u32) {
        if let Some(pos) = self
            .afe
            .iter()
            .rposition(|e| matches!(*e, AfeEntry::Marker(n) if n == owner_node))
        {
            self.afe.truncate(pos);
        }
    }

    fn is_afe_stop(&self, e: AfeEntry) -> bool {
        matches!(e, AfeEntry::Marker(_))
            || matches!(e, AfeEntry::Elem(node, ..) if self.stack.iter().rev().any(|s| s.node == node))
    }

    #[inline(always)]
    fn reconstruct_afe(&mut self) -> Result<(), HtmlError> {
        if self.afe.is_empty() {
            return Ok(());
        }
        self.reconstruct_afe_slow()
    }

    #[cold]
    fn reconstruct_afe_slow(&mut self) -> Result<(), HtmlError> {
        let last = *self.afe.back().expect("non-empty afe");
        if self.is_afe_stop(last) {
            return Ok(());
        }
        let mut idx = self.afe.len() - 1;
        while idx > 0 {
            idx -= 1;
            if self.is_afe_stop(self.afe[idx]) {
                idx += 1;
                break;
            }
        }
        while idx < self.afe.len() {
            if let AfeEntry::Elem(node, atom, attr_hash) = self.afe[idx] {
                if self.stack.len() >= self.max_depth && !self.opts.strict_depth {
                    break;
                }
                let cloned = self.arena.clone_element(node)?;
                let (parent, before) = self.appropriate_insertion_place(None);
                self.arena.insert_before(parent, before, cloned);
                if !self.push_stack(cloned, atom, Namespace::Html, false)? {
                    break;
                }
                self.afe[idx] = AfeEntry::Elem(cloned, atom, attr_hash);
            }
            idx += 1;
        }
        Ok(())
    }

    fn run_adoption_agency(&mut self, subject: TagAtom) -> Result<(), HtmlError> {
        if let Some(top) = self.stack.last()
            && top.ns == Namespace::Html
            && top.atom == subject
            && !self
                .afe
                .iter()
                .rev()
                .take_while(|e| !matches!(e, AfeEntry::Marker(_)))
                .any(|e| matches!(e, AfeEntry::Elem(node, ..) if *node == top.node))
        {
            self.pop_stack();
            return Ok(());
        }
        for _ in 0..8 {
            let found = self
                .afe
                .iter()
                .enumerate()
                .rev()
                .find_map(|(i, &e)| match e {
                    AfeEntry::Marker(_) => Some(None),
                    AfeEntry::Elem(node, atom, attr_hash) if atom == subject => {
                        Some(Some((i, node, attr_hash)))
                    }
                    _ => None,
                });
            let Some(Some((mut fmt_afe_pos, fmt_node, fmt_hash))) = found else {
                self.any_other_end_tag(subject, TokSpan::Src(0, 0));
                return Ok(());
            };
            let Some(fmt_stack_pos) = self.stack.iter().rposition(|e| e.node == fmt_node) else {
                self.afe.remove(fmt_afe_pos);
                return Ok(());
            };
            if self.stack[fmt_stack_pos + 1..]
                .iter()
                .any(|&e| is_default_barrier(e))
            {
                return Ok(());
            }
            let fb_opt = self
                .stack
                .iter()
                .enumerate()
                .skip(fmt_stack_pos + 1)
                .find_map(|(i, e)| {
                    ((e.ns == Namespace::Html && e.atom.is_special_html())
                        || is_special_foreign(e.ns, e.atom))
                    .then_some(i)
                });
            let Some(mut fb_pos) = fb_opt else {
                self.truncate_stack(fmt_stack_pos);
                self.afe.remove(fmt_afe_pos);
                return Ok(());
            };
            let common_ancestor = self.stack[fmt_stack_pos.saturating_sub(1)].node;
            let furthest_block = self.stack[fb_pos].node;
            let (mut bookmark, mut node_pos, mut last_node) = (fmt_afe_pos, fb_pos, furthest_block);

            for inner in 1.. {
                if node_pos == 0 {
                    break;
                }
                node_pos -= 1;
                let ne = self.stack[node_pos];
                if ne.node == fmt_node {
                    break;
                }
                let mut in_afe = self
                    .afe
                    .iter()
                    .enumerate()
                    .rev()
                    .take_while(|(_, e)| !matches!(e, AfeEntry::Marker(_)))
                    .find_map(|(i, e)| {
                        matches!(e, AfeEntry::Elem(node, ..) if *node == ne.node).then_some(i)
                    });
                if inner > 3
                    && let Some(pos) = in_afe
                {
                    self.afe.remove(pos);
                    fmt_afe_pos -= usize::from(pos < fmt_afe_pos);
                    bookmark -= usize::from(pos < bookmark);
                    in_afe = None;
                }
                let Some(afe_pos) = in_afe else {
                    self.remove_stack_at(node_pos);
                    fb_pos -= 1;
                    continue;
                };
                let cloned = self.arena.clone_element(ne.node)?;
                let hash = self.compute_attr_hash(cloned);
                self.afe[afe_pos] = AfeEntry::Elem(cloned, ne.atom, hash);
                self.stack[node_pos].node = cloned;
                if last_node == furthest_block {
                    bookmark = afe_pos + 1;
                }
                self.arena.append_child(cloned, last_node);
                last_node = cloned;
            }
            let (ins_p, ins_b) = self.appropriate_insertion_place(Some(common_ancestor));
            self.arena.insert_before(ins_p, ins_b, last_node);

            let new_fmt = self.arena.clone_element(fmt_node)?;
            self.arena.reparent_children(furthest_block, new_fmt);
            self.arena.append_child(furthest_block, new_fmt);

            if fmt_afe_pos < self.afe.len() {
                self.afe.remove(fmt_afe_pos);
                bookmark -= usize::from(bookmark > fmt_afe_pos);
            }
            if self.afe.len() >= MAX_AFE_ENTRIES {
                self.afe.pop_front();
                bookmark = bookmark.saturating_sub(1);
            }
            let bm = bookmark.min(self.afe.len());
            self.afe
                .insert(bm, AfeEntry::Elem(new_fmt, subject, fmt_hash));
            self.remove_stack_at(fmt_stack_pos);
            let ins_at = fb_pos.min(self.stack.len());
            self.stack.insert(
                ins_at,
                Self::compute_entry(None, new_fmt, subject, Namespace::Html, false),
            );
            self.recompute_scopes_from(fmt_stack_pos);
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Dispatcher & Foreign Content (§13.2.6.5)
    // -------------------------------------------------------------------------

    fn process_token(&mut self, token: Token) -> Result<(), HtmlError> {
        if self.should_use_foreign_rules(&token) {
            self.process_foreign(token)
        } else {
            self.process_in_mode(self.mode, token)
        }
    }

    fn pop_to_html_or_integration(&mut self) {
        while let Some(top) = self.stack.last() {
            if top.ns == Namespace::Html
                || top.html_integration
                || is_mathml_text_integration_point(top.ns, top.atom)
            {
                break;
            }
            self.pop_stack();
        }
    }

    fn process_foreign(&mut self, token: Token) -> Result<(), HtmlError> {
        let Some(token) = self.handle_trivia(token, None)? else {
            return Ok(());
        };
        match token {
            Token::Text(t) => {
                let bytes = self.tok.bytes(t);
                if self.frameset_ok {
                    self.frameset_ok &= bytes.iter().all(|&b| b == 0 || is_html_ws(b));
                }
                if (self.tok.src_has_nul || t.src_span().is_none())
                    && memchr::memchr(0, bytes).is_some()
                {
                    self.frameset_ok = false;
                    let mut rep = Vec::with_capacity(bytes.len());
                    super::tokenizer::normalize_into(&mut rep, bytes, true);
                    let (p, b) = self.appropriate_insertion_place(None);
                    self.arena.append_text(p, b, &rep, None)?;
                } else {
                    self.insert_text_span(t)?;
                }
            }
            Token::StartTag(t) => {
                let font_break =
                    t.atom == TagAtom::Font
                        && self.tok.attrs.iter().any(|a| {
                            matches!(self.tok.bytes(a.name), b"color" | b"face" | b"size")
                        });
                if (t.atom.flags() & meta::FOREIGN_BREAKOUT) != 0 || font_break {
                    self.pop_to_html_or_integration();
                    return self.process_in_mode(self.mode, Token::StartTag(t));
                }
                let ns = self.adjusted_current_ns_atom().0;
                self.insert_tag(t, ns, !t.self_closing)?;
            }
            Token::EndTag(atom, name) => {
                if matches!(atom, TagAtom::Br | TagAtom::P) {
                    self.pop_to_html_or_integration();
                    return self.process_in_mode(self.mode, Token::EndTag(atom, name));
                }
                let nb = self.tok.bytes(name);
                for i in (0..self.stack.len()).rev() {
                    if self.elem_matches(self.stack[i], atom, nb, true) {
                        self.truncate_stack(i);
                        return Ok(());
                    }
                    if i > 0 && self.stack[i - 1].ns == Namespace::Html {
                        return self.process_in_mode(self.mode, Token::EndTag(atom, name));
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Insertion Modes
    // -------------------------------------------------------------------------

    fn process_in_mode(&mut self, mode: Mode, token: Token) -> Result<(), HtmlError> {
        match mode {
            Mode::Initial => self.mode_initial(token),
            Mode::BeforeHtml => self.mode_before_structural(token, true),
            Mode::BeforeHead => self.mode_before_structural(token, false),
            Mode::InHead => self.mode_in_head(token),
            Mode::InHeadNoscript => self.mode_in_head_noscript(token),
            Mode::AfterHead => self.mode_after_head(token),
            Mode::InBody => self.mode_in_body(token),
            Mode::Text => self.mode_text(token),
            Mode::InTable => self.mode_in_table(token),
            Mode::InTableText => self.mode_in_table_text(token),
            Mode::InCaption => self.mode_in_caption(token),
            Mode::InColumnGroup => self.mode_in_colgroup(token),
            Mode::InTableBody => self.mode_in_table_body(token),
            Mode::InRow => self.mode_in_row(token),
            Mode::InCell => self.mode_in_cell(token),
            Mode::InSelect => self.mode_in_select(token),
            Mode::InSelectInTable => self.mode_in_select_in_table(token),
            Mode::InTemplate => self.mode_in_template(token),
            Mode::AfterBody => self.mode_after_body(token),
            Mode::InFrameset => self.mode_frameset(token, false),
            Mode::AfterFrameset => self.mode_frameset(token, true),
            Mode::AfterAfterBody => self.mode_after_after(token, false),
            Mode::AfterAfterFrameset => self.mode_after_after(token, true),
        }
    }

    fn mode_initial(&mut self, token: Token) -> Result<(), HtmlError> {
        match token {
            Token::Text(t) if self.is_ws_text(t) => Ok(()),
            Token::Comment(c) => self.insert_comment(c, Some(0)),
            Token::Pi(target, data) => self.insert_pi(target, data, Some(0)),
            Token::Doctype(dt) => {
                self.quirks_mode = classify_doctype_quirks(&dt, &self.tok);
                let text = self.intern_tok_span(dt.raw_inner)?;
                self.attach_node(StagingKind::Doctype(text), Some(0))?;
                self.mode = Mode::BeforeHtml;
                Ok(())
            }
            other => {
                self.quirks_mode = QuirksMode::Quirks;
                self.mode = Mode::BeforeHtml;
                self.mode_before_structural(other, true)
            }
        }
    }

    fn split_ws_text(&mut self, t: TokSpan, emit_ws: bool) -> Result<Option<Token>, HtmlError> {
        let (ws, rest) = t.split_leading_ws(self.src, &self.tok.scratch);
        if emit_ws && let Some(w) = ws {
            self.insert_text_span(w)?;
        }
        Ok(rest.map(Token::Text))
    }

    fn mode_before_structural(&mut self, token: Token, before_html: bool) -> Result<(), HtmlError> {
        use TagAtom::*;
        let Some(token) = self.handle_trivia(token, before_html.then_some(0))? else {
            return Ok(());
        };
        let (target, next_mode) = if before_html {
            (Html, Mode::BeforeHead)
        } else {
            (Head, Mode::InHead)
        };
        let reprocess = match token {
            Token::Text(t) => match self.split_ws_text(t, false)? {
                Some(r) => r,
                None => return Ok(()),
            },
            Token::StartTag(t) if !before_html && t.atom == Html => {
                return self.merge_into_html();
            }
            Token::StartTag(t) if t.atom == target => {
                let nid = self.insert_html(t, true)?;
                if !before_html {
                    self.head_elem = nid;
                }
                self.mode = next_mode;
                return Ok(());
            }
            Token::EndTag(atom, _) if !matches!(atom, Head | Body | Html | Br) => return Ok(()),
            other => other,
        };
        let nid = self.insert_implied(target, true)?;
        if !before_html {
            self.head_elem = nid;
        }
        self.mode = next_mode;
        self.process_in_mode(next_mode, reprocess)
    }

    fn leave_head(&mut self) {
        self.pop_if(TagAtom::Head);
        self.mode = Mode::AfterHead;
    }

    fn mode_in_head(&mut self, token: Token) -> Result<(), HtmlError> {
        use TagAtom::*;
        let Some(token) = self.handle_trivia(token, None)? else {
            return Ok(());
        };
        match token {
            Token::Text(t) => {
                if let Some(r) = self.split_ws_text(t, true)? {
                    self.leave_head();
                    return self.mode_after_head(r);
                }
                Ok(())
            }
            Token::StartTag(t) => match t.atom {
                Html => self.merge_into_html(),
                Base | Basefont | Bgsound | Link | Meta => self.insert_html(t, false).map(|_| ()),
                Title | Noframes | Style | Script => {
                    let tm = match t.atom {
                        Title => TextMode::Rcdata,
                        Script => TextMode::ScriptData,
                        _ => TextMode::Rawtext,
                    };
                    self.insert_raw(t, tm)
                }
                Noscript if self.opts.scripting => self.insert_raw(t, TextMode::Rawtext),
                Noscript => {
                    self.insert_html(t, true)?;
                    if self.last_pushed {
                        self.mode = Mode::InHeadNoscript;
                    }
                    Ok(())
                }
                Template => {
                    self.insert_html(t, true)?;
                    if self.last_pushed {
                        self.push_afe_marker();
                        self.frameset_ok = false;
                        self.mode = Mode::InTemplate;
                        self.template_modes.push(Mode::InTemplate);
                    }
                    Ok(())
                }
                Head => Ok(()),
                _ => {
                    self.leave_head();
                    self.mode_after_head(Token::StartTag(t))
                }
            },
            Token::EndTag(Head, _) => {
                self.leave_head();
                Ok(())
            }
            Token::EndTag(Template, _) => {
                if self.has_on_stack(Template) {
                    self.close_template(true);
                }
                Ok(())
            }
            Token::EndTag(atom, _) if !matches!(atom, Body | Html | Br) => Ok(()),
            other => {
                self.leave_head();
                self.mode_after_head(other)
            }
        }
    }

    fn mode_in_head_noscript(&mut self, token: Token) -> Result<(), HtmlError> {
        use TagAtom::*;
        let Some(token) = self.handle_trivia(token, None)? else {
            return Ok(());
        };
        match token {
            Token::StartTag(t) if t.atom == Html => self.merge_into_html(),
            Token::Text(t) if self.is_ws_text(t) => self.mode_in_head(Token::Text(t)),
            Token::StartTag(t)
                if matches!(t.atom, Basefont | Bgsound | Link | Meta | Noframes | Style) =>
            {
                self.mode_in_head(token)
            }
            Token::StartTag(t) if matches!(t.atom, Head | Noscript) => Ok(()),
            Token::EndTag(atom, _) if !matches!(atom, Noscript | Br) => Ok(()),
            other => {
                let is_ns = matches!(other, Token::EndTag(Noscript, _));
                self.pop_if(Noscript);
                self.mode = Mode::InHead;
                if is_ns {
                    Ok(())
                } else {
                    self.mode_in_head(other)
                }
            }
        }
    }

    fn mode_after_head(&mut self, token: Token) -> Result<(), HtmlError> {
        use TagAtom::*;
        let Some(token) = self.handle_trivia(token, None)? else {
            return Ok(());
        };
        let reprocess = match token {
            Token::Text(t) => match self.split_ws_text(t, true)? {
                Some(r) => r,
                None => return Ok(()),
            },
            Token::StartTag(t) => match t.atom {
                Html => return self.merge_into_html(),
                Body => {
                    self.insert_html(t, true)?;
                    self.frameset_ok = false;
                    self.mode = Mode::InBody;
                    return Ok(());
                }
                Frameset => {
                    self.insert_html(t, true)?;
                    self.mode = Mode::InFrameset;
                    return Ok(());
                }
                a if is_head_start_tag(a) => {
                    if self.head_elem != NONE {
                        let pushed =
                            self.push_stack(self.head_elem, Head, Namespace::Html, false)?;
                        self.mode_in_head(Token::StartTag(t))?;
                        if pushed {
                            self.remove_stack_node(self.head_elem);
                        }
                    }
                    return Ok(());
                }
                Head => return Ok(()),
                _ => Token::StartTag(t),
            },
            Token::EndTag(Template, _) => return self.mode_in_head(token),
            Token::EndTag(atom, _) if !matches!(atom, Body | Html | Br) => return Ok(()),
            other => other,
        };
        self.insert_implied(Body, true)?;
        self.mode = Mode::InBody;
        self.mode_in_body(reprocess)
    }

    fn mode_text(&mut self, token: Token) -> Result<(), HtmlError> {
        match token {
            Token::Text(t) => {
                let span = self.strip_lf(t);
                if let Some(folded_parent) = self.text_mode_folded {
                    let bytes = span.as_bytes(self.src, &self.tok.scratch);
                    self.arena
                        .append_text(folded_parent, NONE, bytes, span.src_span())
                } else {
                    self.insert_text_span(span)
                }
            }
            Token::Eof | Token::EndTag(..) => {
                let is_eof = matches!(token, Token::Eof);
                self.skip_leading_lf = false;
                if self.text_mode_folded.take().is_none() {
                    self.pop_stack();
                }
                self.mode = self.orig_mode;
                if is_eof {
                    self.process_in_mode(self.mode, Token::Eof)
                } else {
                    Ok(())
                }
            }
            _ => Ok(()),
        }
    }

    fn mode_in_body(&mut self, token: Token) -> Result<(), HtmlError> {
        let Some(token) = self.handle_trivia(token, None)? else {
            return Ok(());
        };
        match token {
            Token::Text(t) => {
                let span = self.strip_lf(t);
                let bytes = self.tok.bytes(span);
                if bytes.is_empty()
                    || ((self.tok.src_has_nul || span.src_span().is_none())
                        && bytes.iter().all(|&b| b == 0))
                {
                    return Ok(());
                }
                if self.frameset_ok && bytes.iter().any(|&b| b != 0 && !is_html_ws(b)) {
                    self.frameset_ok = false;
                }
                self.reconstruct_afe()?;
                self.insert_text_strip_nul(span)
            }
            Token::Eof => {
                if !self.template_modes.is_empty() {
                    return self.mode_in_template(Token::Eof);
                }
                Ok(())
            }
            Token::StartTag(t) => {
                self.skip_leading_lf = false;
                self.in_body_start(t)
            }
            Token::EndTag(atom, name) => {
                self.skip_leading_lf = false;
                self.in_body_end(atom, name)
            }
            _ => Ok(()),
        }
    }

    fn in_body_start(&mut self, mut t: StartTag) -> Result<(), HtmlError> {
        use TagAtom::*;
        match t.atom {
            Html => self.merge_into_html(),
            a if is_head_start_tag(a) => self.mode_in_head(Token::StartTag(t)),
            Body => {
                if self.stack.len() > 1
                    && self.stack[1].ns == Namespace::Html
                    && self.stack[1].atom == Body
                    && !self.has_on_stack(Template)
                {
                    self.frameset_ok = false;
                    self.merge_into_elem(self.stack[1].node)?;
                }
                Ok(())
            }
            Frameset => {
                if self.frameset_ok && self.stack.len() > 1 && self.stack[1].atom == Body {
                    self.arena.remove_from_parent(self.stack[1].node);
                    self.truncate_stack(1);
                    self.insert_html(t, true)?;
                    self.mode = Mode::InFrameset;
                }
                Ok(())
            }
            Form => {
                let in_tmpl = self.has_on_stack(Template);
                if self.form_elem != NONE && !in_tmpl {
                    return Ok(());
                }
                self.close_p_in_button_scope();
                let nid = self.insert_html(t, true)?;
                if !in_tmpl {
                    self.form_elem = nid;
                }
                Ok(())
            }
            Li | Dd | Dt => {
                self.frameset_ok = false;
                let is_li = t.atom == Li;
                for e in self.stack.iter().rev() {
                    if e.ns == Namespace::Html
                        && ((is_li && e.atom == Li) || (!is_li && matches!(e.atom, Dd | Dt)))
                    {
                        let target = e.atom;
                        self.generate_implied_end_tags(Some(target));
                        self.pop_until(target);
                        break;
                    }
                    if (e.ns == Namespace::Html
                        && e.atom.is_special_html()
                        && !matches!(e.atom, Address | Div | P))
                        || is_special_foreign(e.ns, e.atom)
                    {
                        break;
                    }
                }
                self.close_p_in_button_scope();
                self.insert_html(t, true).map(|_| ())
            }
            Button => {
                self.close_in_scope(Button, None);
                self.reconstruct_afe()?;
                self.insert_html(t, true)?;
                self.frameset_ok = false;
                Ok(())
            }
            A => {
                let active_a = self
                    .afe
                    .iter()
                    .rev()
                    .take_while(|e| !matches!(e, AfeEntry::Marker(_)))
                    .find_map(|&e| match e {
                        AfeEntry::Elem(node, A, _) => Some(node),
                        _ => None,
                    });
                if let Some(a_node) = active_a {
                    self.run_adoption_agency(A)?;
                    if let Some(p) = self
                        .afe
                        .iter()
                        .rposition(|e| matches!(e, AfeEntry::Elem(node, ..) if *node == a_node))
                    {
                        self.afe.remove(p);
                    }
                    self.remove_stack_node(a_node);
                }
                self.reconstruct_afe()?;
                self.insert_fmt(t, A)
            }
            a if a.is_formatting() => {
                self.reconstruct_afe()?;
                if a == Nobr && self.in_scope(Nobr) {
                    self.run_adoption_agency(Nobr)?;
                    self.reconstruct_afe()?;
                }
                self.insert_fmt(t, a)
            }
            Applet | Marquee | Object => {
                self.reconstruct_afe()?;
                self.insert_html(t, true)?;
                if self.last_pushed {
                    self.push_afe_marker();
                }
                self.frameset_ok = false;
                Ok(())
            }
            Table => {
                if self.quirks_mode != QuirksMode::Quirks {
                    self.close_p_in_button_scope();
                }
                self.insert_html(t, true)?;
                self.frameset_ok = false;
                if self.last_pushed {
                    self.mode = Mode::InTable;
                }
                Ok(())
            }
            Area | Br | Embed | Img | Keygen | Wbr | Input | Image => {
                self.reconstruct_afe()?;
                let hidden = is_hidden_input(t, &self.tok);
                if t.atom == Image {
                    let lo = self.tok.scratch.len();
                    self.tok.scratch.extend_from_slice(b"img");
                    (t.atom, t.name) = (Img, TokSpan::Scratch(lo, 3));
                }
                self.insert_html(t, false)?;
                self.frameset_ok &= hidden;
                Ok(())
            }
            Param | Source | Track => self.insert_html(t, false).map(|_| ()),
            Hr => {
                self.close_p_in_button_scope();
                self.insert_html(t, false)?;
                self.frameset_ok = false;
                Ok(())
            }
            Textarea | Xmp | Iframe | Noembed => {
                if t.atom == Xmp {
                    self.close_p_in_button_scope();
                    self.reconstruct_afe()?;
                }
                if t.atom == Textarea {
                    self.skip_leading_lf = true;
                }
                if t.atom != Noembed {
                    self.frameset_ok = false;
                }
                let tm = if t.atom == Textarea {
                    TextMode::Rcdata
                } else {
                    TextMode::Rawtext
                };
                self.insert_raw(t, tm)
            }
            Noscript if self.opts.scripting => self.insert_raw(t, TextMode::Rawtext),
            Select => {
                if self.opts.spec_mode == SpecMode::Living2026 && self.close_in_scope(Select, None)
                {
                    return Ok(());
                }
                self.reconstruct_afe()?;
                self.insert_html(t, true)?;
                self.frameset_ok = false;
                if self.opts.spec_mode == SpecMode::Html5LibLegacy && self.last_pushed {
                    self.mode = if matches!(
                        self.mode,
                        Mode::InTable
                            | Mode::InCaption
                            | Mode::InTableBody
                            | Mode::InRow
                            | Mode::InCell
                    ) {
                        Mode::InSelectInTable
                    } else {
                        Mode::InSelect
                    };
                }
                Ok(())
            }
            Optgroup | Option => {
                let to_close: &[TagAtom] = if t.atom == Optgroup {
                    &[Option, Optgroup]
                } else {
                    &[Option]
                };
                for &ca in to_close {
                    if self.opts.spec_mode == SpecMode::Living2026 {
                        if self.in_scope_dyn(ca) {
                            self.generate_implied_end_tags(Some(ca));
                            self.pop_until(ca);
                        }
                    } else {
                        self.pop_if(ca);
                    }
                }
                self.reconstruct_afe()?;
                self.insert_html(t, true).map(|_| ())
            }
            Rb | Rtc | Rp | Rt => {
                if self.in_scope(Ruby) {
                    self.generate_implied_end_tags(matches!(t.atom, Rp | Rt).then_some(Rtc));
                }
                self.insert_html(t, true).map(|_| ())
            }
            Math | Svg => {
                self.reconstruct_afe()?;
                let ns = if t.atom == Svg {
                    Namespace::Svg
                } else {
                    Namespace::MathMl
                };
                self.insert_tag(t, ns, !t.self_closing).map(|_| ())
            }
            a if is_table_struct_tag(a) || matches!(a, Frame | Head) => Ok(()),
            a if (a.flags() & meta::P_CLOSER) != 0 => {
                self.close_p_in_button_scope();
                if a.is_heading()
                    && self
                        .stack
                        .last()
                        .is_some_and(|e| e.ns == Namespace::Html && e.atom.is_heading())
                {
                    self.pop_stack();
                }
                self.insert_html(t, true)?;
                if matches!(a, Pre | Listing) {
                    self.skip_leading_lf = true;
                    self.frameset_ok = false;
                } else if a == Plaintext {
                    self.tok.mode = TextMode::Plaintext;
                }
                Ok(())
            }
            _ => {
                self.reconstruct_afe()?;
                self.insert_html(t, true).map(|_| ())
            }
        }
    }

    fn in_body_end(&mut self, atom: TagAtom, name: TokSpan) -> Result<(), HtmlError> {
        use TagAtom::*;
        match atom {
            Template => self.mode_in_head(Token::EndTag(atom, name)),
            Body | Html => {
                if self.in_scope(Body) {
                    self.mode = Mode::AfterBody;
                    if atom == Html {
                        return self.mode_after_body(Token::EndTag(atom, name));
                    }
                }
                Ok(())
            }
            Address | Article | Aside | Blockquote | Button | Center | Dd | Details | Dialog
            | Dir | Div | Dl | Dt | Fieldset | Figcaption | Figure | Footer | Header | Hgroup
            | Listing | Main | Menu | Nav | Ol | Pre | Search | Section | Select | Summary | Ul => {
                self.close_in_scope(atom, matches!(atom, Dd | Dt).then_some(atom));
                Ok(())
            }
            Option | Optgroup if self.opts.spec_mode == SpecMode::Living2026 => {
                if self.in_scope_dyn(atom) {
                    self.generate_implied_end_tags(Some(atom));
                    self.pop_until(atom);
                }
                Ok(())
            }
            Form => {
                if !self.has_on_stack(Template) {
                    let node = core::mem::replace(&mut self.form_elem, NONE);
                    if node != NONE && self.in_scope(Form) {
                        self.generate_implied_end_tags(None);
                        self.remove_stack_node(node);
                    }
                } else {
                    self.close_in_scope(Form, None);
                }
                Ok(())
            }
            P => {
                if !self.in_scope_mask(P, |e| e.scope_button) {
                    self.insert_implied(P, true)?;
                }
                self.close_p_in_button_scope();
                Ok(())
            }
            Li => {
                if self.in_scope_mask(Li, |e| e.scope_list) {
                    self.generate_implied_end_tags(Some(Li));
                    self.pop_until(Li);
                }
                Ok(())
            }
            a if a.is_heading() => {
                if self
                    .stack
                    .last()
                    .is_some_and(|e| (e.scope_default & HEADING_SCOPE_MASK) != 0)
                {
                    self.generate_implied_end_tags(None);
                    while let Some(e) = self.pop_stack() {
                        if e.ns == Namespace::Html && e.atom.is_heading() {
                            break;
                        }
                    }
                }
                Ok(())
            }
            a if a.is_formatting() => self.run_adoption_agency(a),
            Applet | Marquee | Object => {
                self.close_in_scope(atom, None);
                Ok(())
            }
            Br => {
                self.reconstruct_afe()?;
                self.insert_implied(Br, false)?;
                self.frameset_ok = false;
                Ok(())
            }
            _ => {
                self.any_other_end_tag(atom, name);
                Ok(())
            }
        }
    }

    fn any_other_end_tag(&mut self, atom: TagAtom, name: TokSpan) {
        let nb = name.as_bytes(self.src, &self.tok.scratch);
        for i in (0..self.stack.len()).rev() {
            let e = self.stack[i];
            if e.ns == Namespace::Html && self.elem_matches(e, atom, nb, false) {
                self.generate_implied_end_tags(Some(atom));
                self.truncate_stack(i.min(self.stack.len()));
                return;
            }
            if (e.ns == Namespace::Html && e.atom.is_special_html())
                || is_special_foreign(e.ns, e.atom)
            {
                return;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Table Modes
    // -------------------------------------------------------------------------

    fn mode_in_table(&mut self, token: Token) -> Result<(), HtmlError> {
        use TagAtom::*;
        let Some(token) = self.handle_trivia(token, None)? else {
            return Ok(());
        };
        let cur_foster = self
            .stack
            .last()
            .is_some_and(|e| e.ns == Namespace::Html && (e.atom.flags() & meta::FOSTER_HOST) != 0);
        match token {
            Token::Text(t) if cur_foster => {
                self.pending_table_text.clear();
                self.pending_table_has_non_ws = false;
                self.orig_mode = self.mode;
                self.mode = Mode::InTableText;
                self.mode_in_table_text(Token::Text(t))
            }
            Token::StartTag(t) => match t.atom {
                Caption | Colgroup | Tbody | Tfoot | Thead => {
                    self.clear_stack_until(|a| matches!(a, Table | Template | Html));
                    let next = match t.atom {
                        Caption => Mode::InCaption,
                        Colgroup => Mode::InColumnGroup,
                        _ => Mode::InTableBody,
                    };
                    self.insert_html(t, true)?;
                    if self.last_pushed {
                        if t.atom == Caption {
                            self.push_afe_marker();
                        }
                        self.mode = next;
                    }
                    Ok(())
                }
                Col | Td | Th | Tr => {
                    self.clear_stack_until(|a| matches!(a, Table | Template | Html));
                    let (imp, next) = if t.atom == Col {
                        (Colgroup, Mode::InColumnGroup)
                    } else {
                        (Tbody, Mode::InTableBody)
                    };
                    self.insert_implied(imp, true)?;
                    if self.last_pushed {
                        self.mode = next;
                        return self.process_in_mode(next, Token::StartTag(t));
                    }
                    if t.atom == Col {
                        self.insert_html(t, false)?;
                    }
                    Ok(())
                }
                Table => {
                    if self.in_table_scope(Table) {
                        self.pop_until(Table);
                        self.reset_insertion_mode();
                        return self.process_in_mode(self.mode, Token::StartTag(t));
                    }
                    Ok(())
                }
                Style | Script | Template => self.mode_in_head(Token::StartTag(t)),
                Input if is_hidden_input(t, &self.tok) => self.insert_html(t, false).map(|_| ()),
                Form => {
                    if self.form_elem == NONE && !self.has_on_stack(Template) {
                        self.form_elem = self.insert_html(t, false)?;
                    }
                    Ok(())
                }
                _ => self.foster_in_body(Token::StartTag(t)),
            },
            Token::EndTag(Table, _) => {
                if self.in_table_scope(Table) {
                    self.pop_until(Table);
                    self.reset_insertion_mode();
                }
                Ok(())
            }
            Token::EndTag(atom, _) if is_table_ignorable_end(atom) => Ok(()),
            Token::EndTag(Template, _) => self.mode_in_head(token),
            Token::Eof => self.mode_in_body(Token::Eof),
            other => self.foster_in_body(other),
        }
    }

    fn mode_in_table_text(&mut self, token: Token) -> Result<(), HtmlError> {
        if let Token::Text(t) = token {
            for &b in t.as_bytes(self.src, &self.tok.scratch) {
                if b != 0 {
                    self.pending_table_has_non_ws |= !is_html_ws(b);
                    self.pending_table_text.push(b);
                }
            }
            return Ok(());
        }
        let pending = core::mem::take(&mut self.pending_table_text);
        let non_ws = core::mem::replace(&mut self.pending_table_has_non_ws, false);
        if !pending.is_empty() {
            if non_ws {
                self.foster_parenting = true;
                self.frameset_ok = false;
                let r = self.reconstruct_afe().and_then(|()| {
                    let (p, b) = self.appropriate_insertion_place(None);
                    self.arena.append_text(p, b, &pending, None)
                });
                self.foster_parenting = false;
                r?;
            } else {
                let (p, b) = self.appropriate_insertion_place(None);
                self.arena.append_text(p, b, &pending, None)?;
            }
        }
        self.mode = self.orig_mode;
        self.process_in_mode(self.mode, token)
    }

    fn mode_in_caption(&mut self, token: Token) -> Result<(), HtmlError> {
        use TagAtom::*;
        let close_caption = matches!(&token, Token::EndTag(Caption | Table, _))
            || matches!(&token, Token::StartTag(t) if is_table_struct_tag(t.atom));
        if close_caption {
            if self.in_table_scope(Caption) {
                self.generate_implied_end_tags(None);
                self.pop_until(Caption);
                self.mode = Mode::InTable;
                if !matches!(token, Token::EndTag(Caption, _)) {
                    return self.mode_in_table(token);
                }
            }
            return Ok(());
        }
        if matches!(token, Token::EndTag(atom, _) if is_table_ignorable_end(atom)) {
            return Ok(());
        }
        self.mode_in_body(token)
    }

    fn mode_in_colgroup(&mut self, token: Token) -> Result<(), HtmlError> {
        use TagAtom::*;
        let Some(token) = self.handle_trivia(token, None)? else {
            return Ok(());
        };
        let reprocess = match token {
            Token::Text(t) => match self.split_ws_text(t, true)? {
                Some(r) => r,
                None => return Ok(()),
            },
            Token::EndTag(Col, _) => return Ok(()),
            Token::StartTag(t) if t.atom == Html => return self.merge_into_html(),
            Token::StartTag(t) if t.atom == Col => return self.insert_html(t, false).map(|_| ()),
            Token::EndTag(Colgroup, _) => {
                if self.pop_if(Colgroup) {
                    self.mode = Mode::InTable;
                }
                return Ok(());
            }
            Token::StartTag(StartTag { atom: Template, .. }) | Token::EndTag(Template, _) => {
                return self.mode_in_head(token);
            }
            Token::Eof => return self.mode_in_body(Token::Eof),
            other => other,
        };
        if self.pop_if(Colgroup) {
            self.mode = Mode::InTable;
            return self.mode_in_table(reprocess);
        }
        Ok(())
    }

    fn exit_table_body(&mut self, target: Option<TagAtom>) -> bool {
        use TagAtom::*;
        let ok = target.map_or_else(
            || {
                self.in_table_scope(Tbody)
                    || self.in_table_scope(Thead)
                    || self.in_table_scope(Tfoot)
            },
            |a| self.in_table_scope(a),
        );
        if ok {
            self.clear_stack_until(|a| is_table_section(a) || matches!(a, Template | Html));
            self.pop_stack();
            self.mode = Mode::InTable;
        }
        ok
    }

    fn exit_row(&mut self) -> bool {
        use TagAtom::*;
        if self.in_table_scope(Tr) {
            self.clear_stack_until(|a| matches!(a, Tr | Template | Html));
            self.pop_stack();
            self.mode = Mode::InTableBody;
            true
        } else {
            false
        }
    }

    fn mode_in_table_body(&mut self, token: Token) -> Result<(), HtmlError> {
        use TagAtom::*;
        match token {
            Token::StartTag(t) if t.atom == Tr => {
                self.clear_stack_until(|a| is_table_section(a) || matches!(a, Template | Html));
                self.insert_html(t, true)?;
                if self.last_pushed {
                    self.mode = Mode::InRow;
                }
                Ok(())
            }
            Token::StartTag(t) if matches!(t.atom, Th | Td) => {
                self.clear_stack_until(|a| is_table_section(a) || matches!(a, Template | Html));
                self.insert_implied(Tr, true)?;
                if self.last_pushed {
                    self.mode = Mode::InRow;
                    return self.mode_in_row(Token::StartTag(t));
                }
                Ok(())
            }
            Token::EndTag(atom, _) if is_table_section(atom) => {
                self.exit_table_body(Some(atom));
                Ok(())
            }
            Token::StartTag(StartTag {
                atom: Caption | Col | Colgroup | Tbody | Tfoot | Thead,
                ..
            })
            | Token::EndTag(Table, _) => {
                if self.exit_table_body(None) {
                    return self.mode_in_table(token);
                }
                Ok(())
            }
            Token::EndTag(atom, _) if is_table_ignorable_end(atom) => Ok(()),
            other => self.mode_in_table(other),
        }
    }

    fn mode_in_row(&mut self, token: Token) -> Result<(), HtmlError> {
        use TagAtom::*;
        match token {
            Token::StartTag(t) if matches!(t.atom, Th | Td) => {
                self.clear_stack_until(|a| matches!(a, Tr | Template | Html));
                self.insert_html(t, true)?;
                if self.last_pushed {
                    self.mode = Mode::InCell;
                    self.push_afe_marker();
                }
                Ok(())
            }
            Token::EndTag(Tr, _) => {
                self.exit_row();
                Ok(())
            }
            Token::StartTag(StartTag {
                atom: Caption | Col | Colgroup | Tbody | Tfoot | Thead | Tr,
                ..
            })
            | Token::EndTag(Table | Tbody | Tfoot | Thead, _) => {
                let sec_ok = !matches!(token, Token::EndTag(a, _) if is_table_section(a) && !self.in_table_scope(a));
                if sec_ok && self.exit_row() {
                    return self.mode_in_table_body(token);
                }
                Ok(())
            }
            Token::EndTag(atom, _) if is_table_ignorable_end(atom) => Ok(()),
            other => self.mode_in_table(other),
        }
    }

    fn close_cell(&mut self, target: Option<TagAtom>) {
        self.generate_implied_end_tags(None);
        if let Some(a) = target {
            self.pop_until(a);
        } else {
            while let Some(e) = self.pop_stack() {
                if e.ns == Namespace::Html && matches!(e.atom, TagAtom::Td | TagAtom::Th) {
                    break;
                }
            }
        }
        self.mode = Mode::InRow;
    }

    fn mode_in_cell(&mut self, token: Token) -> Result<(), HtmlError> {
        use TagAtom::*;
        match token {
            Token::EndTag(atom @ (Td | Th), _) => {
                if self.in_table_scope(atom) {
                    self.close_cell(Some(atom));
                }
                Ok(())
            }
            Token::StartTag(ref t) if is_table_struct_tag(t.atom) => {
                if self.in_table_scope(Td) || self.in_table_scope(Th) {
                    self.close_cell(None);
                    return self.mode_in_row(token);
                }
                Ok(())
            }
            Token::EndTag(atom, _) if matches!(atom, Table | Tr) || is_table_section(atom) => {
                if self.in_table_scope(atom) {
                    self.close_cell(None);
                    return self.mode_in_row(token);
                }
                Ok(())
            }
            Token::EndTag(atom, _) if is_table_ignorable_end(atom) => Ok(()),
            other => self.mode_in_body(other),
        }
    }

    // -------------------------------------------------------------------------
    // Select, Template, Frameset, and Trailing Modes
    // -------------------------------------------------------------------------

    fn mode_in_select(&mut self, token: Token) -> Result<(), HtmlError> {
        use TagAtom::*;
        let Some(token) = self.handle_trivia(token, None)? else {
            return Ok(());
        };
        match token {
            Token::Text(t) => self.insert_text_strip_nul(t),
            Token::StartTag(t) => match t.atom {
                Html => self.merge_into_html(),
                Option => {
                    self.pop_if(Option);
                    self.insert_html(t, true).map(|_| ())
                }
                Optgroup | Hr => {
                    self.pop_if(Option);
                    self.pop_if(Optgroup);
                    self.insert_html(t, t.atom == Optgroup).map(|_| ())
                }
                Select | Input | Keygen | Textarea => {
                    let reprocess = t.atom != Select;
                    if self.stack.last().is_some_and(|e| e.in_select_scope) {
                        self.leave_select();
                        if reprocess {
                            return self.process_in_mode(self.mode, Token::StartTag(t));
                        }
                    }
                    Ok(())
                }
                Script | Template => self.mode_in_head(Token::StartTag(t)),
                _ => Ok(()),
            },
            Token::EndTag(Optgroup, _) => {
                if self.cur_atom() == Some(Option)
                    && self.stack.len() >= 2
                    && self.stack[self.stack.len() - 2].atom == Optgroup
                {
                    self.pop_stack();
                }
                self.pop_if(Optgroup);
                Ok(())
            }
            Token::EndTag(Option, _) => {
                self.pop_if(Option);
                Ok(())
            }
            Token::EndTag(Select, _) => {
                if self.stack.last().is_some_and(|e| e.in_select_scope) {
                    self.leave_select();
                }
                Ok(())
            }
            Token::EndTag(Template, _) => self.mode_in_head(token),
            Token::Eof => self.mode_in_body(Token::Eof),
            _ => Ok(()),
        }
    }

    fn mode_in_select_in_table(&mut self, token: Token) -> Result<(), HtmlError> {
        use TagAtom::*;
        let tbl_tag =
            |a: TagAtom| matches!(a, Caption | Table | Tr | Td | Th) || is_table_section(a);
        match &token {
            Token::StartTag(t) if tbl_tag(t.atom) => {
                self.leave_select();
                self.process_in_mode(self.mode, token)
            }
            Token::EndTag(atom, _) if tbl_tag(*atom) => {
                if self.in_table_scope(*atom) {
                    self.leave_select();
                    return self.process_in_mode(self.mode, token);
                }
                Ok(())
            }
            _ => self.mode_in_select(token),
        }
    }

    fn mode_in_template(&mut self, token: Token) -> Result<(), HtmlError> {
        use TagAtom::*;
        match &token {
            Token::Text(_) | Token::Comment(_) | Token::Pi(..) | Token::Doctype(_) => {
                self.mode_in_body(token)
            }
            Token::StartTag(t) if is_head_start_tag(t.atom) => self.mode_in_head(token),
            Token::EndTag(Template, _) => self.mode_in_head(token),
            Token::StartTag(t) => {
                let next_mode = match t.atom {
                    Caption | Colgroup | Tbody | Tfoot | Thead => Mode::InTable,
                    Col => Mode::InColumnGroup,
                    Tr => Mode::InTableBody,
                    Td | Th => Mode::InRow,
                    _ => Mode::InBody,
                };
                self.template_modes.pop();
                self.template_modes.push(next_mode);
                self.mode = next_mode;
                self.process_in_mode(next_mode, token)
            }
            Token::EndTag(..) => Ok(()),
            Token::Eof => {
                while self.has_on_stack(Template) {
                    self.close_template(false);
                    if !matches!(
                        self.mode,
                        Mode::InTemplate
                            | Mode::InBody
                            | Mode::InTable
                            | Mode::InTableBody
                            | Mode::InRow
                            | Mode::InCell
                            | Mode::InCaption
                            | Mode::InColumnGroup
                            | Mode::InSelect
                            | Mode::InSelectInTable
                    ) {
                        return self.process_in_mode(self.mode, Token::Eof);
                    }
                }
                Ok(())
            }
        }
    }

    fn mode_after_body(&mut self, token: Token) -> Result<(), HtmlError> {
        use TagAtom::*;
        let html_node = Some(self.stack.first().map_or(0, |e| e.node));
        let Some(token) = self.handle_trivia(token, html_node)? else {
            return Ok(());
        };
        match token {
            Token::Text(t) if self.is_ws_text(t) => self.mode_in_body(Token::Text(t)),
            Token::Eof => Ok(()),
            Token::StartTag(t) if t.atom == Html => self.merge_into_html(),
            Token::EndTag(Html, _) => {
                if self.fragment_root.is_none() {
                    self.mode = Mode::AfterAfterBody;
                }
                Ok(())
            }
            other => {
                self.mode = Mode::InBody;
                self.mode_in_body(other)
            }
        }
    }

    fn mode_frameset(&mut self, token: Token, after: bool) -> Result<(), HtmlError> {
        use TagAtom::*;
        let Some(token) = self.handle_trivia(token, None)? else {
            return Ok(());
        };
        match token {
            Token::Text(t) => self.insert_filtered_text(t, is_html_ws),
            Token::StartTag(t) => match t.atom {
                Html => self.merge_into_html(),
                Noframes => self.mode_in_head(Token::StartTag(t)),
                Frameset if !after => self.insert_html(t, true).map(|_| ()),
                Frame if !after => self.insert_html(t, false).map(|_| ()),
                _ => Ok(()),
            },
            Token::EndTag(Frameset, _) if !after => {
                if self.stack.len() > 1
                    && self.pop_if(Frameset)
                    && self.fragment_root.is_none()
                    && self.cur_atom() != Some(Frameset)
                {
                    self.mode = Mode::AfterFrameset;
                }
                Ok(())
            }
            Token::EndTag(Html, _) if after => {
                self.mode = Mode::AfterAfterFrameset;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn mode_after_after(&mut self, token: Token, is_frameset: bool) -> Result<(), HtmlError> {
        let Some(token) = self.handle_trivia(token, Some(0))? else {
            return Ok(());
        };
        match token {
            Token::Eof => Ok(()),
            Token::StartTag(t) if t.atom == TagAtom::Html => self.merge_into_html(),
            Token::StartTag(t) if is_frameset && t.atom == TagAtom::Noframes => {
                self.mode_in_head(Token::StartTag(t))
            }
            Token::Text(t) if self.is_ws_text(t) => self.mode_in_body(Token::Text(t)),
            other if !is_frameset => {
                self.mode = Mode::InBody;
                self.mode_in_body(other)
            }
            _ => Ok(()),
        }
    }

    fn merge_into_elem(&mut self, elem_id: u32) -> Result<(), HtmlError> {
        let count = self.tok.attrs.len();
        if count == 0 {
            return Ok(());
        }
        let mut extra = Vec::new();
        for i in 0..count {
            let ra = self.tok.attrs[i];
            let key = ra.name.as_bytes(self.src, &self.tok.scratch);
            if self.arena.has_elem_attr_indexed(elem_id, key, self.src)? {
                continue;
            }
            extra.try_reserve(1).map_err(|_| HtmlError::OutOfMemory)?;
            extra.push(self.intern_raw_attr(ra, Namespace::Html)?);
        }
        self.arena.merge_attrs_onto(elem_id, &extra, self.src)
    }

    fn merge_into_html(&mut self) -> Result<(), HtmlError> {
        if !self.has_on_stack(TagAtom::Template)
            && let Some(first) = self.stack.first()
        {
            return self.merge_into_elem(first.node);
        }
        Ok(())
    }
}

fn classify_doctype_quirks(dt: &DoctypeToken, tok: &Tokenizer<'_>) -> QuirksMode {
    if dt.force_quirks || dt.name.map(|s| tok.bytes(s)) != Some(b"html".as_slice()) {
        return QuirksMode::Quirks;
    }
    let (pub_id, sys_id) = (
        dt.public_id.map(|s| tok.bytes(s)),
        dt.system_id.map(|s| tok.bytes(s)),
    );
    if pub_id.is_none() && sys_id.is_none() {
        return QuirksMode::NoQuirks;
    }
    if sys_id.is_some_and(|s| {
        s.eq_ignore_ascii_case(b"http://www.ibm.com/data/dtd/v11/ibmxhtml1-transitional.dtd")
    }) {
        return QuirksMode::Quirks;
    }
    if let Some(p) = pub_id {
        let low: Vec<u8> = p.iter().map(u8::to_ascii_lowercase).collect();
        if matches!(
            low.as_slice(),
            b"-//w3o//dtd w3 html strict 3.0//en//"
                | b"-/w3c/dtd html 4.0 transitional/en"
                | b"html"
        ) {
            return QuirksMode::Quirks;
        }
        const QUIRKS_PREFIXES: &str = "\
+//silmaril//dtd html pro v0r11 19970101//\n-//as//dtd html 3.0 aswedit + extensions//\n\
-//advasoft ltd//dtd html 3.0 aswedit + extensions//\n-//ietf//dtd html 2.0 level 1//\n\
-//ietf//dtd html 2.0 level 2//\n-//ietf//dtd html 2.0 strict level 1//\n\
-//ietf//dtd html 2.0 strict level 2//\n-//ietf//dtd html 2.0 strict//\n-//ietf//dtd html 2.0//\n\
-//ietf//dtd html 2.1e//\n-//ietf//dtd html 3.0//\n-//ietf//dtd html 3.2 final//\n\
-//ietf//dtd html 3.2//\n-//ietf//dtd html 3//\n-//ietf//dtd html level 0//\n\
-//ietf//dtd html level 1//\n-//ietf//dtd html level 2//\n-//ietf//dtd html level 3//\n\
-//ietf//dtd html strict level 0//\n-//ietf//dtd html strict level 1//\n\
-//ietf//dtd html strict level 2//\n-//ietf//dtd html strict level 3//\n-//ietf//dtd html strict//\n\
-//ietf//dtd html//\n-//metrius//dtd metrius presentational//\n\
-//microsoft//dtd internet explorer 2.0 html strict//\n-//microsoft//dtd internet explorer 2.0 html//\n\
-//microsoft//dtd internet explorer 2.0 tables//\n-//microsoft//dtd internet explorer 3.0 html strict//\n\
-//microsoft//dtd internet explorer 3.0 html//\n-//microsoft//dtd internet explorer 3.0 tables//\n\
-//netscape comm. corp.//dtd html//\n-//netscape comm. corp.//dtd strict html//\n\
-//o'reilly and associates//dtd html 2.0//\n-//o'reilly and associates//dtd html extended 1.0//\n\
-//o'reilly and associates//dtd html extended relaxed 1.0//\n-//sq//dtd html 2.0 hotmetal + extensions//\n\
-//softquad software//dtd hotmetal pro 6.0::19990601::extensions to html 4.0//\n\
-//softquad//dtd hotmetal pro 4.0::19971010::extensions to html 4.0//\n\
-//spyglass//dtd html 2.0 extended//\n-//sun microsystems corp.//dtd hotjava html//\n\
-//sun microsystems corp.//dtd hotjava strict html//\n-//w3c//dtd html 3 1995-03-24//\n\
-//w3c//dtd html 3.2 draft//\n-//w3c//dtd html 3.2 final//\n-//w3c//dtd html 3.2//\n\
-//w3c//dtd html 3.2s draft//\n-//w3c//dtd html 4.0 frameset//\n-//w3c//dtd html 4.0 transitional//\n\
-//w3c//dtd html experimental 19960712//\n-//w3c//dtd html experimental 970421//\n\
-//w3c//dtd w3 html//\n-//w3o//dtd w3 html 3.0//\n-//webtechs//dtd mozilla html 2.0//\n\
-//webtechs//dtd mozilla html//";
        if QUIRKS_PREFIXES
            .split('\n')
            .any(|pfx| low.starts_with(pfx.as_bytes()))
        {
            return QuirksMode::Quirks;
        }
        if low.starts_with(b"-//w3c//dtd html 4.01 frameset//")
            || low.starts_with(b"-//w3c//dtd html 4.01 transitional//")
        {
            return if sys_id.is_none() {
                QuirksMode::Quirks
            } else {
                QuirksMode::LimitedQuirks
            };
        }
        if low.starts_with(b"-//w3c//dtd xhtml 1.0 frameset//")
            || low.starts_with(b"-//w3c//dtd xhtml 1.0 transitional//")
        {
            return QuirksMode::LimitedQuirks;
        }
    }
    QuirksMode::NoQuirks
}
