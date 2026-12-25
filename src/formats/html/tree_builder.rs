//! WHATWG HTML5 tree construction (§13.2.6) with O(1) inherited scope bitmasks, bounded
//! Adoption Agency Algorithm, foster parenting, foreign content (`<svg>`/`<math>`), quirks mode,
//! and strict depth/node-count DoS caps (`no_std + alloc`, zero `unsafe`).

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use super::arena::{NONE, StagingArena, StagingAttr, StagingKind, StrSpan};
use super::atoms::{
    AttrNs, Namespace, TagAtom, adjust_foreign_attr, adjust_mathml_attr_name, adjust_svg_attr_name,
    adjust_svg_tag_name, is_mathml_text_integration_point, is_special_foreign, meta,
};
use super::tokenizer::{
    DoctypeToken, RawAttr, StartTag, TextMode, TextTok, Token, Tokenizer, is_html_ws,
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

// Compile-time verification of `TagAtom` bitmask layout:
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
}

#[derive(Debug, Clone, Copy)]
enum AfeEntry {
    Marker,
    Elem {
        node: u32,
        atom: TagAtom,
        attr_hash: u64,
    },
}

const MAX_AFE_ENTRIES: usize = 128;

/// Built HTML5 staging tree plus document quirks mode.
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
    let mut tb = TreeBuilder::new(src, opts, Some((ctx_atom, ctx_lower.into_bytes())))?;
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
    afe: Vec<AfeEntry>,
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
    max_depth: usize,
    strict_depth: bool,
    spec_mode: SpecMode,
    scripting: bool,
    context_atom: Option<TagAtom>,
    fragment_root: Option<u32>,
}

impl<'a> TreeBuilder<'a> {
    fn new(
        src: &'a [u8],
        opts: &HtmlParseOptions,
        fragment_ctx: Option<(TagAtom, Vec<u8>)>,
    ) -> Result<Self, HtmlError> {
        let mut tb = Self {
            src,
            tok: Tokenizer::new(src, opts.spec_mode),
            arena: StagingArena::new(src.len(), opts.max_nodes),
            stack: Vec::with_capacity(32),
            afe: Vec::with_capacity(16),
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
            max_depth: opts.max_depth.max(4),
            strict_depth: opts.strict_depth,
            spec_mode: opts.spec_mode,
            scripting: opts.scripting,
            context_atom: fragment_ctx.as_ref().map(|(a, _)| *a),
            fragment_root: None,
        };
        if let Some((ctx_atom, ctx_bytes)) = fragment_ctx {
            match ctx_atom {
                TagAtom::Title | TagAtom::Textarea => {
                    tb.tok.mode = TextMode::Rcdata;
                    tb.tok.set_last_start_tag(&ctx_bytes);
                }
                TagAtom::Style
                | TagAtom::Xmp
                | TagAtom::Iframe
                | TagAtom::Noembed
                | TagAtom::Noframes => {
                    tb.tok.mode = TextMode::Rawtext;
                    tb.tok.set_last_start_tag(&ctx_bytes);
                }
                TagAtom::Script => {
                    tb.tok.mode = TextMode::ScriptData;
                    tb.tok.set_last_start_tag(&ctx_bytes);
                }
                TagAtom::Noscript if tb.scripting => {
                    tb.tok.mode = TextMode::Rawtext;
                    tb.tok.set_last_start_tag(&ctx_bytes);
                }
                TagAtom::Plaintext => tb.tok.mode = TextMode::Plaintext,
                _ => {}
            }
            let html_span = tb.arena.push_utf8(b"html")?;
            let root = tb.arena.alloc_node(StagingKind::Element {
                atom: TagAtom::Html,
                ns: Namespace::Html,
                name: html_span,
                attr_lo: 0,
                attr_len: 0,
            })?;
            tb.arena.append_child(0, root);
            tb.push_stack(root, TagAtom::Html, Namespace::Html, false)?;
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
            self.tok.allow_cdata = self.adjusted_current_ns_atom().0 != Namespace::Html;
            let token = self.tok.next_token();
            let is_eof = matches!(token, Token::Eof);
            self.process_token(token)?;
            if is_eof {
                return Ok(());
            }
        }
    }

    #[inline]
    fn cur_atom(&self) -> Option<TagAtom> {
        self.stack.last().map(|e| e.atom)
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
        if is_mathml_text_integration_point(ns, atom) {
            match token {
                Token::StartTag(t) if !matches!(t.atom, TagAtom::Mglyph | TagAtom::Malignmark) => {
                    return false;
                }
                Token::Text(_) => return false,
                _ => {}
            }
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
            sd |= b;
            sb |= b;
            sl |= b;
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
        }
    }

    fn push_stack(
        &mut self,
        node: u32,
        atom: TagAtom,
        ns: Namespace,
        html_int: bool,
    ) -> Result<(), HtmlError> {
        if self.stack.len() >= self.max_depth {
            return if self.strict_depth {
                Err(HtmlError::DepthExceeded)
            } else {
                Ok(())
            };
        }
        let entry = Self::compute_entry(self.stack.last(), node, atom, ns, html_int);
        self.stack.push(entry);
        Ok(())
    }

    fn recompute_scopes_from(&mut self, start: usize) {
        for i in start..self.stack.len() {
            let prev = i.checked_sub(1).map(|p| &self.stack[p]);
            let c = self.stack[i];
            self.stack[i] = Self::compute_entry(prev, c.node, c.atom, c.ns, c.html_integration);
        }
    }

    #[inline(always)]
    fn in_scope(&self, atom: TagAtom) -> bool {
        let bit = scope_bit(atom);
        bit != 0
            && self
                .stack
                .last()
                .is_some_and(|e| (e.scope_default & bit) != 0)
    }

    #[inline(always)]
    fn in_button_scope(&self, atom: TagAtom) -> bool {
        let bit = scope_bit(atom);
        bit != 0
            && self
                .stack
                .last()
                .is_some_and(|e| (e.scope_button & bit) != 0)
    }

    #[inline(always)]
    fn in_list_item_scope(&self, atom: TagAtom) -> bool {
        let bit = scope_bit(atom);
        bit != 0 && self.stack.last().is_some_and(|e| (e.scope_list & bit) != 0)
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
    fn in_select_scope(&self) -> bool {
        self.stack.last().is_some_and(|e| e.in_select_scope)
    }

    #[inline(always)]
    fn any_heading_in_scope(&self) -> bool {
        self.stack
            .last()
            .is_some_and(|e| (e.scope_default & HEADING_SCOPE_MASK) != 0)
    }

    fn has_on_stack(&self, atom: TagAtom) -> bool {
        self.stack
            .iter()
            .rev()
            .any(|e| e.ns == Namespace::Html && e.atom == atom)
    }

    fn pop_until(&mut self, atom: TagAtom) {
        while let Some(e) = self.stack.pop() {
            if e.ns == Namespace::Html && e.atom == atom {
                break;
            }
        }
    }

    fn generate_implied_end_tags(&mut self, except: Option<TagAtom>) {
        while let Some(e) = self.stack.last() {
            if e.ns == Namespace::Html
                && (e.atom.flags() & meta::IMPLIED_END) != 0
                && Some(e.atom) != except
            {
                self.stack.pop();
            } else {
                break;
            }
        }
    }

    fn generate_all_implied_end_tags_thoroughly(&mut self) {
        while let Some(e) = self.stack.last() {
            if e.ns == Namespace::Html
                && (e.atom.flags() & (meta::IMPLIED_END | meta::THOROUGH_IMPLIED)) != 0
            {
                self.stack.pop();
            } else {
                break;
            }
        }
    }

    fn close_p_in_button_scope(&mut self) {
        if self.in_button_scope(TagAtom::P) {
            self.generate_implied_end_tags(Some(TagAtom::P));
            self.pop_until(TagAtom::P);
        }
    }

    fn clear_stack_until(&mut self, pred: impl Fn(TagAtom) -> bool) {
        while let Some(e) = self.stack.last() {
            if e.ns == Namespace::Html && pred(e.atom) {
                break;
            }
            self.stack.pop();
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
                TagAtom::Select if self.spec_mode == SpecMode::Html5LibLegacy => {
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
                TagAtom::Select => Mode::InBody,
                TagAtom::Td | TagAtom::Th if !last => Mode::InCell,
                TagAtom::Tr => Mode::InRow,
                TagAtom::Tbody | TagAtom::Thead | TagAtom::Tfoot => Mode::InTableBody,
                TagAtom::Caption => Mode::InCaption,
                TagAtom::Colgroup => Mode::InColumnGroup,
                TagAtom::Table => Mode::InTable,
                TagAtom::Template => self
                    .template_modes
                    .last()
                    .copied()
                    .unwrap_or(Mode::InTemplate),
                TagAtom::Head if !last => Mode::InHead,
                TagAtom::Body => Mode::InBody,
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

    fn intern_span(
        &mut self,
        bytes: &[u8],
        src_span: Option<(usize, usize)>,
    ) -> Result<StrSpan, HtmlError> {
        match src_span {
            Some((lo, len)) if lo + len <= u32::MAX as usize => Ok(StrSpan::src(lo, len)),
            _ => self.arena.push_utf8(bytes),
        }
    }

    fn intern_attrs(
        &mut self,
        raw_attrs: &[RawAttr],
        ns: Namespace,
    ) -> Result<(u32, u16), HtmlError> {
        if raw_attrs.is_empty() {
            return Ok((0, 0));
        }
        let attr_lo = self.arena.attrs.len() as u32;
        let count = raw_attrs.len().min(u16::MAX as usize);
        if self.arena.attrs.try_reserve(count).is_err() {
            return Err(HtmlError::OutOfMemory);
        }
        for ra in &raw_attrs[..count] {
            let (name_span, attr_ns) = match ns {
                Namespace::Html => (self.intern_span(&ra.name, ra.name_src)?, AttrNs::None),
                Namespace::Svg => {
                    if let Some((adj, ans)) = adjust_foreign_attr(&ra.name) {
                        (self.arena.push_utf8(adj.as_bytes())?, ans)
                    } else if let Some(adj) = adjust_svg_attr_name(&ra.name) {
                        (self.arena.push_utf8(adj.as_bytes())?, AttrNs::None)
                    } else {
                        (self.intern_span(&ra.name, ra.name_src)?, AttrNs::None)
                    }
                }
                Namespace::MathMl => {
                    if let Some((adj, ans)) = adjust_foreign_attr(&ra.name) {
                        (self.arena.push_utf8(adj.as_bytes())?, ans)
                    } else if let Some(adj) = adjust_mathml_attr_name(&ra.name) {
                        (self.arena.push_utf8(adj.as_bytes())?, AttrNs::None)
                    } else {
                        (self.intern_span(&ra.name, ra.name_src)?, AttrNs::None)
                    }
                }
            };
            let val_span = self.intern_span(&ra.value, ra.value_src)?;
            self.arena.attrs.push(StagingAttr {
                name: name_span,
                value: val_span,
                ns: attr_ns,
            });
        }
        Ok((attr_lo, count as u16))
    }

    fn insert_tag(&mut self, t: &StartTag, ns: Namespace, push: bool) -> Result<u32, HtmlError> {
        let name_span = if ns == Namespace::Svg
            && let Some(adj) = adjust_svg_tag_name(&t.name)
        {
            self.arena.push_utf8(adj.as_bytes())?
        } else {
            self.intern_span(&t.name, t.name_src)?
        };
        let (attr_lo, attr_len) = self.intern_attrs(&t.attrs, ns)?;
        let nid = self.arena.alloc_node(StagingKind::Element {
            atom: t.atom,
            ns,
            name: name_span,
            attr_lo,
            attr_len,
        })?;
        let (parent, before) = self.appropriate_insertion_place(None);
        self.arena.insert_before(parent, before, nid);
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
    fn insert_html(&mut self, t: &StartTag, push: bool) -> Result<u32, HtmlError> {
        self.insert_tag(t, Namespace::Html, push)
    }

    fn insert_implied(&mut self, atom: TagAtom, push: bool) -> Result<u32, HtmlError> {
        let name_span = self.arena.push_utf8(atom.as_bytes())?;
        let nid = self.arena.alloc_node(StagingKind::Element {
            atom,
            ns: Namespace::Html,
            name: name_span,
            attr_lo: 0,
            attr_len: 0,
        })?;
        let (parent, before) = self.appropriate_insertion_place(None);
        self.arena.insert_before(parent, before, nid);
        if push {
            self.push_stack(nid, atom, Namespace::Html, false)?;
        }
        Ok(nid)
    }

    #[inline]
    fn enter_raw_mode(&mut self, tm: TextMode) {
        self.tok.mode = tm;
        self.orig_mode = self.mode;
        self.mode = Mode::Text;
    }

    fn insert_comment(
        &mut self,
        c: &TextTok,
        parent_override: Option<u32>,
    ) -> Result<(), HtmlError> {
        let span = self.intern_span(&c.data, c.src_span)?;
        let cid = self.arena.alloc_node(StagingKind::Comment { span })?;
        let (parent, before) =
            parent_override.map_or_else(|| self.appropriate_insertion_place(None), |p| (p, NONE));
        self.arena.insert_before(parent, before, cid);
        Ok(())
    }

    fn insert_pi(
        &mut self,
        target: &[u8],
        data: &[u8],
        parent_override: Option<u32>,
    ) -> Result<(), HtmlError> {
        let tspan = self.arena.push_utf8(target)?;
        let dspan = self.arena.push_utf8(data)?;
        let pid = self.arena.alloc_node(StagingKind::Pi {
            target: tspan,
            data: dspan,
        })?;
        let (parent, before) =
            parent_override.map_or_else(|| self.appropriate_insertion_place(None), |p| (p, NONE));
        self.arena.insert_before(parent, before, pid);
        Ok(())
    }

    fn insert_text(
        &mut self,
        text: &[u8],
        src_span: Option<(usize, usize)>,
    ) -> Result<(), HtmlError> {
        if text.is_empty() {
            return Ok(());
        }
        let (parent, before) = self.appropriate_insertion_place(None);
        if parent == 0 && self.fragment_root.is_none() {
            return Ok(());
        }
        self.arena
            .append_text(parent, before, self.src, text, src_span)
    }

    fn insert_text_strip_nul(
        &mut self,
        text: &[u8],
        src_span: Option<(usize, usize)>,
    ) -> Result<(), HtmlError> {
        if memchr::memchr(0, text).is_none() {
            return self.insert_text(text, src_span);
        }
        let clean: Vec<u8> = text.iter().copied().filter(|&b| b != 0).collect();
        self.insert_text(&clean, None)
    }

    // -------------------------------------------------------------------------
    // Active Formatting Elements & Bounded Adoption Agency Algorithm (8 x 3)
    // -------------------------------------------------------------------------

    fn compute_attr_hash(&self, node: u32) -> u64 {
        let StagingKind::Element {
            attr_lo, attr_len, ..
        } = self.arena.nodes[node as usize].kind
        else {
            return 0;
        };
        let mut acc = 0x517c_c1b7_2722_0a95u64 ^ u64::from(attr_len);
        for a in &self.arena.attrs[attr_lo as usize..attr_lo as usize + attr_len as usize] {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &b in a.name.as_bytes(self.src, &self.arena.utf8) {
                h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
            }
            h ^= 0xFF;
            for &b in a.value.as_bytes(self.src, &self.arena.utf8) {
                h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
            }
            acc ^= h;
        }
        acc
    }

    fn attrs_equal(&self, a: u32, b: u32) -> bool {
        let (
            StagingKind::Element {
                attr_lo: alo,
                attr_len: alen,
                ..
            },
            StagingKind::Element {
                attr_lo: blo,
                attr_len: blen,
                ..
            },
        ) = (
            self.arena.nodes[a as usize].kind,
            self.arena.nodes[b as usize].kind,
        )
        else {
            return false;
        };
        if alen != blen {
            return false;
        }
        let sa = &self.arena.attrs[alo as usize..alo as usize + alen as usize];
        let sb = &self.arena.attrs[blo as usize..blo as usize + blen as usize];
        sa.iter().all(|aa| {
            let (an, av) = (
                aa.name.as_bytes(self.src, &self.arena.utf8),
                aa.value.as_bytes(self.src, &self.arena.utf8),
            );
            sb.iter().any(|ba| {
                ba.name.as_bytes(self.src, &self.arena.utf8) == an
                    && ba.value.as_bytes(self.src, &self.arena.utf8) == av
            })
        })
    }

    fn push_afe(&mut self, node: u32, atom: TagAtom) {
        let attr_hash = self.compute_attr_hash(node);
        let (mut matches, mut earliest) = (0usize, None);
        for (i, &entry) in self.afe.iter().enumerate().rev() {
            match entry {
                AfeEntry::Marker => break,
                AfeEntry::Elem {
                    node: en,
                    atom: ea,
                    attr_hash: eh,
                } if ea == atom && eh == attr_hash && self.attrs_equal(en, node) => {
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
            self.afe.remove(0);
        }
        self.afe.push(AfeEntry::Elem {
            node,
            atom,
            attr_hash,
        });
    }

    fn clear_afe_to_last_marker(&mut self) {
        while let Some(e) = self.afe.pop() {
            if matches!(e, AfeEntry::Marker) {
                break;
            }
        }
    }

    fn is_in_stack(&self, node: u32) -> bool {
        self.stack.iter().rev().any(|e| e.node == node)
    }

    fn reconstruct_afe(&mut self) -> Result<(), HtmlError> {
        let Some(&last) = self.afe.last() else {
            return Ok(());
        };
        if matches!(last, AfeEntry::Marker)
            || matches!(last, AfeEntry::Elem { node, .. } if self.is_in_stack(node))
        {
            return Ok(());
        }
        let mut idx = self.afe.len() - 1;
        while idx > 0 {
            idx -= 1;
            if matches!(self.afe[idx], AfeEntry::Marker)
                || matches!(self.afe[idx], AfeEntry::Elem { node, .. } if self.is_in_stack(node))
            {
                idx += 1;
                break;
            }
        }
        while idx < self.afe.len() {
            if let AfeEntry::Elem {
                node,
                atom,
                attr_hash,
            } = self.afe[idx]
            {
                let cloned = self.arena.clone_element(node)?;
                let (parent, before) = self.appropriate_insertion_place(None);
                self.arena.insert_before(parent, before, cloned);
                self.push_stack(cloned, atom, Namespace::Html, false)?;
                self.afe[idx] = AfeEntry::Elem {
                    node: cloned,
                    atom,
                    attr_hash,
                };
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
                .any(|e| matches!(e, AfeEntry::Elem { node, .. } if *node == top.node))
        {
            self.stack.pop();
            return Ok(());
        }
        for _ in 0..8 {
            let found = self
                .afe
                .iter()
                .enumerate()
                .rev()
                .find_map(|(i, &e)| match e {
                    AfeEntry::Marker => Some(None),
                    AfeEntry::Elem {
                        node,
                        atom,
                        attr_hash,
                    } if atom == subject => Some(Some((i, node, attr_hash))),
                    _ => None,
                });
            let Some(Some((mut fmt_afe_pos, fmt_node, fmt_hash))) = found else {
                self.any_other_end_tag(subject, subject.as_bytes());
                return Ok(());
            };
            let Some(fmt_stack_pos) = self.stack.iter().rposition(|e| e.node == fmt_node) else {
                self.afe.remove(fmt_afe_pos);
                return Ok(());
            };
            if !self.in_scope(subject) {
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
                self.stack.truncate(fmt_stack_pos);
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
                let in_afe = self
                    .afe
                    .iter()
                    .position(|e| matches!(e, AfeEntry::Elem { node, .. } if *node == ne.node));
                if inner > 3
                    && let Some(pos) = in_afe
                {
                    self.afe.remove(pos);
                    fmt_afe_pos -= usize::from(pos < fmt_afe_pos);
                    bookmark -= usize::from(pos < bookmark);
                    continue;
                }
                let Some(afe_pos) = in_afe else {
                    self.stack.remove(node_pos);
                    fb_pos -= 1;
                    self.recompute_scopes_from(node_pos);
                    continue;
                };
                let cloned = self.arena.clone_element(ne.node)?;
                let hash = self.compute_attr_hash(cloned);
                self.afe[afe_pos] = AfeEntry::Elem {
                    node: cloned,
                    atom: ne.atom,
                    attr_hash: hash,
                };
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
                if bookmark > fmt_afe_pos {
                    bookmark -= 1;
                }
            }
            let bm = bookmark.min(self.afe.len());
            self.afe.insert(
                bm,
                AfeEntry::Elem {
                    node: new_fmt,
                    atom: subject,
                    attr_hash: fmt_hash,
                },
            );
            self.stack.remove(fmt_stack_pos);
            let ins_at = fb_pos.min(self.stack.len());
            self.stack.insert(
                ins_at,
                StackEntry {
                    node: new_fmt,
                    atom: subject,
                    ns: Namespace::Html,
                    scope_default: 0,
                    scope_button: 0,
                    scope_list: 0,
                    scope_table: 0,
                    in_select_scope: false,
                    html_integration: false,
                },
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
            self.stack.pop();
        }
    }

    fn process_foreign(&mut self, token: Token) -> Result<(), HtmlError> {
        match token {
            Token::Text(t) => {
                let bytes = t.as_bytes(self.src);
                if memchr::memchr(0, bytes).is_some() {
                    let mut rep = Vec::with_capacity(bytes.len());
                    for &b in bytes {
                        if b == 0 {
                            rep.extend_from_slice("\u{FFFD}".as_bytes());
                        } else {
                            rep.push(b);
                        }
                    }
                    if rep.iter().any(|&b| !is_html_ws(b)) {
                        self.frameset_ok = false;
                    }
                    self.insert_text(&rep, None)?;
                } else {
                    if bytes.iter().any(|&b| !is_html_ws(b)) {
                        self.frameset_ok = false;
                    }
                    self.insert_text(bytes, t.src_span)?;
                }
            }
            Token::Comment(c) => self.insert_comment(&c, None)?,
            Token::Pi { target, data } => self.insert_pi(&target, &data, None)?,
            Token::Doctype(_) | Token::Eof => {}
            Token::StartTag(t) => {
                let font_break = t.atom == TagAtom::Font
                    && t.attrs
                        .iter()
                        .any(|a| matches!(a.name.as_slice(), b"color" | b"face" | b"size"));
                if (t.atom.flags() & meta::FOREIGN_BREAKOUT) != 0 || font_break {
                    self.pop_to_html_or_integration();
                    return self.process_in_mode(self.mode, Token::StartTag(t));
                }
                let ns = self.adjusted_current_ns_atom().0;
                self.insert_tag(&t, ns, !t.self_closing)?;
            }
            Token::EndTag { atom, name } => {
                if matches!(atom, TagAtom::Br | TagAtom::P) {
                    self.pop_to_html_or_integration();
                    return self.process_in_mode(self.mode, Token::EndTag { atom, name });
                }
                for i in (0..self.stack.len()).rev() {
                    let entry = self.stack[i];
                    let same = if atom != TagAtom::Other {
                        entry.atom == atom
                    } else if let StagingKind::Element { name: en, .. } =
                        self.arena.nodes[entry.node as usize].kind
                    {
                        en.as_bytes(self.src, &self.arena.utf8)
                            .eq_ignore_ascii_case(&name)
                    } else {
                        false
                    };
                    if same {
                        self.stack.truncate(i);
                        return Ok(());
                    }
                    if i > 0 && self.stack[i - 1].ns == Namespace::Html {
                        return self.process_in_mode(self.mode, Token::EndTag { atom, name });
                    }
                }
            }
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Insertion Modes
    // -------------------------------------------------------------------------

    fn process_in_mode(&mut self, mode: Mode, token: Token) -> Result<(), HtmlError> {
        match mode {
            Mode::Initial => self.mode_initial(token),
            Mode::BeforeHtml => self.mode_before_html(token),
            Mode::BeforeHead => self.mode_before_head(token),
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
            Mode::InFrameset => self.mode_in_frameset(token),
            Mode::AfterFrameset => self.mode_after_frameset(token),
            Mode::AfterAfterBody => self.mode_after_after_body(token),
            Mode::AfterAfterFrameset => self.mode_after_after_frameset(token),
        }
    }

    fn mode_initial(&mut self, token: Token) -> Result<(), HtmlError> {
        match token {
            Token::Text(t) if t.as_bytes(self.src).iter().all(|&b| is_html_ws(b)) => Ok(()),
            Token::Comment(c) => self.insert_comment(&c, Some(0)),
            Token::Pi { target, data } => self.insert_pi(&target, &data, Some(0)),
            Token::Doctype(dt) => {
                self.quirks_mode = classify_doctype_quirks(&dt);
                let text = StrSpan::src(dt.raw_inner.0, dt.raw_inner.1 - dt.raw_inner.0);
                let nid = self.arena.alloc_node(StagingKind::Doctype { text })?;
                self.arena.append_child(0, nid);
                self.mode = Mode::BeforeHtml;
                Ok(())
            }
            other => {
                self.quirks_mode = QuirksMode::Quirks;
                self.mode = Mode::BeforeHtml;
                self.mode_before_html(other)
            }
        }
    }

    fn mode_before_html(&mut self, token: Token) -> Result<(), HtmlError> {
        match token {
            Token::Doctype(_) => Ok(()),
            Token::Comment(c) => self.insert_comment(&c, Some(0)),
            Token::Pi { target, data } => self.insert_pi(&target, &data, Some(0)),
            Token::Text(t) => {
                let (_, Some(rest)) = t.split_leading_ws(self.src) else {
                    return Ok(());
                };
                self.insert_implied(TagAtom::Html, true)?;
                self.mode = Mode::BeforeHead;
                self.mode_before_head(Token::Text(rest))
            }
            Token::StartTag(t) if t.atom == TagAtom::Html => {
                self.insert_html(&t, true)?;
                self.mode = Mode::BeforeHead;
                Ok(())
            }
            Token::EndTag { atom, .. }
                if !matches!(
                    atom,
                    TagAtom::Head | TagAtom::Body | TagAtom::Html | TagAtom::Br
                ) =>
            {
                Ok(())
            }
            other => {
                self.insert_implied(TagAtom::Html, true)?;
                self.mode = Mode::BeforeHead;
                self.mode_before_head(other)
            }
        }
    }

    fn mode_before_head(&mut self, token: Token) -> Result<(), HtmlError> {
        match token {
            Token::Doctype(_) => Ok(()),
            Token::Comment(c) => self.insert_comment(&c, None),
            Token::Pi { target, data } => self.insert_pi(&target, &data, None),
            Token::Text(t) => {
                let (_, Some(rest)) = t.split_leading_ws(self.src) else {
                    return Ok(());
                };
                self.head_elem = self.insert_implied(TagAtom::Head, true)?;
                self.mode = Mode::InHead;
                self.mode_in_head(Token::Text(rest))
            }
            Token::StartTag(t) if t.atom == TagAtom::Html => self.merge_into_html(&t.attrs),
            Token::StartTag(t) if t.atom == TagAtom::Head => {
                self.head_elem = self.insert_html(&t, true)?;
                self.mode = Mode::InHead;
                Ok(())
            }
            Token::EndTag { atom, .. }
                if !matches!(
                    atom,
                    TagAtom::Head | TagAtom::Body | TagAtom::Html | TagAtom::Br
                ) =>
            {
                Ok(())
            }
            other => {
                self.head_elem = self.insert_implied(TagAtom::Head, true)?;
                self.mode = Mode::InHead;
                self.mode_in_head(other)
            }
        }
    }

    fn mode_in_head(&mut self, token: Token) -> Result<(), HtmlError> {
        match token {
            Token::Text(t) => {
                let (ws, rest) = t.split_leading_ws(self.src);
                if let Some(w) = ws {
                    self.insert_text(w.as_bytes(self.src), w.src_span)?;
                }
                if let Some(r) = rest {
                    self.stack.pop();
                    self.mode = Mode::AfterHead;
                    return self.mode_after_head(Token::Text(r));
                }
                Ok(())
            }
            Token::Comment(c) => self.insert_comment(&c, None),
            Token::Pi { target, data } => self.insert_pi(&target, &data, None),
            Token::Doctype(_) => Ok(()),
            Token::StartTag(t) => match t.atom {
                TagAtom::Html => self.merge_into_html(&t.attrs),
                TagAtom::Base
                | TagAtom::Basefont
                | TagAtom::Bgsound
                | TagAtom::Link
                | TagAtom::Meta => self.insert_html(&t, false).map(|_| ()),
                TagAtom::Title => {
                    self.insert_html(&t, true)?;
                    self.enter_raw_mode(TextMode::Rcdata);
                    Ok(())
                }
                TagAtom::Noframes | TagAtom::Style => {
                    self.insert_html(&t, true)?;
                    self.enter_raw_mode(TextMode::Rawtext);
                    Ok(())
                }
                TagAtom::Noscript => {
                    self.insert_html(&t, true)?;
                    if self.scripting {
                        self.enter_raw_mode(TextMode::Rawtext);
                    } else {
                        self.mode = Mode::InHeadNoscript;
                    }
                    Ok(())
                }
                TagAtom::Script => {
                    self.insert_html(&t, true)?;
                    self.enter_raw_mode(TextMode::ScriptData);
                    Ok(())
                }
                TagAtom::Template => {
                    self.insert_html(&t, true)?;
                    self.afe.push(AfeEntry::Marker);
                    self.frameset_ok = false;
                    self.mode = Mode::InTemplate;
                    self.template_modes.push(Mode::InTemplate);
                    Ok(())
                }
                TagAtom::Head => Ok(()),
                _ => {
                    self.stack.pop();
                    self.mode = Mode::AfterHead;
                    self.mode_after_head(Token::StartTag(t))
                }
            },
            Token::EndTag {
                atom: TagAtom::Head,
                ..
            } => {
                self.stack.pop();
                self.mode = Mode::AfterHead;
                Ok(())
            }
            Token::EndTag {
                atom: TagAtom::Template,
                ..
            } => {
                if self.has_on_stack(TagAtom::Template) {
                    self.generate_all_implied_end_tags_thoroughly();
                    self.pop_until(TagAtom::Template);
                    self.clear_afe_to_last_marker();
                    self.template_modes.pop();
                    self.reset_insertion_mode();
                }
                Ok(())
            }
            Token::EndTag { atom, .. }
                if !matches!(atom, TagAtom::Body | TagAtom::Html | TagAtom::Br) =>
            {
                Ok(())
            }
            other => {
                self.stack.pop();
                self.mode = Mode::AfterHead;
                self.mode_after_head(other)
            }
        }
    }

    fn mode_in_head_noscript(&mut self, token: Token) -> Result<(), HtmlError> {
        match token {
            Token::Doctype(_) => Ok(()),
            Token::StartTag(t) if t.atom == TagAtom::Html => self.merge_into_html(&t.attrs),
            Token::EndTag {
                atom: TagAtom::Noscript,
                ..
            } => {
                self.stack.pop();
                self.mode = Mode::InHead;
                Ok(())
            }
            Token::Comment(_) | Token::Pi { .. } => self.mode_in_head(token),
            Token::Text(t) if t.as_bytes(self.src).iter().all(|&b| is_html_ws(b)) => {
                self.mode_in_head(Token::Text(t))
            }
            Token::StartTag(ref t)
                if matches!(
                    t.atom,
                    TagAtom::Basefont
                        | TagAtom::Bgsound
                        | TagAtom::Link
                        | TagAtom::Meta
                        | TagAtom::Noframes
                        | TagAtom::Style
                ) =>
            {
                self.mode_in_head(token)
            }
            Token::StartTag(t) if matches!(t.atom, TagAtom::Head | TagAtom::Noscript) => Ok(()),
            Token::EndTag { atom, .. } if atom != TagAtom::Br => Ok(()),
            other => {
                self.stack.pop();
                self.mode = Mode::InHead;
                self.mode_in_head(other)
            }
        }
    }

    fn mode_after_head(&mut self, token: Token) -> Result<(), HtmlError> {
        match token {
            Token::Text(t) => {
                let (ws, rest) = t.split_leading_ws(self.src);
                if let Some(w) = ws {
                    self.insert_text(w.as_bytes(self.src), w.src_span)?;
                }
                if let Some(r) = rest {
                    self.insert_implied(TagAtom::Body, true)?;
                    self.mode = Mode::InBody;
                    return self.mode_in_body(Token::Text(r));
                }
                Ok(())
            }
            Token::Comment(c) => self.insert_comment(&c, None),
            Token::Pi { target, data } => self.insert_pi(&target, &data, None),
            Token::Doctype(_) => Ok(()),
            Token::StartTag(t) => match t.atom {
                TagAtom::Html => self.merge_into_html(&t.attrs),
                TagAtom::Body => {
                    self.insert_html(&t, true)?;
                    self.frameset_ok = false;
                    self.mode = Mode::InBody;
                    Ok(())
                }
                TagAtom::Frameset => {
                    self.insert_html(&t, true)?;
                    self.mode = Mode::InFrameset;
                    Ok(())
                }
                a if is_head_start_tag(a) => {
                    if self.head_elem != NONE {
                        self.push_stack(self.head_elem, TagAtom::Head, Namespace::Html, false)?;
                        self.mode_in_head(Token::StartTag(t))?;
                        if let Some(p) = self.stack.iter().rposition(|e| e.node == self.head_elem) {
                            self.stack.remove(p);
                            self.recompute_scopes_from(p);
                        }
                    }
                    Ok(())
                }
                TagAtom::Head => Ok(()),
                _ => {
                    self.insert_implied(TagAtom::Body, true)?;
                    self.mode = Mode::InBody;
                    self.mode_in_body(Token::StartTag(t))
                }
            },
            Token::EndTag {
                atom: TagAtom::Template,
                ..
            } => self.mode_in_head(token),
            Token::EndTag { atom, .. }
                if !matches!(atom, TagAtom::Body | TagAtom::Html | TagAtom::Br) =>
            {
                Ok(())
            }
            other => {
                self.insert_implied(TagAtom::Body, true)?;
                self.mode = Mode::InBody;
                self.mode_in_body(other)
            }
        }
    }

    fn mode_text(&mut self, token: Token) -> Result<(), HtmlError> {
        match token {
            Token::Text(t) => {
                let bytes = t.as_bytes(self.src);
                if self.skip_leading_lf {
                    self.skip_leading_lf = false;
                    if bytes.starts_with(b"\n") {
                        return self.insert_text(
                            &bytes[1..],
                            t.src_span.map(|(lo, len)| (lo + 1, len - 1)),
                        );
                    }
                }
                self.insert_text(bytes, t.src_span)
            }
            Token::Eof => {
                self.skip_leading_lf = false;
                self.stack.pop();
                self.mode = self.orig_mode;
                self.process_in_mode(self.mode, Token::Eof)
            }
            Token::EndTag { .. } => {
                self.skip_leading_lf = false;
                self.stack.pop();
                self.mode = self.orig_mode;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn mode_in_body(&mut self, token: Token) -> Result<(), HtmlError> {
        match token {
            Token::Text(t) => {
                let mut bytes = t.as_bytes(self.src);
                let mut span = t.src_span;
                if self.skip_leading_lf {
                    self.skip_leading_lf = false;
                    if bytes.starts_with(b"\n") {
                        bytes = &bytes[1..];
                        span = span.map(|(lo, len)| (lo + 1, len - 1));
                        if bytes.is_empty() {
                            return Ok(());
                        }
                    }
                }
                if bytes.iter().any(|&b| b != 0 && !is_html_ws(b)) {
                    self.frameset_ok = false;
                }
                self.reconstruct_afe()?;
                self.insert_text_strip_nul(bytes, span)
            }
            Token::Comment(c) => self.insert_comment(&c, None),
            Token::Pi { target, data } => self.insert_pi(&target, &data, None),
            Token::Doctype(_) => Ok(()),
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
            Token::EndTag { atom, name } => {
                self.skip_leading_lf = false;
                self.in_body_end(atom, name)
            }
        }
    }

    fn in_body_start(&mut self, t: StartTag) -> Result<(), HtmlError> {
        use TagAtom::*;
        match t.atom {
            Html => self.merge_into_html(&t.attrs),
            Base | Basefont | Bgsound | Link | Meta | Noframes | Script | Style | Template
            | Title => self.mode_in_head(Token::StartTag(t)),
            Body => {
                if self.stack.len() > 1
                    && self.stack[1].ns == Namespace::Html
                    && self.stack[1].atom == Body
                    && !self.has_on_stack(Template)
                {
                    self.frameset_ok = false;
                    let body_id = self.stack[1].node;
                    let extra = self.build_staging_attrs(&t.attrs)?;
                    self.arena.merge_attrs_onto(body_id, &extra, self.src)?;
                }
                Ok(())
            }
            Frameset => {
                if self.frameset_ok && self.stack.len() > 1 && self.stack[1].atom == Body {
                    let body_id = self.stack[1].node;
                    self.arena.remove_from_parent(body_id);
                    self.stack.truncate(1);
                    self.insert_html(&t, true)?;
                    self.mode = Mode::InFrameset;
                }
                Ok(())
            }
            Pre | Listing => {
                self.close_p_in_button_scope();
                self.insert_html(&t, true)?;
                self.skip_leading_lf = true;
                self.frameset_ok = false;
                Ok(())
            }
            Form => {
                let in_tmpl = self.has_on_stack(Template);
                if self.form_elem != NONE && !in_tmpl {
                    return Ok(());
                }
                self.close_p_in_button_scope();
                let nid = self.insert_html(&t, true)?;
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
                self.insert_html(&t, true).map(|_| ())
            }
            Plaintext => {
                self.close_p_in_button_scope();
                self.insert_html(&t, true)?;
                self.tok.mode = TextMode::Plaintext;
                Ok(())
            }
            Button => {
                if self.in_scope(Button) {
                    self.generate_implied_end_tags(None);
                    self.pop_until(Button);
                }
                self.reconstruct_afe()?;
                self.insert_html(&t, true)?;
                self.frameset_ok = false;
                Ok(())
            }
            A => {
                let has_a = self
                    .afe
                    .iter()
                    .rev()
                    .take_while(|e| !matches!(e, AfeEntry::Marker))
                    .any(|e| matches!(e, AfeEntry::Elem { atom: A, .. }));
                if has_a {
                    self.run_adoption_agency(A)?;
                    if let Some(p) = self
                        .afe
                        .iter()
                        .rposition(|e| matches!(e, AfeEntry::Elem { atom: A, .. }))
                    {
                        self.afe.remove(p);
                    }
                    if let Some(p) = self
                        .stack
                        .iter()
                        .rposition(|e| e.ns == Namespace::Html && e.atom == A)
                    {
                        self.stack.remove(p);
                        self.recompute_scopes_from(p);
                    }
                }
                self.reconstruct_afe()?;
                let nid = self.insert_html(&t, true)?;
                self.push_afe(nid, A);
                Ok(())
            }
            Nobr => {
                self.reconstruct_afe()?;
                if self.in_scope(Nobr) {
                    self.run_adoption_agency(Nobr)?;
                    self.reconstruct_afe()?;
                }
                let nid = self.insert_html(&t, true)?;
                self.push_afe(nid, Nobr);
                Ok(())
            }
            a if a.is_formatting() => {
                self.reconstruct_afe()?;
                let nid = self.insert_html(&t, true)?;
                self.push_afe(nid, a);
                Ok(())
            }
            Applet | Marquee | Object => {
                self.reconstruct_afe()?;
                self.insert_html(&t, true)?;
                self.afe.push(AfeEntry::Marker);
                self.frameset_ok = false;
                Ok(())
            }
            Table => {
                if self.quirks_mode != QuirksMode::Quirks {
                    self.close_p_in_button_scope();
                }
                self.insert_html(&t, true)?;
                self.frameset_ok = false;
                self.mode = Mode::InTable;
                Ok(())
            }
            Area | Br | Embed | Img | Keygen | Wbr => {
                self.reconstruct_afe()?;
                self.insert_html(&t, false)?;
                self.frameset_ok = false;
                Ok(())
            }
            Input => {
                self.reconstruct_afe()?;
                let hidden = t
                    .attrs
                    .iter()
                    .any(|a| a.name == b"type" && a.value.eq_ignore_ascii_case(b"hidden"));
                self.insert_html(&t, false)?;
                if !hidden {
                    self.frameset_ok = false;
                }
                Ok(())
            }
            Param | Source | Track => self.insert_html(&t, false).map(|_| ()),
            Hr => {
                self.close_p_in_button_scope();
                self.insert_html(&t, false)?;
                self.frameset_ok = false;
                Ok(())
            }
            Image => {
                self.reconstruct_afe()?;
                let img_tag = StartTag {
                    atom: Img,
                    name: b"img".to_vec(),
                    name_src: None,
                    attrs: t.attrs,
                    self_closing: t.self_closing,
                };
                self.insert_html(&img_tag, false)?;
                self.frameset_ok = false;
                Ok(())
            }
            Textarea => {
                self.insert_html(&t, true)?;
                self.skip_leading_lf = true;
                self.frameset_ok = false;
                self.enter_raw_mode(TextMode::Rcdata);
                Ok(())
            }
            Xmp => {
                self.close_p_in_button_scope();
                self.reconstruct_afe()?;
                self.frameset_ok = false;
                self.insert_html(&t, true)?;
                self.enter_raw_mode(TextMode::Rawtext);
                Ok(())
            }
            Iframe | Noembed => {
                if t.atom == Iframe {
                    self.frameset_ok = false;
                }
                self.insert_html(&t, true)?;
                self.enter_raw_mode(TextMode::Rawtext);
                Ok(())
            }
            Noscript if self.scripting => {
                self.insert_html(&t, true)?;
                self.enter_raw_mode(TextMode::Rawtext);
                Ok(())
            }
            Select => {
                self.reconstruct_afe()?;
                self.insert_html(&t, true)?;
                self.frameset_ok = false;
                if self.spec_mode == SpecMode::Html5LibLegacy {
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
            Optgroup => {
                if self.cur_atom() == Some(Option) {
                    self.stack.pop();
                }
                if self.cur_atom() == Some(Optgroup) {
                    self.stack.pop();
                }
                self.reconstruct_afe()?;
                self.insert_html(&t, true).map(|_| ())
            }
            Option => {
                if self.cur_atom() == Some(Option) {
                    self.stack.pop();
                }
                self.reconstruct_afe()?;
                self.insert_html(&t, true).map(|_| ())
            }
            Rb | Rtc | Rp | Rt => {
                if self.in_scope(Ruby) {
                    self.generate_implied_end_tags(matches!(t.atom, Rp | Rt).then_some(Rtc));
                }
                self.insert_html(&t, true).map(|_| ())
            }
            Math => {
                self.reconstruct_afe()?;
                self.insert_tag(&t, Namespace::MathMl, !t.self_closing)
                    .map(|_| ())
            }
            Svg => {
                self.reconstruct_afe()?;
                self.insert_tag(&t, Namespace::Svg, !t.self_closing)
                    .map(|_| ())
            }
            Caption | Col | Colgroup | Frame | Head | Tbody | Td | Tfoot | Th | Thead | Tr => {
                Ok(())
            }
            a if a.is_heading() => {
                self.close_p_in_button_scope();
                if self
                    .stack
                    .last()
                    .is_some_and(|e| e.ns == Namespace::Html && e.atom.is_heading())
                {
                    self.stack.pop();
                }
                self.insert_html(&t, true).map(|_| ())
            }
            a if (a.flags() & meta::P_CLOSER) != 0 => {
                self.close_p_in_button_scope();
                self.insert_html(&t, true).map(|_| ())
            }
            _ => {
                self.reconstruct_afe()?;
                self.insert_html(&t, true).map(|_| ())
            }
        }
    }

    fn in_body_end(&mut self, atom: TagAtom, name: Vec<u8>) -> Result<(), HtmlError> {
        use TagAtom::*;
        match atom {
            Template => self.mode_in_head(Token::EndTag { atom, name }),
            Body => {
                if self.in_scope(Body) {
                    self.mode = Mode::AfterBody;
                }
                Ok(())
            }
            Html => {
                if self.in_scope(Body) {
                    self.mode = Mode::AfterBody;
                    return self.mode_after_body(Token::EndTag { atom, name });
                }
                Ok(())
            }
            Address | Article | Aside | Blockquote | Button | Center | Details | Dialog | Dir
            | Div | Dl | Fieldset | Figcaption | Figure | Footer | Header | Hgroup | Listing
            | Main | Menu | Nav | Ol | Pre | Search | Section | Summary | Ul => {
                if self.in_scope(atom) {
                    self.generate_implied_end_tags(None);
                    self.pop_until(atom);
                }
                Ok(())
            }
            Form => {
                if !self.has_on_stack(Template) {
                    let node = self.form_elem;
                    self.form_elem = NONE;
                    if node != NONE && self.in_scope(Form) {
                        self.generate_implied_end_tags(None);
                        if let Some(p) = self.stack.iter().rposition(|e| e.node == node) {
                            self.stack.remove(p);
                            self.recompute_scopes_from(p);
                        }
                    }
                } else if self.in_scope(Form) {
                    self.generate_implied_end_tags(None);
                    self.pop_until(Form);
                }
                Ok(())
            }
            P => {
                if !self.in_button_scope(P) {
                    self.insert_implied(P, true)?;
                }
                self.close_p_in_button_scope();
                Ok(())
            }
            Li => {
                if self.in_list_item_scope(Li) {
                    self.generate_implied_end_tags(Some(Li));
                    self.pop_until(Li);
                }
                Ok(())
            }
            Dd | Dt => {
                if self.in_scope(atom) {
                    self.generate_implied_end_tags(Some(atom));
                    self.pop_until(atom);
                }
                Ok(())
            }
            a if a.is_heading() => {
                if self.any_heading_in_scope() {
                    self.generate_implied_end_tags(None);
                    while let Some(e) = self.stack.pop() {
                        if e.ns == Namespace::Html && e.atom.is_heading() {
                            break;
                        }
                    }
                }
                Ok(())
            }
            a if a.is_formatting() => self.run_adoption_agency(a),
            Applet | Marquee | Object => {
                if self.in_scope(atom) {
                    self.generate_implied_end_tags(None);
                    self.pop_until(atom);
                    self.clear_afe_to_last_marker();
                }
                Ok(())
            }
            Br => {
                self.reconstruct_afe()?;
                self.insert_implied(Br, false)?;
                self.frameset_ok = false;
                Ok(())
            }
            _ => {
                self.any_other_end_tag(atom, &name);
                Ok(())
            }
        }
    }

    fn any_other_end_tag(&mut self, atom: TagAtom, name: &[u8]) {
        for i in (0..self.stack.len()).rev() {
            let e = self.stack[i];
            let matches = e.ns == Namespace::Html
                && if atom != TagAtom::Other {
                    e.atom == atom
                } else if let StagingKind::Element { name: en, .. } =
                    self.arena.nodes[e.node as usize].kind
                {
                    en.as_bytes(self.src, &self.arena.utf8) == name
                } else {
                    false
                };
            if matches {
                self.generate_implied_end_tags(Some(atom));
                if i < self.stack.len() {
                    self.stack.truncate(i);
                }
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
            Token::Comment(c) => self.insert_comment(&c, None),
            Token::Pi { target, data } => self.insert_pi(&target, &data, None),
            Token::Doctype(_) => Ok(()),
            Token::StartTag(t) => match t.atom {
                Caption => {
                    self.clear_stack_until(|a| matches!(a, Table | Template | Html));
                    self.afe.push(AfeEntry::Marker);
                    self.insert_html(&t, true)?;
                    self.mode = Mode::InCaption;
                    Ok(())
                }
                Colgroup => {
                    self.clear_stack_until(|a| matches!(a, Table | Template | Html));
                    self.insert_html(&t, true)?;
                    self.mode = Mode::InColumnGroup;
                    Ok(())
                }
                Col => {
                    self.clear_stack_until(|a| matches!(a, Table | Template | Html));
                    self.insert_implied(Colgroup, true)?;
                    self.mode = Mode::InColumnGroup;
                    self.mode_in_colgroup(Token::StartTag(t))
                }
                Tbody | Tfoot | Thead => {
                    self.clear_stack_until(|a| matches!(a, Table | Template | Html));
                    self.insert_html(&t, true)?;
                    self.mode = Mode::InTableBody;
                    Ok(())
                }
                Td | Th | Tr => {
                    self.clear_stack_until(|a| matches!(a, Table | Template | Html));
                    self.insert_implied(Tbody, true)?;
                    self.mode = Mode::InTableBody;
                    self.mode_in_table_body(Token::StartTag(t))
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
                Input
                    if t.attrs
                        .iter()
                        .any(|a| a.name == b"type" && a.value.eq_ignore_ascii_case(b"hidden")) =>
                {
                    self.insert_html(&t, false).map(|_| ())
                }
                Form => {
                    if self.form_elem == NONE && !self.has_on_stack(Template) {
                        self.form_elem = self.insert_html(&t, false)?;
                    }
                    Ok(())
                }
                _ => {
                    self.foster_parenting = true;
                    let r = self.mode_in_body(Token::StartTag(t));
                    self.foster_parenting = false;
                    r
                }
            },
            Token::EndTag { atom: Table, .. } => {
                if self.in_table_scope(Table) {
                    self.pop_until(Table);
                    self.reset_insertion_mode();
                }
                Ok(())
            }
            Token::EndTag {
                atom: Body | Caption | Col | Colgroup | Html | Tbody | Td | Tfoot | Th | Thead | Tr,
                ..
            } => Ok(()),
            Token::EndTag { atom: Template, .. } => self.mode_in_head(token),
            Token::Eof => self.mode_in_body(Token::Eof),
            other => {
                self.foster_parenting = true;
                let r = self.mode_in_body(other);
                self.foster_parenting = false;
                r
            }
        }
    }

    fn mode_in_table_text(&mut self, token: Token) -> Result<(), HtmlError> {
        if let Token::Text(t) = token {
            for &b in t.as_bytes(self.src) {
                if b != 0 {
                    self.pending_table_has_non_ws |= !is_html_ws(b);
                    self.pending_table_text.push(b);
                }
            }
            return Ok(());
        }
        let pending = core::mem::take(&mut self.pending_table_text);
        let non_ws = self.pending_table_has_non_ws;
        self.pending_table_has_non_ws = false;
        if !pending.is_empty() {
            if non_ws {
                self.foster_parenting = true;
                let r = self.mode_in_body(Token::Text(TextTok {
                    data: pending,
                    src_span: None,
                }));
                self.foster_parenting = false;
                r?;
            } else {
                self.insert_text(&pending, None)?;
            }
        }
        self.mode = self.orig_mode;
        self.process_in_mode(self.mode, token)
    }

    fn mode_in_caption(&mut self, token: Token) -> Result<(), HtmlError> {
        let close_caption = matches!(
            &token,
            Token::EndTag {
                atom: TagAtom::Caption | TagAtom::Table,
                ..
            }
        ) || matches!(&token, Token::StartTag(t) if is_table_struct_tag(t.atom));
        if close_caption {
            if self.in_table_scope(TagAtom::Caption) {
                self.generate_implied_end_tags(None);
                self.pop_until(TagAtom::Caption);
                self.clear_afe_to_last_marker();
                self.mode = Mode::InTable;
                if !matches!(
                    token,
                    Token::EndTag {
                        atom: TagAtom::Caption,
                        ..
                    }
                ) {
                    return self.mode_in_table(token);
                }
            }
            return Ok(());
        }
        if matches!(token, Token::EndTag { atom, .. } if is_table_ignorable_end(atom)) {
            return Ok(());
        }
        self.mode_in_body(token)
    }

    fn mode_in_colgroup(&mut self, token: Token) -> Result<(), HtmlError> {
        match token {
            Token::Text(t) => {
                let (ws, rest) = t.split_leading_ws(self.src);
                if let Some(w) = ws {
                    self.insert_text(w.as_bytes(self.src), w.src_span)?;
                }
                if let Some(r) = rest
                    && self.cur_atom() == Some(TagAtom::Colgroup)
                {
                    self.stack.pop();
                    self.mode = Mode::InTable;
                    return self.mode_in_table(Token::Text(r));
                }
                Ok(())
            }
            Token::Comment(c) => self.insert_comment(&c, None),
            Token::Pi { target, data } => self.insert_pi(&target, &data, None),
            Token::Doctype(_)
            | Token::EndTag {
                atom: TagAtom::Col, ..
            } => Ok(()),
            Token::StartTag(t) if t.atom == TagAtom::Html => self.merge_into_html(&t.attrs),
            Token::StartTag(t) if t.atom == TagAtom::Col => self.insert_html(&t, false).map(|_| ()),
            Token::EndTag {
                atom: TagAtom::Colgroup,
                ..
            } => {
                if self.cur_atom() == Some(TagAtom::Colgroup) {
                    self.stack.pop();
                    self.mode = Mode::InTable;
                }
                Ok(())
            }
            Token::StartTag(ref t) if t.atom == TagAtom::Template => self.mode_in_head(token),
            Token::EndTag {
                atom: TagAtom::Template,
                ..
            } => self.mode_in_head(token),
            Token::Eof => self.mode_in_body(Token::Eof),
            other => {
                if self.cur_atom() == Some(TagAtom::Colgroup) {
                    self.stack.pop();
                    self.mode = Mode::InTable;
                    return self.mode_in_table(other);
                }
                Ok(())
            }
        }
    }

    fn mode_in_table_body(&mut self, token: Token) -> Result<(), HtmlError> {
        use TagAtom::*;
        let clear_body = |s: &mut Self| {
            s.clear_stack_until(|a| matches!(a, Tbody | Tfoot | Thead | Template | Html))
        };
        match token {
            Token::StartTag(t) if t.atom == Tr => {
                clear_body(self);
                self.insert_html(&t, true)?;
                self.mode = Mode::InRow;
                Ok(())
            }
            Token::StartTag(t) if matches!(t.atom, Th | Td) => {
                clear_body(self);
                self.insert_implied(Tr, true)?;
                self.mode = Mode::InRow;
                self.mode_in_row(Token::StartTag(t))
            }
            Token::EndTag { atom, .. } if is_table_section(atom) => {
                if self.in_table_scope(atom) {
                    clear_body(self);
                    self.stack.pop();
                    self.mode = Mode::InTable;
                }
                Ok(())
            }
            Token::StartTag(ref t)
                if matches!(t.atom, Caption | Col | Colgroup) || is_table_section(t.atom) =>
            {
                if self.in_table_scope(Tbody)
                    || self.in_table_scope(Thead)
                    || self.in_table_scope(Tfoot)
                {
                    clear_body(self);
                    self.stack.pop();
                    self.mode = Mode::InTable;
                    return self.mode_in_table(token);
                }
                Ok(())
            }
            Token::EndTag { atom: Table, .. } => {
                if self.in_table_scope(Tbody)
                    || self.in_table_scope(Thead)
                    || self.in_table_scope(Tfoot)
                {
                    clear_body(self);
                    self.stack.pop();
                    self.mode = Mode::InTable;
                    return self.mode_in_table(token);
                }
                Ok(())
            }
            Token::EndTag { atom, .. } if is_table_ignorable_end(atom) => Ok(()),
            other => self.mode_in_table(other),
        }
    }

    fn mode_in_row(&mut self, token: Token) -> Result<(), HtmlError> {
        use TagAtom::*;
        let clear_row = |s: &mut Self| s.clear_stack_until(|a| matches!(a, Tr | Template | Html));
        match token {
            Token::StartTag(t) if matches!(t.atom, Th | Td) => {
                clear_row(self);
                self.insert_html(&t, true)?;
                self.mode = Mode::InCell;
                self.afe.push(AfeEntry::Marker);
                Ok(())
            }
            Token::EndTag { atom: Tr, .. } => {
                if self.in_table_scope(Tr) {
                    clear_row(self);
                    self.stack.pop();
                    self.mode = Mode::InTableBody;
                }
                Ok(())
            }
            Token::StartTag(StartTag {
                atom: Caption | Col | Colgroup | Tbody | Tfoot | Thead | Tr,
                ..
            })
            | Token::EndTag { atom: Table, .. } => {
                if self.in_table_scope(Tr) {
                    clear_row(self);
                    self.stack.pop();
                    self.mode = Mode::InTableBody;
                    return self.mode_in_table_body(token);
                }
                Ok(())
            }
            Token::EndTag {
                atom: atom @ (Tbody | Tfoot | Thead),
                ..
            } => {
                if self.in_table_scope(atom) && self.in_table_scope(Tr) {
                    clear_row(self);
                    self.stack.pop();
                    self.mode = Mode::InTableBody;
                    return self.mode_in_table_body(token);
                }
                Ok(())
            }
            Token::EndTag {
                atom: Body | Caption | Col | Colgroup | Html | Td | Th,
                ..
            } => Ok(()),
            other => self.mode_in_table(other),
        }
    }

    fn close_cell(&mut self) {
        self.generate_implied_end_tags(None);
        while let Some(e) = self.stack.pop() {
            if e.ns == Namespace::Html && matches!(e.atom, TagAtom::Td | TagAtom::Th) {
                break;
            }
        }
        self.clear_afe_to_last_marker();
        self.mode = Mode::InRow;
    }

    fn mode_in_cell(&mut self, token: Token) -> Result<(), HtmlError> {
        use TagAtom::*;
        match token {
            Token::EndTag {
                atom: atom @ (Td | Th),
                ..
            } => {
                if self.in_table_scope(atom) {
                    self.generate_implied_end_tags(None);
                    self.pop_until(atom);
                    self.clear_afe_to_last_marker();
                    self.mode = Mode::InRow;
                }
                Ok(())
            }
            Token::StartTag(ref t) if is_table_struct_tag(t.atom) => {
                if self.in_table_scope(Td) || self.in_table_scope(Th) {
                    self.close_cell();
                    return self.mode_in_row(token);
                }
                Ok(())
            }
            Token::EndTag {
                atom: Body | Caption | Col | Colgroup | Html,
                ..
            } => Ok(()),
            Token::EndTag { atom, .. } if matches!(atom, Table | Tr) || is_table_section(atom) => {
                if self.in_table_scope(atom) {
                    self.close_cell();
                    return self.mode_in_row(token);
                }
                Ok(())
            }
            other => self.mode_in_body(other),
        }
    }

    // -------------------------------------------------------------------------
    // Select, Template, Frameset, and Trailing Modes
    // -------------------------------------------------------------------------

    fn mode_in_select(&mut self, token: Token) -> Result<(), HtmlError> {
        use TagAtom::*;
        match token {
            Token::Text(t) => self.insert_text_strip_nul(t.as_bytes(self.src), t.src_span),
            Token::Comment(c) => self.insert_comment(&c, None),
            Token::Pi { target, data } => self.insert_pi(&target, &data, None),
            Token::Doctype(_) => Ok(()),
            Token::StartTag(t) => match t.atom {
                Html => self.merge_into_html(&t.attrs),
                Option => {
                    if self.cur_atom() == Some(Option) {
                        self.stack.pop();
                    }
                    self.insert_html(&t, true).map(|_| ())
                }
                Optgroup | Hr => {
                    if self.cur_atom() == Some(Option) {
                        self.stack.pop();
                    }
                    if self.cur_atom() == Some(Optgroup) {
                        self.stack.pop();
                    }
                    self.insert_html(&t, t.atom == Optgroup).map(|_| ())
                }
                Select => {
                    if self.in_select_scope() {
                        self.pop_until(Select);
                        self.reset_insertion_mode();
                    }
                    Ok(())
                }
                Input | Keygen | Textarea => {
                    if self.in_select_scope() {
                        self.pop_until(Select);
                        self.reset_insertion_mode();
                        return self.process_in_mode(self.mode, Token::StartTag(t));
                    }
                    Ok(())
                }
                Script | Template => self.mode_in_head(Token::StartTag(t)),
                _ => Ok(()),
            },
            Token::EndTag { atom: Optgroup, .. } => {
                if self.cur_atom() == Some(Option)
                    && self.stack.len() >= 2
                    && self.stack[self.stack.len() - 2].atom == Optgroup
                {
                    self.stack.pop();
                }
                if self.cur_atom() == Some(Optgroup) {
                    self.stack.pop();
                }
                Ok(())
            }
            Token::EndTag { atom: Option, .. } => {
                if self.cur_atom() == Some(Option) {
                    self.stack.pop();
                }
                Ok(())
            }
            Token::EndTag { atom: Select, .. } => {
                if self.in_select_scope() {
                    self.pop_until(Select);
                    self.reset_insertion_mode();
                }
                Ok(())
            }
            Token::EndTag { atom: Template, .. } => self.mode_in_head(token),
            Token::Eof => self.mode_in_body(Token::Eof),
            _ => Ok(()),
        }
    }

    fn mode_in_select_in_table(&mut self, token: Token) -> Result<(), HtmlError> {
        use TagAtom::*;
        let tbl_tag =
            |a: TagAtom| matches!(a, Caption | Table | Tbody | Tfoot | Thead | Tr | Td | Th);
        match &token {
            Token::StartTag(t) if tbl_tag(t.atom) => {
                self.pop_until(Select);
                self.reset_insertion_mode();
                self.process_in_mode(self.mode, token)
            }
            Token::EndTag { atom, .. } if tbl_tag(*atom) => {
                if self.in_table_scope(*atom) {
                    self.pop_until(Select);
                    self.reset_insertion_mode();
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
            Token::Text(_) | Token::Comment(_) | Token::Pi { .. } | Token::Doctype(_) => {
                self.mode_in_body(token)
            }
            Token::StartTag(StartTag {
                atom:
                    Base | Basefont | Bgsound | Link | Meta | Noframes | Script | Style | Template
                    | Title,
                ..
            })
            | Token::EndTag { atom: Template, .. } => self.mode_in_head(token),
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
            Token::EndTag { .. } => Ok(()),
            Token::Eof => {
                if !self.has_on_stack(Template) {
                    return Ok(());
                }
                self.pop_until(Template);
                self.clear_afe_to_last_marker();
                self.template_modes.pop();
                self.reset_insertion_mode();
                self.process_in_mode(self.mode, Token::Eof)
            }
        }
    }

    fn mode_after_body(&mut self, token: Token) -> Result<(), HtmlError> {
        match token {
            Token::Text(t) if t.as_bytes(self.src).iter().all(|&b| is_html_ws(b)) => {
                self.mode_in_body(Token::Text(t))
            }
            Token::Comment(c) => {
                self.insert_comment(&c, Some(self.stack.first().map_or(0, |e| e.node)))
            }
            Token::Pi { target, data } => self.insert_pi(
                &target,
                &data,
                Some(self.stack.first().map_or(0, |e| e.node)),
            ),
            Token::Doctype(_) | Token::Eof => Ok(()),
            Token::StartTag(t) if t.atom == TagAtom::Html => self.merge_into_html(&t.attrs),
            Token::EndTag {
                atom: TagAtom::Html,
                ..
            } => {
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

    fn mode_in_frameset(&mut self, token: Token) -> Result<(), HtmlError> {
        match token {
            Token::Text(t) => {
                let ws: Vec<u8> = t
                    .as_bytes(self.src)
                    .iter()
                    .copied()
                    .filter(|&b| is_html_ws(b))
                    .collect();
                self.insert_text(&ws, None)
            }
            Token::Comment(c) => self.insert_comment(&c, None),
            Token::Pi { target, data } => self.insert_pi(&target, &data, None),
            Token::Doctype(_) | Token::Eof => Ok(()),
            Token::StartTag(t) => match t.atom {
                TagAtom::Html => self.merge_into_html(&t.attrs),
                TagAtom::Frameset => self.insert_html(&t, true).map(|_| ()),
                TagAtom::Frame => self.insert_html(&t, false).map(|_| ()),
                TagAtom::Noframes => self.mode_in_head(Token::StartTag(t)),
                _ => Ok(()),
            },
            Token::EndTag {
                atom: TagAtom::Frameset,
                ..
            } => {
                if self.stack.len() > 1 {
                    self.stack.pop();
                    if self.fragment_root.is_none() && self.cur_atom() != Some(TagAtom::Frameset) {
                        self.mode = Mode::AfterFrameset;
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn mode_after_frameset(&mut self, token: Token) -> Result<(), HtmlError> {
        match token {
            Token::Text(t) => {
                let ws: Vec<u8> = t
                    .as_bytes(self.src)
                    .iter()
                    .copied()
                    .filter(|&b| is_html_ws(b))
                    .collect();
                self.insert_text(&ws, None)
            }
            Token::Comment(c) => self.insert_comment(&c, None),
            Token::Pi { target, data } => self.insert_pi(&target, &data, None),
            Token::StartTag(t) if t.atom == TagAtom::Html => self.merge_into_html(&t.attrs),
            Token::StartTag(t) if t.atom == TagAtom::Noframes => {
                self.mode_in_head(Token::StartTag(t))
            }
            Token::EndTag {
                atom: TagAtom::Html,
                ..
            } => {
                self.mode = Mode::AfterAfterFrameset;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn mode_after_after_body(&mut self, token: Token) -> Result<(), HtmlError> {
        match token {
            Token::Comment(c) => self.insert_comment(&c, Some(0)),
            Token::Pi { target, data } => self.insert_pi(&target, &data, Some(0)),
            Token::Doctype(_) | Token::Eof => Ok(()),
            Token::StartTag(t) if t.atom == TagAtom::Html => self.merge_into_html(&t.attrs),
            Token::Text(t) if t.as_bytes(self.src).iter().all(|&b| is_html_ws(b)) => {
                self.mode_in_body(Token::Text(t))
            }
            other => {
                self.mode = Mode::InBody;
                self.mode_in_body(other)
            }
        }
    }

    fn mode_after_after_frameset(&mut self, token: Token) -> Result<(), HtmlError> {
        match token {
            Token::Comment(c) => self.insert_comment(&c, Some(0)),
            Token::Pi { target, data } => self.insert_pi(&target, &data, Some(0)),
            Token::Doctype(_) | Token::Eof => Ok(()),
            Token::StartTag(t) if t.atom == TagAtom::Html => self.merge_into_html(&t.attrs),
            Token::StartTag(t) if t.atom == TagAtom::Noframes => {
                self.mode_in_head(Token::StartTag(t))
            }
            Token::Text(t) if t.as_bytes(self.src).iter().all(|&b| is_html_ws(b)) => {
                self.mode_in_body(Token::Text(t))
            }
            _ => Ok(()),
        }
    }

    fn build_staging_attrs(&mut self, attrs: &[RawAttr]) -> Result<Vec<StagingAttr>, HtmlError> {
        let mut out = Vec::with_capacity(attrs.len());
        for ra in attrs {
            out.push(StagingAttr {
                name: self.intern_span(&ra.name, ra.name_src)?,
                value: self.intern_span(&ra.value, ra.value_src)?,
                ns: AttrNs::None,
            });
        }
        Ok(out)
    }

    fn merge_into_html(&mut self, attrs: &[RawAttr]) -> Result<(), HtmlError> {
        if !self.has_on_stack(TagAtom::Template)
            && let Some(first) = self.stack.first()
        {
            let html_id = first.node;
            let extra = self.build_staging_attrs(attrs)?;
            self.arena.merge_attrs_onto(html_id, &extra, self.src)?;
        }
        Ok(())
    }
}

fn classify_doctype_quirks(dt: &DoctypeToken) -> QuirksMode {
    if dt.force_quirks || dt.name.as_deref() != Some(b"html".as_slice()) {
        return QuirksMode::Quirks;
    }
    let (pub_id, sys_id) = (dt.public_id.as_deref(), dt.system_id.as_deref());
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
+//silmaril//dtd html pro v0r11 19970101//\n\
-//as//dtd html 3.0 aswedit + extensions//\n\
-//advasoft ltd//dtd html 3.0 aswedit + extensions//\n\
-//ietf//dtd html 2.0 level 1//\n-//ietf//dtd html 2.0 level 2//\n\
-//ietf//dtd html 2.0 strict level 1//\n-//ietf//dtd html 2.0 strict level 2//\n\
-//ietf//dtd html 2.0 strict//\n-//ietf//dtd html 2.0//\n-//ietf//dtd html 2.1e//\n\
-//ietf//dtd html 3.0//\n-//ietf//dtd html 3.2 final//\n-//ietf//dtd html 3.2//\n\
-//ietf//dtd html 3//\n-//ietf//dtd html level 0//\n-//ietf//dtd html level 1//\n\
-//ietf//dtd html level 2//\n-//ietf//dtd html level 3//\n\
-//ietf//dtd html strict level 0//\n-//ietf//dtd html strict level 1//\n\
-//ietf//dtd html strict level 2//\n-//ietf//dtd html strict level 3//\n\
-//ietf//dtd html strict//\n-//ietf//dtd html//\n\
-//metrius//dtd metrius presentational//\n\
-//microsoft//dtd internet explorer 2.0 html strict//\n\
-//microsoft//dtd internet explorer 2.0 html//\n-//microsoft//dtd internet explorer 2.0 tables//\n\
-//microsoft//dtd internet explorer 3.0 html strict//\n\
-//microsoft//dtd internet explorer 3.0 html//\n-//microsoft//dtd internet explorer 3.0 tables//\n\
-//netscape comm. corp.//dtd html//\n-//netscape comm. corp.//dtd strict html//\n\
-//o'reilly and associates//dtd html 2.0//\n\
-//o'reilly and associates//dtd html extended 1.0//\n\
-//o'reilly and associates//dtd html extended relaxed 1.0//\n\
-//sq//dtd html 2.0 hotmetal + extensions//\n\
-//softquad software//dtd hotmetal pro 6.0::19990601::extensions to html 4.0//\n\
-//softquad//dtd hotmetal pro 4.0::19971010::extensions to html 4.0//\n\
-//spyglass//dtd html 2.0 extended//\n\
-//sun microsystems corp.//dtd hotjava html//\n-//sun microsystems corp.//dtd hotjava strict html//\n\
-//w3c//dtd html 3 1995-03-24//\n-//w3c//dtd html 3.2 draft//\n\
-//w3c//dtd html 3.2 final//\n-//w3c//dtd html 3.2//\n-//w3c//dtd html 3.2s draft//\n\
-//w3c//dtd html 4.0 frameset//\n-//w3c//dtd html 4.0 transitional//\n\
-//w3c//dtd html experimental 19960712//\n-//w3c//dtd html experimental 970421//\n\
-//w3c//dtd w3 html//\n-//w3o//dtd w3 html 3.0//\n\
-//webtechs//dtd mozilla html 2.0//\n-//webtechs//dtd mozilla html//";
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
