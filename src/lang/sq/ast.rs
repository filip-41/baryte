//! Flat abstract syntax tree for the `sq` query, validation, and document-update language.

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::vec::Vec;

pub(crate) use crate::ir::{EmbedMode, FrameBound, FrameExclude, FrameKind, JoinKind, WindowFrame};

/// Byte span `(start, end)` in the source file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Span {
    pub(crate) start: usize,
    pub(crate) end: usize,
}

impl Span {
    #[inline]
    #[must_use]
    pub(crate) const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }
}

/// Top-level `sq` program parsed from source.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Program {
    pub(crate) decls: Vec<Decl>,
    pub(crate) body: ProgramBody,
}

/// Top-level body kind of a `sq` program.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ProgramBody {
    Expr(Expr),
    Update(Vec<UpdateItem>),
    Check(Vec<CheckItem>),
    ShapeOnly,
}

/// Top-level declaration (`import`, `include`, `shape`, `input:`, `source`, `let`, `def`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Decl {
    Import {
        path: String,
        alias: String,
        span: Span,
    },
    Include {
        path: String,
        span: Span,
    },
    Shape(ShapeDecl),
    InputType {
        ty: TypeExpr,
        span: Span,
    },
    Source(SourceDecl),
    Let {
        pat: Pattern,
        ty: Option<TypeExpr>,
        value: Expr,
        span: Span,
    },
    Def(DefDecl),
}

/// Named structural `shape` declaration.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ShapeDecl {
    pub(crate) name: String,
    pub(crate) fields: Vec<ShapeField>,
    pub(crate) open: bool,
    pub(crate) span: Span,
}

/// Single field in a `shape` or inline object type.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ShapeField {
    pub(crate) name: String,
    pub(crate) optional: bool,
    pub(crate) ty: TypeExpr,
    pub(crate) span: Span,
}

/// External `source` declaration.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SourceDecl {
    pub(crate) name: String,
    pub(crate) ty: Option<TypeExpr>,
    pub(crate) init: SourceInit,
    pub(crate) span: Span,
}

/// Initializer for a `source` declaration.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum SourceInit {
    Path(String),
    Provider { name: String, args: Vec<Expr> },
}

/// Function definition (`def name(params...)[: ret_ty] = body`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DefDecl {
    pub(crate) name: String,
    pub(crate) params: Vec<DefParam>,
    pub(crate) ret_ty: Option<TypeExpr>,
    pub(crate) body: Expr,
    pub(crate) span: Span,
}

/// Parameter of a `def` function.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DefParam {
    pub(crate) name: String,
    pub(crate) ty: Option<TypeExpr>,
    pub(crate) span: Span,
}

/// Type expression for `shape`, `input:`, `source`, `let`, and `def`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum TypeExpr {
    Prim(PrimType),
    Any,
    Seq,
    Named { alias: Option<String>, name: String },
    List(Box<TypeExpr>),
    Map(Box<TypeExpr>),
    InlineObj { fields: Vec<ShapeField>, open: bool },
    Nullable(Box<TypeExpr>),
    Union(Vec<TypeExpr>),
}

/// Primitive scalar type keywords in `sq`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum PrimType {
    Bool,
    Int,
    Float,
    Number,
    String,
    Bytes,
    Date,
    Time,
    DateTime,
}

/// Literal scalar value in the AST.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Literal {
    Null,
    Absent,
    Bool(bool),
    Int(i64),
    BigInt(String),
    Float(f64),
    Str(String),
}

/// Pattern literal kind (`~r`, `~g`, `~p`, `~peg`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum PatternLit {
    Regex {
        source: String,
        flags: String,
        typed_captures: Vec<(String, String)>,
    },
    Glob(String),
    Struct(Box<Pattern>),
    Peg {
        source: String,
        raw: bool,
    },
}

/// Unified pattern used across `match`, `~p{...}`, `let`, and `for`/`join` destructuring.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Pattern {
    pub(crate) kind: PatternKind,
    pub(crate) span: Span,
}

/// Pattern variants.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum PatternKind {
    Wildcard,
    Absent,
    Bind(String),
    Lit(Literal),
    Array {
        items: Vec<Pattern>,
        rest: Option<Option<String>>,
    },
    Object {
        fields: Vec<(String, Pattern)>,
        rest: Option<Option<String>>,
    },
    PatLit(PatternLit),
    Or(Vec<Pattern>),
}

/// Part of an interpolated `f"..."` / `f'...'` string literal.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum FStrPart {
    Lit(String),
    Expr(Expr),
}

/// Unary operator (`-x`, `not x`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum UnaryOp {
    Neg,
    Not,
}

/// Binary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Coalesce,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    NotIn,
    Same,
    Is,
    And,
    Or,
}

/// Element inside an array literal `[a, ...seq]`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ArrayItem {
    Elem(Expr),
    Spread(Expr),
}

/// Entry inside an object literal `{ k: v, [dyn]: v, shorthand, ...spread }`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ObjectItem {
    KeyVal { key: String, value: Expr },
    Computed { key: Expr, value: Expr },
    Spread(Expr),
}

/// Single entry inside `with { @fact: v, &attr: v }`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FactEntry {
    pub(crate) name: String,
    pub(crate) is_attr: bool,
    pub(crate) value: Expr,
    pub(crate) span: Span,
}

/// Sort key clause in `order by`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct OrderKey {
    pub(crate) expr: Expr,
    pub(crate) desc: bool,
    pub(crate) nulls_first: Option<bool>,
}

/// Body clause inside a `for` block.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ForClause {
    Let {
        pat: Pattern,
        ty: Option<TypeExpr>,
        value: Expr,
        span: Span,
    },
    Where {
        cond: Expr,
        span: Span,
    },
    Join {
        kind: JoinKind,
        pat: Pattern,
        source: Expr,
        on: Expr,
        span: Span,
    },
}

/// Terminal of a `for` block.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ForTerminal {
    Yield(Expr),
    For(Box<ForBlock>),
    Group(Box<GroupBlock>),
}

/// `for pat in source [where cond] { clauses... [order by ...] [limit ...] [offset ...] terminal }`
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ForBlock {
    pub(crate) pat: Pattern,
    pub(crate) source: Expr,
    pub(crate) header_where: Option<Expr>,
    pub(crate) clauses: Vec<ForClause>,
    pub(crate) order_by: Vec<OrderKey>,
    pub(crate) limit: Option<Expr>,
    pub(crate) offset: Option<Expr>,
    pub(crate) terminal: ForTerminal,
    pub(crate) span: Span,
}

/// Single key in a `group ... by` clause.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GroupKey {
    pub(crate) alias: Option<String>,
    pub(crate) expr: Expr,
    pub(crate) span: Span,
}

/// Grouping specification (`by`, `rollup`, `cube`, `grouping_sets`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum GroupByMode {
    Plain(Vec<GroupKey>),
    Rollup(Vec<GroupKey>),
    Cube(Vec<GroupKey>),
    GroupingSets {
        keys: Vec<GroupKey>,
        sets: Vec<Vec<usize>>,
    },
}

/// `group [pat in source] [by ...] into rows [where cond] { clauses... yield expr }`
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GroupBlock {
    pub(crate) source: Option<(Pattern, Expr)>,
    pub(crate) nested_item: Option<Expr>,
    pub(crate) by: GroupByMode,
    pub(crate) into_name: String,
    pub(crate) header_where: Option<Expr>,
    pub(crate) clauses: Vec<ForClause>,
    pub(crate) order_by: Vec<OrderKey>,
    pub(crate) limit: Option<Expr>,
    pub(crate) offset: Option<Expr>,
    pub(crate) yield_expr: Expr,
    pub(crate) span: Span,
}

/// Single arm in a `match` expression.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MatchArm {
    pub(crate) pat: Pattern,
    pub(crate) guard: Option<Expr>,
    pub(crate) body: Expr,
    pub(crate) span: Span,
}

/// `match subject { arm, ... }`
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MatchExpr {
    pub(crate) subject: Expr,
    pub(crate) arms: Vec<MatchArm>,
    pub(crate) span: Span,
}

/// Declarative `over (...)` window expression.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WindowExpr {
    pub(crate) func: String,
    pub(crate) args: Vec<Expr>,
    pub(crate) ignore_nulls: bool,
    pub(crate) partition_by: Vec<Expr>,
    pub(crate) order_by: Vec<OrderKey>,
    pub(crate) frame: Option<WindowFrame>,
    pub(crate) span: Span,
}

/// Cross-language embedded query `~lang[(target)][:mode][#...]{...}[#...]`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct EmbedExpr {
    pub(crate) lang: String,
    pub(crate) target: Option<Box<Expr>>,
    pub(crate) mode: EmbedMode,
    pub(crate) raw: bool,
    pub(crate) body: String,
    pub(crate) span: Span,
}

/// Expression AST node.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Expr {
    pub(crate) kind: ExprKind,
    pub(crate) span: Span,
}

impl Expr {
    #[inline]
    #[must_use]
    pub(crate) const fn new(kind: ExprKind, span: Span) -> Self {
        Self { kind, span }
    }
}

/// Expression variants.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ExprKind {
    Lit(Literal),
    Ident(String),
    FStr(Vec<FStrPart>),
    Array(Vec<ArrayItem>),
    Object(Vec<ObjectItem>),
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    If {
        branches: Vec<(Expr, Expr)>,
        else_br: Option<Box<Expr>>,
    },
    Field {
        base: Box<Expr>,
        name: String,
        optional: bool,
    },
    Index {
        base: Box<Expr>,
        index: Box<Expr>,
        optional: bool,
    },
    Slice {
        base: Box<Expr>,
        lo: Option<Box<Expr>>,
        hi: Option<Box<Expr>>,
        optional: bool,
    },
    ProjectAll(Box<Expr>),
    FactStep {
        base: Box<Expr>,
        name: String,
        is_attr: bool,
    },
    WithFacts {
        base: Box<Expr>,
        entries: Vec<FactEntry>,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<Expr>,
    },
    Lambda {
        params: Vec<String>,
        body: Box<Expr>,
    },
    For(Box<ForBlock>),
    Group(Box<GroupBlock>),
    Match(Box<MatchExpr>),
    PatternLit(PatternLit),
    Embed(EmbedExpr),
    Window(Box<WindowExpr>),
    DocUpdate {
        target: Box<Expr>,
        items: Vec<UpdateItem>,
    },
}

/// Step in an update lvalue path (`input.a[0].@comment`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum LValueStep {
    Field(String),
    Index(Expr),
    Fact(String),
    Attr(String),
}

/// Target lvalue for `update { ... }` verbs.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LValue {
    pub(crate) root: String,
    pub(crate) steps: Vec<LValueStep>,
    pub(crate) span: Span,
}

/// Insert/move relative placement (`before` / `after`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum RelPos {
    Before,
    After,
}

/// Statement inside `update { ... }` or `doc update { ... }`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum UpdateItem {
    Let {
        pat: Pattern,
        ty: Option<TypeExpr>,
        value: Expr,
        span: Span,
    },
    Where {
        cond: Expr,
        span: Span,
    },
    For {
        pat: Pattern,
        source: Expr,
        header_where: Option<Expr>,
        items: Vec<UpdateItem>,
        span: Span,
    },
    Set {
        optional: bool,
        target: LValue,
        value: Expr,
        span: Span,
    },
    Drop {
        target: LValue,
        span: Span,
    },
    Rename {
        target: LValue,
        new_key: String,
        span: Span,
    },
    Insert {
        key: Option<String>,
        value: Expr,
        pos: RelPos,
        anchor: LValue,
        span: Span,
    },
    Move {
        target: LValue,
        pos: RelPos,
        anchor: LValue,
        span: Span,
    },
    Append {
        target: LValue,
        value: Expr,
        span: Span,
    },
    Prepend {
        target: LValue,
        value: Expr,
        span: Span,
    },
    Merge {
        target: LValue,
        value: Expr,
        span: Span,
    },
}

/// Statement inside a `check { ... }` block.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum CheckItem {
    Let {
        pat: Pattern,
        ty: Option<TypeExpr>,
        value: Expr,
        span: Span,
    },
    Where {
        cond: Expr,
        span: Span,
    },
    Rule {
        is_warn: bool,
        on_view: Option<Expr>,
        cond: Expr,
        message: Option<Expr>,
        span: Span,
    },
    For {
        pat: Pattern,
        source: Expr,
        header_where: Option<Expr>,
        items: Vec<CheckItem>,
        span: Span,
    },
}

// ---------------------------------------------------------------------------
// Shared pattern-binding extraction helpers (used by both `check` and `lower_vm`)
// ---------------------------------------------------------------------------

pub(crate) fn collect_pat_vars(pat: &Pattern) -> BTreeSet<String> {
    let mut out = Vec::new();
    collect_pat_names(pat, &mut out);
    out.into_iter().collect()
}

pub(crate) fn collect_pat_vars_into(pat: &Pattern, out: &mut BTreeSet<String>) {
    let mut names = Vec::new();
    collect_pat_names(pat, &mut names);
    out.extend(names);
}

pub(crate) fn collect_pat_names(pat: &Pattern, out: &mut Vec<String>) {
    let push = |out: &mut Vec<String>, n: &str| {
        if !out.iter().any(|x| x == n) {
            out.push(String::from(n));
        }
    };
    match &pat.kind {
        PatternKind::Bind(n) => push(out, n),
        PatternKind::PatLit(pl) => {
            for n in extract_pat_lit_binds(pl) {
                push(out, &n);
            }
        }
        PatternKind::Array { items, rest } => {
            for it in items {
                collect_pat_names(it, out);
            }
            if let Some(Some(r)) = rest {
                push(out, r);
            }
        }
        PatternKind::Object { fields, rest } => {
            for (_, p) in fields {
                collect_pat_names(p, out);
            }
            if let Some(Some(r)) = rest {
                push(out, r);
            }
        }
        PatternKind::Or(alts) => {
            if let Some(first) = alts.first() {
                collect_pat_names(first, out);
            }
        }
        _ => {}
    }
}

pub(crate) fn extract_pat_lit_binds(pl: &PatternLit) -> Vec<String> {
    match pl {
        PatternLit::Regex {
            source,
            typed_captures,
            ..
        } => {
            let mut out = extract_regex_named_groups(source);
            for (n, _) in typed_captures {
                if !out.contains(n) {
                    out.push(n.clone());
                }
            }
            out
        }
        PatternLit::Struct(inner) => {
            let mut out = Vec::new();
            collect_pat_names(inner, &mut out);
            out
        }
        PatternLit::Peg { source, .. } => extract_peg_entry_fields(source),
        PatternLit::Glob(_) => Vec::new(),
    }
}

pub(crate) fn extract_regex_named_groups(pat: &str) -> Vec<String> {
    let (b, mut out, mut i) = (pat.as_bytes(), Vec::new(), 0usize);
    while i + 3 < b.len() {
        if b[i] == b'\\' {
            i += 2;
            continue;
        }
        let s = if b.get(i..i + 3) == Some(b"(?<") && !matches!(b.get(i + 3), Some(b'=' | b'!')) {
            i + 3
        } else if b.get(i..i + 4) == Some(b"(?P<") {
            i + 4
        } else {
            i += 1;
            continue;
        };
        if let Some(rel) = pat[s..].find('>') {
            let n = &pat[s..s + rel];
            if !n.is_empty() && !out.iter().any(|x| x == n) {
                out.push(String::from(n));
            }
            i = s + rel + 1;
            continue;
        }
        i += 1;
    }
    out
}

pub(crate) fn extract_peg_entry_fields(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let Some(body) = src.lines().map(str::trim).find_map(|t| {
        if t.is_empty() || t.starts_with('#') || t.starts_with("%skip") {
            return None;
        }
        t.split_once("<-")
            .or_else(|| t.split_once(":="))
            .map(|(_, r)| r)
    }) else {
        return out;
    };
    let (b, mut i) = (body.as_bytes(), 0usize);
    while i < b.len() {
        if !(b[i].is_ascii_alphabetic() || b[i] == b'_') {
            i += 1;
            continue;
        }
        let s = i;
        while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
            i += 1;
        }
        let j = i + b[i..].iter().take_while(|&&c| c == b' ').count();
        let is_f =
            (b.get(i) == Some(&b':') && b.get(i + 1) != Some(&b'=')) || b.get(j) == Some(&b'=');
        let n = &body[s..i];
        if is_f && !out.iter().any(|x| x == n) {
            out.push(String::from(n));
        }
    }
    out
}
