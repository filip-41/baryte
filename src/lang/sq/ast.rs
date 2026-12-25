//! Flat abstract syntax tree for the `sq` query, validation, and document-update language.

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use crate::ir::EmbedMode;

/// Byte span `(start, end)` in the source file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl Span {
    #[inline]
    #[must_use]
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }
}

/// Top-level `sq` program parsed from source.
#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    pub decls: Vec<Decl>,
    pub body: ProgramBody,
}

/// Top-level body kind of a `sq` program.
#[derive(Debug, Clone, PartialEq)]
pub enum ProgramBody {
    Expr(Expr),
    Update(Vec<UpdateItem>),
    Check(Vec<CheckItem>),
    ShapeOnly,
}

/// Top-level declaration (`import`, `include`, `shape`, `input:`, `source`, `let`, `def`).
#[derive(Debug, Clone, PartialEq)]
pub enum Decl {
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
pub struct ShapeDecl {
    pub name: String,
    pub fields: Vec<ShapeField>,
    pub open: bool,
    pub span: Span,
}

/// Single field in a `shape` or inline object type.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapeField {
    pub name: String,
    pub optional: bool,
    pub ty: TypeExpr,
    pub span: Span,
}

/// External `source` declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceDecl {
    pub name: String,
    pub ty: Option<TypeExpr>,
    pub init: SourceInit,
    pub span: Span,
}

/// Initializer for a `source` declaration.
#[derive(Debug, Clone, PartialEq)]
pub enum SourceInit {
    Path(String),
    Provider { name: String, args: Vec<Expr> },
}

/// Function definition (`def name(params...)[: ret_ty] = body`).
#[derive(Debug, Clone, PartialEq)]
pub struct DefDecl {
    pub name: String,
    pub params: Vec<DefParam>,
    pub ret_ty: Option<TypeExpr>,
    pub body: Expr,
    pub span: Span,
}

/// Parameter of a `def` function.
#[derive(Debug, Clone, PartialEq)]
pub struct DefParam {
    pub name: String,
    pub ty: Option<TypeExpr>,
    pub span: Span,
}

/// Type expression for `shape`, `input:`, `source`, `let`, and `def`.
#[derive(Debug, Clone, PartialEq)]
pub enum TypeExpr {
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
pub enum PrimType {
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
pub enum Literal {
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
pub enum PatternLit {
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
pub struct Pattern {
    pub kind: PatternKind,
    pub span: Span,
}

/// Pattern variants.
#[derive(Debug, Clone, PartialEq)]
pub enum PatternKind {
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
pub enum FStrPart {
    Lit(String),
    Expr(Expr),
}

/// Unary operator (`-x`, `not x`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
    Not,
}

/// Binary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinOp {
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
pub enum ArrayItem {
    Elem(Expr),
    Spread(Expr),
}

/// Entry inside an object literal `{ k: v, [dyn]: v, shorthand, ...spread }`.
#[derive(Debug, Clone, PartialEq)]
pub enum ObjectItem {
    KeyVal { key: String, value: Expr },
    Computed { key: Expr, value: Expr },
    Spread(Expr),
}

/// Single entry inside `with { @fact: v, &attr: v }`.
#[derive(Debug, Clone, PartialEq)]
pub struct FactEntry {
    pub name: String,
    pub is_attr: bool,
    pub value: Expr,
    pub span: Span,
}

/// Relational join kind supported in `sq` `for` blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SqJoinKind {
    Inner,
    Left,
    Right,
    Full,
    Semi,
    Anti,
}

/// Sort key clause in `order by`.
#[derive(Debug, Clone, PartialEq)]
pub struct OrderKey {
    pub expr: Expr,
    pub desc: bool,
    pub nulls_first: Option<bool>,
}

/// Body clause inside a `for` block.
#[derive(Debug, Clone, PartialEq)]
pub enum ForClause {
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
        kind: SqJoinKind,
        pat: Pattern,
        source: Expr,
        on: Expr,
        span: Span,
    },
}

/// Terminal of a `for` block.
#[derive(Debug, Clone, PartialEq)]
pub enum ForTerminal {
    Yield(Expr),
    For(Box<ForBlock>),
    Group(Box<GroupBlock>),
}

/// `for pat in source [where cond] { clauses... [order by ...] [limit ...] [offset ...] terminal }`
#[derive(Debug, Clone, PartialEq)]
pub struct ForBlock {
    pub pat: Pattern,
    pub source: Expr,
    pub header_where: Option<Expr>,
    pub clauses: Vec<ForClause>,
    pub order_by: Vec<OrderKey>,
    pub limit: Option<Expr>,
    pub offset: Option<Expr>,
    pub terminal: ForTerminal,
    pub span: Span,
}

/// Single key in a `group ... by` clause.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupKey {
    pub alias: Option<String>,
    pub expr: Expr,
    pub span: Span,
}

/// Grouping specification (`by`, `rollup`, `cube`, `grouping_sets`).
#[derive(Debug, Clone, PartialEq)]
pub enum GroupByMode {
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
pub struct GroupBlock {
    pub source: Option<(Pattern, Expr)>,
    pub nested_item: Option<Expr>,
    pub by: GroupByMode,
    pub into_name: String,
    pub header_where: Option<Expr>,
    pub clauses: Vec<ForClause>,
    pub order_by: Vec<OrderKey>,
    pub limit: Option<Expr>,
    pub offset: Option<Expr>,
    pub yield_expr: Expr,
    pub span: Span,
}

/// Single arm in a `match` expression.
#[derive(Debug, Clone, PartialEq)]
pub struct MatchArm {
    pub pat: Pattern,
    pub guard: Option<Expr>,
    pub body: Expr,
    pub span: Span,
}

/// `match subject { arm, ... }`
#[derive(Debug, Clone, PartialEq)]
pub struct MatchExpr {
    pub subject: Expr,
    pub arms: Vec<MatchArm>,
    pub span: Span,
}

/// Window frame unit (`rows`, `range`, `groups`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SqFrameUnit {
    Rows,
    Range,
    Groups,
}

/// Window frame boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SqFrameBound {
    UnboundedPreceding,
    Preceding(i64),
    CurrentRow,
    Following(i64),
    UnboundedFollowing,
}

/// Window frame exclusion mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SqFrameExclude {
    #[default]
    NoOthers,
    CurrentRow,
    Group,
    Ties,
}

/// Window frame clause inside `over (...)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SqWindowFrame {
    pub unit: SqFrameUnit,
    pub start: SqFrameBound,
    pub end: SqFrameBound,
    pub exclude: SqFrameExclude,
}

/// Declarative `over (...)` window expression.
#[derive(Debug, Clone, PartialEq)]
pub struct WindowExpr {
    pub func: String,
    pub args: Vec<Expr>,
    pub ignore_nulls: bool,
    pub partition_by: Vec<Expr>,
    pub order_by: Vec<OrderKey>,
    pub frame: Option<SqWindowFrame>,
    pub span: Span,
}

/// Cross-language embedded query `~lang[(target)][:mode][#...]{...}[#...]`.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbedExpr {
    pub lang: String,
    pub target: Option<Box<Expr>>,
    pub mode: EmbedMode,
    pub raw: bool,
    pub body: String,
    pub span: Span,
}

/// Expression AST node.
#[derive(Debug, Clone, PartialEq)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

impl Expr {
    #[inline]
    #[must_use]
    pub const fn new(kind: ExprKind, span: Span) -> Self {
        Self { kind, span }
    }
}

/// Expression variants.
#[derive(Debug, Clone, PartialEq)]
pub enum ExprKind {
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
pub enum LValueStep {
    Field(String),
    Index(Expr),
    Fact(String),
    Attr(String),
}

/// Target lvalue for `update { ... }` verbs.
#[derive(Debug, Clone, PartialEq)]
pub struct LValue {
    pub root: String,
    pub steps: Vec<LValueStep>,
    pub span: Span,
}

/// Insert/move relative placement (`before` / `after`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RelPos {
    Before,
    After,
}

/// Statement inside `update { ... }` or `doc update { ... }`.
#[derive(Debug, Clone, PartialEq)]
pub enum UpdateItem {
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
pub enum CheckItem {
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
