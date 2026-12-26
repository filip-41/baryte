//! Compact analytical SQL AST lowered by [`super::bind`] into [`crate::ir::PlanArena`].

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use crate::ir::{
    BinaryOp, FrameBound, FrameExclude, FrameInterval, FrameKind, JoinKind, NullTreatment,
    SetOpKind, UnaryOp,
};
use crate::model::columnar::{LogicalType, ScalarValue};

#[derive(Debug, Clone)]
pub(super) enum Stmt {
    With {
        recursive: bool,
        ctes: Vec<Cte>,
        body: Box<Stmt>,
    },
    Select(Box<SelectStmt>),
    Values(Vec<Vec<SqlExpr>>),
    SetOp {
        kind: SetOpKind,
        all: bool,
        left: Box<Stmt>,
        right: Box<Stmt>,
        order_by: Vec<OrderByItem>,
        limit: Option<usize>,
        offset: usize,
    },
    Pivot(Box<PivotStmt>),
    Unpivot(Box<UnpivotStmt>),
    Describe(Box<Stmt>),
    Summarize(Box<Stmt>),
    Explain {
        analyze: bool,
        inner: Box<Stmt>,
    },
}

#[derive(Debug, Clone)]
pub(super) struct Cte {
    pub name: String,
    pub columns: Vec<String>,
    pub using_key: Vec<String>,
    pub body: Stmt,
}

#[derive(Debug, Clone)]
pub(super) enum DistinctClause {
    None,
    All,
    On(Vec<SqlExpr>),
}

#[derive(Debug, Clone)]
pub(super) struct SelectStmt {
    pub distinct: DistinctClause,
    pub items: Vec<SelectItem>,
    pub from: Option<TableRef>,
    pub where_expr: Option<SqlExpr>,
    pub group_by: GroupByClause,
    pub having: Option<SqlExpr>,
    pub windows: Vec<NamedWindow>,
    pub qualify: Option<SqlExpr>,
    pub order_by: Vec<OrderByItem>,
    pub limit: Option<usize>,
    pub offset: usize,
}

#[derive(Debug, Clone)]
pub(super) enum SelectItem {
    Expr {
        expr: SqlExpr,
        alias: Option<String>,
    },
    Wildcard {
        table: Option<String>,
        exclude: Vec<String>,
        replace: Vec<(SqlExpr, String)>,
    },
}

#[derive(Debug, Clone)]
pub(super) enum GroupByClause {
    None,
    All,
    Items(Vec<GroupByItem>),
}

#[derive(Debug, Clone)]
pub(super) enum GroupByItem {
    Expr(SqlExpr),
    Rollup(Vec<SqlExpr>),
    Cube(Vec<SqlExpr>),
    GroupingSets(Vec<Vec<SqlExpr>>),
}

#[derive(Debug, Clone)]
pub(super) struct NamedWindow {
    pub name: String,
    pub spec: WindowClause,
}

#[derive(Debug, Clone, Default)]
pub(super) struct WindowClause {
    pub base_name: Option<String>,
    pub partition_by: Vec<SqlExpr>,
    pub order_by: Vec<OrderByItem>,
    pub frame: Option<WindowFrameAst>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct WindowFrameAst {
    pub kind: FrameKind,
    pub start: FrameBound,
    pub end: FrameBound,
    pub exclude: FrameExclude,
}

#[derive(Debug, Clone)]
pub(super) struct OrderByItem {
    pub expr: SqlExpr,
    pub descending: bool,
    pub nulls_first: Option<bool>,
}

#[derive(Debug, Clone)]
pub(super) enum TableRef {
    Table {
        name: String,
        path: Vec<String>,
        alias: Option<String>,
        offset: usize,
    },
    Subquery {
        query: Box<Stmt>,
        alias: Option<String>,
        col_aliases: Vec<String>,
        lateral: bool,
    },
    Values {
        rows: Vec<Vec<SqlExpr>>,
        alias: Option<String>,
        col_aliases: Vec<String>,
    },
    Unnest {
        expr: SqlExpr,
        with_ordinality: bool,
        alias: Option<String>,
        col_aliases: Vec<String>,
        offset: usize,
    },
    Embed {
        lang: String,
        body: String,
        target: Option<Box<Stmt>>,
        alias: Option<String>,
    },
    Pivot {
        stmt: Box<PivotStmt>,
        alias: Option<String>,
    },
    Unpivot {
        stmt: Box<UnpivotStmt>,
        alias: Option<String>,
    },
    Join {
        left: Box<TableRef>,
        right: Box<TableRef>,
        kind: JoinKind,
        natural: bool,
        cross: bool,
        on: Option<SqlExpr>,
        using: Vec<String>,
        offset: usize,
    },
}

#[derive(Debug, Clone)]
pub(super) struct PivotStmt {
    pub input: TableRef,
    pub on_expr: SqlExpr,
    pub in_values: Vec<ScalarValue>,
    pub aggs: Vec<(SqlExpr, Option<String>)>,
    pub group_by: Vec<SqlExpr>,
    pub offset: usize,
}

#[derive(Debug, Clone)]
pub(super) struct UnpivotStmt {
    pub input: TableRef,
    pub on_cols: Vec<String>,
    pub name_col: String,
    pub value_col: String,
    pub include_nulls: bool,
    pub offset: usize,
}

#[derive(Debug, Clone)]
pub(super) struct SqlExpr {
    pub kind: ExprKind,
    pub offset: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PatternKind {
    Like,
    ILike,
    SimilarTo,
}

#[derive(Debug, Clone)]
pub(super) enum ExprKind {
    Ident {
        name: String,
        quoted: bool,
    },
    CompoundIdent(Vec<(String, bool)>),
    Lit(ScalarValue),
    Interval(FrameInterval),
    Param(String),
    Unary {
        op: UnaryOp,
        arg: Box<SqlExpr>,
    },
    Binary {
        op: BinaryOp,
        lhs: Box<SqlExpr>,
        rhs: Box<SqlExpr>,
    },
    Concat(Box<SqlExpr>, Box<SqlExpr>),
    IsDistinctFrom {
        lhs: Box<SqlExpr>,
        rhs: Box<SqlExpr>,
        negated: bool,
    },
    Between {
        arg: Box<SqlExpr>,
        lo: Box<SqlExpr>,
        hi: Box<SqlExpr>,
        negated: bool,
    },
    InList {
        arg: Box<SqlExpr>,
        list: Vec<SqlExpr>,
        negated: bool,
    },
    InSubquery {
        arg: Box<SqlExpr>,
        query: Box<Stmt>,
        negated: bool,
    },
    PatternPred {
        kind: PatternKind,
        arg: Box<SqlExpr>,
        pattern: Box<SqlExpr>,
        escape: Option<Box<SqlExpr>>,
        negated: bool,
    },
    Cast {
        arg: Box<SqlExpr>,
        to: LogicalType,
        try_cast: bool,
    },
    Case {
        operand: Option<Box<SqlExpr>>,
        when_then: Vec<(SqlExpr, SqlExpr)>,
        else_expr: Option<Box<SqlExpr>>,
    },
    Call {
        name: String,
        args: Vec<SqlExpr>,
        star: bool,
        distinct: bool,
        null_treatment: NullTreatment,
        filter: Option<Box<SqlExpr>>,
        over: Option<WindowClause>,
    },
    Extract {
        field: String,
        arg: Box<SqlExpr>,
    },
    Subquery(Box<Stmt>),
    Exists {
        negated: bool,
        query: Box<Stmt>,
    },
    Quantified {
        lhs: Box<SqlExpr>,
        op: BinaryOp,
        all: bool,
        query: Box<Stmt>,
    },
    ListLit(Vec<SqlExpr>),
    Embed {
        lang: String,
        body: String,
    },
}
