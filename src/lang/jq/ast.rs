//! Compact AST definitions for the jq 1.8.2 frontend.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use crate::ir::{EmbedMode, JqBinOp, JqFormatKind};

/// Numeric literal payload preserving arbitrary-precision integer text.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum NumLit {
    Int(i64),
    BigInt(String),
    Float(f64),
}

/// Update assignment operator kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UpdateOp {
    /// `=` plain assignment
    Assign,
    /// `|=` update-assignment
    Modify,
    /// `+=`
    Add,
    /// `-=`
    Sub,
    /// `*=`
    Mul,
    /// `/=`
    Div,
    /// `%=`
    Mod,
    /// `//=`
    Alt,
}

/// Pattern inside `as <pattern>`, `reduce`, `foreach`, or `?//` alternation.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Pattern {
    /// `$name`
    Var(String),
    /// `[p0, p1, ...]`
    Array(Vec<Pattern>),
    /// `{key: pat, (expr): pat, $var}`
    Object(Vec<ObjPatEntry>),
}

/// Single entry inside an object destructuring pattern.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ObjPatEntry {
    pub key: ObjPatKey,
    /// Optional shorthand `$var` also bound to the matched key value (e.g. `{$a: [$x]}`).
    pub var_binding: Option<String>,
    pub pat: Pattern,
}

/// Key specifier inside an object destructuring pattern.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ObjPatKey {
    Static(String),
    Dynamic(Box<Expr>),
}

/// Single entry in an object constructor `{...}`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ObjEntry {
    pub key: ObjKey,
    pub value: Option<Expr>,
}

/// Key expression in an object constructor.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ObjKey {
    Ident(String),
    Var(String),
    Loc,
    Expr(Expr),
}

/// Parameter of a `def` declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DefParam {
    pub name: String,
    /// `true` for value parameters `def f($x): ...`, `false` for filter params `def f(x): ...`.
    pub is_value: bool,
}

/// Function definition `def name(params): body;`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DefDecl {
    pub name: String,
    pub params: Vec<DefParam>,
    pub body: Box<Expr>,
    pub offset: usize,
}

/// Module import or include declaration.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ImportDecl {
    pub path: String,
    /// `None` for `include`, `Some(alias)` for `import ... as alias` or `import ... as $alias`.
    pub alias: Option<String>,
    /// `true` for data import `import "p" as $d;`.
    pub is_data: bool,
    /// Optional constant metadata object literal `{search: ..., optional: ..., raw: ...}`.
    pub meta: Option<Expr>,
    pub offset: usize,
}

/// Parsed top-level jq program or module.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ParsedProgram {
    pub module_meta_json: Option<String>,
    pub imports: Vec<ImportDecl>,
    pub body: Expr,
    /// `true` when the source contains only `def`s (a library module with no main expression).
    pub is_library_only: bool,
}

/// Core jq expression AST node with byte offset for diagnostics and `$__loc__`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Expr {
    pub offset: usize,
    pub kind: ExprKind,
}

impl Expr {
    #[inline]
    pub(crate) fn new(offset: usize, kind: ExprKind) -> Self {
        Self { offset, kind }
    }
}

/// Expression discriminant.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ExprKind {
    Identity,
    RecurseDot,
    Null,
    Bool(bool),
    Num(NumLit),
    Str(String),
    /// String interpolation with optional format prefix (`@html "..."`, default `@text`).
    Interp {
        format: JqFormatKind,
        parts: Vec<InterpPart>,
    },
    Format(JqFormatKind),
    Var(String),
    /// `$__loc__` resolved at compile time to `{"file": ..., "line": ...}`.
    Loc,
    Array(Option<Box<Expr>>),
    Object(Vec<ObjEntry>),
    /// Postfix `.field` (optional `?` if `opt == true`).
    Field {
        target: Box<Expr>,
        name: String,
        opt: bool,
    },
    /// Postfix `.[expr]` (optional `?` if `opt == true`).
    Index {
        target: Box<Expr>,
        index: Box<Expr>,
        opt: bool,
    },
    /// Postfix `.[start:end]` (optional `?` if `opt == true`).
    Slice {
        target: Box<Expr>,
        start: Option<Box<Expr>>,
        end: Option<Box<Expr>>,
        opt: bool,
    },
    /// Postfix `.[]` (optional `?` if `opt == true`).
    Iter {
        target: Box<Expr>,
        opt: bool,
    },
    /// Semantic fact `.@fact` or attribute `.&attr` step.
    Fact {
        target: Box<Expr>,
        name: FactKey,
        is_attr: bool,
        opt: bool,
    },
    /// Postfix `?` optional operator (equivalent to `try <expr>`).
    Optional(Box<Expr>),
    /// `a | b`
    Pipe(Box<Expr>, Box<Expr>),
    /// `a, b`
    Comma(Box<Expr>, Box<Expr>),
    /// `a // b`
    Alt(Box<Expr>, Box<Expr>),
    /// `a and b` / `a or b` (short-circuit jq 2VL boolean operators)
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    /// Binary operator (`+ - * / % == != < <= > >=`).
    Binary {
        op: JqBinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    /// Unary `-expr`.
    Neg(Box<Expr>),
    /// Update assignment (`=`, `|=`, `+=`, `-=`, `*=`, `/=`, `%=`, `//=`).
    Update {
        op: UpdateOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    /// `if cond then then_br elif ... else else_br end`
    If {
        branches: Vec<(Expr, Expr)>,
        else_br: Option<Box<Expr>>,
    },
    /// `try body catch handler` (if `catch` is `None`, suppresses error -> `empty`).
    Try {
        body: Box<Expr>,
        catch: Option<Box<Expr>>,
    },
    /// `expr as pat1 ?// pat2 | body`
    Bind(Box<(Expr, Vec<Pattern>, Expr)>),
    /// `reduce source as pat (init; update)`
    Reduce(Box<(Expr, Vec<Pattern>, Expr, Expr)>),
    /// `foreach source as pat (init; update [; extract])`
    Foreach(Box<ForeachExpr>),
    /// `label $name | body`
    Label {
        name: String,
        body: Box<Expr>,
    },
    /// `break $name`
    Break(String),
    /// `def f(...): ...; rest`
    Def {
        decl: Box<DefDecl>,
        rest: Box<Expr>,
    },
    /// Function/builtin call `name(arg0; arg1; ...)` or `mod::name(...)`.
    Call {
        name: String,
        args: Vec<Expr>,
    },
    /// Embedded query `~lang{...}` / `~lang#{...}#` with optional 2nd arg bindings.
    Embed(Box<EmbedExpr>),
}

/// Boxed payload for `foreach` expressions (keeps `Expr` small on the stack).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ForeachExpr {
    pub source: Expr,
    pub patterns: Vec<Pattern>,
    pub init: Expr,
    pub update: Expr,
    pub extract: Option<Expr>,
}

/// Boxed payload for `~lang{...}` embedded queries (keeps `Expr` small on the stack).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct EmbedExpr {
    pub lang: String,
    pub body: String,
    pub mode: EmbedMode,
    pub raw: bool,
    pub arg2: Option<Expr>,
}

/// Static or dynamic fact/attribute name.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum FactKey {
    Static(String),
    Dynamic(Box<Expr>),
}

/// Piece of an interpolated string literal.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum InterpPart {
    Lit(String),
    Expr(Expr),
}

impl Drop for Expr {
    fn drop(&mut self) {
        let mut stack = Vec::new();
        drain_kind(
            core::mem::replace(&mut self.kind, ExprKind::Null),
            &mut stack,
        );
        while let Some(mut child) = stack.pop() {
            drain_kind(
                core::mem::replace(&mut child.kind, ExprKind::Null),
                &mut stack,
            );
        }
    }
}

fn drain_pats(mut pstack: Vec<Pattern>, out: &mut Vec<Expr>) {
    while let Some(p) = pstack.pop() {
        match p {
            Pattern::Var(_) => {}
            Pattern::Array(ps) => pstack.extend(ps),
            Pattern::Object(es) => {
                for ent in es {
                    if let ObjPatKey::Dynamic(ke) = ent.key {
                        out.push(*ke);
                    }
                    pstack.push(ent.pat);
                }
            }
        }
    }
}

fn drain_kind(kind: ExprKind, out: &mut Vec<Expr>) {
    match kind {
        ExprKind::Interp { parts, .. } => out.extend(parts.into_iter().filter_map(|p| match p {
            InterpPart::Expr(e) => Some(e),
            InterpPart::Lit(_) => None,
        })),
        ExprKind::Array(Some(e))
        | ExprKind::Field { target: e, .. }
        | ExprKind::Iter { target: e, .. }
        | ExprKind::Optional(e)
        | ExprKind::Neg(e)
        | ExprKind::Label { body: e, .. } => out.push(*e),
        ExprKind::Object(es) => {
            for ent in es {
                if let ObjKey::Expr(e) = ent.key {
                    out.push(e);
                }
                if let Some(v) = ent.value {
                    out.push(v);
                }
            }
        }
        ExprKind::Index {
            target: a,
            index: b,
            ..
        }
        | ExprKind::Pipe(a, b)
        | ExprKind::Comma(a, b)
        | ExprKind::Alt(a, b)
        | ExprKind::And(a, b)
        | ExprKind::Or(a, b)
        | ExprKind::Binary { lhs: a, rhs: b, .. }
        | ExprKind::Update { lhs: a, rhs: b, .. } => {
            out.push(*a);
            out.push(*b);
        }
        ExprKind::Slice {
            target, start, end, ..
        } => {
            out.push(*target);
            out.extend(start.map(|b| *b));
            out.extend(end.map(|b| *b));
        }
        ExprKind::Fact { target, name, .. } => {
            out.push(*target);
            if let FactKey::Dynamic(ke) = name {
                out.push(*ke);
            }
        }
        ExprKind::If { branches, else_br } => {
            for (c, t) in branches {
                out.push(c);
                out.push(t);
            }
            out.extend(else_br.map(|b| *b));
        }
        ExprKind::Try { body, catch } => {
            out.push(*body);
            out.extend(catch.map(|b| *b));
        }
        ExprKind::Bind(b) => {
            let (s, ps, body) = *b;
            out.push(s);
            drain_pats(ps, out);
            out.push(body);
        }
        ExprKind::Reduce(b) => {
            let (s, ps, init, upd) = *b;
            out.push(s);
            drain_pats(ps, out);
            out.push(init);
            out.push(upd);
        }
        ExprKind::Foreach(b) => {
            let ForeachExpr {
                source,
                patterns,
                init,
                update,
                extract,
            } = *b;
            out.push(source);
            drain_pats(patterns, out);
            out.push(init);
            out.push(update);
            out.extend(extract);
        }
        ExprKind::Def { decl, rest } => {
            out.push(*decl.body);
            out.push(*rest);
        }
        ExprKind::Call { args, .. } => out.extend(args),
        ExprKind::Embed(e) => out.extend(e.arg2),
        _ => {}
    }
}
