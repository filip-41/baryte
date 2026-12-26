//! Dialect-neutral preorder-tape tree navigation intermediate representation.
//!
//! Compiled by JSONPath (RFC 9535), XPath 1.0, and CSS Selectors Level 4 and executed by the
//! unified preorder-tape navigation engine without format-specific branching.

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use crate::model::hash_name16;

/// Source query dialect that compiled a [`NavPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NavDialect {
    /// Strict RFC 9535 JSONPath.
    JsonPath = 0,
    /// W3C XPath 1.0.
    XPath = 1,
    /// Static CSS Selectors Level 4.
    Css = 2,
}

/// Output ordering and deduplication contract of a [`NavPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NavResultOrder {
    /// Deduplicated in strict W3C document order (XPath 1.0 and CSS Selectors Level 4).
    DedupDocOrder = 0,
    /// Preserves selector evaluation order and duplicate hits (RFC 9535 JSONPath).
    PreserveList = 1,
}

/// Optional CSS `pup`-style display suffix attached to a [`NavPlan`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub enum DisplaySuffix {
    /// Default node-handle output.
    #[default]
    Default,
    /// `json{}` suffix.
    Json,
    /// `text{}` suffix.
    Text,
    /// `attr{name}` suffix extracting an attribute's value.
    Attr(String),
    /// `html{}` suffix.
    Html,
    /// `table{}` suffix extracting HTML `<table>` rows into structured records.
    Table,
}

/// All 13 W3C XPath 1.0 navigation axes (shared by JSONPath and CSS4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NavAxis {
    /// Direct children.
    Child = 0,
    /// Strict descendants in preorder.
    Descendant = 1,
    /// Context node followed by strict descendants in preorder.
    DescendantOrSelf = 2,
    /// Context node itself.
    SelfNode = 3,
    /// Direct parent (owning element for attributes and virtual namespaces).
    Parent = 4,
    /// Strict ancestors in reverse document order.
    Ancestor = 5,
    /// Context node followed by strict ancestors.
    AncestorOrSelf = 6,
    /// Siblings following the context node in document order.
    FollowingSibling = 7,
    /// Siblings preceding the context node in reverse document order.
    PrecedingSibling = 8,
    /// Non-descendant, non-attribute, non-namespace nodes after context in document order.
    Following = 9,
    /// Non-ancestor, non-attribute, non-namespace nodes before context in reverse doc order.
    Preceding = 10,
    /// Element attributes (`@attr`).
    Attribute = 11,
    /// Virtual in-scope XML namespaces (`namespace::`).
    Namespace = 12,
}

impl NavAxis {
    /// Returns `true` for W3C XPath 1.0 reverse axes whose proximity position counts backward.
    #[inline]
    #[must_use]
    pub const fn is_reverse(self) -> bool {
        matches!(
            self,
            Self::Ancestor | Self::AncestorOrSelf | Self::Preceding | Self::PrecedingSibling
        )
    }
}

/// Qualified markup name test shared by [`NodeTest::Element`] and [`NodeTest::Attr`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NameTest {
    /// Required namespace URI (`None` means no namespace unless `ns_any` is `true`).
    pub ns_uri: Option<String>,
    /// When `true`, matches any namespace (CSS `*` or `*|E`).
    pub ns_any: bool,
    /// Required local name (`None` matches any local name in the namespace).
    pub local: Option<String>,
    /// Precomputed ASCII-case-folded 16-bit screening hash of `local` (`0` if wildcard).
    pub hash16: u16,
    /// ASCII case-insensitive local-name comparison (HTML elements/attributes).
    pub ascii_ci: bool,
}

impl NameTest {
    /// Constructs a [`NameTest`] with precomputed [`hash_name16`].
    #[inline]
    #[must_use]
    pub fn new(
        ns_uri: Option<String>,
        ns_any: bool,
        local: Option<String>,
        ascii_ci: bool,
    ) -> Self {
        let hash16 = match &local {
            Some(l) => hash_name16(l.as_bytes()),
            None => 0,
        };
        Self {
            ns_uri,
            ns_any,
            local,
            hash16,
            ascii_ci,
        }
    }
}

/// Compact node test matching a tape node on a [`NavAxis`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeTest {
    /// Matches any principal node for the axis (elements, attrs, namespaces, or JSON child values).
    Any,
    /// Matches a markup [`crate::model::NodeKind::Element`] by namespace and/or local name.
    Element(NameTest),
    /// Matches a markup [`crate::model::NodeKind::Attr`] by namespace and/or local name.
    Attr(NameTest),
    /// Matches a virtual namespace binding (`None` = `*`, `Some(prefix)` = specific prefix).
    Namespace(Option<String>),
    /// Matches a JSON/YAML object member key with precomputed 16-bit screening hash.
    Key {
        /// Exact decoded key string.
        name: String,
        /// Precomputed 16-bit screening hash of `name`.
        hash16: u16,
    },
    /// Matches a JSON/YAML array element by signed index (negative indexes from end).
    Index(i64),
    /// Matches a JSON/YAML array slice (`start:end:step`, RFC 9535 §2.3.4).
    Slice {
        /// Optional inclusive start index.
        start: Option<i64>,
        /// Optional exclusive end index.
        end: Option<i64>,
        /// Stride (`0` selects empty).
        step: i64,
    },
    /// Matches markup [`crate::model::NodeKind::Text`].
    Text,
    /// Matches markup [`crate::model::NodeKind::Comment`].
    Comment,
    /// Matches markup [`crate::model::NodeKind::Pi`] with optional target name filter.
    Pi(Option<String>),
    /// Matches any node kind (`node()` in XPath 1.0).
    Node,
}

impl NodeTest {
    /// Builds a [`NodeTest::Key`] with precomputed [`hash_name16`].
    #[inline]
    #[must_use]
    pub fn key(name: String) -> Self {
        let hash16 = hash_name16(name.as_bytes());
        Self::Key { name, hash16 }
    }

    /// Builds a [`NodeTest::Element`] with precomputed [`hash_name16`].
    #[inline]
    #[must_use]
    pub fn element(
        ns_uri: Option<String>,
        ns_any: bool,
        local: Option<String>,
        ascii_ci: bool,
    ) -> Self {
        Self::Element(NameTest::new(ns_uri, ns_any, local, ascii_ci))
    }

    /// Builds a [`NodeTest::Attr`] with precomputed [`hash_name16`].
    #[inline]
    #[must_use]
    pub fn attr(
        ns_uri: Option<String>,
        ns_any: bool,
        local: Option<String>,
        ascii_ci: bool,
    ) -> Self {
        Self::Attr(NameTest::new(ns_uri, ns_any, local, ascii_ci))
    }
}

/// Relative combinator scope for CSS `:has()` and XPath existential twig predicates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum HasScope {
    /// `:has(S)` — any descendant matches `S`.
    Descendant = 0,
    /// `:has(> S)` — a direct child matches `S`.
    Child = 1,
    /// `:has(+ S)` — immediate following element sibling matches `S`.
    NextSibling = 2,
    /// `:has(~ S)` — any subsequent element sibling matches `S`.
    SubsequentSibling = 3,
}

/// Comparison operator shared by XPath 1.0 and RFC 9535 JSONPath predicates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NavCmpOp {
    /// Equality (`=` in XPath, `==` in JSONPath).
    Eq = 0,
    /// Inequality (`!=`).
    Ne = 1,
    /// Less-than (`<`).
    Lt = 2,
    /// Less-than-or-equal (`<=`).
    Le = 3,
    /// Greater-than (`>`).
    Gt = 4,
    /// Greater-than-or-equal (`>=`).
    Ge = 5,
}

/// Arithmetic operator for XPath 1.0 expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NavArithOp {
    /// Addition (`+`).
    Add = 0,
    /// Subtraction (`-`).
    Sub = 1,
    /// Multiplication (`*`).
    Mul = 2,
    /// Floating-point division (`div`).
    Div = 3,
    /// Truncating remainder (`mod`).
    Mod = 4,
}

/// CSS Selectors Level 4 attribute match operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AttrOp {
    /// Presence (`[attr]`).
    Exists = 0,
    /// Exact equality (`[attr=val]`).
    Eq = 1,
    /// Whitespace-separated token list inclusion (`[attr~=val]`).
    Includes = 2,
    /// Exact or hyphen-prefixed match (`[attr|=val]`).
    DashMatch = 3,
    /// Prefix match (`[attr^=val]`).
    Prefix = 4,
    /// Suffix match (`[attr$=val]`).
    Suffix = 5,
    /// Substring match (`[attr*=val]`).
    Substring = 6,
}

/// Case-sensitivity flag for CSS attribute value comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AttrCase {
    /// Case-sensitive (`s` flag or non-HTML default).
    Sensitive = 0,
    /// ASCII case-insensitive (`i` flag).
    Insensitive = 1,
    /// HTML default: ASCII case-insensitive for the 46 HTML CI attributes in HTML mode.
    HtmlAuto = 2,
}

/// CSS Selectors Level 4 structural, form, and content pseudo-classes.
#[derive(Debug, Clone, PartialEq)]
pub enum CssPseudo {
    /// `:root`.
    Root,
    /// `:empty` (no child elements and no non-whitespace text children).
    Empty,
    /// `:first-child`.
    FirstChild,
    /// `:last-child`.
    LastChild,
    /// `:only-child`.
    OnlyChild,
    /// `:first-of-type`.
    FirstOfType,
    /// `:last-of-type`.
    LastOfType,
    /// `:only-of-type`.
    OnlyOfType,
    /// `:nth-child(An+B [of S])` or `:nth-last-child(An+B [of S])`.
    NthChild {
        /// Step coefficient `A`.
        a: i32,
        /// Offset `B`.
        b: i32,
        /// `true` for `:nth-last-child`.
        from_end: bool,
        /// Optional `of S` filter predicate.
        of_filter: Option<Box<NavPred>>,
    },
    /// `:nth-of-type(An+B)` or `:nth-last-of-type(An+B)`.
    NthOfType {
        /// Step coefficient `A`.
        a: i32,
        /// Offset `B`.
        b: i32,
        /// `true` for `:nth-last-of-type`.
        from_end: bool,
    },
    /// `:checked`.
    Checked,
    /// `:disabled`.
    Disabled,
    /// `:enabled`.
    Enabled,
    /// `:contains(text)`.
    Contains(String),
}

/// All 27 W3C XPath 1.0 §4 core library functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum XPathFunc {
    /// `last()`
    Last = 0,
    /// `position()`
    Position = 1,
    /// `count(node-set)`
    Count = 2,
    /// `id(object)`
    Id = 3,
    /// `local-name(node-set?)`
    LocalName = 4,
    /// `namespace-uri(node-set?)`
    NamespaceUri = 5,
    /// `name(node-set?)`
    Name = 6,
    /// `string(object?)`
    String = 7,
    /// `concat(string, string, string*)`
    Concat = 8,
    /// `starts-with(string, string)`
    StartsWith = 9,
    /// `contains(string, string)`
    Contains = 10,
    /// `substring-before(string, string)`
    SubstringBefore = 11,
    /// `substring-after(string, string)`
    SubstringAfter = 12,
    /// `substring(string, number, number?)`
    Substring = 13,
    /// `string-length(string?)`
    StringLength = 14,
    /// `normalize-space(string?)`
    NormalizeSpace = 15,
    /// `translate(string, string, string)`
    Translate = 16,
    /// `boolean(object)`
    Boolean = 17,
    /// `not(boolean)`
    Not = 18,
    /// `true()`
    True = 19,
    /// `false()`
    False = 20,
    /// `lang(string)`
    Lang = 21,
    /// `number(object?)`
    Number = 22,
    /// `sum(node-set)`
    Sum = 23,
    /// `floor(number)`
    Floor = 24,
    /// `ceiling(number)`
    Ceiling = 25,
    /// `round(number)`
    Round = 26,
}

/// All 5 RFC 9535 §2.4 JSONPath function extensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum JsonPathFunc {
    /// `length(ValueType) -> ValueType`
    Length = 0,
    /// `count(NodesType) -> ValueType`
    Count = 1,
    /// `match(ValueType, ValueType) -> LogicalType`
    Match = 2,
    /// `search(ValueType, ValueType) -> LogicalType`
    Search = 3,
    /// `value(NodesType) -> ValueType`
    Value = 4,
}

/// Predicate and scalar expression AST shared across JSONPath, XPath 1.0, and CSS4.
#[derive(Debug, Clone, PartialEq)]
pub enum NavPred {
    /// Boolean literal.
    Bool(bool),
    /// IEEE-754 floating-point literal.
    Number(f64),
    /// Exact 64-bit signed integer literal (JSONPath).
    Int(i64),
    /// String literal.
    String(String),
    /// JSON `null` literal.
    Null,
    /// Logical negation.
    Not(Box<NavPred>),
    /// Short-circuit logical conjunction.
    And(Box<NavPred>, Box<NavPred>),
    /// Short-circuit logical disjunction.
    Or(Box<NavPred>, Box<NavPred>),
    /// XPath 1.0 existential node-set comparison.
    CmpXPath(NavCmpOp, Box<NavPred>, Box<NavPred>),
    /// RFC 9535 JSONPath strict value comparison (`Nothing != null`, `Nothing == Nothing`).
    CmpJson(NavCmpOp, Box<NavPred>, Box<NavPred>),
    /// XPath 1.0 binary arithmetic (`+`, `-`, `*`, `div`, `mod`).
    Arith(NavArithOp, Box<NavPred>, Box<NavPred>),
    /// XPath 1.0 unary numeric negation (`-x`).
    Neg(Box<NavPred>),
    /// Sub-query evaluated relative to current node (or root if rooted); `singular` marks JSONPath singular queries.
    Query {
        /// Navigation sub-plan.
        plan: NavPlan,
        /// `true` for RFC 9535 singular queries.
        singular: bool,
    },
    /// Existential relative check (`:has(...)` or XPath twig).
    RelativeHas {
        /// Relative combinator scope.
        scope: HasScope,
        /// Inner target plan.
        sub: NavPlan,
    },
    /// Fused CSS attribute selector test.
    AttrMatch {
        /// Attribute name/namespace test.
        name: NameTest,
        /// Match operator.
        op: AttrOp,
        /// Target value.
        value: String,
        /// Case-sensitivity rule.
        case: AttrCase,
    },
    /// Fused CSS `.class` selector test.
    Class(String),
    /// Fused CSS `#id` selector test.
    Id(String),
    /// Fused element node test (used inside `:is()`, `:where()`, `:not()`, `of S`).
    NodeTest(NodeTest),
    /// CSS structural, form, or content pseudo-class test.
    CssPseudo(CssPseudo),
    /// W3C XPath 1.0 §4 built-in function call.
    XPathFunc(XPathFunc, Vec<NavPred>),
    /// RFC 9535 §2.4 JSONPath built-in function call.
    JsonPathFunc(JsonPathFunc, Vec<NavPred>),
    /// Explicit RFC 9485 I-Regexp match predicate (`anchored`: `match` vs `search`).
    IRegexpMatch {
        /// Subject string expression.
        input: Box<NavPred>,
        /// Pattern string expression.
        pattern: Box<NavPred>,
        /// `true` for full-string `match()`, `false` for unanchored `search()`.
        anchored: bool,
    },
}

/// Core navigation plan operator shared by all three dialects.
#[derive(Debug, Clone, PartialEq)]
pub enum NavOp {
    /// Reset active node set to document root (`0`).
    Root,
    /// Single axis step with node test.
    Step {
        /// Traversal axis.
        axis: NavAxis,
        /// Node test applied along `axis`.
        test: NodeTest,
    },
    /// XPath 1.0 axis step paired with step-level predicates evaluated per context node.
    StepFiltered {
        /// Traversal axis.
        axis: NavAxis,
        /// Node test applied along `axis`.
        test: NodeTest,
        /// Step predicates evaluated sequentially in axis direction.
        preds: Vec<NavPred>,
    },
    /// CSS adjacent next-element sibling combinator (`+`), skipping non-element siblings.
    NextElemSibling(NodeTest),
    /// Filter active nodes using `pred`.
    Filter(NavPred),
    /// Union of multiple sub-plans.
    Union(Vec<NavPlan>),
    /// RFC 9535 descendant segment (`..[s1, s2, ...]`).
    DescendantApply(Vec<NavPlan>),
    /// Relative existential check (CSS `:has()` / XPath twig).
    RelativeHas {
        /// Relative combinator scope.
        scope: HasScope,
        /// Target sub-plan.
        sub: NavPlan,
    },
    /// Evaluates a top-level scalar/boolean/number/string expression (XPath 1.0).
    EvalExpr(NavPred),
    /// Evaluates a single-step JSONPath filter selector (`[?expr]`) across container children.
    JsonFilterChildren(NavPred),
}

/// Compiled dialect-neutral navigation plan executed by the unified preorder-tape engine.
#[derive(Debug, Clone, PartialEq)]
pub struct NavPlan {
    /// Source query dialect.
    pub dialect: NavDialect,
    /// Output ordering & deduplication mode.
    pub order: NavResultOrder,
    /// Sequence of navigation operators.
    pub ops: Vec<NavOp>,
    /// When `true`, tracks RFC 9535 §2.7 normalized paths (`$['a'][0]`).
    pub track_normalized_paths: bool,
    /// Optional CSS `pup` display suffix.
    pub display_suffix: DisplaySuffix,
    /// Enables HTML ASCII case-insensitive element/attribute matching.
    pub html_mode: bool,
    /// Enables CSS quirks-mode ASCII case-insensitive `.class` and `#id` matching.
    pub quirks_mode: bool,
}

impl NavPlan {
    /// Creates a [`NavPlan`] initialized with `ops` and its dialect's canonical [`NavResultOrder`].
    #[inline]
    #[must_use]
    pub const fn with_ops(dialect: NavDialect, ops: Vec<NavOp>) -> Self {
        let order = match dialect {
            NavDialect::JsonPath => NavResultOrder::PreserveList,
            NavDialect::XPath | NavDialect::Css => NavResultOrder::DedupDocOrder,
        };
        Self {
            dialect,
            order,
            ops,
            track_normalized_paths: false,
            display_suffix: DisplaySuffix::Default,
            html_mode: false,
            quirks_mode: false,
        }
    }
}
