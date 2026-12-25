//! Dialect-neutral intermediate representation for vectorized queries, arena-indexed plan DAGs,
//! and resumable `JqVm` bytecode.

#[cfg(any(feature = "engine-peg", feature = "lang-peg"))]
pub mod auto;
#[cfg(any(
    feature = "lang-jq",
    feature = "lang-sql",
    feature = "lang-sq",
    feature = "engine-vec",
    feature = "ops-query"
))]
mod bytecode;
#[cfg(any(
    feature = "engine-vec",
    feature = "lang-sql",
    feature = "lang-jq",
    feature = "lang-sq",
    feature = "ops-query"
))]
mod expr;
#[cfg(any(feature = "engine-nav", feature = "lang-nav"))]
pub mod nav;
#[cfg(any(
    feature = "engine-vec",
    feature = "lang-sql",
    feature = "lang-jq",
    feature = "lang-sq",
    feature = "ops-query"
))]
mod plan;

#[cfg(any(
    feature = "lang-jq",
    feature = "lang-sql",
    feature = "lang-sq",
    feature = "engine-vec",
    feature = "ops-query"
))]
pub use bytecode::{
    ACC_STEP_BACKTRACK, EMBED_HAS_ARG2, EmbedMode, FACT_ATTR, HALT_WITH_VALUE, Instr,
    JQ_BUILTIN_NAMES, JqBinOp, JqEmbedSpec, JqExitCode, JqFormatKind, JqFuncMeta, JqProgram, Op,
    STEP_OPT, SqPatternKind, SqPatternSpec, THROW_STATIC, on_backtrack,
};
#[cfg(any(
    feature = "lang-jq",
    feature = "lang-sql",
    feature = "lang-sq",
    feature = "engine-vec",
    feature = "ops-query"
))]
pub(crate) use bytecode::{
    SqFastCheckSpec, SqFastMsgPart, SqGroupSpec, SqPrimType, SqSortDir, SqSpecs, SqStructPat,
    SqTypeSpec, SqWindowSpec,
};
#[cfg(feature = "engine-vec")]
pub(crate) use expr::try_lower_arena_conjunct_with;
#[cfg(any(
    feature = "engine-vec",
    feature = "lang-sql",
    feature = "lang-jq",
    feature = "lang-sq",
    feature = "ops-query"
))]
pub use expr::{
    BinaryOp, BuiltinId, ColId, Expr, ExprArena, ExprId, ExprNode, SubqueryExpr, SubqueryKind,
    SymId, UnaryOp, extract_scan_predicates, extract_scan_predicates_for,
};
#[cfg(any(
    feature = "engine-vec",
    feature = "lang-sql",
    feature = "lang-jq",
    feature = "lang-sq",
    feature = "ops-query"
))]
pub use plan::{
    AggOp, AggregateSpec, DynamicFilterPushdown, FrameBound, FrameExclude, FrameInterval,
    FrameKind, JoinKind, JoinSpec, NullTreatment, PlanArena, PlanId, PlanNode, PlanOp,
    ScanSourceId, SetOpKind, SortKey, WindowFrame, WindowOp, WindowSpec,
};

/// Evaluation semantics governing boolean logic, null propagation, and division edge cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum EvalDialect {
    /// Standard SQL three-valued logic (`NULL` propagates through comparisons and logic).
    #[default]
    Sql3vl,
    /// Two-valued jq logic (`null`/`false` falsy; total cross-type ordering).
    Jq2vl,
    /// `sq` query dialect (`absent` != `null`, `not null == true`, safe div-by-zero -> `null`).
    Sq,
}

/// Boolean logic lattice mode carried by [`DialectConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LogicMode {
    /// SQL three-valued logic (`p = !0`).
    Sql3vl = 0,
    /// Two-valued jq truthiness (`k = !0, p = !0`).
    Jq2vl = 1,
    /// Four-valued presence-preserving logic (`FALSE < ABSENT < NULL < TRUE`).
    Sq4vl = 2,
}

/// Numeric overflow and division-by-zero policy carried by [`DialectConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NumMode {
    /// Checked integer arithmetic and division-by-zero errors.
    SqlStrict = 0,
    /// Arbitrary-precision integer promotion on overflow (`jq`).
    JqBigInt = 1,
    /// Safe division-by-zero returning `NULL` (`sq`).
    SqSafeDiv = 2,
}

/// Absent-value error propagation policy carried by [`DialectConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ErrorMode {
    /// Coalesce absent values to `NULL` without raising an absent-operand error.
    NullOnAbsent = 0,
    /// Raise an error when an `absent` operand reaches a strict arithmetic or ordering operator.
    ErrorOnAbsent = 1,
}

/// Compact 4-byte dialect parameter pack passed into hot expression and VM loops.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct DialectConfig {
    /// Boolean logic lattice mode.
    pub logic: LogicMode,
    /// Numeric overflow / division-by-zero mode.
    pub num_mode: NumMode,
    /// Absent-operand error handling mode.
    pub err_mode: ErrorMode,
    /// Sequence indexing origin (`0` for jq/sq, `1` for SQL).
    pub index_base: u8,
}

const _: () = assert!(core::mem::size_of::<DialectConfig>() == 4);

impl EvalDialect {
    /// Returns the compact 4-byte [`DialectConfig`] for this evaluation dialect.
    #[inline]
    #[must_use]
    pub const fn config(self) -> DialectConfig {
        match self {
            Self::Sql3vl => DialectConfig {
                logic: LogicMode::Sql3vl,
                num_mode: NumMode::SqlStrict,
                err_mode: ErrorMode::NullOnAbsent,
                index_base: 1,
            },
            Self::Jq2vl => DialectConfig {
                logic: LogicMode::Jq2vl,
                num_mode: NumMode::JqBigInt,
                err_mode: ErrorMode::NullOnAbsent,
                index_base: 0,
            },
            Self::Sq => DialectConfig {
                logic: LogicMode::Sq4vl,
                num_mode: NumMode::SqSafeDiv,
                err_mode: ErrorMode::ErrorOnAbsent,
                index_base: 0,
            },
        }
    }

    /// Returns the ordering [`CmpMode`] paired with this evaluation dialect.
    #[inline]
    #[must_use]
    pub const fn cmp_mode(self) -> CmpMode {
        match self {
            Self::Sql3vl | Self::Sq => CmpMode::Sql3vl,
            Self::Jq2vl => CmpMode::JqTotalOrder,
        }
    }
}

/// Branchless 3-bitplane 64-lane boolean representation unifying 4VL (`FALSE < ABSENT < NULL <
/// TRUE`), SQL 3VL (`p = !0`), and jq 2VL (`k = !0, p = !0`).
///
/// Per-lane invariant (`t => k => p`): `TRUE=(1,1,1)`, `FALSE=(0,1,1)`, `NULL=(0,0,1)`,
/// `ABSENT=(0,0,0)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct LogicPlanes {
    /// Bit `i` is `1` iff lane `i` is known `TRUE`.
    pub t: u64,
    /// Bit `i` is `1` iff lane `i` is known (`TRUE` or `FALSE`).
    pub k: u64,
    /// Bit `i` is `1` iff lane `i` is present (non-`ABSENT`).
    pub p: u64,
}

impl LogicPlanes {
    /// Normalizes raw column bitplanes (`t` = true, `k` = known, `p` = present) under `mode`.
    #[inline(always)]
    #[must_use]
    pub const fn from_column_planes(t: u64, k: u64, p: u64, mode: LogicMode) -> Self {
        match mode {
            LogicMode::Sql3vl => Self { t: t & k, k, p: !0 },
            LogicMode::Jq2vl => Self {
                t: t & k,
                k: !0,
                p: !0,
            },
            LogicMode::Sq4vl => {
                let kp = k & p;
                Self {
                    t: t & kp,
                    k: kp,
                    p,
                }
            }
        }
    }

    /// Branchless 64-lane conjunction (`min` on `FALSE < ABSENT < NULL < TRUE`).
    #[inline(always)]
    #[must_use]
    pub const fn and(self, rhs: Self) -> Self {
        let f = (!self.t & self.k) | (!rhs.t & rhs.k);
        let t = self.t & rhs.t;
        let k = t | f;
        Self {
            t,
            k,
            p: (self.p & rhs.p) | k,
        }
    }

    /// Branchless 64-lane disjunction (`max` on `FALSE < ABSENT < NULL < TRUE`).
    #[inline(always)]
    #[must_use]
    pub const fn or(self, rhs: Self) -> Self {
        let t = self.t | rhs.t;
        let k = t | (self.k & rhs.k);
        Self {
            t,
            k,
            p: k | (self.p & !self.k) | (rhs.p & !rhs.k),
        }
    }

    /// Branchless 64-lane Kleene negation (`TRUE <-> FALSE`, preserving `NULL` and `ABSENT`).
    ///
    /// For dialect-aware negation (where [`LogicMode::Sq4vl`] maps `NOT NULL` and `NOT ABSENT` to
    /// `TRUE`), use [`Self::not_for`].
    #[inline(always)]
    #[must_use]
    pub const fn not(self) -> Self {
        Self {
            t: !self.t & self.k,
            k: self.k,
            p: self.p,
        }
    }

    /// Branchless 64-lane negation under `mode`: Kleene negation for [`LogicMode::Sql3vl`] and
    /// [`LogicMode::Jq2vl`], and total boolean negation (`NOT NULL == TRUE`, `NOT ABSENT == TRUE`)
    /// for [`LogicMode::Sq4vl`].
    #[inline(always)]
    #[must_use]
    pub const fn not_for(self, mode: LogicMode) -> Self {
        match mode {
            LogicMode::Sql3vl | LogicMode::Jq2vl => self.not(),
            LogicMode::Sq4vl => Self {
                t: !self.to_truthy_mask(),
                k: !0,
                p: !0,
            },
        }
    }

    /// Returns the 64-lane truthy bitmask (`1` iff known `TRUE`).
    #[inline(always)]
    #[must_use]
    pub const fn to_truthy_mask(self) -> u64 {
        self.t & self.k & self.p
    }
}

/// Ordering comparison mode used by sort, top-k, and window operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum CmpMode {
    /// SQL three-valued ordering with explicit `nulls_first` placement and canonical float order.
    #[default]
    Sql3vl,
    /// Total ordering matching jq's cross-type rank (`null < false < true < number < string`).
    JqTotalOrder,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Val4 {
        False = 0,
        Absent = 1,
        Null = 2,
        True = 3,
    }

    fn encode_lane(v: Val4) -> (u64, u64, u64) {
        match v {
            Val4::False => (0, 1, 1),
            Val4::Absent => (0, 0, 0),
            Val4::Null => (0, 0, 1),
            Val4::True => (1, 1, 1),
        }
    }

    fn decode_lane(lp: LogicPlanes, lane: u32) -> Val4 {
        match ((lp.t >> lane) & 1, (lp.k >> lane) & 1, (lp.p >> lane) & 1) {
            (1, 1, 1) => Val4::True,
            (0, 1, 1) => Val4::False,
            (0, 0, 1) => Val4::Null,
            (0, 0, 0) => Val4::Absent,
            other => panic!("invalid LogicPlanes invariant state: {other:?}"),
        }
    }

    #[test]
    fn dialect_config_is_four_bytes_and_matches_dialects() {
        assert_eq!(core::mem::size_of::<DialectConfig>(), 4);
        assert_eq!(
            EvalDialect::Sql3vl.config(),
            DialectConfig {
                logic: LogicMode::Sql3vl,
                num_mode: NumMode::SqlStrict,
                err_mode: ErrorMode::NullOnAbsent,
                index_base: 1,
            }
        );
        assert_eq!(
            EvalDialect::Jq2vl.config(),
            DialectConfig {
                logic: LogicMode::Jq2vl,
                num_mode: NumMode::JqBigInt,
                err_mode: ErrorMode::NullOnAbsent,
                index_base: 0,
            }
        );
        assert_eq!(
            EvalDialect::Sq.config(),
            DialectConfig {
                logic: LogicMode::Sq4vl,
                num_mode: NumMode::SqSafeDiv,
                err_mode: ErrorMode::ErrorOnAbsent,
                index_base: 0,
            }
        );
    }

    #[test]
    fn logic_planes_exhaustive_truth_tables_for_all_three_modes() {
        let all4 = [Val4::False, Val4::Absent, Val4::Null, Val4::True];
        let (mut lt, mut lk, mut lp, mut rt, mut rk, mut rp) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        for (i, &a) in all4.iter().enumerate() {
            for (j, &b) in all4.iter().enumerate() {
                let lane = (i * 4 + j) as u32;
                let ((at, ak, ap), (bt, bk, bp)) = (encode_lane(a), encode_lane(b));
                (lt, lk, lp) = (lt | (at << lane), lk | (ak << lane), lp | (ap << lane));
                (rt, rk, rp) = (rt | (bt << lane), rk | (bk << lane), rp | (bp << lane));
            }
        }
        let a4 = LogicPlanes::from_column_planes(lt, lk, lp, LogicMode::Sq4vl);
        let b4 = LogicPlanes::from_column_planes(rt, rk, rp, LogicMode::Sq4vl);
        let (and4, or4, not4) = (a4.and(b4), a4.or(b4), a4.not());
        for (i, &a) in all4.iter().enumerate() {
            for (j, &b) in all4.iter().enumerate() {
                let lane = (i * 4 + j) as u32;
                let (e_and, e_or) = (
                    all4[(a as usize).min(b as usize)],
                    all4[(a as usize).max(b as usize)],
                );
                assert_eq!(
                    (decode_lane(and4, lane), decode_lane(or4, lane)),
                    (e_and, e_or)
                );
                assert_eq!(
                    (and4.to_truthy_mask() >> lane) & 1,
                    u64::from(e_and == Val4::True)
                );
                assert_eq!(
                    (or4.to_truthy_mask() >> lane) & 1,
                    u64::from(e_or == Val4::True)
                );
                let e_not = match a {
                    Val4::True => Val4::False,
                    Val4::False => Val4::True,
                    other => other,
                };
                assert_eq!(decode_lane(not4, lane), e_not);
            }
        }
        let a3 = LogicPlanes::from_column_planes(lt, lk, lp, LogicMode::Sql3vl);
        let b3 = LogicPlanes::from_column_planes(rt, rk, rp, LogicMode::Sql3vl);
        let (and3, or3, not3) = (a3.and(b3), a3.or(b3), a3.not());
        assert_eq!((a3.p, and3.p, or3.p, not3.p), (!0, !0, !0, !0));
        let norm3 = |v: Val4| if v == Val4::Absent { Val4::Null } else { v };
        for (i, &a) in all4.iter().enumerate() {
            for (j, &b) in all4.iter().enumerate() {
                let lane = (i * 4 + j) as u32;
                let (na, nb) = (norm3(a), norm3(b));
                assert_eq!(
                    decode_lane(and3, lane),
                    all4[(na as usize).min(nb as usize)]
                );
                assert_eq!(decode_lane(or3, lane), all4[(na as usize).max(nb as usize)]);
                assert_eq!(
                    decode_lane(not3, lane),
                    match na {
                        Val4::True => Val4::False,
                        Val4::False => Val4::True,
                        _ => Val4::Null,
                    }
                );
            }
        }
        let a2 = LogicPlanes::from_column_planes(lt, lk, lp, LogicMode::Jq2vl);
        let b2 = LogicPlanes::from_column_planes(rt, rk, rp, LogicMode::Jq2vl);
        let (and2, or2, not2) = (a2.and(b2), a2.or(b2), a2.not());
        assert_eq!((a2.k, a2.p, and2.k, or2.k, not2.k), (!0, !0, !0, !0, !0));
        for (i, &a) in all4.iter().enumerate() {
            for (j, &b) in all4.iter().enumerate() {
                let lane = (i * 4 + j) as u32;
                let (ba, bb) = (a == Val4::True, b == Val4::True);
                assert_eq!(
                    decode_lane(and2, lane),
                    if ba && bb { Val4::True } else { Val4::False }
                );
                assert_eq!(
                    decode_lane(a4.not_for(LogicMode::Sq4vl), lane),
                    if ba { Val4::False } else { Val4::True }
                );
                assert_eq!(
                    decode_lane(a3.not_for(LogicMode::Sql3vl), lane),
                    decode_lane(not3, lane)
                );
                assert_eq!(
                    decode_lane(a2.not_for(LogicMode::Jq2vl), lane),
                    decode_lane(not2, lane)
                );
                assert_eq!(
                    decode_lane(or2, lane),
                    if ba || bb { Val4::True } else { Val4::False }
                );
                assert_eq!(
                    decode_lane(not2, lane),
                    if !ba { Val4::True } else { Val4::False }
                );
            }
        }
    }
}
