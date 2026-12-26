//! Shared Layer-3 structured diagnostic types for declarative validation (`check { ... }`,
//! `shape`, and format/query diagnostics; `#![forbid(unsafe_code)]`, `no_std + alloc`).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

/// Severity of a declarative `check { ... }` finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SqSeverity {
    /// `assert` or `shape` validation error.
    Error,
    /// `warn` advisory finding.
    Warning,
}

impl SqSeverity {
    /// Canonical lowercase severity label (`"error"` or `"warning"`).
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warning => "warning",
        }
    }
}

impl fmt::Display for SqSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Source provenance location attached to a finding or returned by `loc()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqLoc {
    /// Byte offset in the source document.
    pub offset: usize,
    /// Byte length of the source span.
    pub length: usize,
    /// Optional 1-based line number (text formats).
    pub line: Option<usize>,
    /// Optional 1-based column number (text formats).
    pub column: Option<usize>,
    /// Format label (`"json"`, `"yaml"`, `"xml"`, `"peg"`, etc.).
    pub format: Option<String>,
    /// Source filename if known.
    pub file: Option<String>,
}

/// Structured finding emitted by `check { assert/warn }` or `shape` validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqFinding {
    /// Finding severity.
    pub severity: SqSeverity,
    /// Human-readable message.
    pub message: String,
    /// Optional source location provenance.
    pub loc: Option<SqLoc>,
}

/// Aggregated result of running `check_sq_doc` / `check { ... }`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SqCheckResult {
    /// All emitted findings in evaluation order.
    pub findings: Vec<SqFinding>,
    /// Count of `Error`-severity findings.
    pub error_count: usize,
    /// Count of `Warning`-severity findings.
    pub warning_count: usize,
}

impl SqCheckResult {
    /// Aggregates `findings` and tallies `error_count` and `warning_count`.
    #[must_use]
    pub fn from_findings(findings: Vec<SqFinding>) -> Self {
        let error_count = findings
            .iter()
            .filter(|f| f.severity == SqSeverity::Error)
            .count();
        let warning_count = findings.len() - error_count;
        Self {
            findings,
            error_count,
            warning_count,
        }
    }

    /// Appends a single [`SqFinding`], updating severity counters.
    #[inline]
    pub fn push(&mut self, finding: SqFinding) {
        match finding.severity {
            SqSeverity::Error => self.error_count += 1,
            SqSeverity::Warning => self.warning_count += 1,
        }
        self.findings.push(finding);
    }

    /// Returns `true` when zero `Error`-severity findings were recorded.
    #[inline]
    #[must_use]
    pub const fn is_ok(&self) -> bool {
        self.error_count == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{format, vec};

    #[test]
    fn sq_diag_types_tally_and_format() {
        assert_eq!(format!("{}", SqSeverity::Error), "error");
        assert_eq!(format!("{}", SqSeverity::Warning), "warning");

        let loc = SqLoc {
            offset: 12,
            length: 4,
            line: Some(2),
            column: Some(5),
            format: Some(String::from("json")),
            file: Some(String::from("cfg.json")),
        };
        let mut res = SqCheckResult::from_findings(vec![SqFinding {
            severity: SqSeverity::Warning,
            message: String::from("deprecated key"),
            loc: Some(loc),
        }]);
        assert!(res.is_ok());
        assert_eq!((res.error_count, res.warning_count), (0, 1));

        res.push(SqFinding {
            severity: SqSeverity::Error,
            message: String::from("missing required field"),
            loc: None,
        });
        assert!(!res.is_ok());
        assert_eq!((res.error_count, res.warning_count), (1, 1));
    }
}
