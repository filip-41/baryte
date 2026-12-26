//! Per-operator execution profiling and `EXPLAIN ANALYZE` formatting.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

/// Execution metrics captured for a single physical operator in a pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperatorProfile {
    /// Human-readable operator name (e.g. `"Scan"`, `"Filter"`, `"HashAggregate"`).
    pub name: &'static str,
    /// Total input rows processed by this operator.
    pub rows_in: u64,
    /// Total output rows emitted by this operator.
    pub rows_out: u64,
    /// Total batches processed by this operator.
    pub batches: u64,
    /// Cumulative execution time in nanoseconds measured via [`crate::host::Clock`].
    pub time_ns: u64,
    /// Peak memory reservation in bytes observed during this operator.
    pub peak_mem_bytes: usize,
    /// Total bytes written to external spill storage during this operator.
    pub spilled_bytes: u64,
}

impl OperatorProfile {
    /// Creates a zero-initialized profile entry for `name`.
    #[inline]
    #[must_use]
    pub const fn new(name: &'static str) -> Self {
        Self {
            name,
            rows_in: 0,
            rows_out: 0,
            batches: 0,
            time_ns: 0,
            peak_mem_bytes: 0,
            spilled_bytes: 0,
        }
    }
}

/// Aggregated execution profile for a completed [`super::PipelineGraph`] run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QueryProfile {
    /// Ordered per-operator execution profiles from source to sink.
    pub ops: Vec<OperatorProfile>,
    /// End-to-end wall-clock duration in nanoseconds measured via [`crate::host::Clock`].
    pub total_ns: u64,
}

fn format_duration_ns(out: &mut String, ns: u64) {
    if ns >= 1_000_000 {
        let ms_whole = ns / 1_000_000;
        let ms_frac = (ns % 1_000_000) / 10_000;
        let _ = write!(out, "{ms_whole}.{ms_frac:02}ms");
    } else if ns >= 1_000 {
        let us_whole = ns / 1_000;
        let us_frac = (ns % 1_000) / 10;
        let _ = write!(out, "{us_whole}.{us_frac:02}us");
    } else {
        let _ = write!(out, "{ns}ns");
    }
}

fn format_bytes(out: &mut String, bytes: u64) {
    if bytes >= (1 << 20) {
        let mib_x10 = (bytes * 10) / (1 << 20);
        let _ = write!(out, "{}.{}MiB", mib_x10 / 10, mib_x10 % 10);
    } else if bytes >= 1024 {
        let kib_x10 = (bytes * 10) / 1024;
        let _ = write!(out, "{}.{}KiB", kib_x10 / 10, kib_x10 % 10);
    } else {
        let _ = write!(out, "{bytes}B");
    }
}

impl QueryProfile {
    /// Renders a human-readable `EXPLAIN ANALYZE` operator table.
    #[must_use]
    pub fn format_explain_analyze(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "{:<18} {:>10} {:>10} {:>8} {:>12} {:>10} {:>10}",
            "Operator", "RowsIn", "RowsOut", "Batches", "CPU Time", "PeakMem", "Spilled"
        );
        let _ = writeln!(out, "{}", "-".repeat(84));
        let mut cpu_total_ns = 0u64;
        for op in &self.ops {
            cpu_total_ns = cpu_total_ns.saturating_add(op.time_ns);
            let mut time_s = String::new();
            format_duration_ns(&mut time_s, op.time_ns);
            let mut mem_s = String::new();
            format_bytes(&mut mem_s, op.peak_mem_bytes as u64);
            let mut spill_s = String::new();
            format_bytes(&mut spill_s, op.spilled_bytes);
            let _ = writeln!(
                out,
                "{:<18} {:>10} {:>10} {:>8} {:>12} {:>10} {:>10}",
                op.name, op.rows_in, op.rows_out, op.batches, time_s, mem_s, spill_s
            );
        }
        let (mut total_s, mut cpu_s) = (String::new(), String::new());
        format_duration_ns(&mut total_s, self.total_ns);
        format_duration_ns(&mut cpu_s, cpu_total_ns);
        let _ = writeln!(
            out,
            "Total: {total_s} (wall; summed operator CPU time: {cpu_s})"
        );
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn explain_analyze_renders_all_columns() {
        let profile = QueryProfile {
            ops: vec![
                OperatorProfile {
                    name: "Scan",
                    rows_in: 0,
                    rows_out: 10_000,
                    batches: 5,
                    time_ns: 1_250_000,
                    peak_mem_bytes: 65_536,
                    spilled_bytes: 0,
                },
                OperatorProfile {
                    name: "HashAggregate",
                    rows_in: 10_000,
                    rows_out: 42,
                    batches: 5,
                    time_ns: 450_000,
                    peak_mem_bytes: 2 * 1024 * 1024,
                    spilled_bytes: 4096,
                },
            ],
            total_ns: 1_700_000,
        };
        let text = profile.format_explain_analyze();
        assert!(text.contains("Operator"));
        assert!(text.contains("Scan"));
        assert!(text.contains("HashAggregate"));
        assert!(text.contains("1.25ms"));
        assert!(text.contains("450.00us"));
        assert!(text.contains("2.0MiB"));
        assert!(text.contains("4.0KiB"));
        assert!(text.contains("Total: 1.70ms"));
    }
}
