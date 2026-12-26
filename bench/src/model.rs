//! Serializable benchmark report schema shared across `lib`, `cli`, `ab`, and `report`.

use serde::{Deserialize, Serialize};

/// Top-level JSON artifact emitted by `stury-bench lib` and `stury-bench cli`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunReport {
    /// Schema version for forward-compatible tooling.
    pub schema_version: u32,
    /// Benchmark kind (`"lib"` or `"cli"`).
    pub kind: String,
    /// UTC timestamp (RFC 3339-like seconds since epoch or ISO string).
    pub timestamp: String,
    /// Host metadata captured during the run.
    pub host: HostInfo,
    /// Individual measured cases (each may hold stury + one or more peers).
    pub cases: Vec<CaseRecord>,
}

/// Host hardware, OS, and ISA metadata recorded with every run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostInfo {
    pub os: String,
    pub arch: String,
    pub isa_tier: String,
    pub logical_cpus: usize,
    pub stury_version: String,
    pub hw_counters_available: bool,
}

/// One benchmark case (e.g., `json/validate/twitter`) containing measurements for `stury` and peers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaseRecord {
    /// Logical suite name (e.g. `json`, `tabular`, `markup`, `binary`, `regex_schema`, `storage`, `edit_diff`).
    pub suite: String,
    /// Unique case identifier within the suite.
    pub case_id: String,
    /// Human-readable description of the workload.
    pub description: String,
    /// Logical input size in bytes (used for throughput MB/s).
    pub input_bytes: u64,
    /// Parity verification status (`"ok"`, `"skipped"`, or `"mismatch: ..."`).
    pub parity: String,
    /// Optional extra metric (e.g. compressed file size in bytes for `.sty` vs Parquet).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_note: Option<String>,
    /// Measurements per implementation (`"stury"`, `"stury-1t"`, `"jq"`, `"serde_json"`, etc.).
    pub entries: Vec<ToolMeasurement>,
}

/// Timing, throughput, memory, hardware counter, and parity statistics for one tool on one case.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolMeasurement {
    /// Tool or library identifier (`"stury"`, `"serde_json"`, `"sonic-rs"`, `"jq"`, `"duckdb"`, ...).
    pub tool: String,
    /// Version string if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Number of timed samples/rounds.
    pub rounds: usize,
    /// Iterations per sample (for in-process lib probes; 1 for CLI runs).
    pub iters_per_round: usize,
    /// Median wall time per iteration in nanoseconds.
    pub median_ns: f64,
    /// Minimum wall time per iteration in nanoseconds.
    pub min_ns: f64,
    /// 95th percentile wall time per iteration in nanoseconds.
    pub p95_ns: f64,
    /// Control-loop normalized per-round wall times (ns/iter) used for statistical A/B verdicts.
    pub round_ns: Vec<f64>,
    /// Throughput in MiB/s (`input_bytes / (1024*1024) / (median_ns * 1e-9)`).
    pub throughput_mib_s: f64,
    /// Throughput in MB/s (`input_bytes / 1e6 / (median_ns * 1e-9)`).
    pub throughput_mb_s: f64,
    /// Peak resident set size delta or process peak RSS in bytes (when measurable).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_rss_bytes: Option<u64>,
    /// Retired instructions per iteration (native hardware counter, when available).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub insns_per_iter: Option<f64>,
    /// Relative spread of per-round instruction counts (max-min)/median.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub insns_spread: Option<f64>,
    /// CPU cycles per iteration (native hardware counter, when available).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cycles_per_iter: Option<f64>,
    /// Deterministic parity checksum / canonical answer digest.
    pub parity_digest: String,
    /// Optional secondary size metric (e.g. encoded output bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_bytes: Option<u64>,
}

/// Statistical A/B comparison verdict for one `(suite, case_id, tool)` entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbVerdict {
    pub suite: String,
    pub case_id: String,
    pub tool: String,
    /// `"faster"`, `"slower"`, `"noise"`, `"layout"`, or `"parity_mismatch"`.
    pub word: String,
    /// Relative speedup: `(base_ns / cand_ns) - 1.0` (positive = faster, negative = slower).
    pub speedup: f64,
    /// Relative instruction delta: `(cand_insns / base_ns) - 1.0` when native counters exist.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub insns_delta: Option<f64>,
    /// Secondary flag: `"insn+"`, `"insn-"`, or `""`.
    pub flag: String,
    pub base_median_ns: f64,
    pub cand_median_ns: f64,
    pub parity_ok: bool,
}
