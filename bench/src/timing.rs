//! Calibration, warm-up, statistical sampling, and throughput/counter aggregation.

use std::hint::black_box;
use std::time::Instant;

use crate::counters::{read_hw_counters, read_peak_rss_bytes};
use crate::model::ToolMeasurement;

/// Timing configuration for in-process library benchmarks.
#[derive(Debug, Clone, Copy)]
pub struct BenchConfig {
    /// Number of warmup invocations before calibration.
    pub warmups: usize,
    /// Number of timed rounds per case.
    pub rounds: usize,
    /// Target minimum duration per round in milliseconds.
    pub min_round_ms: u64,
    /// Maximum iterations per round (guards against tiny no-op loops).
    pub max_iters: usize,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            warmups: 2,
            rounds: 7,
            min_round_ms: 25,
            max_iters: 200_000,
        }
    }
}

impl BenchConfig {
    /// Fast smoke configuration for quick local verification and CI checks.
    pub fn quick() -> Self {
        Self {
            warmups: 1,
            rounds: 5,
            min_round_ms: 10,
            max_iters: 50_000,
        }
    }
}

/// Output of one benchmarked closure: deterministic parity digest plus optional output size.
#[derive(Debug, Clone)]
pub struct ProbeOutcome {
    pub parity_digest: String,
    pub output_bytes: Option<u64>,
}

impl ProbeOutcome {
    pub fn count(n: u64) -> Self {
        Self {
            parity_digest: format!("count={n}"),
            output_bytes: None,
        }
    }

    pub fn checksum(c: u64) -> Self {
        Self {
            parity_digest: format!("chk={c:016x}"),
            output_bytes: None,
        }
    }

    pub fn with_bytes(mut self, bytes: u64) -> Self {
        self.output_bytes = Some(bytes);
        self
    }
}

/// Run an in-process library benchmark closure with calibration, hardware counters, and RSS.
pub fn measure_lib<F>(
    tool: &str,
    version: Option<&str>,
    input_bytes: u64,
    cfg: BenchConfig,
    mut f: F,
) -> ToolMeasurement
where
    F: FnMut() -> ProbeOutcome,
{
    for _ in 0..cfg.warmups {
        let _ = black_box(f());
    }

    // Calibrate iteration count to hit `min_round_ms`.
    let t_cal = Instant::now();
    let mut last_outcome = black_box(f());
    let single_ns = t_cal.elapsed().as_nanos().max(1) as f64;
    let target_ns = (cfg.min_round_ms as f64) * 1_000_000.0;
    let iters = ((target_ns / single_ns).ceil() as usize).clamp(1, cfg.max_iters);

    let mut round_ns = Vec::with_capacity(cfg.rounds);
    let mut insns_samples = Vec::with_capacity(cfg.rounds);
    let mut cycles_samples = Vec::with_capacity(cfg.rounds);

    for _ in 0..cfg.rounds {
        let c0 = read_hw_counters();
        let t0 = Instant::now();
        for _ in 0..iters {
            last_outcome = black_box(f());
        }
        let dt_ns = t0.elapsed().as_nanos().max(1) as f64;
        let c1 = read_hw_counters();

        round_ns.push(dt_ns / (iters as f64));
        if let (Some(a), Some(b)) = (c0, c1) {
            if b.instructions >= a.instructions {
                insns_samples.push((b.instructions - a.instructions) as f64 / (iters as f64));
            }
            if b.cycles >= a.cycles {
                cycles_samples.push((b.cycles - a.cycles) as f64 / (iters as f64));
            }
        }
    }

    let (median_ns, min_ns, p95_ns) = summarize_ns(&round_ns);
    let (insns_per_iter, insns_spread) = summarize_counter(&insns_samples);
    let (cycles_per_iter, _) = summarize_counter(&cycles_samples);

    let sec = median_ns * 1e-9;
    let throughput_mib_s = if sec > 0.0 && input_bytes > 0 {
        (input_bytes as f64) / (1024.0 * 1024.0) / sec
    } else {
        0.0
    };
    let throughput_mb_s = if sec > 0.0 && input_bytes > 0 {
        (input_bytes as f64) / 1_000_000.0 / sec
    } else {
        0.0
    };

    ToolMeasurement {
        tool: tool.to_owned(),
        version: version.map(str::to_owned),
        rounds: cfg.rounds,
        iters_per_round: iters,
        median_ns,
        min_ns,
        p95_ns,
        round_ns,
        throughput_mib_s,
        throughput_mb_s,
        peak_rss_bytes: read_peak_rss_bytes(),
        insns_per_iter,
        insns_spread,
        cycles_per_iter,
        parity_digest: last_outcome.parity_digest,
        output_bytes: last_outcome.output_bytes,
    }
}

/// Compute `(median, min, p95)` from a non-empty slice of nanosecond durations.
pub fn summarize_ns(samples: &[f64]) -> (f64, f64, f64) {
    assert!(!samples.is_empty());
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let median = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    };
    let min = sorted[0];
    let p95_idx = (((n as f64) * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(n - 1);
    let p95 = sorted[p95_idx];
    (median, min, p95)
}

fn summarize_counter(samples: &[f64]) -> (Option<f64>, Option<f64>) {
    if samples.is_empty() {
        return (None, None);
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let med = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    };
    let spread = if med > 0.0 {
        (sorted[n - 1] - sorted[0]) / med
    } else {
        0.0
    };
    (Some(med), Some(spread))
}

/// Check output parity across all entries in a case record.
pub fn check_case_parity(entries: &[crate::model::ToolMeasurement]) -> String {
    if entries.len() <= 1 {
        return "ok".to_owned();
    }
    let expected = &entries[0].parity_digest;
    for e in &entries[1..] {
        if &e.parity_digest != expected {
            return format!(
                "mismatch: {}={} vs {}={}",
                entries[0].tool, expected, e.tool, e.parity_digest
            );
        }
    }
    "ok".to_owned()
}
