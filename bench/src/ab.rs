//! Statistical A/B regression verdicts (`faster`, `slower`, `noise`, `layout`, `insn+`).
//!
//! Verdict rules:
//! - `parity_mismatch`: parity digests disagree between baseline and candidate (exit code 2).
//! - `faster` / `slower`: median wall speedup clears ±3% over at least 3 rounds with every
//!   paired round moving in the same direction (exit code 3 if any case is `slower` or `insn+`).
//! - `layout`: wall moved past ±3% consistently, but native retired instructions stayed within
//!   `max(0.2%, insns_spread)` — indicates code layout/alignment sensitivity, not work done.
//! - `noise`: wall stayed inside ±3%; if native instructions rose past `max(0.5%, 2*insns_spread)`,
//!   attaches the `insn+` flag (or `insn-` if dropped).

use std::collections::BTreeMap;

use crate::model::{AbVerdict, RunReport, ToolMeasurement};

pub const WALL_THRESHOLD: f64 = 0.03;
pub const INSN_FLAG: f64 = 0.005;
pub const INSN_EQUAL: f64 = 0.002;
pub const MIN_ROUNDS: usize = 3;

/// Judge a single baseline vs candidate measurement pair.
pub fn judge_pair(
    suite: &str,
    case_id: &str,
    base: &ToolMeasurement,
    cand: &ToolMeasurement,
) -> AbVerdict {
    let parity_ok = base.parity_digest == cand.parity_digest;
    // Independent runs are unpaired: compute the Hodges-Lehmann median over all pairwise ratios
    // `b / c` and require non-overlapping sample ranges for a decisive `faster` / `slower` call.
    let min_samples = base.round_ns.len().min(cand.round_ns.len());
    let mut ratios = Vec::with_capacity(base.round_ns.len() * cand.round_ns.len());
    for &b in &base.round_ns {
        for &c in &cand.round_ns {
            if c > 0.0 {
                ratios.push(b / c);
            }
        }
    }

    let speedup = if !ratios.is_empty() {
        median(&ratios) - 1.0
    } else if cand.median_ns > 0.0 {
        (base.median_ns / cand.median_ns) - 1.0
    } else {
        0.0
    };

    let insns_delta = match (base.insns_per_iter, cand.insns_per_iter) {
        (Some(a), Some(b)) if a > 0.0 => Some((b / a) - 1.0),
        _ => None,
    };
    let insns_spread = base
        .insns_spread
        .unwrap_or(0.0)
        .max(cand.insns_spread.unwrap_or(0.0));

    if !parity_ok {
        return AbVerdict {
            suite: suite.to_owned(),
            case_id: case_id.to_owned(),
            tool: cand.tool.clone(),
            word: "parity_mismatch".to_owned(),
            speedup,
            insns_delta,
            flag: String::new(),
            base_median_ns: base.median_ns,
            cand_median_ns: cand.median_ns,
            parity_ok: false,
        };
    }

    let mut word = "noise";
    if min_samples >= MIN_ROUNDS && !ratios.is_empty() {
        if speedup < -WALL_THRESHOLD && ratios.iter().all(|&r| r < 1.0) {
            word = "slower";
        } else if speedup > WALL_THRESHOLD && ratios.iter().all(|&r| r > 1.0) {
            word = "faster";
        }
    }

    if word != "noise"
        && let Some(id) = insns_delta
        && id.abs() <= INSN_EQUAL.max(insns_spread)
    {
        word = "layout";
    }

    let mut flag = String::new();
    if word == "noise"
        && let Some(id) = insns_delta
    {
        let bar = INSN_FLAG.max(2.0 * insns_spread);
        if id > bar {
            flag = "insn+".to_owned();
        } else if id < -bar {
            flag = "insn-".to_owned();
        }
    }

    AbVerdict {
        suite: suite.to_owned(),
        case_id: case_id.to_owned(),
        tool: cand.tool.clone(),
        word: word.to_owned(),
        speedup,
        insns_delta,
        flag,
        base_median_ns: base.median_ns,
        cand_median_ns: cand.median_ns,
        parity_ok: true,
    }
}

/// Compare two `RunReport` JSON reports and return verdicts for every matching case & tool.
pub fn compare_reports(base: &RunReport, cand: &RunReport) -> Vec<AbVerdict> {
    let mut base_map: BTreeMap<(String, String, String), &ToolMeasurement> = BTreeMap::new();
    for c in &base.cases {
        for e in &c.entries {
            base_map.insert((c.suite.clone(), c.case_id.clone(), e.tool.clone()), e);
        }
    }

    let mut out = Vec::new();
    for c in &cand.cases {
        for e in &c.entries {
            let key = (c.suite.clone(), c.case_id.clone(), e.tool.clone());
            if let Some(b) = base_map.get(&key) {
                out.push(judge_pair(&c.suite, &c.case_id, b, e));
            }
        }
    }
    out
}

/// Render a Markdown summary table for A/B verdicts and return exit code (0=ok, 2=parity, 3=slower/insn+).
pub fn format_ab_markdown(verdicts: &[AbVerdict]) -> (String, i32) {
    let mut md = String::new();
    md.push_str("| Suite | Case | Tool | Base | Cand | Speedup | Insns | Verdict |\n");
    md.push_str("| --- | --- | --- | ---: | ---: | ---: | ---: | --- |\n");

    let mut exit_code = 0;
    for v in verdicts {
        if !v.parity_ok || v.word == "parity_mismatch" {
            exit_code = 2;
        } else if (v.word == "slower" || v.flag == "insn+") && exit_code == 0 {
            exit_code = 3;
        }
        let insn_str = match v.insns_delta {
            Some(d) => format!("{:+.2}%", d * 100.0),
            None => "n/a".to_owned(),
        };
        let verdict_str = if v.flag.is_empty() {
            v.word.clone()
        } else {
            format!("{} ({})", v.word, v.flag)
        };
        md.push_str(&format!(
            "| {} | `{}` | {} | {} | {} | {:+.2}% | {} | **{}** |\n",
            v.suite,
            v.case_id,
            v.tool,
            fmt_ns(v.base_median_ns),
            fmt_ns(v.cand_median_ns),
            v.speedup * 100.0,
            insn_str,
            verdict_str,
        ));
    }
    (md, exit_code)
}

fn median(vals: &[f64]) -> f64 {
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

fn fmt_ns(ns: f64) -> String {
    if ns >= 1_000_000_000.0 {
        format!("{:.3} s", ns / 1e9)
    } else if ns >= 1_000_000.0 {
        format!("{:.2} ms", ns / 1e6)
    } else if ns >= 1_000.0 {
        format!("{:.1} us", ns / 1e3)
    } else {
        format!("{:.0} ns", ns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk(tool: &str, rounds: &[f64], insns: Option<f64>, digest: &str) -> ToolMeasurement {
        let med = median(rounds);
        ToolMeasurement {
            tool: tool.to_owned(),
            version: None,
            rounds: rounds.len(),
            iters_per_round: 1,
            median_ns: med,
            min_ns: rounds.iter().copied().fold(f64::INFINITY, f64::min),
            p95_ns: rounds.iter().copied().fold(0.0, f64::max),
            round_ns: rounds.to_vec(),
            throughput_mib_s: 0.0,
            throughput_mb_s: 0.0,
            peak_rss_bytes: None,
            insns_per_iter: insns,
            insns_spread: Some(0.0005),
            cycles_per_iter: None,
            parity_digest: digest.to_owned(),
            output_bytes: None,
        }
    }

    #[test]
    fn verdict_faster_slower_layout_insn_and_parity() {
        let base = mk("stury", &[100.0, 100.0, 100.0, 100.0], Some(1000.0), "ok");
        let faster = mk("stury", &[80.0, 81.0, 79.0, 80.0], Some(800.0), "ok");
        assert_eq!(judge_pair("json", "a", &base, &faster).word, "faster");

        let slower = mk("stury", &[120.0, 121.0, 119.0, 120.0], Some(1200.0), "ok");
        assert_eq!(judge_pair("json", "a", &base, &slower).word, "slower");

        let layout = mk("stury", &[110.0, 110.0, 110.0, 110.0], Some(1001.0), "ok");
        assert_eq!(judge_pair("json", "a", &base, &layout).word, "layout");

        let insn_up = mk("stury", &[101.0, 100.0, 101.0, 100.0], Some(1020.0), "ok");
        let v = judge_pair("json", "a", &base, &insn_up);
        assert_eq!(v.word, "noise");
        assert_eq!(v.flag, "insn+");

        let bad_parity = mk("stury", &[90.0, 90.0, 90.0], Some(900.0), "diff");
        assert_eq!(
            judge_pair("json", "a", &base, &bad_parity).word,
            "parity_mismatch"
        );
    }
}
