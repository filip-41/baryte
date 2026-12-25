//! Shared `no_std + alloc` statistical and time-series kernels serving `sq`, SQL, and `jq`.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

/// Sorts a copy of finite numeric values ascending using total IEEE-754 order.
#[must_use]
pub fn sorted_f64(vals: &[f64]) -> Vec<f64> {
    let mut v: Vec<f64> = vals.iter().copied().filter(|x| !x.is_nan()).collect();
    v.sort_by(f64::total_cmp);
    v
}

/// Computes linear-interpolated quantile `p` in `[0.0, 1.0]` over `vals`, returning `None` if empty
/// or `p` is outside `[0.0, 1.0]`.
#[must_use]
pub fn percentile(vals: &[f64], p: f64) -> Option<f64> {
    if vals.is_empty() || !(0.0..=1.0).contains(&p) || p.is_nan() {
        return None;
    }
    let s = sorted_f64(vals);
    if s.is_empty() {
        return None;
    }
    if s.len() == 1 {
        return Some(s[0]);
    }
    let idx = p * (s.len() - 1) as f64;
    let lo = libm::floor(idx) as usize;
    let hi = libm::ceil(idx) as usize;
    let frac = idx - lo as f64;
    Some(s[lo] + (s[hi] - s[lo]) * frac)
}

/// Computes the median (`percentile(vals, 0.5)`).
#[inline]
#[must_use]
pub fn median(vals: &[f64]) -> Option<f64> {
    percentile(vals, 0.5)
}

/// Computes arithmetic mean using compensated summation.
#[must_use]
pub fn mean(vals: &[f64]) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    let (mut sum, mut c) = (0.0, 0.0);
    for &x in vals {
        let y = x - c;
        let t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    Some(sum / vals.len() as f64)
}

/// Computes population (`sample = false`) or Bessel-corrected sample (`sample = true`) variance
/// via Welford's one-pass algorithm.
#[must_use]
pub fn variance(vals: &[f64], sample: bool) -> Option<f64> {
    let n = vals.len();
    if n == 0 || (sample && n < 2) {
        return None;
    }
    let (mut m, mut m2) = (0.0, 0.0);
    for (i, &x) in vals.iter().enumerate() {
        let k = (i + 1) as f64;
        let d = x - m;
        m += d / k;
        m2 += d * (x - m);
    }
    let denom = if sample { (n - 1) as f64 } else { n as f64 };
    Some(m2 / denom)
}

/// Computes population (`sample = false`) or sample (`sample = true`) standard deviation.
#[inline]
#[must_use]
pub fn stddev(vals: &[f64], sample: bool) -> Option<f64> {
    variance(vals, sample).map(libm::sqrt)
}

/// Computes interquartile range (`Q3 - Q1`).
#[must_use]
pub fn iqr(vals: &[f64]) -> Option<f64> {
    Some(percentile(vals, 0.75)? - percentile(vals, 0.25)?)
}

/// Computes median absolute deviation (`median(|x - median(x)|)`).
#[must_use]
pub fn mad(vals: &[f64]) -> Option<f64> {
    let med = median(vals)?;
    let devs: Vec<f64> = vals.iter().map(|&x| libm::fabs(x - med)).collect();
    median(&devs)
}

/// Computes population covariance between equal-length slices `xs` and `ys`.
#[must_use]
pub fn covariance(xs: &[f64], ys: &[f64]) -> Option<f64> {
    if xs.is_empty() || xs.len() != ys.len() {
        return None;
    }
    let (mx, my) = (mean(xs)?, mean(ys)?);
    let s: f64 = xs.iter().zip(ys).map(|(&x, &y)| (x - mx) * (y - my)).sum();
    Some(s / xs.len() as f64)
}

/// Computes Pearson correlation coefficient between equal-length slices `xs` and `ys`.
#[must_use]
pub fn correlation(xs: &[f64], ys: &[f64]) -> Option<f64> {
    if xs.is_empty() || xs.len() != ys.len() {
        return None;
    }
    let (mx, my) = (mean(xs)?, mean(ys)?);
    let (mut num, mut dx2, mut dy2) = (0.0, 0.0, 0.0);
    for (&x, &y) in xs.iter().zip(ys) {
        let (dx, dy) = (x - mx, y - my);
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    let denom = libm::sqrt(dx2 * dy2);
    if denom == 0.0 {
        None
    } else {
        Some(num / denom)
    }
}

/// Ordinary least-squares linear regression result (`y = slope * x + intercept`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinRegResult {
    /// Regression slope.
    pub slope: f64,
    /// Regression y-intercept.
    pub intercept: f64,
    /// Coefficient of determination (`R^2`).
    pub r2: f64,
}

/// Computes ordinary least-squares linear regression over equal-length `xs` and `ys`.
#[must_use]
pub fn linreg(xs: &[f64], ys: &[f64]) -> Option<LinRegResult> {
    if xs.len() < 2 || xs.len() != ys.len() {
        return None;
    }
    let (mx, my) = (mean(xs)?, mean(ys)?);
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (&x, &y) in xs.iter().zip(ys) {
        let (dx, dy) = (x - mx, y - my);
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }
    if sxx == 0.0 {
        return None;
    }
    let slope = sxy / sxx;
    let intercept = my - slope * mx;
    let r2 = if syy == 0.0 {
        1.0
    } else {
        (sxy * sxy) / (sxx * syy)
    };
    Some(LinRegResult {
        slope,
        intercept,
        r2,
    })
}

/// Computes z-score standardized series `(x - mean) / stddev` (`None` elements if `stddev == 0`).
#[must_use]
pub fn zscore(vals: &[f64]) -> Vec<Option<f64>> {
    let (Some(m), Some(sd)) = (mean(vals), stddev(vals, false)) else {
        return Vec::new();
    };
    if sd == 0.0 {
        vec![Some(0.0); vals.len()]
    } else {
        vals.iter().map(|&x| Some((x - m) / sd)).collect()
    }
}

/// Scales values to `[0.0, 1.0]` using `(x - min) / (max - min)`.
#[must_use]
pub fn minmax_scale(vals: &[f64]) -> Vec<f64> {
    if vals.is_empty() {
        return Vec::new();
    }
    let (mut lo, mut hi) = (vals[0], vals[0]);
    for &x in &vals[1..] {
        if x.total_cmp(&lo) == Ordering::Less {
            lo = x;
        }
        if x.total_cmp(&hi) == Ordering::Greater {
            hi = x;
        }
    }
    let span = hi - lo;
    if span == 0.0 {
        vec![0.0; vals.len()]
    } else {
        vals.iter().map(|&x| (x - lo) / span).collect()
    }
}

/// Computes proportional fractions `x / sum(vals)` (`None` elements when sum is zero).
#[must_use]
pub fn fractions(vals: &[f64]) -> Vec<Option<f64>> {
    let total: f64 = vals.iter().sum();
    if total == 0.0 {
        vec![None; vals.len()]
    } else {
        vals.iter().map(|&x| Some(x / total)).collect()
    }
}

/// Fixed-width histogram bin `(low, high, count)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HistBin {
    /// Lower bin edge (inclusive).
    pub low: f64,
    /// Upper bin edge (exclusive except last bin).
    pub high: f64,
    /// Number of observations in this bin.
    pub count: u64,
}

/// Computes a fixed-bin histogram over `vals` with `bins >= 1`.
#[must_use]
pub fn histogram(vals: &[f64], bins: usize) -> Vec<HistBin> {
    if vals.is_empty() || bins == 0 {
        return Vec::new();
    }
    let (mut lo, mut hi) = (vals[0], vals[0]);
    for &x in &vals[1..] {
        if x < lo {
            lo = x;
        }
        if x > hi {
            hi = x;
        }
    }
    let width = if hi == lo {
        1.0
    } else {
        (hi - lo) / bins as f64
    };
    let mut counts = vec![0u64; bins];
    for &x in vals {
        let idx = if hi == lo {
            0
        } else {
            (libm::floor((x - lo) / width) as isize).clamp(0, (bins - 1) as isize) as usize
        };
        counts[idx] += 1;
    }
    (0..bins)
        .map(|i| HistBin {
            low: lo + width * i as f64,
            high: if i + 1 == bins && hi != lo {
                hi
            } else {
                lo + width * (i + 1) as f64
            },
            count: counts[i],
        })
        .collect()
}

/// Computes the final exponentially weighted moving average scalar with smoothing factor `alpha`.
#[must_use]
pub fn ewma(vals: &[f64], alpha: f64) -> Option<f64> {
    if vals.is_empty() || !(0.0..=1.0).contains(&alpha) || alpha.is_nan() {
        return None;
    }
    let mut acc = vals[0];
    for &x in &vals[1..] {
        acc = alpha * x + (1.0 - alpha) * acc;
    }
    Some(acc)
}

/// Descriptive statistics summary over a numeric series.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SummaryStats {
    /// Number of numeric observations.
    pub count: u64,
    /// Sum of observations.
    pub sum: f64,
    /// Minimum observation.
    pub min: f64,
    /// Maximum observation.
    pub max: f64,
    /// Arithmetic mean.
    pub mean: f64,
    /// Median (`p50`).
    pub median: f64,
    /// Population standard deviation.
    pub stddev: f64,
    /// First quartile (`p25`).
    pub q1: f64,
    /// Third quartile (`p75`).
    pub q3: f64,
}

/// Computes descriptive summary statistics over `vals`, returning `None` if empty.
#[must_use]
pub fn summary(vals: &[f64]) -> Option<SummaryStats> {
    let s = sorted_f64(vals);
    if s.is_empty() {
        return None;
    }
    let sum: f64 = s.iter().sum();
    Some(SummaryStats {
        count: s.len() as u64,
        sum,
        min: s[0],
        max: *s.last().unwrap(),
        mean: mean(&s)?,
        median: percentile(&s, 0.5)?,
        stddev: stddev(&s, false)?,
        q1: percentile(&s, 0.25)?,
        q3: percentile(&s, 0.75)?,
    })
}

/// Cumulative running sum of `vals`.
#[must_use]
pub fn cumsum(vals: &[f64]) -> Vec<f64> {
    let mut acc = 0.0;
    vals.iter()
        .map(|&x| {
            acc += x;
            acc
        })
        .collect()
}

/// Cumulative running minimum of `vals`.
#[must_use]
pub fn cummin(vals: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(vals.len());
    for (i, &x) in vals.iter().enumerate() {
        let cur = if i == 0 || x < out[i - 1] {
            x
        } else {
            out[i - 1]
        };
        out.push(cur);
    }
    out
}

/// Cumulative running maximum of `vals`.
#[must_use]
pub fn cummax(vals: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(vals.len());
    for (i, &x) in vals.iter().enumerate() {
        let cur = if i == 0 || x > out[i - 1] {
            x
        } else {
            out[i - 1]
        };
        out.push(cur);
    }
    out
}

/// First differences `vals[i] - vals[i - 1]`.
#[must_use]
pub fn deltas(vals: &[f64]) -> Vec<f64> {
    vals.windows(2).map(|w| w[1] - w[0]).collect()
}

/// Simple sliding moving average over window size `window >= 1`.
#[must_use]
pub fn moving_avg(vals: &[f64], window: usize) -> Vec<f64> {
    if window == 0 || vals.len() < window {
        return Vec::new();
    }
    let mut sum: f64 = vals[..window].iter().sum();
    let mut out = Vec::with_capacity(vals.len() - window + 1);
    out.push(sum / window as f64);
    for i in window..vals.len() {
        sum += vals[i] - vals[i - window];
        out.push(sum / window as f64);
    }
    out
}

/// Step-to-step relative change `(x[i] - x[i - 1]) / x[i - 1]` (`None` when `x[i - 1] == 0.0`).
#[must_use]
pub fn pct_change(vals: &[f64]) -> Vec<Option<f64>> {
    vals.windows(2)
        .map(|w| (w[0] != 0.0).then_some((w[1] - w[0]) / w[0]))
        .collect()
}
