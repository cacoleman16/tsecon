//! CORP reliability diagrams and the score decomposition
//! (Dimitriadis, Gneiting & Jordan 2021; Gneiting & Resin 2023).
//!
//! A forecast `x` of a binary event (a probability) or of a real-valued
//! outcome's mean is *calibrated* when `E[Y | x] = x`. The classical
//! reliability diagram estimates `E[Y | x]` by binning the forecasts, and its
//! verdict moves with the arbitrary bin edges. The CORP approach —
//! **C**onsistent, **O**ptimally binned, **R**eproducible, **P**ool-adjacent-
//! violators — replaces the bins with the isotonic regression of `y` on `x`
//! (the pool-adjacent-violators algorithm), which needs no tuning
//! parameter, is the maximum-likelihood estimate of a non-decreasing
//! calibration curve, and is the optimal binning in a precise sense.
//!
//! The isotonic fit `c` also yields an exact decomposition of the mean score
//! (Brier for probabilities, squared error for means):
//!
//! ```text
//! S(x) = MCB - DSC + UNC,
//! MCB = S(x) - S(c)    >= 0   miscalibration: what recalibration would save
//! DSC = S(r) - S(c)    >= 0   discrimination: what the forecast's ranking buys
//! UNC = S(r)                  uncertainty: the score of the climatology r = ybar
//! ```
//!
//! For binary outcomes, consistency bands and a calibration test follow
//! from resampling under the hypothesis of calibration: draw `y*_t ~
//! Bernoulli(x_t)`, refit, and read off the pointwise quantiles of the
//! refitted curve and the distribution of `MCB*`. The resampling treats the
//! outcomes as conditionally independent given the forecasts, which
//! overlapping multi-step event forecasts are not; read the band and the
//! p-value as one-step diagnostics.

use rayon::prelude::*;
use tsecon_rng::Stream;

use crate::error::ForecastError;
use crate::scoring::quantile_sorted;

/// Upper bound on `n_boot * n`, the size of the consistency resampling.
pub const RELIABILITY_BOOT_BUDGET: u64 = 2_000_000_000;

/// Options for [`reliability_diagram`].
#[derive(Debug, Clone, Copy)]
pub struct ReliabilityOptions {
    /// Number of consistency resamples (binary outcomes only; 0 for none).
    pub n_boot: usize,
    /// Pointwise coverage of the consistency band, inside `(0, 1)`.
    pub level: f64,
    /// Seed of the Philox substreams, one per resample.
    pub seed: u64,
}

/// The CORP report of [`reliability_diagram`].
#[derive(Debug, Clone)]
pub struct ReliabilityResult {
    /// The distinct forecast values, ascending.
    pub x: Vec<f64>,
    /// The isotonic (PAV) recalibrated value at each distinct forecast.
    pub recalibrated: Vec<f64>,
    /// The recalibrated value for every observation, in input order.
    pub fitted: Vec<f64>,
    /// Lower consistency band at each distinct forecast (`NaN` without
    /// resampling).
    pub band_lower: Vec<f64>,
    /// Upper consistency band at each distinct forecast (`NaN` without
    /// resampling).
    pub band_upper: Vec<f64>,
    /// Mean score `S(x)` (Brier score for probabilities, else MSE).
    pub score: f64,
    /// Miscalibration `S(x) - S(c)`.
    pub mcb: f64,
    /// Discrimination `S(r) - S(c)`.
    pub dsc: f64,
    /// Uncertainty `S(r)`.
    pub unc: f64,
    /// Calibration-test p-value `(1 + #{MCB* >= MCB}) / (1 + n_boot)`
    /// (`NaN` without resampling).
    pub mcb_pvalue: f64,
    /// Whether the outcomes are binary and the forecasts probabilities.
    pub binary: bool,
    /// Number of observations.
    pub n: usize,
    /// Number of consistency resamples run.
    pub n_boot: usize,
    /// Band coverage level.
    pub level: f64,
}

fn invalid(name: &'static str, value: String, req: &str) -> ForecastError {
    ForecastError::InvalidScoringParam {
        what: "reliability_diagram",
        name,
        value,
        requirement: req.to_string(),
    }
}

/// Pool-adjacent-violators on blocks with weights: returns the
/// non-decreasing fitted value of every block.
fn pav(sums: &[f64], counts: &[f64]) -> Vec<f64> {
    // Stack of merged blocks: (sum, weight, number of input blocks).
    let mut st_sum: Vec<f64> = Vec::with_capacity(sums.len());
    let mut st_w: Vec<f64> = Vec::with_capacity(sums.len());
    let mut st_len: Vec<usize> = Vec::with_capacity(sums.len());
    for (&s, &w) in sums.iter().zip(counts.iter()) {
        st_sum.push(s);
        st_w.push(w);
        st_len.push(1);
        while st_sum.len() >= 2 {
            let k = st_sum.len();
            if st_sum[k - 2] / st_w[k - 2] > st_sum[k - 1] / st_w[k - 1] {
                let (s1, w1, l1) = (st_sum[k - 1], st_w[k - 1], st_len[k - 1]);
                st_sum.truncate(k - 1);
                st_w.truncate(k - 1);
                st_len.truncate(k - 1);
                st_sum[k - 2] += s1;
                st_w[k - 2] += w1;
                st_len[k - 2] += l1;
            } else {
                break;
            }
        }
    }
    let mut out = Vec::with_capacity(sums.len());
    for ((s, w), l) in st_sum.iter().zip(st_w.iter()).zip(st_len.iter()) {
        let v = s / w;
        out.extend(std::iter::repeat_n(v, *l));
    }
    out
}

/// Mean squared error of `x` against `y` where `x` is given per distinct
/// forecast block (`block_of[t]` maps observation `t` to its block).
fn mean_sq(vals: &[f64], block_of: &[usize], y: &[f64]) -> f64 {
    let mut s = 0.0;
    for (t, &b) in block_of.iter().enumerate() {
        let e = vals[b] - y[t];
        s += e * e;
    }
    s / y.len() as f64
}

/// CORP reliability diagram and score decomposition.
///
/// `forecast` holds probabilities (with 0/1 `outcome`s) or mean forecasts
/// of real-valued outcomes; the decomposition uses the Brier score in the
/// first case and the squared error in the second, which are the same
/// formula. Consistency resampling (`n_boot > 0`) is defined for binary
/// outcomes only.
///
/// # Errors
///
/// [`ForecastError::LengthMismatch`], [`ForecastError::NonFinite`],
/// [`ForecastError::SeriesTooShort`] for fewer than two observations,
/// [`ForecastError::InvalidScoringParam`] for resampling a non-binary
/// problem or a level outside `(0, 1)`, and [`ForecastError::TooLarge`]
/// past [`RELIABILITY_BOOT_BUDGET`].
pub fn reliability_diagram(
    forecast: &[f64],
    outcome: &[f64],
    opts: &ReliabilityOptions,
) -> Result<ReliabilityResult, ForecastError> {
    const WHAT: &str = "reliability_diagram";
    let n = crate::validate::check_pair(outcome, forecast, WHAT)?;
    if n < 2 {
        return Err(ForecastError::SeriesTooShort {
            what: WHAT,
            n,
            needed: 2,
        });
    }
    if !(opts.level > 0.0 && opts.level < 1.0) {
        return Err(invalid(
            "level",
            format!("{}", opts.level),
            "the band's coverage level lies strictly inside (0, 1)",
        ));
    }
    let binary = outcome.iter().all(|&v| v == 0.0 || v == 1.0)
        && forecast.iter().all(|&p| (0.0..=1.0).contains(&p));
    if opts.n_boot > 0 && !binary {
        return Err(invalid(
            "n_boot",
            format!("{}", opts.n_boot),
            "consistency resampling draws y* ~ Bernoulli(forecast), so it needs 0/1 \
             outcomes and probability forecasts in [0, 1]; pass n_boot=0 for mean \
             forecasts of a real-valued outcome",
        ));
    }
    let work = (opts.n_boot as u64).saturating_mul(n as u64);
    if work > RELIABILITY_BOOT_BUDGET {
        return Err(ForecastError::TooLarge {
            what: WHAT,
            name: "n_boot",
            value: opts.n_boot,
            requirement: format!(
                "n_boot * n = {work} resampled outcomes, over the budget of \
                 {RELIABILITY_BOOT_BUDGET}"
            ),
            max: Some((RELIABILITY_BOOT_BUDGET / n as u64) as usize),
        });
    }

    // Sort by forecast and pool exact ties into blocks.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| forecast[a].total_cmp(&forecast[b]).then(a.cmp(&b)));
    let mut x: Vec<f64> = Vec::new();
    let mut members: Vec<Vec<usize>> = Vec::new();
    for &t in &order {
        if x.last() == Some(&forecast[t]) {
            if let Some(last) = members.last_mut() {
                last.push(t);
            }
        } else {
            x.push(forecast[t]);
            members.push(vec![t]);
        }
    }
    let nb = x.len();
    let mut block_of = vec![0usize; n];
    for (b, ms) in members.iter().enumerate() {
        for &t in ms {
            block_of[t] = b;
        }
    }
    let counts: Vec<f64> = members.iter().map(|m| m.len() as f64).collect();
    let block_sums = |yv: &[f64]| -> Vec<f64> {
        members
            .iter()
            .map(|ms| ms.iter().map(|&t| yv[t]).sum())
            .collect()
    };
    let recal = pav(&block_sums(outcome), &counts);

    let ybar = outcome.iter().sum::<f64>() / n as f64;
    let score = mean_sq(&x, &block_of, outcome);
    let s_c = mean_sq(&recal, &block_of, outcome);
    let s_r = outcome.iter().map(|v| (v - ybar) * (v - ybar)).sum::<f64>() / n as f64;
    // The decomposition terms are non-negative in exact arithmetic; clamp
    // the roundoff so a perfectly calibrated forecast reports MCB = 0.
    let mcb = (score - s_c).max(0.0);
    let dsc = (s_r - s_c).max(0.0);

    let (mut band_lower, mut band_upper) = (vec![f64::NAN; nb], vec![f64::NAN; nb]);
    let mut mcb_pvalue = f64::NAN;
    if opts.n_boot > 0 {
        let streams = Stream::substreams(opts.seed, opts.n_boot)
            .map_err(tsecon_bootstrap::BootstrapError::from)?;
        let reps: Vec<(Vec<f64>, f64)> = streams
            .into_par_iter()
            .map(|mut st| {
                let ystar: Vec<f64> = forecast
                    .iter()
                    .map(|&p| if st.uniform_f64() < p { 1.0 } else { 0.0 })
                    .collect();
                let c = pav(&block_sums(&ystar), &counts);
                let s_x = mean_sq(&x, &block_of, &ystar);
                let s_cs = mean_sq(&c, &block_of, &ystar);
                (c, s_x - s_cs)
            })
            .collect();
        let exceed = reps.iter().filter(|(_, m)| *m >= mcb).count();
        mcb_pvalue = (1.0 + exceed as f64) / (1.0 + opts.n_boot as f64);
        let lo_q = 0.5 * (1.0 - opts.level);
        let hi_q = 0.5 * (1.0 + opts.level);
        let mut col = vec![0.0; opts.n_boot];
        for b in 0..nb {
            for (slot, (c, _)) in col.iter_mut().zip(reps.iter()) {
                *slot = c[b];
            }
            col.sort_by(f64::total_cmp);
            band_lower[b] = quantile_sorted(&col, lo_q);
            band_upper[b] = quantile_sorted(&col, hi_q);
        }
    }

    Ok(ReliabilityResult {
        fitted: block_of.iter().map(|&b| recal[b]).collect(),
        x,
        recalibrated: recal,
        band_lower,
        band_upper,
        score,
        mcb,
        dsc,
        unc: s_r,
        mcb_pvalue,
        binary,
        n,
        n_boot: opts.n_boot,
        level: opts.level,
    })
}
