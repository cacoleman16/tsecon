//! Proper scoring rules for univariate probabilistic forecasts: the CRPS,
//! the logarithmic score, the quantile (pinball) score and the interval
//! score.
//!
//! Every score here is **negatively oriented** (lower is better) and
//! **strictly proper** for its target: the forecaster minimises the expected
//! score only by issuing the distribution (or quantile, or central interval)
//! it actually believes (Gneiting & Raftery 2007). That is what makes the
//! scores safe to rank models on, and what an accuracy measure on a point
//! forecast cannot offer for a density.
//!
//! * **CRPS** — `CRPS(F, y) = E|X - y| - 0.5 E|X - X'|` for `X, X' ~ F`
//!   independent, which reduces to the absolute error for a point forecast.
//!   Closed forms for the normal, Student-t, logistic, Laplace and lognormal
//!   families follow Jordan, Krüger & Lerch (2019), and the normal mixture
//!   (the predictive of a Bayesian model whose draws carry a conditional
//!   mean and standard deviation) follows Grimit et al. (2006). For a finite
//!   ensemble `x_1..x_m` (posterior or bootstrap draws) three estimators are
//!   offered, all computed from the sorted ensemble in `O(m log m)`: `"nrg"`
//!   is the exact CRPS of the ensemble's empirical distribution; `"fair"`
//!   (Ferro 2014) replaces `1/m^2` by `1/(m(m-1))` in the spread term, which
//!   makes it unbiased for the CRPS of the distribution the draws came from;
//!   `"pwm"` is the probability-weighted-moment form, algebraically equal to
//!   `"fair"` (Taillardat et al. 2016). Threshold weighting (Gneiting &
//!   Ranjan 2011; Allen, Ginsbourger & Ziegel 2023) scores the forecast only
//!   on `[lower, upper]` by applying the chaining function `v(z) =
//!   min(max(z, lower), upper)` to the outcome and every draw: the twCRPS
//!   with indicator weight, still proper.
//! * **Log score** — `-ln f(y)`, the local proper score. For a finite
//!   ensemble the predictive density is a Gaussian kernel density estimate
//!   with Silverman's rule-of-thumb bandwidth `1.06 min(s, IQR/1.34)
//!   m^(-1/5)` unless one is given (the `scoringrules` convention), and the
//!   log of the mixture is accumulated with a log-sum-exp so tail
//!   realisations do not underflow to an infinite score.
//! * **Quantile score** — the pinball loss `(1{y < q} - tau)(q - y)` per
//!   level; averaged over a fine, evenly spaced grid of levels, twice the
//!   mean pinball loss approximates the CRPS. Crossed quantiles are sorted
//!   first (the monotone rearrangement of Chernozhukov, Fernández-Val &
//!   Galichon 2010, which never increases the loss) unless told not to.
//! * **Interval score** — `(u - l) + (2/alpha)(l - y)1{y < l} +
//!   (2/alpha)(y - u)1{y > u}` for a central `(1 - alpha)` interval
//!   (Gneiting & Raftery 2007, eq. 43), with the empirical coverage and the
//!   Kupiec / Christoffersen coverage tests on the miss sequence (shared
//!   with the VaR battery, so the two never disagree).

use rayon::prelude::*;
use tsecon_stats::special::{erfc, ln_gamma};
use tsecon_stats::{ContinuousDist, StudentT};

use crate::error::ForecastError;
use crate::var_backtest::markov_coverage;

const FRAC_1_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_8;

/// Upper bound on the `n * k^2` pairwise component evaluations of the
/// normal-mixture CRPS. Each evaluation costs an `erfc` and an `exp`, so
/// this is a few seconds of work; past it the call is refused by name
/// instead of appearing to hang.
pub const MIXTURE_PAIR_BUDGET: u64 = 400_000_000;

/// Standard normal density.
#[inline]
pub(crate) fn norm_pdf(z: f64) -> f64 {
    FRAC_1_SQRT_2PI * (-0.5 * z * z).exp()
}

/// Standard normal distribution function, `0.5 erfc(-z / sqrt 2)` (accurate
/// in both tails).
#[inline]
pub(crate) fn norm_cdf(z: f64) -> f64 {
    0.5 * erfc(-z / std::f64::consts::SQRT_2)
}

/// `ln(1 + e^x)` without overflow or cancellation.
#[inline]
fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// A parametric univariate predictive family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredictiveFamily {
    /// Normal with mean `loc` and standard deviation `scale`.
    Normal,
    /// Location-scale Student-t with `df` degrees of freedom.
    StudentT,
    /// Logistic with location `loc` and scale `scale`.
    Logistic,
    /// Laplace (double exponential) with location `loc` and scale `scale`.
    Laplace,
    /// Lognormal: `ln Y ~ N(loc, scale^2)` (the `meanlog` / `sdlog`
    /// parameterisation).
    LogNormal,
}

impl PredictiveFamily {
    /// The family's name as the Python API spells it.
    pub fn name(&self) -> &'static str {
        match self {
            PredictiveFamily::Normal => "normal",
            PredictiveFamily::StudentT => "t",
            PredictiveFamily::Logistic => "logistic",
            PredictiveFamily::Laplace => "laplace",
            PredictiveFamily::LogNormal => "lognormal",
        }
    }
}

/// Per-observation parameters of a [`PredictiveFamily`]: each slice has one
/// entry per outcome.
#[derive(Debug, Clone, Copy)]
pub struct FamilyParams<'a> {
    /// Location (`meanlog` for the lognormal).
    pub loc: &'a [f64],
    /// Scale, strictly positive (`sdlog` for the lognormal).
    pub scale: &'a [f64],
    /// Degrees of freedom, required for the Student-t only.
    pub df: Option<&'a [f64]>,
}

/// The finite-ensemble CRPS estimator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnsembleEstimator {
    /// The exact CRPS of the ensemble's empirical distribution
    /// (`scoringrules`' `"nrg"`, `"int"` and `"qd"` are this number).
    Nrg,
    /// Ferro's (2014) fair estimator: unbiased for the CRPS of the
    /// distribution the members were drawn from.
    Fair,
    /// The probability-weighted-moment form (Taillardat et al. 2016),
    /// algebraically equal to [`EnsembleEstimator::Fair`].
    Pwm,
}

impl EnsembleEstimator {
    /// The estimator's name as the Python API spells it.
    pub fn name(&self) -> &'static str {
        match self {
            EnsembleEstimator::Nrg => "nrg",
            EnsembleEstimator::Fair => "fair",
            EnsembleEstimator::Pwm => "pwm",
        }
    }
}

fn invalid(what: &'static str, name: &'static str, value: String, req: &str) -> ForecastError {
    ForecastError::InvalidScoringParam {
        what,
        name,
        value,
        requirement: req.to_string(),
    }
}

/// Validate the outcome vector: non-empty and finite.
pub(crate) fn check_outcomes(y: &[f64], what: &'static str) -> Result<usize, ForecastError> {
    if y.is_empty() {
        return Err(ForecastError::SeriesTooShort {
            what,
            n: 0,
            needed: 1,
        });
    }
    crate::validate::check_finite(y, what)?;
    Ok(y.len())
}

fn check_len(what: &'static str, n: usize, got: usize) -> Result<(), ForecastError> {
    if got != n {
        return Err(ForecastError::LengthMismatch {
            what,
            expected: n,
            actual: got,
        });
    }
    Ok(())
}

/// Validate family parameters against `n` outcomes. `df_min` is the
/// smallest admissible Student-t `df` (exclusive): 0 for densities and
/// distribution functions, 1 for the CRPS (which needs a finite mean).
pub(crate) fn check_family(
    what: &'static str,
    n: usize,
    family: PredictiveFamily,
    p: &FamilyParams<'_>,
    df_min: f64,
) -> Result<(), ForecastError> {
    check_len(what, n, p.loc.len())?;
    check_len(what, n, p.scale.len())?;
    crate::validate::check_finite(p.loc, what)?;
    for &s in p.scale {
        if !(s.is_finite() && s > 0.0) {
            return Err(invalid(
                what,
                "scale",
                format!("{s}"),
                "every predictive scale must be finite and strictly positive (a zero \
                 scale is a point forecast: score it with the absolute error instead)",
            ));
        }
    }
    match (family, p.df) {
        (PredictiveFamily::StudentT, None) => Err(invalid(
            what,
            "df",
            "None".into(),
            "the Student-t family needs its degrees of freedom: pass df=",
        )),
        (PredictiveFamily::StudentT, Some(df)) => {
            check_len(what, n, df.len())?;
            for &v in df {
                if !(v.is_finite() && v > df_min) {
                    let req = if df_min >= 1.0 {
                        "the CRPS of a Student-t needs df > 1, because CRPS(F, y) = \
                         E|X - y| - E|X - X'|/2 is infinite when F has no mean; score \
                         a df <= 1 forecast with the log score instead"
                    } else {
                        "Student-t degrees of freedom must be finite and strictly positive"
                    };
                    return Err(invalid(what, "df", format!("{v}"), req));
                }
            }
            Ok(())
        }
        (_, Some(_)) => Err(invalid(
            what,
            "df",
            "given".into(),
            "df applies to the Student-t family only (dist=\"t\"); drop it for this family",
        )),
        (_, None) => Ok(()),
    }
}

fn student_t(df: f64) -> Result<StudentT, ForecastError> {
    Ok(StudentT::new(df)?)
}

/// CRPS of the standard (unit-scale, zero-location) member of a family at
/// `z`, times nothing: the caller multiplies by the scale. The lognormal is
/// not location-scale and is handled separately.
fn crps_standard(family: PredictiveFamily, z: f64, df: f64) -> Result<f64, ForecastError> {
    Ok(match family {
        PredictiveFamily::Normal => {
            z * (2.0 * norm_cdf(z) - 1.0) + 2.0 * norm_pdf(z) - 1.0 / std::f64::consts::PI.sqrt()
        }
        PredictiveFamily::StudentT => {
            let t = student_t(df)?;
            let f = t.pdf(z);
            let cdf = t.cdf(z);
            let g = (df + z * z) / (df - 1.0);
            // B(1/2, df - 1/2) / B(1/2, df/2)^2 through log-gammas:
            // ln B(a, b) = lnG(a) + lnG(b) - lnG(a + b).
            let ln_half = ln_gamma(0.5);
            let ln_b1 = ln_half + ln_gamma(df - 0.5) - ln_gamma(df);
            let ln_b2 = ln_half + ln_gamma(0.5 * df) - ln_gamma(0.5 * df + 0.5);
            let tail = 2.0 * df.sqrt() / (df - 1.0) * (ln_b1 - 2.0 * ln_b2).exp();
            z * (2.0 * cdf - 1.0) + 2.0 * f * g - tail
        }
        PredictiveFamily::Logistic => {
            // z - 2 ln Lambda(z) - 1, with ln Lambda(z) = -softplus(-z).
            z + 2.0 * softplus(-z) - 1.0
        }
        PredictiveFamily::Laplace => {
            let a = z.abs();
            a + (-a).exp() - 0.75
        }
        PredictiveFamily::LogNormal => unreachable_family(),
    })
}

#[inline]
fn unreachable_family() -> f64 {
    // The lognormal branch is dispatched before crps_standard; keeping this a
    // NaN (not a panic) honours the crate's no-panic contract.
    f64::NAN
}

/// CRPS of a lognormal predictive `ln Y ~ N(mu, sigma^2)` at `y`
/// (Baran & Lerch 2015). For `y <= 0` the outcome lies below the support and
/// the score is `E X - y - E|X - X'|/2 = -y + 2 e^(mu + sigma^2/2)
/// (1 - Phi(sigma / sqrt 2))`, the limit of the closed form.
fn crps_lognormal(y: f64, mu: f64, sigma: f64) -> f64 {
    let ex = 2.0 * (mu + 0.5 * sigma * sigma).exp();
    let s2 = norm_cdf(sigma / std::f64::consts::SQRT_2);
    if y <= 0.0 {
        return -y + ex * (1.0 - s2);
    }
    let w = (y.ln() - mu) / sigma;
    y * (2.0 * norm_cdf(w) - 1.0) - ex * (norm_cdf(w - sigma) + s2 - 1.0)
}

/// CRPS of a parametric predictive at each outcome, in closed form.
///
/// # Errors
///
/// [`ForecastError::LengthMismatch`] when a parameter slice does not have
/// one entry per outcome, [`ForecastError::NonFinite`] for a non-finite
/// outcome or location, and [`ForecastError::InvalidScoringParam`] for a
/// non-positive scale or a Student-t `df <= 1`.
pub fn crps_parametric(
    y: &[f64],
    family: PredictiveFamily,
    params: &FamilyParams<'_>,
) -> Result<Vec<f64>, ForecastError> {
    const WHAT: &str = "crps";
    let n = check_outcomes(y, WHAT)?;
    check_family(WHAT, n, family, params, 1.0)?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let (mu, sigma) = (params.loc[i], params.scale[i]);
        let s = if family == PredictiveFamily::LogNormal {
            crps_lognormal(y[i], mu, sigma)
        } else {
            let df = params.df.map_or(f64::NAN, |d| d[i]);
            sigma * crps_standard(family, (y[i] - mu) / sigma, df)?
        };
        out.push(s);
    }
    Ok(out)
}

/// A validated normal mixture: per-row means, standard deviations and
/// normalised weights.
pub(crate) struct Mixture {
    pub(crate) means: Vec<Vec<f64>>,
    pub(crate) sds: Vec<Vec<f64>>,
    pub(crate) weights: Vec<Vec<f64>>,
}

/// Validate `n` rows of `k`-component normal mixtures; weights default to
/// equal and are normalised to sum to one per row.
pub(crate) fn check_mixture(
    what: &'static str,
    n: usize,
    means: &[Vec<f64>],
    sds: &[Vec<f64>],
    weights: Option<&[Vec<f64>]>,
) -> Result<Mixture, ForecastError> {
    check_len(what, n, means.len())?;
    check_len(what, n, sds.len())?;
    if let Some(w) = weights {
        check_len(what, n, w.len())?;
    }
    let k = means[0].len();
    if k == 0 {
        return Err(invalid(
            what,
            "loc",
            "an empty row".into(),
            "a normal mixture needs at least one component per outcome",
        ));
    }
    let mut out_w = Vec::with_capacity(n);
    for i in 0..n {
        check_len(what, k, means[i].len())?;
        check_len(what, k, sds[i].len())?;
        crate::validate::check_finite(&means[i], what)?;
        for &s in &sds[i] {
            if !(s.is_finite() && s > 0.0) {
                return Err(invalid(
                    what,
                    "scale",
                    format!("{s}"),
                    "every mixture component needs a finite, strictly positive standard \
                     deviation",
                ));
            }
        }
        let row = match weights {
            None => vec![1.0 / k as f64; k],
            Some(w) => {
                check_len(what, k, w[i].len())?;
                let mut total = 0.0;
                for &v in &w[i] {
                    if !(v.is_finite() && v >= 0.0) {
                        return Err(invalid(
                            what,
                            "weights",
                            format!("{v}"),
                            "mixture weights must be finite and non-negative",
                        ));
                    }
                    total += v;
                }
                if total <= 0.0 {
                    return Err(invalid(
                        what,
                        "weights",
                        "a row summing to 0".into(),
                        "each row of mixture weights needs a positive total (it is \
                         normalised to sum to one)",
                    ));
                }
                w[i].iter().map(|v| v / total).collect()
            }
        };
        out_w.push(row);
    }
    Ok(Mixture {
        means: means.to_vec(),
        sds: sds.to_vec(),
        weights: out_w,
    })
}

/// `A(m, s) = m (2 Phi(m/s) - 1) + 2 s phi(m/s)`, i.e. `E|m + s Z|`.
#[inline]
fn abs_normal_mean(m: f64, s: f64) -> f64 {
    let z = m / s;
    m * (2.0 * norm_cdf(z) - 1.0) + 2.0 * s * norm_pdf(z)
}

/// CRPS of a normal-mixture predictive `sum_j w_j N(mu_j, s_j^2)` at each
/// outcome (Grimit, Gneiting, Berrocal & Johnson 2006):
/// `sum_j w_j A(y - mu_j, s_j) - 0.5 sum_jk w_j w_k A(mu_j - mu_k,
/// sqrt(s_j^2 + s_k^2))`. This is the Krüger et al. (2021)
/// mixture-of-parameters estimator when the components are posterior draws
/// of a conditional mean and standard deviation. Rows are scored in
/// parallel; each row's sums run in a fixed order, so the result is
/// bit-identical at any thread count.
///
/// # Errors
///
/// As [`crps_parametric`], plus [`ForecastError::TooLarge`] when `n k^2`
/// exceeds [`MIXTURE_PAIR_BUDGET`].
pub fn crps_mixture_normal(
    y: &[f64],
    means: &[Vec<f64>],
    sds: &[Vec<f64>],
    weights: Option<&[Vec<f64>]>,
) -> Result<Vec<f64>, ForecastError> {
    const WHAT: &str = "crps";
    let n = check_outcomes(y, WHAT)?;
    if means.len() == n && !means.is_empty() {
        let k = means[0].len() as u64;
        let work = (n as u64).saturating_mul(k.saturating_mul(k));
        if work > MIXTURE_PAIR_BUDGET {
            let max_k = ((MIXTURE_PAIR_BUDGET / n as u64) as f64).sqrt().floor() as usize;
            return Err(ForecastError::TooLarge {
                what: WHAT,
                name: "loc",
                value: k as usize,
                requirement: format!(
                    "the mixture CRPS evaluates n * k^2 = {work} component pairs, over the \
                     budget of {MIXTURE_PAIR_BUDGET}; thin the draws, or score them as an \
                     ensemble (dist=\"ensemble\", O(k log k) per outcome)"
                ),
                max: Some(max_k),
            });
        }
    }
    let mix = check_mixture(WHAT, n, means, sds, weights)?;
    let out = (0..n)
        .into_par_iter()
        .map(|i| {
            let (m, s, w) = (&mix.means[i], &mix.sds[i], &mix.weights[i]);
            let k = m.len();
            let mut s1 = 0.0;
            for j in 0..k {
                s1 += w[j] * abs_normal_mean(y[i] - m[j], s[j]);
            }
            let mut s2 = 0.0;
            for j in 0..k {
                for l in 0..k {
                    let sd = (s[j] * s[j] + s[l] * s[l]).sqrt();
                    s2 += w[j] * w[l] * abs_normal_mean(m[j] - m[l], sd);
                }
            }
            s1 - 0.5 * s2
        })
        .collect();
    Ok(out)
}

/// Validate an ensemble: `n` rows of `m >= min_m` finite members.
pub(crate) fn check_ensemble(
    what: &'static str,
    n: usize,
    members: &[Vec<f64>],
    min_m: usize,
    why: &str,
) -> Result<usize, ForecastError> {
    check_len(what, n, members.len())?;
    let m = members[0].len();
    if m < min_m {
        return Err(invalid(
            what,
            "ensemble",
            format!("{m} member(s) per outcome"),
            why,
        ));
    }
    for row in members {
        check_len(what, m, row.len())?;
        crate::validate::check_finite(row, what)?;
    }
    Ok(m)
}

/// CRPS of one sorted ensemble at `y`.
fn crps_sorted(x: &[f64], y: f64, est: EnsembleEstimator) -> f64 {
    let m = x.len();
    let mf = m as f64;
    let mut e1 = 0.0;
    for &v in x {
        e1 += (v - y).abs();
    }
    e1 /= mf;
    match est {
        EnsembleEstimator::Nrg | EnsembleEstimator::Fair => {
            // sum_i sum_j |x_i - x_j| = 2 sum_i (2i - m - 1) x_(i), i = 1..m.
            let mut spread = 0.0;
            for (i, &v) in x.iter().enumerate() {
                spread += (2.0 * (i as f64 + 1.0) - mf - 1.0) * v;
            }
            spread *= 2.0;
            let denom = if est == EnsembleEstimator::Nrg {
                2.0 * mf * mf
            } else {
                2.0 * mf * (mf - 1.0)
            };
            e1 - spread / denom
        }
        EnsembleEstimator::Pwm => {
            let mut b0 = 0.0;
            let mut b1 = 0.0;
            for (i, &v) in x.iter().enumerate() {
                b0 += v;
                b1 += i as f64 * v;
            }
            b0 /= mf;
            b1 /= mf * (mf - 1.0);
            e1 + b0 - 2.0 * b1
        }
    }
}

/// CRPS of a finite ensemble at each outcome, optionally threshold-weighted.
///
/// `members[i]` holds the `m` ensemble members (draws) for outcome `y[i]`.
/// With `threshold = Some((lower, upper))` the outcome and every member pass
/// through `v(z) = min(max(z, lower), upper)` first, which is the twCRPS
/// with weight `1{lower < z < upper}` (Allen, Ginsbourger & Ziegel 2023,
/// Proposition 4); use `f64::NEG_INFINITY` / `f64::INFINITY` for a one-sided
/// region.
///
/// # Errors
///
/// [`ForecastError::LengthMismatch`] for ragged input,
/// [`ForecastError::NonFinite`] for a non-finite value, and
/// [`ForecastError::InvalidScoringParam`] when the fair or PWM estimator is
/// asked of a single-member ensemble or the threshold region is empty.
pub fn crps_ensemble(
    y: &[f64],
    members: &[Vec<f64>],
    estimator: EnsembleEstimator,
    threshold: Option<(f64, f64)>,
) -> Result<Vec<f64>, ForecastError> {
    const WHAT: &str = "crps";
    let n = check_outcomes(y, WHAT)?;
    let min_m = if estimator == EnsembleEstimator::Nrg {
        1
    } else {
        2
    };
    check_ensemble(
        WHAT,
        n,
        members,
        min_m,
        "the fair and PWM estimators average over distinct member pairs, which needs at \
         least two members; use estimator=\"nrg\" for a single member (it is then the \
         absolute error)",
    )?;
    if let Some((lo, hi)) = threshold {
        if lo.is_nan() || hi.is_nan() || lo >= hi {
            return Err(invalid(
                WHAT,
                "lower/upper",
                format!("({lo}, {hi})"),
                "the threshold-weighting region needs lower < upper (use -inf or +inf for \
                 a one-sided tail)",
            ));
        }
    }
    let chain = |z: f64| match threshold {
        Some((lo, hi)) => z.max(lo).min(hi),
        None => z,
    };
    let out = members
        .par_iter()
        .zip(y.par_iter())
        .map(|(row, &yi)| {
            let mut x: Vec<f64> = row.iter().map(|&v| chain(v)).collect();
            x.sort_by(f64::total_cmp);
            crps_sorted(&x, chain(yi), estimator)
        })
        .collect();
    Ok(out)
}

/// Log density of the standard member of a location-scale family at `z`.
fn ln_pdf_standard(family: PredictiveFamily, z: f64, df: f64) -> Result<f64, ForecastError> {
    Ok(match family {
        PredictiveFamily::Normal => -LN_SQRT_2PI - 0.5 * z * z,
        PredictiveFamily::StudentT => student_t(df)?.ln_pdf(z),
        PredictiveFamily::Logistic => {
            let a = z.abs();
            -a - 2.0 * (-a).exp().ln_1p()
        }
        PredictiveFamily::Laplace => -std::f64::consts::LN_2 - z.abs(),
        PredictiveFamily::LogNormal => unreachable_family(),
    })
}

/// Logarithmic score `-ln f(y)` of a parametric predictive at each outcome.
/// A lognormal outcome `y <= 0` lies outside the support and scores `+inf`
/// (the honest value: the forecast called it impossible).
///
/// # Errors
///
/// As [`crps_parametric`], except that any Student-t `df > 0` is accepted.
pub fn log_score_parametric(
    y: &[f64],
    family: PredictiveFamily,
    params: &FamilyParams<'_>,
) -> Result<Vec<f64>, ForecastError> {
    const WHAT: &str = "log_score";
    let n = check_outcomes(y, WHAT)?;
    check_family(WHAT, n, family, params, 0.0)?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let (mu, sigma) = (params.loc[i], params.scale[i]);
        let s = if family == PredictiveFamily::LogNormal {
            if y[i] <= 0.0 {
                f64::INFINITY
            } else {
                let ly = y[i].ln();
                let z = (ly - mu) / sigma;
                LN_SQRT_2PI + 0.5 * z * z + sigma.ln() + ly
            }
        } else {
            let df = params.df.map_or(f64::NAN, |d| d[i]);
            sigma.ln() - ln_pdf_standard(family, (y[i] - mu) / sigma, df)?
        };
        out.push(s);
    }
    Ok(out)
}

/// `-ln sum_j w_j N(y; m_j, s_j^2)` by log-sum-exp.
fn neg_ln_mixture(y: f64, m: &[f64], s: &[f64], w: &[f64]) -> f64 {
    let mut terms = Vec::with_capacity(m.len());
    let mut top = f64::NEG_INFINITY;
    for j in 0..m.len() {
        if w[j] == 0.0 {
            continue;
        }
        let z = (y - m[j]) / s[j];
        let t = w[j].ln() - LN_SQRT_2PI - s[j].ln() - 0.5 * z * z;
        top = top.max(t);
        terms.push(t);
    }
    let mut acc = 0.0;
    for t in &terms {
        acc += (t - top).exp();
    }
    -(top + acc.ln())
}

/// Logarithmic score of a normal-mixture predictive at each outcome,
/// accumulated by log-sum-exp (Krüger et al. 2021's mixture-of-parameters
/// estimator when the components are posterior draws).
///
/// # Errors
///
/// As [`crps_mixture_normal`], without the pair budget (the cost is `n k`).
pub fn log_score_mixture_normal(
    y: &[f64],
    means: &[Vec<f64>],
    sds: &[Vec<f64>],
    weights: Option<&[Vec<f64>]>,
) -> Result<Vec<f64>, ForecastError> {
    const WHAT: &str = "log_score";
    let n = check_outcomes(y, WHAT)?;
    let mix = check_mixture(WHAT, n, means, sds, weights)?;
    Ok((0..n)
        .map(|i| neg_ln_mixture(y[i], &mix.means[i], &mix.sds[i], &mix.weights[i]))
        .collect())
}

/// Linear-interpolation quantile of sorted data (NumPy's default method).
pub(crate) fn quantile_sorted(x: &[f64], q: f64) -> f64 {
    let pos = q * (x.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    x[lo] + frac * (x[hi] - x[lo])
}

/// Silverman's rule-of-thumb bandwidth `1.06 min(s, IQR/1.34) m^(-1/5)` of
/// a sorted sample, with `s` the `m - 1` standard deviation (the
/// `scoringrules` convention).
pub(crate) fn silverman_bandwidth(sorted: &[f64]) -> f64 {
    let m = sorted.len() as f64;
    let mean = sorted.iter().sum::<f64>() / m;
    let ss: f64 = sorted.iter().map(|v| (v - mean) * (v - mean)).sum();
    let sd = (ss / (m - 1.0)).sqrt();
    let iqr = quantile_sorted(sorted, 0.75) - quantile_sorted(sorted, 0.25);
    1.06 * sd.min(iqr / 1.34) * m.powf(-0.2)
}

/// Logarithmic score of a finite ensemble through a Gaussian kernel density
/// estimate, with one bandwidth per outcome (Silverman's rule when
/// `bandwidth` is `None`). Returns the scores and the bandwidths used.
///
/// # Errors
///
/// [`ForecastError::InvalidScoringParam`] for an ensemble with fewer than
/// two members, a non-positive given bandwidth, or a rule-of-thumb
/// bandwidth of zero (an ensemble whose interquartile range is zero, e.g.
/// heavily tied draws: pass `bandwidth` explicitly).
pub fn log_score_ensemble(
    y: &[f64],
    members: &[Vec<f64>],
    bandwidth: Option<&[f64]>,
) -> Result<(Vec<f64>, Vec<f64>), ForecastError> {
    const WHAT: &str = "log_score";
    let n = check_outcomes(y, WHAT)?;
    let m = check_ensemble(
        WHAT,
        n,
        members,
        2,
        "a kernel density estimate needs at least two members",
    )?;
    if let Some(b) = bandwidth {
        check_len(WHAT, n, b.len())?;
        for &v in b {
            if !(v.is_finite() && v > 0.0) {
                return Err(invalid(
                    WHAT,
                    "bandwidth",
                    format!("{v}"),
                    "a kernel bandwidth must be finite and strictly positive",
                ));
            }
        }
    }
    let mut bws = Vec::with_capacity(n);
    let mut scores = Vec::with_capacity(n);
    let w = vec![1.0 / m as f64; m];
    for i in 0..n {
        let h = match bandwidth {
            Some(b) => b[i],
            None => {
                let mut x = members[i].clone();
                x.sort_by(f64::total_cmp);
                let h = silverman_bandwidth(&x);
                if !(h.is_finite() && h > 0.0) {
                    return Err(invalid(
                        WHAT,
                        "bandwidth",
                        format!("{h} (Silverman's rule, outcome {i})"),
                        "the rule-of-thumb bandwidth is zero because the ensemble's \
                         spread or interquartile range is zero (tied draws); pass \
                         bandwidth= explicitly",
                    ));
                }
                h
            }
        };
        let s = vec![h; m];
        scores.push(neg_ln_mixture(y[i], &members[i], &s, &w));
        bws.push(h);
    }
    Ok((scores, bws))
}

/// The quantile-score report.
#[derive(Debug, Clone)]
pub struct QuantileScore {
    /// Pinball loss per outcome and level, `n x K` (row-major rows).
    pub scores: Vec<Vec<f64>>,
    /// Mean pinball loss at each level.
    pub mean_by_level: Vec<f64>,
    /// Mean over outcomes and levels.
    pub mean: f64,
    /// Twice `mean`: the CRPS approximation (close only for a fine, evenly
    /// spaced grid of levels).
    pub crps_approx: f64,
    /// Number of outcomes whose forecast quantiles crossed.
    pub crossings: usize,
    /// Whether crossed rows were sorted before scoring.
    pub rearranged: bool,
    /// Empirical share of outcomes below each forecast quantile (a
    /// calibrated forecast puts it at the level).
    pub hit_rate: Vec<f64>,
}

/// Quantile (pinball) scores of forecast quantiles at the given levels.
///
/// `quantiles[i]` holds the `K` forecast quantiles for outcome `y[i]` at
/// `levels` (strictly increasing, inside `(0, 1)`). With `rearrange` the
/// rows whose quantiles cross are sorted first.
///
/// # Errors
///
/// [`ForecastError::LengthMismatch`], [`ForecastError::NonFinite`], and
/// [`ForecastError::InvalidScoringParam`] for invalid levels.
pub fn quantile_score(
    y: &[f64],
    quantiles: &[Vec<f64>],
    levels: &[f64],
    rearrange: bool,
) -> Result<QuantileScore, ForecastError> {
    const WHAT: &str = "quantile_score";
    let n = check_outcomes(y, WHAT)?;
    let k = levels.len();
    if k == 0 {
        return Err(invalid(
            WHAT,
            "levels",
            "[]".into(),
            "give at least one quantile level",
        ));
    }
    for (j, &tau) in levels.iter().enumerate() {
        if !(tau > 0.0 && tau < 1.0) {
            return Err(invalid(
                WHAT,
                "levels",
                format!("{tau}"),
                "every quantile level must lie strictly inside (0, 1)",
            ));
        }
        if j > 0 && tau <= levels[j - 1] {
            return Err(invalid(
                WHAT,
                "levels",
                format!("{tau} after {}", levels[j - 1]),
                "quantile levels must be strictly increasing (sort them, and the \
                 matching columns of quantiles, first)",
            ));
        }
    }
    check_len(WHAT, n, quantiles.len())?;
    for row in quantiles {
        check_len(WHAT, k, row.len())?;
        crate::validate::check_finite(row, WHAT)?;
    }
    let mut crossings = 0usize;
    let mut scores = Vec::with_capacity(n);
    let mut by_level = vec![0.0; k];
    let mut below = vec![0usize; k];
    for i in 0..n {
        let mut q = quantiles[i].clone();
        if q.windows(2).any(|w| w[1] < w[0]) {
            crossings += 1;
            if rearrange {
                q.sort_by(f64::total_cmp);
            }
        }
        let row: Vec<f64> = q
            .iter()
            .zip(levels.iter())
            .map(|(&qj, &tau)| {
                let ind = if y[i] < qj { 1.0 } else { 0.0 };
                (ind - tau) * (qj - y[i])
            })
            .collect();
        for j in 0..k {
            by_level[j] += row[j];
            if y[i] < q[j] {
                below[j] += 1;
            }
        }
        scores.push(row);
    }
    let nf = n as f64;
    for v in &mut by_level {
        *v /= nf;
    }
    let mean = by_level.iter().sum::<f64>() / k as f64;
    Ok(QuantileScore {
        scores,
        mean_by_level: by_level,
        mean,
        crps_approx: 2.0 * mean,
        crossings,
        rearranged: rearrange,
        hit_rate: below.iter().map(|&b| b as f64 / nf).collect(),
    })
}

/// The interval-score report.
#[derive(Debug, Clone)]
pub struct IntervalScore {
    /// Interval score per outcome.
    pub scores: Vec<f64>,
    /// Mean interval score.
    pub mean: f64,
    /// The nominal central coverage `1 - alpha`.
    pub nominal: f64,
    /// Empirical coverage: share of outcomes inside `[lower, upper]`.
    pub coverage: f64,
    /// Mean width `upper - lower`.
    pub mean_width: f64,
    /// Outcomes below the interval.
    pub n_below: usize,
    /// Outcomes above the interval.
    pub n_above: usize,
    /// Kupiec unconditional-coverage LR on the miss sequence.
    pub lr_uc: f64,
    /// Its chi-squared(1) p-value.
    pub p_uc: f64,
    /// Christoffersen independence LR (are misses clustered?).
    pub lr_ind: f64,
    /// Its chi-squared(1) p-value.
    pub p_ind: f64,
    /// Conditional-coverage LR, `lr_uc + lr_ind`.
    pub lr_cc: f64,
    /// Its chi-squared(2) p-value.
    pub p_cc: f64,
}

/// Interval scores of central `(1 - alpha)` prediction intervals, with
/// coverage diagnostics.
///
/// The coverage tests treat a miss on either side as a violation with
/// nominal rate `alpha`; they need at least two outcomes. They assume the
/// misses of a correct forecast are independent, which holds for
/// one-step-ahead intervals only: overlapping `h`-step intervals miss in
/// runs under the null, so read `p_ind` and `p_cc` as one-step diagnostics.
///
/// # Errors
///
/// [`ForecastError::LengthMismatch`], [`ForecastError::NonFinite`],
/// [`ForecastError::InvalidAlpha`] unless `0 < alpha < 1`, and
/// [`ForecastError::InvalidScoringParam`] when some `lower > upper`.
pub fn interval_score(
    y: &[f64],
    lower: &[f64],
    upper: &[f64],
    alpha: f64,
) -> Result<IntervalScore, ForecastError> {
    const WHAT: &str = "interval_score";
    let n = check_outcomes(y, WHAT)?;
    if n < 2 {
        return Err(ForecastError::SeriesTooShort {
            what: WHAT,
            n,
            needed: 2,
        });
    }
    if !(alpha > 0.0 && alpha < 1.0) {
        return Err(ForecastError::InvalidAlpha { value: alpha });
    }
    check_len(WHAT, n, lower.len())?;
    check_len(WHAT, n, upper.len())?;
    crate::validate::check_finite(lower, WHAT)?;
    crate::validate::check_finite(upper, WHAT)?;
    let mut scores = Vec::with_capacity(n);
    let mut hits = Vec::with_capacity(n);
    let (mut n_below, mut n_above, mut width_sum) = (0usize, 0usize, 0.0);
    for i in 0..n {
        let (l, u) = (lower[i], upper[i]);
        if l > u {
            return Err(invalid(
                WHAT,
                "lower",
                format!("{l} > upper = {u} at outcome {i}"),
                "every interval needs lower <= upper (were the bounds swapped?)",
            ));
        }
        let mut s = u - l;
        width_sum += u - l;
        let mut miss = 0.0;
        if y[i] < l {
            s += 2.0 / alpha * (l - y[i]);
            n_below += 1;
            miss = 1.0;
        } else if y[i] > u {
            s += 2.0 / alpha * (y[i] - u);
            n_above += 1;
            miss = 1.0;
        }
        scores.push(s);
        hits.push(miss);
    }
    let cov = markov_coverage(&hits, alpha)?;
    let nf = n as f64;
    Ok(IntervalScore {
        mean: scores.iter().sum::<f64>() / nf,
        scores,
        nominal: 1.0 - alpha,
        coverage: 1.0 - cov.n1 as f64 / nf,
        mean_width: width_sum / nf,
        n_below,
        n_above,
        lr_uc: cov.lr_uc,
        p_uc: cov.p_uc,
        lr_ind: cov.lr_ind,
        p_ind: cov.p_ind,
        lr_cc: cov.lr_cc,
        p_cc: cov.p_cc,
    })
}
