//! Proper scores for multivariate (joint or path) ensemble forecasts: the
//! energy score and the variogram score.
//!
//! A marginal score such as the CRPS cannot see whether a forecast got the
//! *dependence* between variables (or between horizons of a path) right.
//! The energy score (Gneiting & Raftery 2007),
//! `ES(F, y) = E||X - y|| - 0.5 E||X - X'||`, is the multivariate CRPS:
//! proper, but known to have little power against a misspecified
//! correlation (Pinson & Tastu 2013). The variogram score of order `p`
//! (Scheuerer & Hamill 2015),
//! `VS_p(F, y) = sum_{i,j} w_ij (|y_i - y_j|^p - E|X_i - X_j|^p)^2`, targets
//! exactly that: it compares the forecast's pairwise variogram with the
//! outcome's. Both are negatively oriented.
//!
//! Two estimators, as for the univariate CRPS: `"nrg"` scores the
//! ensemble's empirical distribution, `"fair"` is unbiased for the score of
//! the distribution the members were drawn from (for the variogram score,
//! `(Vbar - v)^2 - s^2/m` per pair, with `s^2` the members' unbiased
//! variance, which equals the `scoringrules` "fair" kernel form exactly in
//! exact arithmetic and avoids its cancellation). Outcomes are scored in
//! parallel, each in a fixed summation order, so results are bit-identical
//! at any thread count.

use rayon::prelude::*;

use crate::error::ForecastError;
use crate::scoring::EnsembleEstimator;

/// Upper bound on the `n m (m - 1) d / 2` coordinate operations of the
/// energy score, and on the `n m d (d - 1) / 2` of the variogram score.
pub const MULTIVARIATE_WORK_BUDGET: u64 = 4_000_000_000;

fn invalid(what: &'static str, name: &'static str, value: String, req: &str) -> ForecastError {
    ForecastError::InvalidScoringParam {
        what,
        name,
        value,
        requirement: req.to_string(),
    }
}

/// Validate `y` (`n x d`) and `members` (`n x m x d`); returns `(n, m, d)`.
fn check_panel(
    what: &'static str,
    y: &[Vec<f64>],
    members: &[Vec<Vec<f64>>],
    est: EnsembleEstimator,
) -> Result<(usize, usize, usize), ForecastError> {
    let n = y.len();
    if n == 0 {
        return Err(ForecastError::SeriesTooShort {
            what,
            n: 0,
            needed: 1,
        });
    }
    if members.len() != n {
        return Err(ForecastError::LengthMismatch {
            what,
            expected: n,
            actual: members.len(),
        });
    }
    let d = y[0].len();
    if d == 0 {
        return Err(invalid(
            what,
            "y",
            "zero columns".into(),
            "a multivariate outcome needs at least one variable",
        ));
    }
    let m = members[0].len();
    let min_m = if est == EnsembleEstimator::Nrg { 1 } else { 2 };
    if m < min_m {
        return Err(invalid(
            what,
            "ensemble",
            format!("{m} member(s) per outcome"),
            "the fair estimator averages over distinct member pairs, which needs at least \
             two members; use estimator=\"nrg\"",
        ));
    }
    if est == EnsembleEstimator::Pwm {
        return Err(invalid(
            what,
            "estimator",
            "\"pwm\"".into(),
            "the probability-weighted-moment form is univariate; use \"fair\" (its \
             multivariate counterpart) or \"nrg\"",
        ));
    }
    for (row, ens) in y.iter().zip(members.iter()) {
        if row.len() != d {
            return Err(ForecastError::LengthMismatch {
                what,
                expected: d,
                actual: row.len(),
            });
        }
        crate::validate::check_finite(row, what)?;
        if ens.len() != m {
            return Err(ForecastError::LengthMismatch {
                what,
                expected: m,
                actual: ens.len(),
            });
        }
        for x in ens {
            if x.len() != d {
                return Err(ForecastError::LengthMismatch {
                    what,
                    expected: d,
                    actual: x.len(),
                });
            }
            crate::validate::check_finite(x, what)?;
        }
    }
    Ok((n, m, d))
}

fn budget(
    what: &'static str,
    name: &'static str,
    value: usize,
    work: u64,
    detail: String,
) -> Result<(), ForecastError> {
    if work > MULTIVARIATE_WORK_BUDGET {
        return Err(ForecastError::TooLarge {
            what,
            name,
            value,
            requirement: format!(
                "{detail} = {work} coordinate operations, over the budget of \
                 {MULTIVARIATE_WORK_BUDGET}; thin the ensemble or score fewer outcomes per call"
            ),
            max: None,
        });
    }
    Ok(())
}

fn dist(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for (x, y) in a.iter().zip(b.iter()) {
        let d = x - y;
        s += d * d;
    }
    s.sqrt()
}

/// Energy score of an ensemble forecast of a `d`-vector at each outcome.
///
/// `y[t]` is the `d`-vector outcome and `members[t][k]` the `k`-th member's
/// `d`-vector forecast for it.
///
/// # Errors
///
/// [`ForecastError::LengthMismatch`] for ragged input,
/// [`ForecastError::NonFinite`], [`ForecastError::InvalidScoringParam`] for
/// a one-member fair ensemble or `"pwm"`, and [`ForecastError::TooLarge`]
/// past [`MULTIVARIATE_WORK_BUDGET`].
pub fn energy_score(
    y: &[Vec<f64>],
    members: &[Vec<Vec<f64>>],
    estimator: EnsembleEstimator,
) -> Result<Vec<f64>, ForecastError> {
    const WHAT: &str = "energy_score";
    let (n, m, d) = check_panel(WHAT, y, members, estimator)?;
    let work = (n as u64)
        .saturating_mul(m as u64)
        .saturating_mul(m.saturating_sub(1) as u64)
        .saturating_mul(d as u64)
        / 2;
    budget(WHAT, "ensemble", m, work, "n m (m - 1) d / 2".into())?;
    let mf = m as f64;
    Ok(y.par_iter()
        .zip(members.par_iter())
        .map(|(yt, xs)| {
            let mut e1 = 0.0;
            for x in xs {
                e1 += dist(x, yt);
            }
            e1 /= mf;
            let mut e2 = 0.0;
            for k in 0..m {
                for l in (k + 1)..m {
                    e2 += dist(&xs[k], &xs[l]);
                }
            }
            // e2 holds sum_{k<l}; the full double sum is twice that.
            let pairs = match estimator {
                EnsembleEstimator::Nrg => mf * mf,
                _ => mf * (mf - 1.0),
            };
            e1 - e2 / pairs
        })
        .collect())
}

/// Variogram score of order `p` of an ensemble forecast at each outcome.
///
/// `weights` is an optional `d x d` matrix of non-negative pair weights
/// (all ones by default); the sum runs over all ordered pairs `(i, j)` as
/// in Scheuerer & Hamill (2015) and `scoringrules`, so with symmetric
/// weights each unordered pair counts twice.
///
/// # Errors
///
/// As [`energy_score`], plus [`ForecastError::InvalidScoringParam`] for
/// `p <= 0` or invalid weights.
pub fn variogram_score(
    y: &[Vec<f64>],
    members: &[Vec<Vec<f64>>],
    p: f64,
    weights: Option<&[Vec<f64>]>,
    estimator: EnsembleEstimator,
) -> Result<Vec<f64>, ForecastError> {
    const WHAT: &str = "variogram_score";
    let (n, m, d) = check_panel(WHAT, y, members, estimator)?;
    if !(p.is_finite() && p > 0.0) {
        return Err(invalid(
            WHAT,
            "p",
            format!("{p}"),
            "the variogram order must be finite and positive (0.5, Scheuerer and \
             Hamill's recommendation, is the default)",
        ));
    }
    let w: Vec<Vec<f64>> = match weights {
        None => vec![vec![1.0; d]; d],
        Some(w) => {
            if w.len() != d || w.iter().any(|r| r.len() != d) {
                return Err(invalid(
                    WHAT,
                    "weights",
                    format!("{} rows", w.len()),
                    "pair weights form a d x d matrix, one row and column per variable",
                ));
            }
            for r in w {
                for &v in r {
                    if !(v.is_finite() && v >= 0.0) {
                        return Err(invalid(
                            WHAT,
                            "weights",
                            format!("{v}"),
                            "pair weights must be finite and non-negative",
                        ));
                    }
                }
            }
            w.to_vec()
        }
    };
    let work = (n as u64)
        .saturating_mul(m as u64)
        .saturating_mul(d as u64)
        .saturating_mul(d.saturating_sub(1) as u64)
        / 2;
    budget(WHAT, "ensemble", m, work, "n m d (d - 1) / 2".into())?;
    let mf = m as f64;
    Ok(y.par_iter()
        .zip(members.par_iter())
        .map(|(yt, xs)| {
            let mut total = 0.0;
            let mut vals = vec![0.0; m];
            for i in 0..d {
                for j in (i + 1)..d {
                    let wij = w[i][j] + w[j][i];
                    if wij == 0.0 {
                        continue;
                    }
                    let v_obs = (yt[i] - yt[j]).abs().powf(p);
                    let mut mean = 0.0;
                    for (k, x) in xs.iter().enumerate() {
                        let v = (x[i] - x[j]).abs().powf(p);
                        vals[k] = v;
                        mean += v;
                    }
                    mean /= mf;
                    let dev = v_obs - mean;
                    let mut term = dev * dev;
                    if estimator == EnsembleEstimator::Fair {
                        let ss: f64 = vals.iter().map(|v| (v - mean) * (v - mean)).sum();
                        term -= ss / (mf - 1.0) / mf;
                    }
                    total += wij * term;
                }
            }
            total
        })
        .collect())
}
