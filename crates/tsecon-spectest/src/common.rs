//! Shared plumbing: input validation, the OLS-backed auxiliary regression,
//! and the F p-value in this crate's error terms.
//!
//! The single owner of the OLS arithmetic is [`tsecon_hac::ols`]; this module
//! only assembles designs, extracts residual sums of squares, and forms
//! centered `R^2` values on top of that fit. Distribution tails come from
//! [`tsecon_stats`] ([`tsecon_stats::chi2_sf`] and [`tsecon_stats::f_sf`]).
//! Nothing here reimplements a solver or a distribution.

use tsecon_hac::{ols, OlsFit};
use tsecon_stats::{f_sf, StatsError};

use crate::error::SpecTestError;

/// Validate a response `y` and design columns `x_cols` (statsmodels exog
/// convention — include the constant column yourself). Returns `(n, k)`.
///
/// Checks, in order: `y` non-empty; at least one design column; every column
/// the same length as `y`; and every value finite. The per-test residual
/// degree-of-freedom requirement (`n > k` etc.) is enforced by each caller.
pub(crate) fn validate(y: &[f64], x_cols: &[Vec<f64>]) -> Result<(usize, usize), SpecTestError> {
    let n = y.len();
    if n == 0 {
        return Err(SpecTestError::EmptyInput { what: "y" });
    }
    if x_cols.is_empty() {
        return Err(SpecTestError::NoRegressors);
    }
    let k = x_cols.len();
    for (j, col) in x_cols.iter().enumerate() {
        if col.len() != n {
            return Err(SpecTestError::DimensionMismatch {
                what: col_name(j),
                expected: n,
                got: col.len(),
            });
        }
    }
    for &v in y.iter() {
        if !v.is_finite() {
            return Err(SpecTestError::NonFinite { what: "y" });
        }
    }
    for col in x_cols.iter() {
        for &v in col.iter() {
            if !v.is_finite() {
                return Err(SpecTestError::NonFinite {
                    what: "a design column",
                });
            }
        }
    }
    Ok((n, k))
}

/// A stable static name for the `j`-th design column (error messages only).
fn col_name(j: usize) -> &'static str {
    match j {
        0 => "design column 0",
        1 => "design column 1",
        2 => "design column 2",
        3 => "design column 3",
        _ => "a design column",
    }
}

/// `true` if some design column is (numerically) constant — the intercept the
/// White / Breusch-Pagan auxiliary regressions need for a centered `R^2`.
pub(crate) fn has_constant(x_cols: &[Vec<f64>]) -> bool {
    x_cols.iter().any(|col| {
        let first = match col.first() {
            Some(&v) => v,
            None => return false,
        };
        col.iter()
            .all(|&v| (v - first).abs() <= first.abs() * 1e-12 + 1e-12)
    })
}

/// `v` multiplied by the power of two that puts its largest magnitude in
/// `[1, 2)`. Only exponents change, so the scaling is exact (an entry more
/// than about `2^1000` below the largest can underflow, as it would in any
/// sum with it). A statistic invariant to rescaling `y` or a design column
/// is therefore unchanged, while its sums of squares can neither overflow
/// nor underflow. A zero vector is returned unchanged; `v` must be finite.
pub(crate) fn pow2_normalized(v: &[f64]) -> Vec<f64> {
    let max_abs = v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    if max_abs == 0.0 || !max_abs.is_finite() {
        return v.to_vec();
    }
    // floor(log2) of a finite positive double lies in [-1074, 1023]; the
    // factor 2^-e is applied in two halves so each stays a normal double.
    let e = max_abs.log2().floor() as i32;
    let s1 = -e / 2;
    let (f1, f2) = (2.0_f64.powi(s1), 2.0_f64.powi(-e - s1));
    v.iter().map(|x| x * f1 * f2).collect()
}

/// Fitted values `yhat_t = y_t - u_t` of an OLS fit.
pub(crate) fn fitted(y: &[f64], fit: &OlsFit) -> Vec<f64> {
    y.iter()
        .zip(fit.residuals.iter())
        .map(|(&yt, &ut)| yt - ut)
        .collect()
}

/// Residual sum of squares of an OLS fit.
pub(crate) fn ssr(fit: &OlsFit) -> f64 {
    fit.residuals.iter().map(|u| u * u).sum()
}

/// The outcome of an auxiliary OLS regression with an intercept: the centered
/// `R^2`, its residual and total sums of squares, and the sample size.
pub(crate) struct AuxFit {
    /// Centered coefficient of determination `1 - SSR/TSS`.
    pub r2: f64,
    /// Residual sum of squares of the auxiliary regression.
    pub ssr: f64,
    /// Total (centered) sum of squares of the auxiliary regressand.
    pub tss: f64,
}

/// Regress `z` on the columns `aux` (which must contain a constant) by OLS and
/// return the centered `R^2` decomposition. `what` names the regression for
/// error messages.
pub(crate) fn aux_regression(
    z: &[f64],
    aux: &[Vec<f64>],
    what: &'static str,
) -> Result<AuxFit, SpecTestError> {
    let n = z.len();
    let m = aux.len();
    if n <= m {
        return Err(SpecTestError::DegreesOfFreedom { what, n, k: m });
    }
    let mean = z.iter().sum::<f64>() / n as f64;
    let tss: f64 = z.iter().map(|&v| (v - mean) * (v - mean)).sum();
    if tss <= 0.0 {
        return Err(SpecTestError::DegenerateResponse { what });
    }
    let fit = ols(z, aux)?;
    let rss = ssr(&fit);
    Ok(AuxFit {
        r2: 1.0 - rss / tss,
        ssr: rss,
        tss,
    })
}

/// Upper-tail p-value `P(F(d1, d2) > x)`: the shared
/// [`tsecon_stats::f_sf`] (upper tail evaluated directly, so small p-values
/// keep their relative accuracy) with its errors in this crate's terms. A NaN
/// statistic is [`SpecTestError::NonFinite`], never a p-value of 1; any other
/// `tsecon-stats` error is [`SpecTestError::Stats`], as everywhere else in
/// the crate.
pub(crate) fn f_test_pvalue(x: f64, d1: f64, d2: f64) -> Result<f64, SpecTestError> {
    f_sf(x, d1, d2).map_err(|e| match e {
        StatsError::Domain { name: "x", .. } => SpecTestError::NonFinite {
            what: "F statistic",
        },
        e => SpecTestError::Stats(e),
    })
}
