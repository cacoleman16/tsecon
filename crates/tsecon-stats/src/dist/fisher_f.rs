//! Fisher-Snedecor F distribution: the p-value helpers for F tests.
//!
//! The one owner of the F tail probabilities in the workspace (ROADMAP §5):
//! every crate that refers a statistic to `F(d1, d2)` calls [`f_sf`] rather
//! than re-deriving the incomplete-beta expression.

use crate::error::StatsError;
use crate::special::beta_inc;

/// Validate the arguments shared by [`f_sf`] and [`f_cdf`]: the degrees of
/// freedom first (as [`crate::chi2_sf`] does), then the statistic.
fn check_args(x: f64, d1: f64, d2: f64) -> Result<(), StatsError> {
    if !(d1 > 0.0 && d1.is_finite()) {
        return Err(StatsError::InvalidParameter {
            name: "d1",
            value: d1,
            requirement: "0 < d1 < inf",
        });
    }
    if !(d2 > 0.0 && d2.is_finite()) {
        return Err(StatsError::InvalidParameter {
            name: "d2",
            value: d2,
            requirement: "0 < d2 < inf",
        });
    }
    if x.is_nan() {
        return Err(StatsError::Domain {
            name: "x",
            value: x,
            requirement: "not NaN",
        });
    }
    Ok(())
}

/// F survival function `P(F > x)` for `F ~ F(d1, d2)` — the p-value of an F
/// test statistic — via the regularized incomplete beta function
/// ([`beta_inc`]):
///
/// ```text
/// SF(x) = I_{d2 / (d2 + d1 x)}(d2 / 2, d1 / 2)
/// ```
///
/// (Abramowitz & Stegun 1964, eq. 26.6.2 with the symmetry
/// `I_x(a, b) = 1 - I_{1-x}(b, a)`). The upper tail is evaluated directly,
/// never as `1 - cdf`, so small p-values keep their relative accuracy: pinned
/// at `1e-12` relative against `scipy.stats.f.sf` down to `1e-200`
/// (`fixtures/f_dist.json`; measured `2e-13`). Two limits, both measured
/// there:
///
/// * For large degrees of freedom the incomplete beta's log-gamma prefactor
///   loses digits: `3e-10` relative at `F(3, 1e5)`.
/// * Where the p-value is near 1 the accuracy is absolute, not relative.
///   `z = d2 / (d2 + d1 x)` is formed in double precision, and for a small
///   `d1` and a statistic near 0 its rounding is magnified: `1e-8` at
///   `F(0.5, 3)`, `x = 3.5e-12`, a p-value of 0.999.
///
/// `d1` and `d2` need not be integers.
///
/// * `x <= 0` (including `-inf`) returns 1; `x = +inf` returns 0.
/// * A NaN statistic is an error, never a p-value of 1: a broken statistic
///   must not come back dressed as "no evidence against the null".
///
/// # Errors
///
/// * [`StatsError::InvalidParameter`] (named `d1` or `d2`) unless both
///   degrees of freedom are finite and positive. Checked first.
/// * [`StatsError::Domain`] named `x` if `x` is NaN. Nothing else raises a
///   `Domain` error with that name, so a caller can match on it and map it to
///   its own "non-finite statistic" error.
/// * [`StatsError::NoConvergence`] if the incomplete-beta continued fraction
///   fails (not observed for valid arguments).
pub fn f_sf(x: f64, d1: f64, d2: f64) -> Result<f64, StatsError> {
    check_args(x, d1, d2)?;
    if x <= 0.0 {
        return Ok(1.0);
    }
    if x == f64::INFINITY {
        return Ok(0.0);
    }
    beta_inc(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * x))
}

/// F cumulative distribution function `P(F <= x)` for `F ~ F(d1, d2)`, via
/// the regularized incomplete beta function:
///
/// ```text
/// CDF(x) = I_{d1 x / (d1 x + d2)}(d1 / 2, d2 / 2) = 1 - SF(x).
/// ```
///
/// Each tail is evaluated from its own incomplete-beta argument, computed
/// directly from `x`. In the lower tail that is `w = d1 x / (d1 x + d2)`, so
/// a small CDF keeps its relative accuracy (pinned at `1e-12` relative
/// against `scipy.stats.f.cdf` down to `1e-100`). In the upper tail, where
/// [`beta_inc`] would itself switch to `1 - I_{1-w}(d2/2, d1/2)`, it is
/// `1 - SF(x)` with `SF` from [`f_sf`] (the identical expression), because
/// `1 - w` formed after rounding `w` loses the digits that `z = d2 / (d2 + d1
/// x)` keeps. SciPy 1.18's `f.cdf`, for one, returns exactly 1 at `F(1, 1)`,
/// `x = 4e19`, where the CDF is `1 - 1e-10` and this function returns it.
///
/// `d1` and `d2` need not be integers.
///
/// * `x <= 0` (including `-inf`) returns 0; `x = +inf` returns 1.
/// * A NaN statistic is an error, as in [`f_sf`].
///
/// # Errors
///
/// As [`f_sf`]: [`StatsError::InvalidParameter`] for invalid degrees of
/// freedom, [`StatsError::Domain`] (named `x`) for a NaN `x`, and
/// [`StatsError::NoConvergence`] if the incomplete beta fails.
pub fn f_cdf(x: f64, d1: f64, d2: f64) -> Result<f64, StatsError> {
    check_args(x, d1, d2)?;
    if x <= 0.0 {
        return Ok(0.0);
    }
    if x == f64::INFINITY {
        return Ok(1.0);
    }
    let (a, b) = (d1 / 2.0, d2 / 2.0);
    let den = d2 + d1 * x;
    // The upper-tail argument, exactly as in `f_sf`.
    let z = d2 / den;
    // Branch on `z`, not `w`: an overflowing `d1 x` (or `den`) leaves `z = 0`,
    // a correct upper-tail argument, where `w` would be NaN or 0.
    if z > (b + 1.0) / (a + b + 2.0) {
        // Lower tail: `w < (a + 1) / (a + b + 2)`, the incomplete beta's own
        // rapidly convergent region, so it does not switch.
        beta_inc(a, b, d1 * x / den)
    } else {
        Ok(1.0 - beta_inc(b, a, z)?)
    }
}
