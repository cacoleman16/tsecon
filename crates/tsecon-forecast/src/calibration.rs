//! Density-forecast calibration: probability integral transforms (PITs)
//! and the tests on them.
//!
//! A predictive distribution `F_t` is *probabilistically calibrated* when
//! its PIT `u_t = F_t(y_t)` is uniform on `[0, 1]`; at the one-step horizon
//! the PITs of a correct forecast are moreover independent (Diebold,
//! Gunther & Tay 1998). Three tests are computed from one PIT sequence:
//!
//! * **Histogram** — Pearson's chi-squared on `bins` equal-width bins,
//!   `chi^2(bins - 1)` under iid uniformity. Valid at one step only.
//! * **Berkowitz (2001)** — transform `z_t = Phi^-1(u_t)`, which is iid
//!   `N(0, 1)` under the one-step null, and fit the Gaussian AR(1)
//!   `z_t - mu = rho (z_{t-1} - mu) + e_t`, `e_t ~ N(0, sigma^2)`, by *exact*
//!   maximum likelihood (the first observation enters with its stationary
//!   variance, as in Berkowitz's paper). `LR3 = 2 [ll(mu, sigma, rho) -
//!   ll(0, 1, 0)] ~ chi^2(3)` tests calibration and independence jointly and
//!   `LR_ind = 2 [ll(mu, sigma, rho) - ll(mu, sigma, 0)] ~ chi^2(1)`
//!   independence alone. At `horizon > 1` the PITs are serially dependent
//!   *under the null*, so the AR(1) leg is dropped and only the marginal
//!   `LR2 = 2 [ll(zbar, s) - ll(0, 1)] ~ chi^2(2)` is reported; its
//!   chi-squared reference still assumes independence, so at `horizon > 1`
//!   prefer the Knüppel test.
//! * **Knüppel (2015)** — a Wald test that the first `R` raw moments of the
//!   standardised PIT match those of the uniform (or, with the normal
//!   transform, of `N(0, 1)`), `W = T dbar' Omega^-1 dbar`. At one step the
//!   PITs are iid uniform under the null, so `Omega` is the moments' *exact*
//!   null covariance `m_{r+s} - m_r m_s` (the LM form) and `W ~ chi^2(R)`.
//!   At `horizon > 1` the PITs are dependent under the null and `Omega` is
//!   the equal-weighted-cosine long-run covariance with `B` cosines
//!   (Lazarus, Lewis, Stock & Watson 2018), read against its fixed-b
//!   reference: `F = W (B - R + 1) / (B R) ~ F(R, B - R + 1)`. This is what
//!   makes it valid for overlapping multi-step forecasts, the case the
//!   other two get wrong. Every extra moment costs a denominator degree of
//!   freedom there, so the multi-step default is `R = 2`.
//!
//! The profile likelihood of the AR(1) is maximised over `rho` alone: for
//! fixed `rho` the GLS mean and the variance have closed forms, and the
//! one-dimensional profile is searched on a grid then refined by golden
//! section, so the fit needs no starting values and cannot stop early.

use tsecon_rng::Stream;
use tsecon_stats::special::inv_norm_cdf;
use tsecon_stats::{chi2_sf, f_sf, ContinuousDist, StatsError, StudentT};

use crate::error::ForecastError;
use crate::hac::wald_statistic;
use crate::scoring::{
    check_ensemble, check_family, check_mixture, check_outcomes, norm_cdf, FamilyParams,
    PredictiveFamily,
};

/// PITs at exactly 0 or 1 have an infinite normal transform; they are
/// clipped to `[PIT_CLIP, 1 - PIT_CLIP]` before it (and counted).
pub const PIT_CLIP: f64 = 1e-12;

const LN_2PI: f64 = 1.837_877_066_409_345_5;

fn invalid(what: &'static str, name: &'static str, value: String, req: &str) -> ForecastError {
    ForecastError::InvalidScoringParam {
        what,
        name,
        value,
        requirement: req.to_string(),
    }
}

/// Distribution function of a parametric family at `y`.
fn family_cdf(
    family: PredictiveFamily,
    y: f64,
    mu: f64,
    sigma: f64,
    df: f64,
) -> Result<f64, ForecastError> {
    if family == PredictiveFamily::LogNormal {
        return Ok(if y <= 0.0 {
            0.0
        } else {
            norm_cdf((y.ln() - mu) / sigma)
        });
    }
    let z = (y - mu) / sigma;
    Ok(match family {
        PredictiveFamily::Normal => norm_cdf(z),
        PredictiveFamily::StudentT => StudentT::new(df)?.cdf(z),
        PredictiveFamily::Logistic => {
            if z >= 0.0 {
                1.0 / (1.0 + (-z).exp())
            } else {
                let e = z.exp();
                e / (1.0 + e)
            }
        }
        PredictiveFamily::Laplace => {
            if z < 0.0 {
                0.5 * z.exp()
            } else {
                1.0 - 0.5 * (-z).exp()
            }
        }
        PredictiveFamily::LogNormal => f64::NAN,
    })
}

/// PITs `F_t(y_t)` of a parametric predictive.
///
/// # Errors
///
/// As [`crate::scoring::log_score_parametric`].
pub fn pit_parametric(
    y: &[f64],
    family: PredictiveFamily,
    params: &FamilyParams<'_>,
) -> Result<Vec<f64>, ForecastError> {
    const WHAT: &str = "pit";
    let n = check_outcomes(y, WHAT)?;
    check_family(WHAT, n, family, params, 0.0)?;
    (0..n)
        .map(|i| {
            let df = params.df.map_or(f64::NAN, |d| d[i]);
            family_cdf(family, y[i], params.loc[i], params.scale[i], df)
        })
        .collect()
}

/// PITs of a normal-mixture predictive, `sum_j w_j Phi((y - mu_j) / s_j)`.
///
/// # Errors
///
/// As [`crate::scoring::log_score_mixture_normal`].
pub fn pit_mixture_normal(
    y: &[f64],
    means: &[Vec<f64>],
    sds: &[Vec<f64>],
    weights: Option<&[Vec<f64>]>,
) -> Result<Vec<f64>, ForecastError> {
    const WHAT: &str = "pit";
    let n = check_outcomes(y, WHAT)?;
    let mix = check_mixture(WHAT, n, means, sds, weights)?;
    Ok((0..n)
        .map(|i| {
            let mut u = 0.0;
            for j in 0..mix.means[i].len() {
                u += mix.weights[i][j] * norm_cdf((y[i] - mix.means[i][j]) / mix.sds[i][j]);
            }
            u.min(1.0)
        })
        .collect())
}

/// PITs of a finite ensemble from the outcome's rank among the members.
///
/// With `b = #{x < y}` and `e = #{x == y}`, the randomised PIT is `(b +
/// V (e + 1)) / (m + 1)` with `V ~ U[0, 1)`, which is exactly uniform when
/// the outcome and the members are exchangeable (the rank histogram made
/// continuous); without randomisation `V = 1/2`, the rank's midpoint. The
/// uniforms come from one Philox stream seeded by `seed`, one per outcome in
/// order, so the result is reproducible.
///
/// # Errors
///
/// [`ForecastError::LengthMismatch`] for ragged input and
/// [`ForecastError::NonFinite`] for a non-finite value.
pub fn pit_ensemble(
    y: &[f64],
    members: &[Vec<f64>],
    randomize: bool,
    seed: u64,
) -> Result<Vec<f64>, ForecastError> {
    const WHAT: &str = "pit";
    let n = check_outcomes(y, WHAT)?;
    let m = check_ensemble(WHAT, n, members, 1, "an ensemble needs at least one member")?;
    let mut stream = Stream::new(seed);
    let denom = m as f64 + 1.0;
    Ok((0..n)
        .map(|i| {
            let (mut below, mut ties) = (0usize, 0usize);
            for &x in &members[i] {
                if x < y[i] {
                    below += 1;
                } else if x == y[i] {
                    ties += 1;
                }
            }
            let v = if randomize { stream.uniform_f64() } else { 0.5 };
            (below as f64 + v * (ties as f64 + 1.0)) / denom
        })
        .collect())
}

/// The space the Knüppel moments are taken in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PitTransform {
    /// `x = sqrt(12) (u - 1/2)`: the standardised uniform, raw moments
    /// `0, 1, 0, 9/5, 0, 27/7` (Knüppel's recommended space).
    Uniform,
    /// `x = Phi^-1(u)`: raw moments `0, 1, 0, 3, 0, 15` of `N(0, 1)`.
    Normal,
}

impl PitTransform {
    /// The transform's name as the Python API spells it.
    pub fn name(&self) -> &'static str {
        match self {
            PitTransform::Uniform => "uniform",
            PitTransform::Normal => "normal",
        }
    }
}

/// Options for [`pit_test`].
#[derive(Debug, Clone, Copy)]
pub struct PitTestOptions {
    /// Forecast horizon `h >= 1` of the PITs (overlapping when `h > 1`).
    pub horizon: usize,
    /// Number of equal-width histogram bins, `>= 2`.
    pub bins: usize,
    /// Number of raw moments `R` in the Knüppel test, `1..=6`; `None` is 4
    /// at `horizon = 1` and 2 otherwise.
    pub moments: Option<usize>,
    /// The space of the Knüppel moments.
    pub transform: PitTransform,
    /// Number of cosines `B` of the Knüppel EWC long-run covariance. `None`
    /// uses the exact null covariance at `horizon = 1` and
    /// `round(0.4 n^(2/3))` (Lazarus et al. 2018) otherwise; `Some(b)` forces
    /// the EWC covariance at any horizon.
    pub ewc_b: Option<usize>,
}

impl Default for PitTestOptions {
    fn default() -> Self {
        PitTestOptions {
            horizon: 1,
            bins: 10,
            moments: None,
            transform: PitTransform::Uniform,
            ewc_b: None,
        }
    }
}

/// The calibration-test report of [`pit_test`].
#[derive(Debug, Clone)]
pub struct PitTestResult {
    /// Number of PITs.
    pub n: usize,
    /// Forecast horizon.
    pub horizon: usize,
    /// Histogram counts per bin.
    pub hist_counts: Vec<usize>,
    /// Pearson chi-squared statistic.
    pub hist_stat: f64,
    /// Its degrees of freedom, `bins - 1`.
    pub hist_df: usize,
    /// Its p-value (valid for independent PITs, i.e. `horizon = 1`).
    pub hist_pvalue: f64,
    /// Berkowitz LR: `LR3` at `horizon = 1`, the marginal `LR2` otherwise.
    pub berkowitz_stat: f64,
    /// Its degrees of freedom (3 or 2).
    pub berkowitz_df: usize,
    /// Its chi-squared p-value.
    pub berkowitz_pvalue: f64,
    /// Fitted mean of the normal-transformed PITs.
    pub berkowitz_mu: f64,
    /// Fitted innovation standard deviation (the marginal standard
    /// deviation at `horizon > 1`).
    pub berkowitz_sigma: f64,
    /// Fitted AR(1) coefficient (`NaN` at `horizon > 1`).
    pub berkowitz_rho: f64,
    /// Maximised exact log-likelihood of the unrestricted fit.
    pub berkowitz_loglik: f64,
    /// Independence LR `2 [ll(mu, sigma, rho) - ll(mu, sigma, 0)]`
    /// (`NaN` at `horizon > 1`).
    pub berkowitz_ind_stat: f64,
    /// Its chi-squared(1) p-value (`NaN` at `horizon > 1`).
    pub berkowitz_ind_pvalue: f64,
    /// Knüppel statistic: the Wald `W` against `chi^2(R)` with the null
    /// covariance, the fixed-b `F = W (B - R + 1) / (B R)` with the EWC one.
    pub knuppel_stat: f64,
    /// Its (numerator) degrees of freedom, `R`.
    pub knuppel_df: usize,
    /// The F reference's denominator degrees of freedom `B - R + 1`
    /// (`None` for the chi-squared reference of the null covariance).
    pub knuppel_df_denom: Option<usize>,
    /// Its p-value.
    pub knuppel_pvalue: f64,
    /// Sample raw moments of the transformed PITs, `r = 1..R`.
    pub knuppel_moments: Vec<f64>,
    /// The moments a calibrated forecast would have.
    pub knuppel_target: Vec<f64>,
    /// Number of EWC cosines `B` (`None` with the null covariance).
    pub knuppel_ewc_b: Option<usize>,
    /// The space of the Knüppel moments.
    pub transform: PitTransform,
    /// PITs clipped to `[PIT_CLIP, 1 - PIT_CLIP]` before the normal
    /// transform.
    pub n_clipped: usize,
}

/// `Phi^-1(u)` computed from the nearer tail, so PITs close to one keep
/// their precision; `u` must already be clipped into `(0, 1)`.
fn probit(u: f64) -> Result<f64, ForecastError> {
    Ok(if u > 0.5 {
        -inv_norm_cdf(1.0 - u)?
    } else {
        inv_norm_cdf(u)?
    })
}

/// Exact Gaussian AR(1) profile log-likelihood at `rho`, with the GLS mean
/// and the ML variance concentrated out. Returns `(loglik, mu, sigma2)`.
fn ar1_profile(z: &[f64], rho: f64) -> (f64, f64, f64) {
    let n = z.len();
    let nf = n as f64;
    let one_m_r2 = 1.0 - rho * rho;
    let mut num = one_m_r2 * z[0];
    for t in 1..n {
        num += (1.0 - rho) * (z[t] - rho * z[t - 1]);
    }
    let den = one_m_r2 + (nf - 1.0) * (1.0 - rho) * (1.0 - rho);
    let mu = num / den;
    let e0 = z[0] - mu;
    let mut ss = one_m_r2 * e0 * e0;
    for t in 1..n {
        let e = z[t] - mu - rho * (z[t - 1] - mu);
        ss += e * e;
    }
    let sigma2 = ss / nf;
    let ll = -0.5 * nf * (LN_2PI + sigma2.ln() + 1.0) + 0.5 * one_m_r2.ln();
    (ll, mu, sigma2)
}

/// Maximise the exact AR(1) profile over `rho` in `(-1, 1)`: a grid at
/// spacing 0.01 (which contains `rho = 0`), then golden section on the
/// bracketing cell to `1e-12`.
fn ar1_mle(z: &[f64]) -> (f64, f64, f64, f64) {
    const EDGE: f64 = 1.0 - 1e-9;
    let mut best_rho = 0.0;
    let mut best_ll = ar1_profile(z, 0.0).0;
    for i in -99i32..=99 {
        let r = f64::from(i) / 100.0;
        let ll = ar1_profile(z, r).0;
        if ll > best_ll {
            best_ll = ll;
            best_rho = r;
        }
    }
    let (mut a, mut b) = ((best_rho - 0.01).max(-EDGE), (best_rho + 0.01).min(EDGE));
    let g = 0.5 * (5f64.sqrt() - 1.0);
    let mut c = b - g * (b - a);
    let mut d = a + g * (b - a);
    let mut fc = ar1_profile(z, c).0;
    let mut fd = ar1_profile(z, d).0;
    while b - a > 1e-12 {
        if fc > fd {
            b = d;
            d = c;
            fd = fc;
            c = b - g * (b - a);
            fc = ar1_profile(z, c).0;
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + g * (b - a);
            fd = ar1_profile(z, d).0;
        }
    }
    let r = 0.5 * (a + b);
    let (ll, mu, s2) = ar1_profile(z, r);
    if ll >= best_ll {
        (r, ll, mu, s2)
    } else {
        let (ll0, mu0, s20) = ar1_profile(z, best_rho);
        (best_rho, ll0, mu0, s20)
    }
}

/// The p-value `P(F(d1, d2) > x)` of the Knüppel fixed-b F statistic: the
/// shared [`tsecon_stats::f_sf`], which evaluates the upper tail directly so
/// small p-values stay accurate, with its errors in this crate's terms. A NaN
/// statistic is [`ForecastError::NonFinite`], never a p-value of 1; any other
/// `tsecon-stats` error is [`ForecastError::Stats`].
fn knuppel_f_pvalue(x: f64, d1: f64, d2: f64) -> Result<f64, ForecastError> {
    f_sf(x, d1, d2).map_err(|e| match e {
        StatsError::Domain {
            name: "x", value, ..
        } => ForecastError::NonFinite {
            what: "pit_test (the Knüppel F statistic)",
            index: 0,
            value,
        },
        e => ForecastError::Stats(e),
    })
}

/// Raw moment `E[x^r]` of the standardised uniform (`Uniform`) or the
/// standard normal (`Normal`).
fn target_moment(transform: PitTransform, r: usize) -> f64 {
    if r % 2 == 1 {
        return 0.0;
    }
    match transform {
        // x = sqrt(12)(u - 1/2) ~ U(-sqrt 3, sqrt 3): E x^r = 3^(r/2)/(r+1).
        PitTransform::Uniform => 3f64.powi((r / 2) as i32) / (r as f64 + 1.0),
        // (r - 1)!! for even r.
        PitTransform::Normal => (1..r).step_by(2).map(|k| k as f64).product(),
    }
}

/// Calibration tests on a PIT sequence: the histogram chi-squared, the
/// Berkowitz likelihood ratio, and the Knüppel raw-moment test.
///
/// # Errors
///
/// [`ForecastError::NonFinite`] for a non-finite PIT,
/// [`ForecastError::SeriesTooShort`] for fewer than 10 PITs,
/// [`ForecastError::InvalidScoringParam`] for a PIT outside `[0, 1]` or
/// invalid options, and
/// [`ForecastError::SingularWaldCovariance`] when the moment covariance is
/// singular (e.g. a constant PIT sequence).
pub fn pit_test(pit: &[f64], opts: &PitTestOptions) -> Result<PitTestResult, ForecastError> {
    const WHAT: &str = "pit_test";
    let n = pit.len();
    crate::validate::check_finite(pit, WHAT)?;
    if n < 10 {
        return Err(ForecastError::SeriesTooShort {
            what: WHAT,
            n,
            needed: 10,
        });
    }
    for &u in pit {
        if !(0.0..=1.0).contains(&u) {
            return Err(invalid(
                WHAT,
                "pit",
                format!("{u}"),
                "a PIT is a probability, F(y), so it must lie in [0, 1]; compute PITs \
                 with tsecon.pit",
            ));
        }
    }
    if opts.horizon == 0 {
        return Err(invalid(
            WHAT,
            "horizon",
            "0".into(),
            "the forecast horizon is at least 1",
        ));
    }
    if opts.bins < 2 || opts.bins > n {
        return Err(invalid(
            WHAT,
            "bins",
            format!("{}", opts.bins),
            "the histogram needs 2 <= bins <= the number of PITs",
        ));
    }
    let r_max = opts
        .moments
        .unwrap_or(if opts.horizon == 1 { 4 } else { 2 });
    if !(1..=6).contains(&r_max) {
        return Err(invalid(
            WHAT,
            "moments",
            format!("{r_max}"),
            "the Knüppel test uses between 1 and 6 raw moments (the default is 4 at one \
             step, 2 at longer horizons)",
        ));
    }
    let ewc_b = match opts.ewc_b {
        Some(b) => Some(b),
        None if opts.horizon == 1 => None,
        None => Some(tsecon_hac::ewc_default_b(n)),
    };
    if let Some(b) = ewc_b {
        if b < r_max || b > n - 1 {
            return Err(invalid(
                WHAT,
                "ewc_b",
                format!("{b}"),
                &format!(
                    "the fixed-b F reference F(R, B - R + 1) needs R = {r_max} <= B <= n - 1 = \
                     {}; pass fewer moments or more PITs",
                    n - 1
                ),
            ));
        }
    }
    let nf = n as f64;

    // ---- histogram ---------------------------------------------------
    let mut counts = vec![0usize; opts.bins];
    for &u in pit {
        let b = ((u * opts.bins as f64).floor() as usize).min(opts.bins - 1);
        counts[b] += 1;
    }
    let expected = nf / opts.bins as f64;
    let hist_stat: f64 = counts
        .iter()
        .map(|&c| {
            let d = c as f64 - expected;
            d * d / expected
        })
        .sum();
    let hist_df = opts.bins - 1;
    let hist_pvalue = chi2_sf(hist_stat, hist_df as f64)?;

    // ---- Berkowitz -----------------------------------------------------
    let mut n_clipped = 0usize;
    let mut z = Vec::with_capacity(n);
    for &u in pit {
        let c = u.clamp(PIT_CLIP, 1.0 - PIT_CLIP);
        if c != u {
            n_clipped += 1;
        }
        z.push(probit(c)?);
    }
    let ss0: f64 = z.iter().map(|v| v * v).sum();
    let ll_null = -0.5 * nf * LN_2PI - 0.5 * ss0;
    let zbar = z.iter().sum::<f64>() / nf;
    let s2_iid = z.iter().map(|v| (v - zbar) * (v - zbar)).sum::<f64>() / nf;
    let ll_iid = -0.5 * nf * (LN_2PI + s2_iid.ln() + 1.0);
    let (b_stat, b_df, b_mu, b_sigma, b_rho, b_ll, ind_stat, ind_p);
    if opts.horizon == 1 {
        let (rho, ll, mu, s2) = ar1_mle(&z);
        b_stat = (2.0 * (ll - ll_null)).max(0.0);
        b_df = 3;
        b_mu = mu;
        b_sigma = s2.sqrt();
        b_rho = rho;
        b_ll = ll;
        ind_stat = (2.0 * (ll - ll_iid)).max(0.0);
        ind_p = chi2_sf(ind_stat, 1.0)?;
    } else {
        b_stat = (2.0 * (ll_iid - ll_null)).max(0.0);
        b_df = 2;
        b_mu = zbar;
        b_sigma = s2_iid.sqrt();
        b_rho = f64::NAN;
        b_ll = ll_iid;
        ind_stat = f64::NAN;
        ind_p = f64::NAN;
    }
    let b_p = chi2_sf(b_stat, b_df as f64)?;

    // ---- Knüppel -----------------------------------------------------
    let target: Vec<f64> = (1..=r_max)
        .map(|r| target_moment(opts.transform, r))
        .collect();
    // Moment contributions d_{t,r} = x_t^r - m_r, stored by column.
    let mut cols = vec![Vec::with_capacity(n); r_max];
    for (&u, &zn) in pit.iter().zip(z.iter()) {
        let x = match opts.transform {
            PitTransform::Uniform => 12f64.sqrt() * (u - 0.5),
            PitTransform::Normal => zn,
        };
        let mut p = 1.0;
        for (col, &m) in cols.iter_mut().zip(target.iter()) {
            p *= x;
            col.push(p - m);
        }
    }
    let dbar: Vec<f64> = cols.iter().map(|c| c.iter().sum::<f64>() / nf).collect();
    let (k_stat, k_p, df_denom) = match ewc_b {
        None => {
            // Exact null covariance m_{r+s} - m_r m_s of iid uniform PITs.
            let omega: Vec<Vec<f64>> = (1..=r_max)
                .map(|r| {
                    (1..=r_max)
                        .map(|s| {
                            target_moment(opts.transform, r + s)
                                - target_moment(opts.transform, r)
                                    * target_moment(opts.transform, s)
                        })
                        .collect()
                })
                .collect();
            let w = wald_statistic(&omega, &dbar, n)?;
            (w, chi2_sf(w, r_max as f64)?, None)
        }
        Some(b) => {
            let demeaned: Vec<Vec<f64>> = cols
                .iter()
                .zip(dbar.iter())
                .map(|(c, &m)| c.iter().map(|v| v - m).collect())
                .collect();
            let flat = tsecon_hac::ewc_lrv_matrix(&demeaned, b)?;
            let omega: Vec<Vec<f64>> = flat.chunks(r_max).map(<[f64]>::to_vec).collect();
            let w = wald_statistic(&omega, &dbar, n)?;
            let d2 = b - r_max + 1;
            let f = w * d2 as f64 / (b as f64 * r_max as f64);
            (f, knuppel_f_pvalue(f, r_max as f64, d2 as f64)?, Some(d2))
        }
    };
    let moments: Vec<f64> = dbar.iter().zip(target.iter()).map(|(d, t)| d + t).collect();

    Ok(PitTestResult {
        n,
        horizon: opts.horizon,
        hist_counts: counts,
        hist_stat,
        hist_df,
        hist_pvalue,
        berkowitz_stat: b_stat,
        berkowitz_df: b_df,
        berkowitz_pvalue: b_p,
        berkowitz_mu: b_mu,
        berkowitz_sigma: b_sigma,
        berkowitz_rho: b_rho,
        berkowitz_loglik: b_ll,
        berkowitz_ind_stat: ind_stat,
        berkowitz_ind_pvalue: ind_p,
        knuppel_stat: k_stat,
        knuppel_df: r_max,
        knuppel_df_denom: df_denom,
        knuppel_pvalue: k_p,
        knuppel_moments: moments,
        knuppel_target: target,
        knuppel_ewc_b: ewc_b,
        transform: opts.transform,
        n_clipped,
    })
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    /// The Knüppel p-value goes through the shared `tsecon_stats::f_sf`, but a
    /// NaN statistic must still come back as this crate's `NonFinite` naming
    /// `pit_test`, never as a p-value of 1 ("no evidence against calibration").
    #[test]
    fn knuppel_f_pvalue_keeps_the_nan_error_and_the_limits() {
        let nan = knuppel_f_pvalue(f64::NAN, 2.0, 9.0);
        assert!(
            matches!(
                nan,
                Err(ForecastError::NonFinite {
                    what: "pit_test (the Knüppel F statistic)",
                    index: 0,
                    ..
                })
            ),
            "{nan:?}"
        );
        assert_eq!(knuppel_f_pvalue(0.0, 2.0, 9.0), Ok(1.0));
        assert_eq!(knuppel_f_pvalue(-1.0, 2.0, 9.0), Ok(1.0));
        assert_eq!(knuppel_f_pvalue(f64::INFINITY, 2.0, 9.0), Ok(0.0));
        // Bit for bit the shared function on an ordinary statistic.
        assert_eq!(
            knuppel_f_pvalue(3.7, 4.0, 12.0),
            Ok(f_sf(3.7, 4.0, 12.0).expect("valid arguments"))
        );
    }
}
