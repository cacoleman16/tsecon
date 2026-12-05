# Model card — Probabilistic forecast evaluation

**Family:** `crps`, `log_score`, `quantile_score`, `interval_score`,
`energy_score`, `variogram_score`, `pit`, `pit_test`, `reliability_diagram`

A point forecast is graded by its error. A density, quantile or ensemble
forecast needs more: a score that rewards the forecaster only for reporting
what it actually believes (a *proper* score), and a test of whether the
stated probabilities come true at the stated rates (*calibration*). This
family supplies both, for every form a forecast takes in this library:
a closed-form predictive (ARIMA, GARCH, a Gaussian VAR), the normal mixture
of a Bayesian model's posterior draws, or a raw ensemble of draws or
simulated paths.

| Function | Role |
|----------|------|
| `crps` | Continuous ranked probability score: closed form, normal mixture or ensemble (fair, threshold-weighted) |
| `log_score` | Logarithmic score `-ln f(y)` |
| `quantile_score` | Pinball loss of a quantile grid, with monotone rearrangement |
| `interval_score` | Interval score of central intervals, with Kupiec/Christoffersen coverage tests |
| `energy_score` | Multivariate CRPS of joint or path ensembles |
| `variogram_score` | Pairwise-dependence score of joint or path ensembles |
| `pit` | Probability integral transforms (randomized rank PITs for ensembles) |
| `pit_test` | Histogram, Berkowitz and Knüppel calibration tests |
| `reliability_diagram` | CORP reliability diagram and the MCB − DSC + UNC decomposition |

Every score is **negatively oriented**: lower is better, for all of them.

## What it estimates

- **`crps(y, loc, scale, dist=..., ensemble=..., estimator=..., lower=..., upper=...)`**
  — `CRPS(F, y) = E|X − y| − ½E|X − X′|` per outcome. It is on the scale of
  `y` and collapses to the absolute error for a point forecast, so it is
  directly comparable with an MAE. Closed forms for the normal, Student-t,
  logistic, Laplace and lognormal (Jordan, Krüger & Lerch 2019) and for the
  normal mixture (Grimit et al. 2006). For an `n × m` ensemble, three
  estimators, all computed from the sorted members in `O(m log m)`:
  `"nrg"` is the exact CRPS of the empirical distribution; `"fair"` (the
  default; Ferro 2014) divides the spread term by `m(m − 1)` instead of
  `m²` and is unbiased for the CRPS of the distribution the members were
  drawn from; `"pwm"` is algebraically equal to `"fair"`. With `lower`
  and/or `upper` it is the **threshold-weighted CRPS** on that region
  (chaining function `v(z) = min(max(z, lower), upper)`; Gneiting & Ranjan
  2011, Allen, Ginsbourger & Ziegel 2023), the proper way to evaluate a
  tail — growth-at-risk, a downside VaR region — without rewarding a
  forecaster for moving mass out of it.
- **`log_score`** — `−ln f(y)`, the only local strictly proper score. For a
  normal mixture it is the mixture-of-parameters estimator of Krüger,
  Lerch, Thorarinsdottir & Gneiting (2021) when each posterior draw carries
  a conditional mean and standard deviation. For raw draws it is a Gaussian
  kernel density with Silverman's bandwidth (the `scoringrules` convention),
  accumulated by log-sum-exp.
- **`quantile_score(y, quantiles, levels)`** — the pinball loss
  `(1{y < q} − τ)(q − y)` per level. `crps_approx` (twice the mean) tracks the
  mean CRPS on a fine, evenly spaced level grid. Crossed quantiles are sorted
  first (Chernozhukov, Fernández-Val & Galichon 2010), which never increases
  the loss.
- **`interval_score(y, lower, upper, alpha)`** — `(u − l) + (2/α)(l − y)1{y < l}
  + (2/α)(y − u)1{y > u}` (Gneiting & Raftery 2007, eq. 43), with the
  empirical coverage and the Kupiec / Christoffersen likelihood ratios on the
  miss sequence. They are computed by the same function as `var_backtest`'s,
  so the two never disagree.
- **`energy_score` / `variogram_score`** — for `n × d` outcomes and
  `n × m × d` ensembles (several variables jointly, or one variable's path
  over `d` horizons). The energy score `E‖X − y‖ − ½E‖X − X′‖` is the
  multivariate CRPS. The variogram score of order `p` (Scheuerer & Hamill
  2015) compares the forecast's pairwise variogram `E|X_i − X_j|^p` with the
  outcome's, so it detects a wrong correlation that the energy score
  barely registers (Pinson & Tastu 2013).
- **`pit`** — `u_t = F_t(y_t)`. For an ensemble, the outcome's rank:
  `(b + V(e + 1))/(m + 1)` with `b` members below, `e` tied and
  `V ~ U(0, 1)` from a seeded Philox stream (Czado, Gneiting & Held 2009),
  exactly uniform for a calibrated ensemble.
- **`pit_test(pit, horizon=1)`** — three tests of `u_t ~ U(0, 1)`:
  Pearson's chi-squared on `bins` bins; Berkowitz's (2001) likelihood ratio on
  `z_t = Φ⁻¹(u_t)` (at one step the exact-likelihood Gaussian AR(1), so
  `LR3` tests mean, variance and independence jointly; at `h > 1` the
  marginal `LR2`); and Knüppel's (2015) Wald test on the first `R` raw
  moments of `√12(u − ½)` (or of `z`). The Knüppel covariance is the
  **exact null covariance** at one step (the PITs are iid uniform under the
  null) and the **equal-weighted-cosine long-run covariance with a fixed-b
  F reference** (Lazarus, Lewis, Stock & Watson 2018) at `h > 1`, where the
  PITs of a correct forecast are serially dependent.
- **`reliability_diagram(forecast, outcome)`** — the CORP approach of
  Dimitriadis, Gneiting & Jordan (2021): the calibration curve
  `E[Y | forecast]` is the isotonic (pool-adjacent-violators) regression of
  the outcome on the forecast. That is the nonparametric MLE of a
  non-decreasing curve, with no bins to choose. It gives the exact
  decomposition `score = MCB − DSC + UNC` of the Brier score (or squared
  error). For binary outcomes, consistency resampling
  `y* ~ Bernoulli(forecast)` gives pointwise bands and a calibration test.

## Assumptions

- **Orientation and propriety.** All scores are proper; the CRPS, log,
  quantile, interval, energy and variogram scores are *strictly* proper for
  their targets. The threshold-weighted CRPS is proper. An indicator-weighted
  *log* score is not, and is not offered.
- **`"fair"` assumes exchangeable draws.** Its unbiasedness is for members
  drawn independently from one predictive. MCMC draws are autocorrelated:
  the estimator stays consistent, but its small-`m` correction is then an
  approximation.
- **One-step PITs are independent under the null; multi-step PITs are not.**
  The histogram test and Berkowitz's `LR2` keep iid references at `h > 1`
  and over-reject there (measured below). Read the Knüppel test at `h > 1`.
- **Parameter estimation error is ignored.** All the PIT tests treat the
  predictive as known. For densities from a model estimated in the same
  sample, the tests are approximate; Rossi & Sekhposyan (2019) is the
  estimation-robust version and is not built yet.
- **CORP resampling assumes conditionally independent outcomes.** The bands
  and `mcb_pvalue` are one-step diagnostics; overlapping multi-step event
  forecasts violate them.

## When to use

| Question | Use |
|---|---|
| Rank density forecasts from different models | `crps` (robust, on the scale of `y`); `log_score` alongside it, not instead |
| Is the difference in scores significant? | Pass the per-outcome scores to `gw_test`, `spa_test` or `model_confidence_set` as loss series |
| Score posterior or bootstrap draws | `crps(y, ensemble=draws)` with the default `"fair"`; with per-draw means and sds, the normal mixture is exact |
| Evaluate the left tail only (growth-at-risk) | `crps(..., ensemble=draws, upper=threshold)` |
| Score a quantile grid (`quantile_regression`, `growth_at_risk`) | `quantile_score` |
| Score prediction intervals (`conformal_forecast`, ARIMA bands) | `interval_score` |
| Score joint forecasts across variables or horizons | `energy_score` and `variogram_score` together |
| Is the density calibrated, one step ahead? | `pit` then `pit_test` (all three tests valid) |
| Is the density calibrated, `h` steps ahead? | `pit_test(..., horizon=h)` and read `knuppel_*` |
| Are event probabilities (recession, rate hike) calibrated? | `reliability_diagram` |

## Key arguments and defaults

| Argument | Default | Meaning |
|---|---|---|
| `dist` | inferred | `"normal"`, or `"mixture_normal"` for 2-D `loc`, or `"ensemble"` with `ensemble=` |
| `loc`, `scale`, `df` | — | floats (broadcast) or one per outcome; n × K for a mixture |
| `estimator` | `"fair"` | `"fair"`, `"nrg"`, `"pwm"` (ensembles only) |
| `lower`, `upper` | None | threshold-weighting region (ensembles only) |
| `bandwidth` | Silverman | kernel bandwidth of an ensemble's log score |
| `randomize`, `seed` | True, 0 | randomized rank PIT for ensembles |
| `rearrange` | True | sort crossed quantiles before scoring |
| `p`, `weights` | 0.5, ones | variogram order and pair weights |
| `horizon` | 1 | PIT horizon; `> 1` switches Knüppel to the EWC fixed-b covariance |
| `moments` | 4 at h = 1, 2 beyond | Knüppel moment count `R` |
| `ewc_b` | `round(0.4 n^(2/3))` at h > 1 | EWC cosines `B`; an integer forces EWC at any horizon |
| `n_boot` | 1000 binary, else 0 | CORP consistency resamples |

`moments` defaults to 2 at `h > 1` because each moment costs the
`F(R, B − R + 1)` reference a denominator degree of freedom. With the
default `B = 14` at n = 200, `R = 4` measured both worse size (0.112 vs 0.082)
and less power (0.377 vs 0.561) than `R = 2`.

## How to read the output

- Scores come back per outcome. Average them for a ranking. Pass the series
  themselves to a predictive-ability test: two mean CRPS that differ in the
  third decimal may or may not be distinguishable.
- `pit_test`'s `berkowitz_mu` and `berkowitz_sigma` say *how* a density is
  off. `sigma > 1` means the realized `z` are more dispersed than the
  forecast claimed, so the forecast is too narrow; `sigma < 1` means it is
  too wide; `mu ≠ 0` means it is biased. `knuppel_moments` against
  `knuppel_target` says the same in moment terms (the second moment of
  `√12(u − ½)` is 1 for a calibrated forecast, larger when it is too narrow).
- `knuppel_covariance` reports which covariance was used (`"null"` or
  `"ewc"`). `knuppel_df_denom` is `None` for the chi-squared reference.
- `reliability_diagram`: a recalibrated curve below the diagonal at high
  forecasts means overconfidence. `mcb` is what recalibration would save
  and `dsc` is the skill the ranking carries. A *calibrated* forecast still
  shows a small positive `mcb` in finite samples (the isotonic fit adapts to
  noise); `mcb_pvalue` is the test of whether it is more than that.

## Failure modes

- **The log score punishes a missed tail without bound.** One outcome in a
  region the forecast gave near-zero density can dominate a mean log score.
  This is why it is strictly local, and also why it should be read beside
  the CRPS.
- **Kernel log scores of small ensembles are biased in the tails.** With
  draws that carry a conditional mean and standard deviation, use the normal
  mixture instead.
- **`"nrg"` on a small ensemble favours under-dispersed ensembles.** Its
  spread term is biased low by `E|X − X′|/(2m)` (measured below). Rankings of
  ensembles of different sizes are only comparable under `"fair"`.
- **Residual over-rejection of Knüppel at short multi-step samples.** 0.082
  at n = 200 for `h = 4` (nominal 0.05), falling to 0.056 at n = 400. Treat a
  p-value near 0.05 at small n as weak evidence.
- **Too few observations for the EWC reference.** `ewc_b` must satisfy
  `R ≤ B ≤ n − 1`; the call refuses otherwise and says so.
- **Lognormal outcomes at or below zero** have zero density: `log_score`
  returns `inf`, the CRPS stays finite, and `pit` returns 0.

## Validated against

Every number is pinned in `crates/tsecon-forecast/tests/scoring_golden.rs`
and re-pinned through the bindings in
`bindings/python/tests/test_scoring.py`, both against
`fixtures/scoring.json`. The generator, `fixtures/generate_scoring_fixtures.py`,
never imports tsecon.

Tolerances are the ones the Rust golden test asserts.

| Callable | Reference | Pinned at |
|---|---|---|
| `crps` closed forms | `scoringrules` 0.12; the CRPS definition integrated by `scipy.integrate.quad` (independent of every closed form); `properscoring` for the normal | 1e-12 vs scoringrules, 1e-11 vs quadrature (quadrature vs scoringrules: ≤ 7.3e-13) |
| `crps` lognormal, y ≤ 0 | quadrature alone (scoringrules returns NaN outside the support) | 1e-11 |
| `crps` mixture | `scoringrules` `crps_mixnorm`; quadrature | 1e-12; 1e-11 |
| `crps` ensembles | `scoringrules` `crps_ensemble` (nrg, fair, pwm), `twcrps_ensemble`; `properscoring` | 1e-13 |
| `log_score` | `scoringrules` `logs_*`, `logs_ensemble` (and its Silverman bandwidth); `−scipy.stats.<dist>.logpdf`; SciPy `logsumexp` | 1e-12 |
| `pit` | `scipy.stats.<dist>.cdf`; a NumPy rank count (midpoint); rank bounds and seed reproduction (randomized) | 1e-13; 1e-15 |
| `quantile_score` | `scoringrules` `quantile_score`, raw and rearranged | 1e-14 |
| `interval_score` | `scoringrules` `interval_score`; NumPy Kupiec/Christoffersen | 1e-14; LRs and p-values 1e-12 |
| `pit_test` histogram | `scipy.stats.chisquare` | exact counts; statistic 1e-11 |
| `pit_test` Berkowitz | the exact AR(1) profile likelihood maximised by `scipy.optimize.minimize_scalar` (xatol 1e-13, grid-guarded); statsmodels `ARIMA(1,0,0)` as a second optimizer | log-likelihood 1e-11, ρ 1e-7; log-likelihood ≥ statsmodels' on every case (higher by 0.8e-8 to 5.6e-8), ρ within 1e-4 of it |
| `pit_test` Knüppel | NumPy transcription of the null and EWC covariances, `scipy.stats.chi2.sf` / `f.sf` | statistic 1e-9 relative, p-value 1e-10 |
| `energy_score`, `variogram_score` | `scoringrules` `es_ensemble`, `vs_ensemble` (both estimators, weighted) | 1e-13; 1e-12 |
| `reliability_diagram` | scikit-learn `IsotonicRegression` (ties pooled); the decomposition from its definition | 1e-13 |

### Measured size and power

Seeded Monte Carlo in `crates/tsecon-forecast/tests/scoring_properties.rs`
(`cargo test --release -p tsecon-forecast --test scoring_properties --
--nocapture` prints these). Rejection rates at 5%.

**PIT tests, one step, n = 200** (2000 replications for size, 1000 for power):

| Design | Histogram | Berkowitz LR3 | Knüppel (R = 4, null covariance) |
|---|---|---|---|
| Calibrated (size) | 0.0545 | 0.0575 | 0.0535 |
| Forecast 30% too narrow (power) | 0.8820 | 0.9960 | 0.9880 |

**PIT tests, four steps** (overlapping, MA(3)-dependent PITs of a correct
forecast; 2000 replications):

| Design | Histogram | Berkowitz LR2 | Knüppel R = 2 (default) | Knüppel R = 4 |
|---|---|---|---|---|
| n = 200, size | 0.2830 | 0.4145 | 0.0815 | 0.1120 |
| n = 400, size | — | — | 0.0555 | — |
| n = 200, 30% too narrow (power, 1000 reps) | — | — | 0.5610 | 0.3770 |

For comparison, a NumPy prototype of the design the roadmap first
specified (Bartlett HAC with six lags, chi-squared reference, R = 4)
measured 0.21 at n = 200, h = 4 (4000 replications). That gap is why the
multi-step covariance is EWC with fixed-b critical values.

**Fair versus nrg CRPS** (4000 outcomes, ensembles of m = 5 draws from the
predictive itself): closed-form mean CRPS 0.5529, `fair` 0.5541, `nrg`
0.6676. The theoretical `nrg` bias `1/(m√π)` = 0.1128; measured 0.1147.

**CORP calibration test** (n = 300, 400 replications, 199 resamples each):
size 0.0425; power 0.9675 against forecasts pushed 60% further from ½.

**Thread invariance**: `energy_score` and the CORP bands and p-value are
bit-identical on 1 and 4 threads.

## References

- Allen, S., Ginsbourger, D. & Ziegel, J. (2023). Evaluating forecasts for
  high-impact events using transformed kernel scores. *SIAM/ASA JUQ* 11.
- Berkowitz, J. (2001). Testing density forecasts, with applications to risk
  management. *JBES* 19, 465–474.
- Chernozhukov, V., Fernández-Val, I. & Galichon, A. (2010). Quantile and
  probability curves without crossing. *Econometrica* 78, 1093–1125.
- Czado, C., Gneiting, T. & Held, L. (2009). Predictive model assessment for
  count data. *Biometrics* 65, 1254–1261.
- Dimitriadis, T., Gneiting, T. & Jordan, A. (2021). Stable reliability
  diagrams for probabilistic classifiers. *PNAS* 118, e2016191118.
- Ferro, C. (2014). Fair scores for ensemble forecasts. *QJRMS* 140,
  1917–1923.
- Gneiting, T. & Raftery, A. (2007). Strictly proper scoring rules,
  prediction, and estimation. *JASA* 102, 359–378.
- Gneiting, T. & Ranjan, R. (2011). Comparing density forecasts using
  threshold- and quantile-weighted scoring rules. *JBES* 29, 411–422.
- Grimit, E., Gneiting, T., Berrocal, V. & Johnson, N. (2006). The continuous
  ranked probability score for circular variables and its application to
  mesoscale forecast ensemble verification. *QJRMS* 132, 2925–2942.
- Jordan, A., Krüger, F. & Lerch, S. (2019). Evaluating probabilistic
  forecasts with scoringRules. *Journal of Statistical Software* 90(12).
- Knüppel, M. (2015). Evaluating the calibration of multi-step-ahead
  density forecasts using raw moments. *JBES* 33, 270–281.
- Krüger, F., Lerch, S., Thorarinsdottir, T. & Gneiting, T. (2021).
  Predictive inference based on Markov chain Monte Carlo output.
  *International Statistical Review* 89, 274–301.
- Lazarus, E., Lewis, D., Stock, J. & Watson, M. (2018). HAR inference:
  recommendations for practice. *JBES* 36, 541–559.
- Pinson, P. & Tastu, J. (2013). Discrimination ability of the energy score.
  DTU technical report.
- Scheuerer, M. & Hamill, T. (2015). Variogram-based proper scoring rules for
  probabilistic forecasts of multivariate quantities. *MWR* 143, 1321–1334.

## Runnable example

```python
import numpy as np
import tsecon

# An AR(1) and three one-step density forecasts of it: the true predictive,
# one 40% too confident, and 200 draws from the true predictive.
rng = np.random.default_rng(0)
n, phi = 400, 0.7
y = np.zeros(n + 1)
for t in range(1, n + 1):
    y[t] = phi * y[t - 1] + rng.standard_normal()
mean, yt = phi * y[:-1], y[1:]

good = tsecon.crps(yt, mean, 1.0)
narrow = tsecon.crps(yt, mean, 0.6)
draws = mean[:, None] + rng.standard_normal((n, 200))
ens = tsecon.crps(yt, ensemble=draws)                 # fair estimator
print(f"mean CRPS  true {good.mean():.4f}  narrow {narrow.mean():.4f}  200 draws {ens.mean():.4f}")
# mean CRPS  true 0.5598  narrow 0.5877  200 draws 0.5588
print(f"mean log score  true {tsecon.log_score(yt, mean, 1.0).mean():.4f}"
      f"  narrow {tsecon.log_score(yt, mean, 0.6).mean():.4f}")
# mean log score  true 1.4147  narrow 1.7853

# Is the CRPS gap significant? Score series are loss series, so the
# Giacomini-White test (or spa_test / model_confidence_set) takes them as is.
gw = tsecon.gw_test(narrow, good)
print(f"GW on the CRPS: stat {gw['gw_stat']:.2f}, p = {gw['p_value']:.2g}")
# GW on the CRPS: stat 32.20, p = 1.4e-08

# Calibration: PITs and the three tests.
for name, sd in (("true", 1.0), ("narrow", 0.6)):
    r = tsecon.pit_test(tsecon.pit(yt, mean, sd))
    print(f"{name:6s} hist p {r['hist_pvalue']:.3f}  Berkowitz p {r['berkowitz_pvalue']:.3g}"
          f"  Knuppel p {r['knuppel_pvalue']:.3g}  sigma {r['berkowitz_sigma']:.3f}")
# true   hist p 0.887  Berkowitz p 0.905  Knuppel p 0.462  sigma 0.995
# narrow hist p 0.000  Berkowitz p 4.4e-64  Knuppel p 1.37e-58  sigma 1.658

# A 90% interval and its coverage.
iv = tsecon.interval_score(yt, mean - 1.645 * 0.6, mean + 1.645 * 0.6, 0.1)
print(f"narrow 90% interval: coverage {iv['coverage']:.3f}, Kupiec p {iv['p_uc']:.2g}, score {iv['mean']:.3f}")
# narrow 90% interval: coverage 0.665, Kupiec p 2.5e-37, score 5.216

# The event y > 0 forecast as a probability, and its CORP diagram.
from math import erf, sqrt
p_true = np.array([0.5 * (1 + erf(m / sqrt(2))) for m in mean])
p_over = np.clip(0.5 + 1.6 * (p_true - 0.5), 0, 1)
event = (yt > 0).astype(float)
for name, p in (("true", p_true), ("overconfident", p_over)):
    rd = tsecon.reliability_diagram(p, event, seed=1)
    print(f"{name:13s} Brier {rd['score']:.4f} = MCB {rd['mcb']:.4f} - DSC {rd['dsc']:.4f}"
          f" + UNC {rd['unc']:.4f};  calibration p = {rd['mcb_pvalue']:.3f}")
# true          Brier 0.1707 = MCB 0.0105 - DSC 0.0881 + UNC 0.2484;  calibration p = 0.293
# overconfident Brier 0.1816 = MCB 0.0205 - DSC 0.0873 + UNC 0.2484;  calibration p = 0.001
```

The narrow forecast loses on every score and fails every calibration test,
and `berkowitz_sigma` = 1.658 says how: the realized outcomes are about
1/0.6 times more dispersed than it claimed. The calibrated event forecast
still shows `mcb` = 0.0105, the finite-sample adaptivity of the isotonic
fit; its p-value of 0.293 says that is noise.
