# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/); versioning follows the
pre-1.0 policy in [ROADMAP.md](ROADMAP.md) (minor = breaking allowed, patch =
fixes) until 1.0, then strict [SemVer](https://semver.org/).

## [Unreleased]

### Added

- **Probabilistic forecast evaluation** (Module 09's Tier 1 density layer; nine callables, 206 → 215), in a new `tsecon-forecast` slice with one golden fixture, `fixtures/scoring.json`, generated without tsecon from `scoringrules` 0.12, `properscoring`, SciPy quadrature, statsmodels and scikit-learn. Model card: `docs/reference/model-cards/probabilistic-evaluation.md`.
  - `crps`: the continuous ranked probability score. Closed forms for the normal, Student-t, logistic, Laplace and lognormal (Jordan, Krüger & Lerch 2019) and the normal mixture (Grimit et al. 2006); for `n x m` ensembles, the sort-based `"fair"` (default; Ferro 2014), `"nrg"` and `"pwm"` estimators, with the threshold-weighted CRPS on `[lower, upper]`. The closed forms are pinned to `scoringrules` and, independently, to the CRPS definition integrated by `scipy.integrate.quad`.
  - `log_score` (closed form, normal mixture, or a Silverman-bandwidth kernel density for draws, accumulated by log-sum-exp), `pit` (randomized rank PITs for ensembles on a seeded Philox stream), `quantile_score` (pinball loss with monotone rearrangement and a CRPS approximation) and `interval_score` (with the Kupiec/Christoffersen coverage tests, computed by the same function as `var_backtest`).
  - `energy_score` and `variogram_score` for joint and path ensembles (`"fair"` and `"nrg"`).
  - `pit_test`: the histogram chi-squared, Berkowitz's LR on an exact-likelihood AR(1) (matching or beating statsmodels' ARIMA log-likelihood on every fixture), and Knüppel's raw-moment test with the exact null covariance at one step and an EWC long-run covariance read against a fixed-b F reference (Lazarus, Lewis, Stock & Watson 2018) at `horizon > 1`. Measured size at 5%, n = 200: 0.0535 at one step; 0.0815 on four-step MA(3) PITs (0.0555 at n = 400), where the iid histogram and Berkowitz references reject 28% and 41%.
  - `reliability_diagram`: the CORP reliability diagram (Dimitriadis, Gneiting & Jordan 2021), a PAV fit matching scikit-learn, the exact MCB − DSC + UNC decomposition, and consistency bands with a calibration test for binary outcomes (size 0.0425, power 0.9675 at n = 300), bit-identical at any thread count.
- `ForecastError::InvalidScoringParam`, the refusal for an invalid scoring argument, naming the argument and the requirement.

### Changed

- `var_backtest`'s Kupiec/Christoffersen arithmetic moved into a shared crate-internal function that `interval_score` also calls; its output is bit-identical.
- The F-distribution upper tail `P(F(d1, d2) > x)` now has one owner, `tsecon_stats::f_sf`, beside `chi2_sf` (ROADMAP §5: one owner per shared capability). It replaces five private copies of the same incomplete-beta expression, in `tsecon-forecast` (the Knüppel fixed-b F reference in `pit_test`), `tsecon-gmm` (the first-stage F), `tsecon-regime` (the STAR linearity battery), `tsecon-spectest` (White, Breusch-Pagan, Chow, Breusch-Godfrey, RESET) and `tsecon-var` (Granger causality). Each crate keeps its own error for a NaN statistic, and `tsecon-var` its own for invalid degrees of freedom, with the same messages as before. The expression is unchanged, so no p-value moved: 790 F statistics and p-values from the public APIs of `tsecon-gmm`, `tsecon-regime`, `tsecon-spectest` and `tsecon-var`, many below `1e-50`, and 400 `pit_test` results on the fixed-b F branch, down to `1.7e-62`, compared byte for byte before and after. The shared function validates the degrees of freedom, which four of the five copies did not, but every call site already guaranteed them. `tsecon_stats::f_cdf` is new. Both are pinned against `scipy.stats.f` in `fixtures/f_dist.json`, down to upper tails of `1e-200`, with every reference value audited against 60-digit mpmath when the fixture is generated.

### Fixed

- Documentation: the guide's "Choosing the lag length" section (chapter 07) still taught a hand-written common-sample loop and called the multivariate Portmanteau test future work, although `var_select_order` and `var_diagnostics` have been public since 0.10.0. It now uses `var_select_order` and points to the Portmanteau test. The new snippet's selected orders and AIC values are those of the old loop on the chapter's data.
- Documentation: the validation matrix's fixture provenance (file and `_meta` counts, the version table, and which fixtures the Python tests reload) is recounted to include `scoring.json` and `f_dist.json`; the "never opened from Python" list now also names `rng_substreams`.
- Dependencies: `serde_json` 1.0.154, mkdocs-material ≥ 9.8.2, and the pinned actions `setup-python` 7.1.0, `rust-cache` 2.9.3, `upload-artifact` 7.0.2, `download-artifact` 8.0.2 and `gh-action-pypi-publish` 1.14.3 (each pin checked against its release tag).

## [0.11.0] - 2026-10-20

### Added

- `variance_ratio`: the Lo-MacKinlay (1988) variance-ratio test of the random-walk hypothesis, with the Chow-Denning (1993) joint test over several horizons (closes #4). It takes the LEVEL series, as `arch.unitroot.VarianceRatio` does, and asks whether the increments are serially uncorrelated; the default statistic is the heteroskedasticity-robust z*, so it stays valid under volatility clustering. `lags` is one horizon (scalar outputs) or a sequence (per-horizon arrays, with `lags` echoed as a list, plus one joint verdict: `cd_stat`, `cd_lag`, `cd_pvalue`, and the SMM(∞)/Šidák `cd_crit`). Horizons are integers under one rule for both forms: a float is refused as the scalar `4.0` and inside a sequence (`[4.0]`, `(2, 4.0)`, a float array) alike, naming `lags[j]`. Validated against arch 8.0.0 on 250 cases: `vr` bit-identical, `stat` within 8.5e-16, and 45 Chow-Denning cases against the closed form. Deliberate departures from arch, each pinned by a test: p-values are `2Φ(-|z|)` through `erfc` (arch's `2 - 2Φ(|z|)` is 0.0 in 72 of the 250 fixture cases, and up to 2.6% off relative where it is still positive), `debiased=True`/`robust=True` under `overlap=False` raise instead of being ignored, and samples with fewer than two q-period sums are refused under both trends. In the seeded Monte Carlo the robust z* holds 3.7–5.2% size under GARCH increments, against 8.5–11.3% for the homoskedastic z; the Chow-Denning bound is conservative (2.3–4.0% wherever its per-horizon statistics are valid). `check_series` now cites `variance_ratio` in its `arma_orders` entry when Ljung-Box and ARCH-LM both fire on the differences; the citation runs no new test.
- `breusch_godfrey_test(y, x, nlags=None)`: the Breusch-Godfrey LM test for serial correlation up to order `nlags` in the errors of the regression of `y` on `x`, in both the LM (`T R^2`, chi2) and F forms. It follows the statsmodels `acorr_breusch_godfrey` convention: the residual lags are zero-padded, the default order is `min(10, T // 5)`, and the auxiliary regression gains a constant when `x` spans none (`constant_added`). It is pinned to statsmodels at 1e-10 on 36 cells over 13 cases (`fixtures/serial_corr.json`), with a measured worst deviation of 2.6e-12. When `x` spans no constant, read the F-form: the LM form (statsmodels' convention) also counts what the added constant explains, and in a seeded Monte Carlo it rejected 12.0–12.7% of the time at a nominal 5% with `nlags=1`, iid errors and a regressor of mean 2, while the F-form held 4.6–5.1% in the same cells. Unlike Durbin-Watson it stays valid with a lagged dependent variable. In a seeded Monte Carlo its LM form rejected 5.1–5.4% of the time at a nominal 5% in that setting, with `nlags=1`.
- `durbin_watson_test(y, x, alternative="positive")`: the Durbin-Watson statistic, pinned to statsmodels `durbin_watson`, with an **exact p-value** under normal errors instead of the inconclusive bounds tables. The p-value is computed by Imhof's inversion on the eigenvalues of `M A M`. No package in the fixture environment computes it, so it is a documented-formula golden (LAPACK + QUADPACK, 1e-10, measured 3.1e-15). The formula itself is graded by Monte Carlo: the null CDF lies within 1.6 standard errors of 200 000 simulated draws on three designs. Size under normal errors was 4.1–5.9% at a nominal 5% (2000 replications each at T = 50, 100, 200). The p-value's cost is cubic in `T`, so it is computed for `T` up to 4000 (measured 14.7 s at the cap); above that the statistic is still returned, with `pvalue` set to `None`. Both tests join the specification-tests model card, which explains why they are two functions rather than one `test=` switch. The `check_series` card now points to them for serial correlation in regression errors; the battery itself is unchanged, since it has no regressors.
- The static-panel menu: `panel_re` (random effects — Swamy-Arora variance components, a per-entity GLS weight `theta`, linearmodels' optional small-sample components), `panel_between` (OLS on the entity means, optionally reweighted by `T_i`), `panel_fd` (first differences by calendar adjacency, with an optional intercept — the plm `model="fd"` / Stata `regress D.y D.x` default) and `panel_fama_macbeth` (per-period cross-sections averaged, with the Fama-MacBeth or the Newey-West standard error). Each takes `panel_fe`'s N × T outcome, k × N × T regressors and optional `mask=`, and uses the house covariance words (`"hc1"`, `"hac"`, with linearmodels' `"robust"`/`"newey_west"` as aliases; the `panel_fe` family still refuses them). Pinned at 1e-10 against linearmodels 7.0 `RandomEffects` / `BetweenOLS` / `FirstDifferenceOLS` / `FamaMacBeth` on the Arellano-Bond EmplUK panel and seeded panels (`fixtures/panel_static.json`: 29 cases, largest measured gap 7.8e-12, on the Mundlak design's covariance). Where tsecon deliberately differs it says so and pins it: first differences and Driscoll-Kraay lags follow the calendar, so a period nobody observes is never bridged (611 EmplUK rows without 1980, against linearmodels' 751); `small_sample=True` on a rank-deficient between design (time dummies on an unbalanced panel) is refused, where linearmodels raises `LinAlgError`; an entity-clustered covariance whose rows all come from one entity, or a Driscoll-Kraay one whose rows all fall in one period (a single-entity or two-period `panel_fd`), is refused by name, where linearmodels returns rounding noise with t-statistics of order 1e15; so is data whose squares leave the double range (magnitude ~1e154 or more, or ~1e-154 or less, where a standard error would otherwise come back as exactly 0 or with lost digits). The panel card gains the Mundlak / correlated-random-effects check — the entity means as extra `panel_re` regressors reproduce `panel_fe`'s slopes exactly (asserted at 1e-12), and the cluster Wald on them is 14.40 on 2 df for EmplUK — and a seeded Monte Carlo of the Petersen (2009) caveat: under a persistent firm effect the Fama-MacBeth 95% interval covers 0.627 at T = 10 and 0.398 at T = 40, its Newey-West version 0.499 and 0.378, against 0.956 and 0.946 for clustered random effects.
- `panel_fe` returns `cov`, `names`, `nobs`, `n_entities` and `df_resid` beside its four existing keys (every existing number unchanged), so the FE-versus-RE contrast can be formed from tsecon output. Its refusal of an entity-constant regressor now points to `panel_re` / `panel_between` by name.
- EWC/HAR inference in Python. `ewc_lrv(x, b=None)` and `ewc_default_b(n)` bind the Lazarus-Lewis-Stock-Watson (2018) equal-weighted cosine long-run variance and its `B = round(0.4 n^(2/3))` rule, and `ols(se_type="ewc", ewc_b=None)` adds the EWC sandwich, whose t-statistics are referred to Student t with `ewc_b` degrees of freedom. That route returns `pvalues` (two-sided `t_B`) and the resolved `ewc_b`. On a T=100 slope with AR(0.7) regressor and errors, nominal 95% intervals cover 0.915 with EWC against 0.855 with the Newey-West default. At T=400 they cover 0.940 against 0.905 (10000 replications through `tsecon.ols`, `lab/audit/wave11/ewc_varcov_measurements.py`). `"hac"` stays the default for statsmodels compatibility. Inert combinations are refused by name: `ewc_b` with another `se_type`, and `maxlags` or `use_correction=False` with `"ewc"`. An unknown `se_type` is checked first, so a typo such as `"ewx"` beside `ewc_b` reads as an unknown `se_type`, not as an inert `ewc_b`. The cosines are evaluated directly, so the cost is superlinear in `n` (`n * b * (k + 8)` operations, like `n^(5/3)` at the default `b`; 1.3 s for one series of 10^5), and a request past a work budget of 2^35 (57 s measured at the largest series it admits at the default `b`) is refused naming `b`/`ewc_b`, with the largest value it admits. The golden, `fixtures/ewc.json`, is graded "documented closed form": no package implements EWC (an absence canary greps statsmodels, `arch` and `linearmodels`), so the formula is evaluated through `scipy.fft.dct` on statsmodels OLS residuals. It is pinned at 1e-12 for `ewc_lrv` and 1e-10 for the `ols` covariances, with p-values at rtol 1e-9. In Rust, `tsecon-hac` gains `ewc_lrv_matrix`, bit-identical to `ewc_lrv` at k = 1, and `SeType::Ewc { b }`. A new robust-inference model card covers `ols`, `ewc_lrv`, `ewc_default_b` and `long_run_variance`.
- VAR forecast covariance and parameter uncertainty. `var_forecast` now always returns `cov` (`[h][i][j]`, the forecast-error covariance the bands are built from) and a `param_uncertainty` echo. `param_uncertainty=True` adds Lütkepohl's (2005) `Omega(h)/T` coefficient-estimation term, the `forecast.rs` `TODO(phase0)`, so `cov(1) = (1 + m/T) Sigma_u` (to rounding) and `lower`/`upper` widen to match. On the interval-coverage audit's VAR(1) at T=100 (6000 replications, same draws), pooled marginal coverage rises from 0.931 to 0.937 and the worst horizon from 0.925 to 0.932. Fitted with four lags, pooled coverage rises from 0.931 to 0.941. This is a partial repair: the rest of the gap is small-sample coefficient bias. The term is derived for stationary VARs; on a near-unit-root levels VAR it inflates 12-step variances by 15-18%. Unlike statsmodels' public `method="auto"`, it also applies under `trend="n"`. The flag is refused with a simultaneous `band`, naming both keywords. Its cost is `steps^3 (k^2 + 8) / 3 + steps^2 k^3 / 2 + 2 steps m^3 + steps^2 m^2` operations with `m = n_trend + k*lags`: cubic in `steps` on a small VAR (0.27 s at 1000 steps on a k = 3 VAR(2)), and on a wide one the `2 steps m^3` term dominates, cubic in `k*lags` (60 series at `lags = 20` admit 4 steps). A work budget of 2^34 refuses past it, naming `steps` with the remedy for whichever terms dominate, or `lags` when not even one step fits (`lab/audit/wave11/var_param_uncertainty_wide.py`). It is golden against statsmodels 0.15.0 `mse`/`forecast_cov` (`fixtures/var_forecast_cov.json`, 1e-10). Every pre-existing `var_forecast` route (pointwise and simultaneous) and every pre-existing `ols` `se_type` returns bit-identical numbers to the build before this change (`lab/audit/wave11/default_path_bits.py`). In Rust, `tsecon-var` gains `ForecastOptions`, `forecast_cov_with`, `forecast_interval_with`, `forecast_param_uncertainty` and `ForecastInterval::cov`.
- `unobserved_components(..., mle_regression=False)`: the regression coefficients become states instead of parameters, matching statsmodels' `mle_regression=False`. They are `k` exactly diffuse constant states after the AR block, with design row `x_t'`. The default (`True` when None) is unchanged, and the keyword is refused without `exog`, even when set to True. The likelihood is then the marginal (diffuse) likelihood of the variance parameters. At the GLS coefficients it equals the MLE-regression likelihood plus ½ ln det of the coefficients' covariance; on six specifications the difference is between −5.09 and −4.34, and the identity holds to 1e-10. Unlike the MLE form, it also depends on the units of the regressors: multiplying one column by 100 moves it by exactly −ln 100 (−186.5505 → −191.1557), while the estimates do not move. Regressor columns whose scales sit so far apart (from each other or from the unit loading of the level) that the exact-diffuse filter cannot resolve their diffuse coefficient states in floating point are refused, naming `exog`, instead of returning a diffuse period that never ends and roundoff coefficients; the check is that the same model on columns divided by their largest absolute values ends its diffuse period at the same observation. There are five new always-present keys: `regression_coefficients`, `regression_coefficients_var`, `filtered_regression_coefficients` and `filtered_regression_coefficients_var` (nobs × k; the smoothed path is constant in t and is the GLS estimate), plus `regression_coefficients_cov` (k × k). Pinned at 1e-8 against statsmodels on four specifications, including a NaN-inserted one and one that combines every new option. Also pinned at 1e-10: against the closed form of white noise plus regressors (OLS coefficients, `σ²(X'X)⁻¹`, the diffuse log-likelihood −479.125183355077, forecasts and their variances), and at 1e-12 against `tvp_regression` at zero coefficient variances. The MLE reaches the better of two optimizers (−185.1819788397). At the true variances, 2000 seeded draws cover the coefficients at 0.9475 and 0.9515, against a nominal 0.95.
- `unobserved_components(..., autoregressive=p)`: an AR(p) component after the cycle, in statsmodels' row-companion form and, as in statsmodels, initialized from its stationary distribution (its states are not counted in `k_diffuse`). Parameters `sigma2.ar` (after the other state variances) and `ar.L1`…`ar.Lp` (after `damping.cycle`); new always-present keys `autoregressive`, `autoregressive_var`, `filtered_autoregressive`, `filtered_autoregressive_var` (the first AR state, None without the component). The coefficients are searched inside the stationarity region (tanh partial autocorrelations through Levinson-Durbin, `tsecon_optim::StationaryAr`); a fixed non-stationary polynomial is refused, naming the partial autocorrelation that leaves (−1, 1), where statsmodels returns a number (Nile, local level + AR(1) at φ = 1.2: −88.02). Pinned at 1e-8 against statsmodels' `autoregressive=` on nine fixed-parameter specifications (Nile, inflation, GDP, GDP growth with every state stationary, and simulated combinations with seasonals, a cycle and regressors). The MLE reaches the better of two optimizers at the default `n_starts=3` on Nile (−631.3802544693), inflation (−453.7373687669, where statsmodels' own fit stops at −455.6236) and GDP (−250.1813180960). Reaching the GDP optimum took a hump-shaped second start, φ = (1.35, −0.5), for AR(p ≥ 2); without it every rung piled the AR variance up at zero (−259.87). When `sigma2.ar` piles up at zero the AR coefficients get NaN standard errors instead of blanking every standard error, and the Hessian probe of an AR coefficient is kept inside the stationarity region. A stationary block (AR component or stationary cycle) whose root sits within roundoff of the unit circle passes the Lyapunov solve but makes the filter skip every later observation as numerically singular, so its "log-likelihood" collapses to the few diffuse terms: during development a five-start local level + AR(2) search on inflation reached −0.92 that way, against a genuine optimum of −453.74. Such a likelihood is undefined in the search and refused at fixed parameters; the all-diffuse specifications are untouched (pinned bit for bit to 0.10.0).
- `unobserved_components(..., cycle_init="stationary")`: the damped stochastic cycle can now start from its unconditional (Lyapunov) distribution, `sigma2.cycle / (1 - damping^2)` on each cycle state, instead of the exactly diffuse prior statsmodels uses. The default (`"diffuse"`) is unchanged. It needs `damped_cycle=True` and `stochastic_cycle=True`, refuses a fixed damping of 1, and removes the low-frequency singularity of the diffuse cycle: at the US-GDP optimum with only the frequency moved to 1e-2, 1e-4 and 1e-6 the log-likelihood reads −266.559, −266.657 and −266.657, where the diffuse cycle at the same parameters keeps climbing (−258.509, −240.094, −238.025 here; −258.509, −253.642, −253.059 in statsmodels, whose absolute tolerance on the diffuse prediction variance clips it). It also changes what the likelihood is: on 100 log US GDP the same parameters score −454.98 stationary against −444.16 diffuse, so `loglik`, `nobs_diffuse`, `k_diffuse`, AIC and BIC are not comparable across the switch. Pinned at 1e-8 against statsmodels' own block `Initialization` (new `fixtures/uc_extensions.json`), the GDP MLE (smooth trend, periods 6–32) reaching the better of two optimizers at −252.1147178886. `k_diffuse` now counts the exactly diffuse states only, and when a stationary cycle's variance piles up at zero its frequency and damping get NaN standard errors instead of making every standard error NaN.
- `ardl_bounds_test`: the ARDL model in its unrestricted error-correction form and the Pesaran-Shin-Smith (2001) bounds test for a level relationship, valid whether the regressors are I(0) or I(1). One call returns the PSS F and the t on `y.L1`, the I(0)/I(1) critical values and response-surface p-values, a `verdict`, the long-run coefficients with delta-method standard errors, and AIC/BIC/HQIC selection of the orders over the subgrid a UECM can represent (`p, q_j ≥ 1`). It is pinned to statsmodels 0.15 (`UECM`, `ARDL`, `ardl_select_order`, `OLS`) on 121 cases at 1e-10, with the F checked through two statsmodels routes and an exact-rational referee. The critical values and p-values are statsmodels' tabulated asymptotic surface, every one of its ~1 200 constants transcribed into `tsecon-coint` (`pss.rs`). On US consumption against income and the real rate (macrodata, BIC ARDL(1, 1, 1)) the F is 4.891 with an upper-bound p-value of 0.0457, a level relationship at 5%, while the t on lagged consumption is −1.61: PSS's degenerate case, which the model card makes its headline. The seeded null size at 5% is 0.048 (upper bound, I(1) regressor) and 0.047 (lower bound, I(0) regressor). A grid of more than 100 000 candidate orders is refused by name; at the guard's edge (seven regressors, 65 536 models) the default search takes about 2.5 s, the same at `T = 300` and `T = 30 000`, because every candidate is scored from one QR factorisation of the largest design. Not shipped yet: t-bound critical values, finite-sample surfaces (Narayan; Kripfganz-Schneider) and order-0 regressors.
- Two statsmodels 0.15 defects found while building the golden, documented and not inherited (`fixtures/ardl.json` pins both as canaries). `bounds_test` looks the PSS table up at `k = 1 + n_x` instead of the number of regressors; statsmodels' own simulator, run at the key it passes, reproduces the `n_x` row, so its p-values come out too small (0.0240 instead of 0.0457 on the macrodata example). `ARDL`/`UECM` keep the `nobs` of `AutoReg`'s hold-back `p` after rebuilding on `max(p, q)`, so whenever an order exceeds `p` they report one or more rows too many, and their `llf`, information criteria, `df_resid` and t p-values shift while their standard errors do not.
- `long_run_svar_bands`: confidence bands for Blanchard-Quah long-run SVARs, the ROADMAP §0 follow-up. It has two arms.
  - `method="bootstrap"` (the default) is a residual bootstrap on `var_irf_bands`' engine and stream that **re-identifies inside every draw**, with the same `restrictions`, `normalize` and `impact_signs`. It offers Kilian's `bias_correct`, the sup-t / Šidák / Bonferroni simultaneous bands, and `return_draws` (`irf_draws`, `long_run_draws`).
  - `method="asymptotic"` is the Lütkepohl delta method with an analytic Jacobian of the Blanchard-Quah map.
  - The imposed long-run zeros come out with exactly zero width. `min_root`, `n_unstable_draws` and `sign_anchor_mismatches` report fragility.
  - The working set is budgeted at 2^28 values before anything is allocated, the delta arm's Jacobian work (quadratic in `horizon`) is capped at 2^28 multiply-adds, and inert keywords are refused.
  - Golden (`fixtures/long_run_svar_bands.json`, rtol 1e-10): an RNG replay of the documented stream with the map re-run per draw. The Kilian branch is a transcription of tsecon's own algorithm, and the delta arm uses statsmodels' building blocks with the Jacobian checked by central differences (2.2e-7).
  - The committed Monte Carlo (`lab/bq_bands/out/mc_coverage.txt`; 3 DGPs × 1,000 replications × 299 draws) shows that **no arm covers every cell**. On the replication page's VAR(8), output LEVEL ← demand at nominal 0.90 covers 0.559–0.684 at h ≤ 8 under Efron (the default), 0.629–0.846 under Efron + Kilian and 0.813–0.914 under the delta method. Kilian is the best arm on the long-run matrix (0.850–0.925). The model card leads with the per-cell table.
- `long_run_svar(..., impact_signs=None)`: per-shock sign anchors on the impact response, applied after `normalize`. Blanchard-Quah's expansionary demand shock is `impact_signs=[(0, 1)]`. A bad index or a shock anchored twice is refused, naming `impact_signs`.
- `historical_decomposition(..., identification="impact", impact=A0)`: the decomposition under any invertible structural impact matrix. `impact` can be an ndarray, a pandas object, or a nested list such as `long_run_svar(...)["impact"]`, and `A0 A0' = Sigma` is not required. It returns the cholesky keys plus `impact` and `shock_covariance` (`E'E/T_eff`). Singularity follows the `numpy.linalg.matrix_rank` rule, and only `Theta_0..Theta_{T_eff-1}` are ever built, so a larger `horizon` is inert.
  - Golden (`fixtures/historical_decomposition_impact.json`, 1e-8): a statsmodels VAR reduced form plus the NumPy closed form, on the Blanchard-Quah VAR(8) and a random non-orthogonal 3-variable `A0`.
  - The Blanchard-Quah replication page now uses `long_run_svar_bands`, `impact_signs` and this mode natively. Its old hand-built constructions remain as cross-checks, agreeing to 2.3e-14 (bands, on a replay of the native stream) and 3.6e-15 (decomposition). Its band table moved by at most 0.019, because the native stream spawns its replication seeds differently.
- Doornik-Hansen multivariate normality in `var_diagnostics`, as two separately named statistics beside the existing statsmodels (Cholesky) Jarque-Bera keys, which are unchanged. The `*_symmetric` keys (`jarque_bera_symmetric`, `skewness_symmetric`, `kurtosis_symmetric`, their p-values and components) are the multivariate Jarque-Bera on the symmetric root of the residual covariance with no transforms: that is what JMulTi prints under "Doornik & Hansen (1994)", and all 16 JMulTi outputs bundled with statsmodels 0.15.0 are reproduced to their printed four decimals (worst gap 4.807e-5); it depends on the units of the series. The `doornik_hansen*` keys (`doornik_hansen`, its p-value and `doornik_hansen_df = 2k`, the skewness and kurtosis parts with their p-values, and the per-component `doornik_hansen_z_skewness` / `doornik_hansen_z_kurtosis`) are the transformed Doornik-Hansen (2008) omnibus test, invariant to column order and units, and the one to report: on Gaussian VAR(1) residuals with T = 40 it rejects 5.30% at a nominal 5% (2000 seeded replications). Every `doornik_hansen*` key is None when `nobs < 8`, where the skewness transform is undefined; `var_diagnostics` adds no refusal, so every fit that worked before still works. Grade: JMulTi at printed precision for the symmetric block; a documented-formula transcription at 1e-10 for DH 2008, with z1 equal to `scipy.stats.skewtest` and the kurtosis coefficients checked by an exact rational identity.
- `multivariate_normality(resid)`: the same three normality tests on any T x k residual matrix (a VECM's, a structural VAR's) or on one series taken as k = 1, which is the univariate Doornik-Hansen test: at n = 50 it rejects 4.89% of Gaussian samples at a nominal 5%, where the asymptotic Jarque-Bera rejects 3.73% (20 000 seeded draws). Refusals name `resid`: fewer than 8 rows, T <= k, not 1-D or 2-D, zero columns, NaN or infinity, entries whose squares overflow or underflow, a constant column, collinear columns, columns on scales too different for the symmetric root.
- A family-wise-error study for `stepm_test` (no API change). On four seeded designs (n = 200, five models, block 8) tsecon's un-studentized StepM matches `arch`'s own StepM rates within Monte Carlo error (FWER 0.0625 against arch's 0.057 at a nominal 0.05 when every model ties the benchmark), and on arch's own 1000 panels its superior set equals arch's in 0.877-0.984 of them, against 0.898-0.984 for arch with a second seed. The studentized default over-rejects family-wise at n = 200 (0.1025 at a nominal 0.05) and falls to 0.065 at n = 800. `fixtures/spa.json` also pins two StepM runs whose later step adds a model, which arch completes without raising, bit-exact on arch's resamples.
- Gaussian soft conditions for `var_conditional_forecast`: `condition_sd=` (one row per row of `conditions`, a standard deviation — not a variance — at each conditioned cell; 0, None or NaN keeps a cell hard) with a required `soft=`. `soft="density"` (Andersson-Palmqvist-Waggoner 2010) reads the value as the centre of the cell's forecast distribution: the cell's forecast IS N(value, sd²), so its point is the value and its se is sd exactly, the path, shocks and Mahalanobis statistic are the hard ones at the central values, and the covariance adds the stated spread through the hard conditioning gain (the conditioned × conditioned block is set to Ω exactly). `soft="signal"` (Monti 2010) reads it as a noisy observation of the cell: point, se and shocks are the posterior given the readings (a soft cell is not pinned and its se is below sd), and `mahalanobis` is r'(BΣB' + Ω)⁻¹r. There is no default reading, because the two disagree on whether a soft cell's point is its value: an sd above 0 without `soft` is refused naming both readings, and `soft` without one is refused as inert; a negative, infinite or square-overflowing sd, or one at a free cell, is refused naming `condition_sd[h][j]`. Three keys are added: `mode` ("hard"/"density"/"signal"), `condition_sd` (the sd applied per cell) and `n_soft`. Golden in `fixtures/var_cf_soft.json` (ten cases): the NumPy closed form of both readings at 1e-10, statsmodels 0.15 `VARMAX` at 1e-8 — for the signal reading a time-varying measurement-noise covariance, agreeing at 3.6e-15 or better, with its future log-likelihood checking the returned Mahalanobis statistic; for the density reading the hard smoother plus an exact perturbation gain, 1.8e-15 or better — and the APW structural form for density. With T = 4000 and 2000 replications, signal-mode 95% intervals covered the true values 0.9410–0.9530 under noisy readings, and density-mode intervals covered 0.9445–0.9580 under exact conditional draws from the true DGP. A soft cell far tighter than its forecast se keeps a correct se (sd 1e-9 gives se 1.0e-9) because the signal reading's soft block uses the cancellation-free identity Ω M⁻¹ BΣB'. With no sd above 0 the function is the 0.10.0 hard path, bit for bit in the same run, and the two keywords are appended at the end of the signature, so positional calls are unchanged. Interval (truncated, Waggoner-Zha) conditions, parameter uncertainty and a `log_density` key are not provided; the model card records why. A str cell in `conditions` or `condition_sd` is now named by its position without also blaming `soft` (both grids and `soft` are read by the binding itself).
- `dfm_smooth(data, loadings, factor_ar, idiosyncratic, factor_cov=None, center=None, scale=None)`: the fixed-parameter dynamic-factor Kalman smoother, bound from Rust (`smooth_fixed`). It runs the filter and smoother at given parameters over a ragged `T x N` panel, after standardizing it as `(data - center) / scale`, and returns `loglik` (of the standardized panel, with no Jacobian term), `smoothed_factors` `(T, r)` over the full panel, `smoothed_state` `(T, rp)`, `smoothed_state_cov` `(T, rp, rp)`, `edge_factor` and the edge `nowcast`. This is the vintage re-smoothing step: passing a `dfm_nowcast` fit's six model keys reproduces its `loglik`, `edge_factor` and `nowcast` bit for bit on both estimation routes, because `dfm_nowcast`'s edge nowcast now runs through the same Rust routine (`tsecon_nowcast::smooth_standardized`; every existing `dfm_nowcast`, `dfm_news`, `arima_fit`, `auto_arima` and `umidas` number is bit-identical to the parent build, `lab/audit/wave11/unbound_default_bits.py`). Pinned against statsmodels 0.15.0 `DynamicFactor(k_factors=2, factor_order=2, error_order=0).smooth` on a ragged panel, its generic `KalmanSmoother` for a non-identity `factor_cov`, and a standardized panel with its edge nowcast (`fixtures/dfm_smooth.json`): log-likelihood within 5.2e-13 relative, states within 2.6e-10 and covariances within 1.2e-10 (the standardized case; 6.0e-11 and 1.7e-11 on the raw panels). Refusals name the argument, never the engine's `Q`/`H`: shapes, non-finite values, negative `idiosyncratic`, `scale <= 0`, a non-stationary `factor_ar`, a non-PSD `factor_cov`, `inf` in `data`, and finite inputs that overflow double precision (a `(data - center) / scale` cell that is not finite, a log-likelihood that would come back as `-inf`, parameters so large the Kalman recursion overflows). Sizes past `2^26` stored covariance cells or `2^34` work units, about `T (2m³ + 20Nm² + N² + 1000N + 12000) + 16m³` with `m = rp`, are refused before anything is built. The one-off term is the stationary initialization at its worst case, a factor VAR at the edge of stationarity, where the Lyapunov doubling runs about 58 steps and one period at `m = 960` takes 10.9 s. A unit measured 0.14–1.07 ns from 3% of the cap up, so a call at the cap takes about 18 s at most; 17.0 s at `N = 8192`, `m = 60`, 10.1 s at `T = 8000`, `N = 1000`, `m = 2` (`lab/audit/wave11/dfm_smooth_cost.py`). In Rust, `DfmSmoothing` gains `smoothed_state_cov`, moved out of the smoother's output rather than copied.
- `adl_midas(y, hf_lags, ar_lags=1, se_type="hac", maxlags=None)`: ADL-MIDAS, `umidas` plus `ar_lags` lags of the low-frequency target, bound from Rust (validated since 0.1, never reachable from Python). It takes the same `(y, hf_lags)` pair as `umidas`, builds the lag columns itself and returns `params`, `param_names` (`const`, `y.L1..y.LP`, `hf1..hfK`; `hf1` is high-frequency lag 0, the period's last observation, hence no `hf.L1`), `bse`, `tvalues`, `rsquared`, `nobs` (`n - P`), `residuals`, `first_index`, `se_type` and the resolved `maxlags`. The default HAC bandwidth is the Newey-West rule on the rows actually fitted, `n - P`: at `n = 275`, `P = 4` that is 4 lags where `umidas`' rule would give 5. Pinned at 1e-10 against statsmodels 0.15.0 `OLS`/HAC on a design built independently with `pandas.shift` (`fixtures/adl_midas.json`; measured 6.9e-15, and on level targets against an exact rational solve, see Fixed), which also pins the parameter order that `testing.md` listed as an unpinned guard. `ar_lags=0` is refused (that model is `umidas`), and so are `maxlags` under `"nonrobust"`, a row count of `hf_lags` that differs from `len(y)`, zero columns, too few rows for the coefficients, and a collinear design (a constant `y`, a duplicated `hf_lags` column), each by name. Because the lag block is built from a scalar, the `nobs x (1 + P + K)` design is capped at `2^26` cells and the work, about `nobs k^2 (min(maxlags, nobs - 1) + 2)`, at `2^33` (measured 0.29–1.65 ns per unit, 11.3 s at the cap; `lab/audit/wave11/adl_midas_cost.py`): `ar_lags=49000` on 100 000 rows (a 20 GB design) or `maxlags=10**9` there is refused in milliseconds, naming `ar_lags` or `maxlags`.
- `arima_fit(..., method="css")`: conditional-sum-of-squares ARIMA estimation, bound from Rust (`fit_css`). `loglik`, `aic` and `bic` are then conditional (BIC with `ln(nobs)`); `bse`/`param_cov` come from the conditional likelihood's Hessian, so `drift_uncertainty=True` uses the CSS `Var(c_hat)`; `residuals` keep the Kalman standardized-innovation definition. Both methods now return a `method` echo and `nobs`: `n - d - D*s` for `"mle"`, and that less `p + s*P` for `"css"`. They are set in `arima_fit`, so `auto_arima`'s keys are unchanged. The CSS recursion is pinned with no optimizer in the loop against statsforecast 2.1.1's `arima_css`, its C++ port of R's `ARIMA_CSS` (ARMA(1,1)+c, SARIMA(1,0,0)(1,0,0)_4+c, MA(1), ARIMA(1,1,1); 1e-12, measured 1.6e-15), through the new `ArimaSpec::css_residuals`. AR(2) is pinned against statsmodels `AutoReg`. The optimum is pinned against a SciPy Levenberg-Marquardt reference at 1e-6, measured 5.5e-9, and `bse` against `approx_hess3` at 1e-4, measured 2.3e-7 (`fixtures/arima_css.json`). The constant is an intercept; R and statsforecast report the mean, and R counts its CSS log-likelihood over `n - d - D*s`, so on the ARMA(1,1) example its figure is -650.97 against tsecon's -649.34 at the same optimum. Because the CSS objective is defined past the unit circle, a trending or I(2)-like series can drive the AR estimate onto the circle itself, where the Kalman residuals and forecasts have no stationary model; that fit is refused with the remedy (difference the series, or `method="mle"`) rather than failing inside the state-space engine (`arima_fit(np.arange(200.0), p=1, method="css")` is the minimal case). The ARIMA card has a new CSS section.

### Changed

- **Behaviour change on short panels:** Driscoll-Kraay standard errors now refuse a `bandwidth` with `bandwidth + 1` above the number of periods that carry scores, in the released `panel_fe`, `panel_distributed_lag` and `panel_lp` as well as the new `panel_re` and `panel_fd`. A default `panel_lp` call raises when a horizon leaves fewer than five periods (any `T <= 14` at the defaults). Those calls used to return standard errors shrunk by `sqrt(S / (bandwidth + 1))` with no warning. See the Driscoll-Kraay entry under Fixed for the mechanism and the fix: pass a smaller `bandwidth` or `horizon`.
- Dependencies: `pyo3` 0.29.0 → 0.29.3 and `serde_json` 1.0.150 → 1.0.151 (the bumps Dependabot proposed in #27, taken to the newest patch), plus the 23 other semver-compatible lockfile changes then available (22 updates and one new transitive crate, `syn` 3.0.6), among them faer's matrix-multiply kernel `private-gemm-x86` 0.1.20 → 0.1.22. The shipped licence notices are regenerated to match.
- CI actions moved to their Node 24 majors, still pinned to commit SHAs: `checkout` v7.0.1, `setup-python` v7.0.0, `upload-artifact` v7.0.1, `download-artifact` v8.0.1 (`merge-multiple` is unchanged; a digest mismatch now fails the publish job instead of warning), `upload-pages-artifact` v5.0.0 and `deploy-pages` v5.0.1 (moved together, since the former now uploads with `upload-artifact` v7). The docs build floor is `mkdocs-material` ≥ 9.7.7, which fixes a DOM-based XSS bug in search suggestions.
- Dev and test builds now compile the third-party dependencies (faer's kernels, rand, rayon) with optimization (`[profile.dev.package."*"] opt-level = 3`), while the workspace crates keep the plain dev profile with debug assertions and overflow checks. CI's `cargo test --workspace` step took 64 minutes on 0.10.0. On this change the full run took 39 minutes on a contended 4-core local machine, and all 1940 Rust tests passed with no pinned number moved: neither the optimization level nor the faer kernel update changed a bit-identical pin.
- The abi3 job now installs and tests the wheel on Python 3.14, the newest release, instead of 3.13, and the package declares 3.14 in its classifiers.
- `docs.yml` now runs when the workflow itself changes, and uploads the Pages artifact on pull requests as well as on `main`, so a bump to either Pages action runs before it merges. Only the deploy job stays restricted to `main`.
- The crate table in `THIRD-PARTY-LICENSES.md` is now generated from `cargo metadata` (`scripts/gen_license_inventory.py`, reproducing the 0.10.0 table byte for byte) and checked by the same CI step as the notices. Before this, nothing regenerated it, so it would have drifted on the first lockfile change. `CONTRIBUTING.md` now describes every CI gate, including the notices step that every Dependabot `cargo` pull request fails until the regenerated files are committed.
- `structural_fevd(impact=...)` now takes the same array-likes as `historical_decomposition`: a nested list, as well as an ndarray or a pandas object. It used to require an ndarray. A malformed `impact` (a ragged list, the wrong ndim, or a complex, string, datetime or other non-real object matrix that the float cast would truncate or misread) is refused, naming `impact`, on both callables, whether it arrives as an ndarray, a pandas object or a nested list; an object array or frame of plain real numbers is read as float64 in every container.
- `var_irf_bands`' residual-bootstrap loop and the per-family critical-value loop of its asymptotic sup-t band are now shared engines, reused by `long_run_svar_bands`. Local x86 FNV-1a fingerprints of `var_irf_bands` output (plain, Kilian, sup-t, Šidák, `trend="n"`, asymptotic sup-t) are identical before and after. The Kilian path, which had no CI guard, is now pinned to the new golden.
- `long_run_svar`'s refusal of a pattern that is not a column permutation of the recursive scheme now names `restrictions`, and no longer suggests `zero_sign_svar`, which imposes zeros at finite horizons only.
- Rust API: `tsecon_var::ConditionalForecast` gains three public fields, `mode` (the new `ConditionMode`), `condition_sd` and `n_soft`, so code that builds the struct by hand must set them; the struct is not `#[non_exhaustive]`. `VarResults::conditional_forecast_soft` and `SoftMode` are new, and `conditional_forecast` keeps its signature, its body now a pure code motion into a shared private core (the hard output's bit fingerprint on the six `var_cf.json` cases is unchanged).
- `ARIMAResults.nobs` now returns the raw `nobs` key, the number of observations behind `loglik` (`n - d - D*s`, or that less `p + s*P` under `method="css"`). Through 0.10 it returned `len(y)`, which is not the likelihood's count once `d > 0`, even though its docstring said it was. The input length is still `len(res.y)`, and a dict without the key falls back to the old count. `summary()` labels a CSS fit's log-likelihood "cond. log-likelihood" and its title "by CSS".

### Fixed

- `breusch_godfrey_test` no longer refuses a design that comes close to spanning a constant without spanning one. A column such as `1 + 1e-8 * noise`, or a level-shifted trend `1e9 + t` with no constant column, used to be refused at every `nlags`, and the message blamed the lagged residuals. The design was not singular: the column of ones added to the auxiliary regression made its normal equations ill-conditioned. The constant now enters as the part of it that `x` does not span, `M_X 1`, which is the same column space. On two such designs (`conditioning_cases` in `fixtures/serial_corr.json`) the test matches the statsmodels convention evaluated in exact rational arithmetic to 1.0e-9. The rule that decides whether `x` spans a constant (a residual below 1e-10 of the constant's norm) is now documented, along with where it departs from statsmodels' scale-dependent `matrix_rank` rule.
- `breusch_godfrey_test` refuses an order whose auxiliary regression would exceed its memory or work budget: 2^26 entries (512 MiB) or 2^34 multiply-adds (about half a minute). The refusal comes before any lag column is built and names `nlags`, the largest order that fits and the budget it exceeds. At `T = 10^5`, `nlags = 20000` needed a 16 GB design and aborted the interpreter in the allocator. With `x` a constant and two regressors it is now refused in 3 ms with the message `nlags <= 564`; that order runs in 14.5 s (`lab/serial_corr/bg_cost.py`). The docstring and model card now state the cost: linear in `T` at a fixed order, quadratic to cubic in `nlags`.
- Driscoll-Kraay standard errors refuse a `bandwidth` with `bandwidth + 1` above `S`, the number of periods that carry scores (`T` on a balanced panel, `T - 1` for first differences), naming `bandwidth`. This applies to `panel_re` and `panel_fd`, and the same guard now covers `panel_fe`, `panel_distributed_lag` and `panel_lp`, whose message also names the horizon that ran short. Beyond that point no lag is added. Because the per-period score sums add up to `X'e = 0`, each standard error is its value at the edge times `sqrt(S / (bandwidth + 1))`, and a large enough bandwidth returned standard errors of 0 and infinite t-statistics; those calls now raise. linearmodels raises at the same point. The largest admissible bandwidth, with every lag weighted, is pinned against linearmodels for `panel_re` and `panel_fd` (`dk_bandwidth_edge` in `fixtures/panel_static.json`). `panel_lp` runs Driscoll-Kraay by default with `bandwidth = 4.0`, so a default call now raises when a horizon leaves fewer than five periods (`T - h - n_lag_controls < 5` on a balanced panel: with the default `horizon = 8` and `n_lag_controls = 2`, any `T <= 14`), where it used to return standard errors shrunk by `sqrt(S / 5)`; pass a smaller `bandwidth` or `horizon`. When the caller left `bandwidth` out, the refusal says the value is the default.
- `panel_re` refuses an outcome that is constant within every entity by naming `outcome`, however the entity means round. When the means were inexact, the old guard compared rounding noise with rounding noise. The refusal then blamed `regressors`, or, with `constant=False`, the call returned `theta = 1` and standard errors near 1e-33.
- `unobserved_components` refuses a specification whose stored filter output cannot fit in memory. The filter and smoother keep four sequences of `len(y) * k_states^2` covariance cells, and above 2^26 cells (half a GiB per sequence) the call is now refused before anything is built, naming the counts that cost the states (`seasonal = s`, `freq_seasonal[i]`, `autoregressive = p`, the regressors under `mle_regression=False`). Bounding each count by `len(y)` alone, as 0.10.0 did for `seasonal`, let a period near the length of a long series request terabytes and end in an allocator abort instead of an exception.
- The exact-diffuse Kalman filter shared by `unobserved_components`, `tvp_regression` and every other model built on `tsecon-ssm` no longer refuses a genuine diffuse element late in a long diffuse period. Its roundoff test compared `F_inf` with a magnitude bound carried through the transition as `|T| P |T|'`, and that bound grows with every period even when `T` preserves norms: about fourfold per period under a dummy seasonal (`T^12 = I`, but the spectral radius of `|T|` is 1.9995) and up to twofold under a cycle or trigonometric rotation. On a monthly local level + seasonal 12 with the same calendar month missing in two consecutive years, the genuine `F_inf = 1.091` at t = 26 met a threshold of 203.8 and was refused. `P_inf` then never washed out: `nobs_diffuse` came back as the sample length (120 instead of 27 or 39), `std_resid` was NaN throughout, and the log-likelihood was 0.64 to 2.87 too low on seven such cases (fixed and stochastic seasonal, with `autoregressive=1`, with a regressor under `mle_regression=False`). The MLE climbed the wrong surface (−180.97 against statsmodels' −178.84). A year or more missing at the start of a monthly seasonal series did the same, the bound compounding through the whole gap: with the first 12 values missing under a local level + fixed seasonal 12, or the first 16 under a local linear trend + seasonal 12, `nobs_diffuse` came back as 120 instead of 24 and 29 and the log-likelihood 0.99 too high and 1.76 too low. With N(0, 1) regressors in the state and nothing missing, the diffuse period could also run one observation long (16 instead of 15, log-likelihood 2.0e-4 low). The test now reads `F_inf` from a square-root factor of `P_inf`, whose resolved directions are removed by an orthogonal projection, and compares it with the diffuse covariance with nothing resolved, carried by the actual transition. The update arithmetic is unchanged, so every existing golden and the 0.10.0 bit-for-bit pins hold. Eleven new statsmodels goldens (`long_diffuse` in `fixtures/uc_extensions.json`) and one MLE now cover the defect, and `scripts/uc_long_diffuse_evidence.py` replays the old and new decisions.
- The same test had also taken leftover roundoff for a diffuse element on a diffuse cycle at a frequency near zero. The `lambda -> 0` divergence documented in 0.10.0 ("25 points over four decades") is 9.2 points. The rest was roundoff: at `lambda = 1e-6` the log-likelihood is now −178.95 instead of −162.53. Each two decades of frequency add `ln 100 = 4.6`, as the one weakly resolved diffuse element predicts. The default `cycle_period_bounds` still keeps a fit out of that region.
- `unobserved_components(exog=..., mle_regression=False)` no longer refuses well-scaled regressors as "too far apart in scale". The units re-check compares a fit with the same model on unit-scaled columns, and the filter defect above made the two disagree on 2 of 400 seeds of a local level + seasonal 12 + one N(0, 1) regressor (largest |x| about 2.8). Now none of the 400 is refused, and each ends the diffuse period where statsmodels does. If the two still disagree while every column's largest absolute value is within a factor of 100 of 1 and of the others, the refusal no longer blames the units or advises rescaling: it says that the diffuse period sees some combination of the coefficients and the level, trend and seasonal states only weakly (a nearly collinear column), and points to dropping that column or to `mle_regression=True`.
- The unobserved-components card now quotes the stationary-cycle recovery from 400 seeds (`scripts/mc_uc_stationary_cycle_recovery.py`): median |period error| 0.45, median |damping error| 0.022, and 2 of the 400 fits miss. It no longer quotes the 8-seed smoke test's medians (0.637 and 0.0117) as the property.
- `ardl_bounds_test`: the bounds F keeps its accuracy when the series sit far from zero beside their variation. It was the Wald form through an explicit inverse of the restriction block's covariance, which in case 2 (the constant tested with the levels) is as ill-conditioned as (level / variation)^2: on the audit's design, increments with sd 0.015 under a level of 1e5, the F was 10.06 instead of 12.935 (22% off), and at 1e6 the call was refused as "exact linear combinations" although nothing was collinear. The F is now the equal restricted-versus-unrestricted SSR F from one QR with the restricted columns last, centred first when the model has a constant (cases 2-5), which leaves both fits unchanged. On a seeded fixture shifted by levels up to 1e6 it holds the exact-rational referee at 1e-10 (worst 2.1e-15 in cases 2-5, where statsmodels' F is up to 0.41 off), and the 121 statsmodels cases are unchanged at 1e-10. A design whose lagged level is a copy of the constant at double precision (1e12 over increments near 0.01) is refused as numerically singular with that reason and the fix — subtract the offset — instead of as a non-positive-definite covariance. Data whose squares leave double precision (`y` and `x` near 1e-160, or near 1e160 in case 1) is refused naming the largest `|y|` and `|x|` and the fix, rescale, instead of as a non-positive-definite covariance or, for a `y` near 1e-155, by returning a subnormal `ssr` and an infinite F.
- `ardl_bounds_test(order=b"3")` (or a `bytearray` / `memoryview`) is refused like `order="3"` instead of being iterated as ints and fitted as order [51]. A two-dimensional `order` is refused too: a DataFrame iterates over its column labels, so `order=pd.DataFrame(..., columns=[1, 2])` was fitted as orders [1, 2]. A 1-D Series is still read by value. `variance_ratio` now refuses `bytearray` and `memoryview` lags as it already refused `bytes`.
- The `ardl_bounds_test` docstring said the response-surface p at a tabulated critical value is off its nominal level by up to 0.001; it is up to 0.0013 (90%), 0.0010 (95%), 0.0003 (99%) and 0.0001 (99.9%), as the model card says.
- The input layer's wrong-type message no longer also blames an integer count that sits beside an integer handed to a `None`-default flag: `auto_ets(y, damped=1, horizon=5)` used to read "damped=1 and horizon=5 are of type int"; it now names `damped=1` alone. A parameter whose declared type takes ints is never the slot that refused one. The declared type is read from the shipped stub's annotation, so this covers counts whose default is a `None` sentinel as well as those with an int default: `ardl_bounds_test(y, x, max_lag=3, max_order=2, ic=1)` names only `ic=1` (it used to name all three and say they take "a string option"), and `unobserved_components(y, exog=X, autoregressive=1, mle_regression=1)` names only `mle_regression=1`. NumPy scalars count as their Python kind, so `max_lag=np.int64(3)` beside `ic=np.int64(1)` is cleared too, and a float data array is no longer named beside a float handed to a string option. Without a readable stub the rule falls back to the signature defaults.
- `ewc_default_b(n)` (Rust `tsecon_hac::ewc_default_b`, and with it the default `b` of `ewc_lrv` and `ewc_b` of `ols(se_type="ewc")`) is now exactly `round(0.4 n^(2/3))` for every `n`. It evaluated a double-precision `n^(2/3)`, whose ~1e-15 relative error rounds the wrong way where `0.4 n^(2/3)` sits within about 1e-6 of a half-integer: `n = 1,755,027,219` gave 581990 instead of 581991. The float value is now only a first guess, corrected in integer arithmetic (`r` is the rounding iff `125 (2r - 1)^3 <= 64 n^2 < 125 (2r + 1)^3`). Every `n` up to 10^6 already rounded correctly, and `ewc_lrv`/`ols` refuse samples that large at the default `b` on their work budget, so only direct callers of `ewc_default_b` past about 1.75e9 saw the off-by-one. `fixtures/ewc.json` now pins eleven such `n`, and ten that sit just below a half-integer, against the integer rule, and its generator no longer shares the float formula.
- `tsecon.summarize` labels a vector with a name list only when the two belong together. It used to label any 1-D vector with the first list of strings of the same length, so equal lengths put coefficient names on unrelated outputs: `ardl_bounds_test`'s four bound levels next to a four-parameter UECM (every single-regressor ARDL(1, 1) at the default case) read `crit_levels (4,) [const=0.900000, y.L1=0.950000, ...]`, `panel_fama_macbeth`'s per-period flags read as coefficients when T equals K, and `unobserved_components` forecasts took the variance-parameter names. Labels now come from an explicit pairing, such as `param_names` with `params`/`se`/`bse`/`tvalues`/`pvalues` and the per-parameter `se_valid`/`boundary` flags, `long_run_names` with the `long_run*` vectors, and `full_param_names` with the `full_*` vectors. Every other vector is shown unlabelled.
- `historical_decomposition(identification="cholesky")` silently ignored non-empty `restrictions` and `narrative_restrictions`; they are now refused, while empty lists are still accepted. Its inert-keyword message suggested `identification="narrative"`, which is not an accepted value; it now points to `identification="sign"` with `narrative_restrictions`. A cholesky-mode `horizon` far above `T_eff - 1` no longer reaches the allocator, and the output is unchanged. `lags=0` is refused naming `lags` (the message used to read "lag length p").
- The `var_diagnostics` documentation misdescribed JMulTi's Doornik-Hansen variant: the Rust module doc and the binding docstring said it uses the symmetric square root with different, transformed moments, and they and the stub said it was not provided. JMulTi's "Doornik & Hansen (1994)" block uses no transforms: it is the symmetric-root Jarque-Bera, now `jarque_bera_symmetric`. The transformed test of the Doornik-Hansen (2008) paper is a different statistic, now `doornik_hansen`.
- `arima_fit` and `auto_arima` refuse `forecast_steps` above 1,000,000 before anything is fitted, as `ets_fit` refuses its horizon. Every forecast step is materialised, so `forecast_steps=2**33` used to request 64 GiB per forecast vector and abort the whole process on the failed allocation, under either `method`; `2**30` was still running past 7 GB of memory after two minutes.
- VAR roots no longer depend on the units of the series. Companion-matrix eigenvalues were solved on the raw matrix, and a QR iteration is accurate only relative to the matrix norm: with three series in units (1e7, 1, 1e-7), a level in currency units next to a rate in decimals, the companion's entries span 3e-15 to 8e13, and a VAR(2) whose smallest root is 1.000887 came back from `var_fit` with `min_root` 0.997715, `max_root` 2.124 instead of 2.366 and `is_stable=False` (2.3e-8 relative at units 1e+-5, 4.3e-6 at 1e+-6). Every companion eigenvalue solve now runs on an exactly balanced matrix (a diagonal similarity by powers of two, as LAPACK's `dgebal`; `tsecon_linalg::balance`): `var_fit`'s `min_root`/`max_root`/`is_stable`, `var_diagnostics`' `roots`/`eigenvalue_moduli`/`is_stable`, `long_run_svar_bands`' `min_root` and `n_unstable_draws` (90 against 47 on that sample), the Kilian stationarity shrink of `bias_correct=True` in `long_run_svar_bands` and `var_irf_bands` (whose bands moved by up to 1.25e-2 relative under that change of units), the stability check of `proxy_ar_sets`' bias correction, `echo_state_network`'s reservoir radius, the Lyapunov initialisation check and the `jsz_fit` starting eigenvalues. The roots match a 60-digit mpmath solve at 1e-12 on companions with entries spanning 3e-15 to 8e13 (`fixtures/companion_roots.json`), and the Kilian bands and `n_unstable_draws` are the same in either unit system. On well-scaled data the roots move only at the last bits (the worst error against mpmath on the `var_diag.json` fits fell from 5.3e-14 to 6.5e-15; `lab/audit/round16/var_numerics/before_after_valid_calls.py`) and every golden holds.
- A singular residual covariance is now refused for what it is, not blamed on a duplicated column. A sample that leaves fewer residual degrees of freedom than series (`len(data) < lags + n_trend + k*lags + k`) has a singular `Sigma_u` whatever the data; `var_fit` and every callable that fits a VAR told the caller to drop a redundant column, or, when rounding let the factorisation through, returned a meaningless `llf` and information criteria. It is refused before the fit, naming the rows needed and the largest lag order that fits (audit round 15, B15-VAR-1); `var_select_order`'s too-short-sample advice now names its keyword `max_lags` (it said `maxlags`). In the bootstrap arms of `long_run_svar_bands` and `var_irf_bands`, a pseudo-sample whose resample drew at most k distinct residual rows has a singular refit covariance even though the full sample is fine (with k = 2, lags = 1 and 1,000 draws, at least one draw does so with probability 1.00, 0.96 and 0.35 at T = 7, 8 and 9); the call aborted with the same false message and no replication index — or, since the Cholesky factorization let most of these exactly singular covariances through by rounding, kept a meaningless draw, depending on the platform's floating-point kernels. Such a draw is now recognised by counting its distinct rows, and the first one is reported by index, as the docstring promised, on every platform. The Kilian inner bias bootstrap refits only the slopes, and the reduced-form responses of `var_irf_bands(orth=False)` never read the refit covariance (bit-identical coefficients and `sigma_u`), so neither fails on such a draw: `bias_correct=True` no longer fails where plain Efron succeeds. The structural-identification card no longer calls a failed refit measure-zero.
- `multivariate_normality` and `var_diagnostics`: the symmetric-root Jarque-Bera (`*_symmetric` keys) keeps its accuracy when the columns are on very different scales. Its inverse root came from an eigensolver accurate only relative to the largest eigenvalue, which loses digits in proportion to trace / smallest eigenvalue: 2.0e-10 relative at a column-scale ratio of 1e3, 1.3e-6 at 1e5 and 7.0e-5 at 3e5, inputs the 1e-12 x trace floor accepts. It is now built from the covariance's Cholesky factor by a one-sided Jacobi SVD, accurate relative to each eigenvalue: on 44 skewed panels up to a ratio of 10^5.75, in every column order, it matches a 60-digit mpmath reference at 1e-10 (worst 1.3e-12, `fixtures/var_normality_graded.json`). On well-scaled data it moves only at the last bits (worst error against mpmath on the 16 JMulTi residual matrices and five seeded panels 2.1e-14, against 3.6e-14 before), the JMulTi and transcription pins hold, and the Cholesky and Doornik-Hansen statistics are bit-for-bit unchanged.
- `multivariate_normality` validates its input once (it ran the validation, centring, covariance and correlation eigendecomposition once per statistic, with strided inner loops) and refuses a residual matrix past a work budget of 2^34 units of `5 T k^2 + 20 k^3` (about 17 s) or a working set above 2^28 values (2 GiB), before any work, naming `resid`, the largest column count at that row count and the largest row count at that column count. `T = 1500, k = 1000` ran for 98 s with the GIL held and is now refused in milliseconds; the docstring and model card state the cost.
- The non-finite refusal of `multivariate_normality` explained itself with the VAR estimator ("would corrupt every coefficient"), which a residual normality test does not have; so did the moving-average expansion of a VAR's coefficient matrices and the bootstrap sup-t draws. Each now states its own consequence; `var_fit`'s message is unchanged.
- An absurd `horizon` no longer kills the interpreter in the VAR callables built on the moving-average expansion. `var_irf`, `var_fevd`, `var_irf_bands`, `connectedness`, `fvar_scenario`, `mean_group_var` and `long_run_svar` aborted on a failed allocation at `horizon=2**31` (120 GB). They now check one shared budget of 2^28 values (2 GiB) before anything is allocated, and refuse naming `horizon` with the largest horizon that fits: 399456 on two variables, 262143 on three. The budget counts real storage, meaning padded matrices plus the Python lists. `mean_group_var` also counts the path it keeps for each entity. The engine check sits in `ma_rep`, so every caller of the expansion inherits it. The forecast paths refuse an oversized count naming `steps`.
- `var_irf_bands(method="bootstrap")` now has a working-set budget. `n_boot=10**7` used to panic in a worker thread and then hang, and `horizon=2**31` aborted the process. The refusal names `n_boot` with the largest count that fits (2886323 on two variables at horizon 10), or `horizon` when no count fits. `long_run_svar_bands` uses the same budget. Its documented count of "real storage" had been about half the measured peak: an admitted `n_boot=4_000_000` at `horizon=0` aborted at 4 GB (it now completes at a 1.1 GB peak). Each replication now writes into its slot of one store instead of keeping `horizon + 1` padded faer matrices. The per-replication peak on two variables at horizon 12 fell from 4087 bytes to 647 bytes, against 848 bytes counted, and every band is bit-identical (`lab/audit/round16/var_budgets/`). With `bias_correct=True` the inner Kilian estimates are now kept the same way. They used to be cloned into matrices of their own, which fragmented the heap to 5644 bytes per replication against 2032 counted on three variables, so the largest admitted `n_boot` (1056780) aborted at a 4 GB cap; it now completes at a 1.16 GiB peak (1190 bytes per replication). `LongRunBands::irf_draws` and `long_run_draws` are now flat row-major arrays.
- `var_irf_bands(method="asymptotic")` caps the work of its delta-method Jacobians, which is QUADRATIC in `horizon`, at 2^28 multiply-adds, the cap `long_run_svar_bands` already applied. At huge horizons the call used to run for hours. The cap allows 2047 periods on a bivariate VAR(8) (3.4 s). Both delta arms now name the term that is over in their size refusals:
  - `horizon and lags` for the pointwise working set;
  - `horizon and band_scope` for a family's joint covariance;
  - `band_n_sim` for the sup-t simulation;
  - `horizon` for the Jacobian work.
  `long_run_svar_bands` used to open every such refusal with "horizon and band_scope", even when `band_n_sim` was the only value out of range. It also told a pointwise band to change `band_scope` or `band_n_sim`, which that band refuses as inert. When `lags` alone exceeds the budget, the refusal now names `lags`.
- `band_n_sim` no longer kills the interpreter. `lp`, `smooth_lp`, `var_forecast` and `var_irf_bands` used to allocate `K * band_n_sim` uniforms unchecked (120 GB at `2**31`). The shared simultaneous-band helper now carries the sup-t budget: `(K + 1) * band_n_sim` values within 2^28 and `n_families * band_n_sim * K^2` multiply-adds within 2^36. The refusal names `band_n_sim` with the largest count that fits (19173961 for `lp` at its default 12 horizons). The simultaneous band of `var_forecast` also budgets its joint covariance, `(steps k)^2` values whose cost is CUBIC in `steps`; it refuses past about ten seconds of work, naming `steps` (685 on two variables). `band_n_sim=0` is refused as "band_n_sim must be at least 2", where the message used to say `n_sim`.
- `var_irf_bands` now refuses inert keywords, as `long_run_svar_bands` (which shares its engines) already did. It used to accept them silently and return output bit-identical to the default call. The two callables share one rule, compared to the defaults:
  - `n_boot` and `seed` with `method="asymptotic"`;
  - `band_seed` and `band_n_sim` anywhere but the asymptotic sup-t band;
  - a non-default `band_scope` with `band="pointwise"`.
  Calls through `VARResults.irf_bands`, which forwards the defaults, are unchanged.
- `long_run_svar(lags=0)` is refused naming `lags`; the message used to name the engine's `coefs` argument. `long_run_svar(restrictions=[(0,)])` is refused naming `restrictions`. Both rules are shared with `long_run_svar_bands`. `normalize="long_run"` is now documented for what it does: it makes each shock's long-run pivot positive, which is `LR[m][s]` with `m` the number of long-run zeros in the shock's column. That is the diagonal only under the recursive pattern; under a permuted pattern the diagonal can be negative. The docstrings, the `normalize` refusal and the structural-identification card had said "positive long-run diagonal". `help(long_run_svar)` now gives the `impact_signs` index range as 0..k-1, matching the stub.
- `dfm_smooth` (and every multi-series model on the shared univariate Kalman filter of `tsecon-ssm`) no longer adds roundoff to the log-likelihood when more than `r` series with zero idiosyncratic variance are observed in the same period. The first ones pin the factors and the rest are deterministic functions of them, so their prediction variances are roundoff of the pinning update; the filter's informative-element test read that against a reference that had collapsed too, took the update on dust and added about +20 points whose sign and size followed the roundoff (`18.657` instead of `-1.737` on the audit's two-period repro; 4 of 24 column orders wrong on a `T = 100` panel). An update now also has to clear `TOLERANCE_CANCEL` of the variance the element could see at the start of the period, so the redundant element is skipped like a missing value: `loglik` is the density on the support, the value with that cell set to NaN. When the pin was itself nearly redundant (two zero-variance series whose loadings are a small angle apart), its downdate leaves dust of order `eps / angle` that clears that test too, so such an `F_*` — one within `1e-6` of the variance the element could see — is read again off a square-root companion of `P_*` (Potter downdates, whose dust is of order `(eps / angle)^2`) and taken only if it clears the test there; with loadings `0.02` rad apart every column order that pinned with that pair had come out 115 to 839 points too high over 60 periods. Single-series models are untouched (for the first element updated in a period the new test is implied by the old), and the companion is built only in a period that has such an element. Pinned in `fixtures/dfm_smooth.json` (`singular_cases`) against statsmodels on the panel with the redundant column missing and an exact rational / 80-digit Kalman filter, at 1e-12, and the nearly collinear case against the dense Gaussian density of the non-redundant cells.
- The shared OLS engine (`tsecon_hac::ols`, behind `ols`, `umidas`, `adl_midas`, `lp`, `har_rv`, `predictive_regression`, `breusch_godfrey_test` and the other least-squares callables) solves by Householder QR of the design instead of Cholesky on `X'X`, after dividing `y` and every column by a power of two near its largest magnitude (exact, so it changes no bit on ordinary data), and builds its robust covariances from per-observation influence vectors instead of multiplying the sandwich out. On a persistent level target `adl_midas` lost digits to the squared condition number: params came out `2.2e-8` relative from the exact least-squares solution on a log-GDP level (`2.8e-5` at `1000 + 0.01 AR(2)`), against statsmodels' `1e-12`; they are now `2.9e-13` from it and the HAC standard errors `1.3e-13` (statsmodels' own: `7.8e-10`), pinned in `fixtures/adl_midas.json` (`level_cases`) against an exact rational solve. Finite inputs no longer come back as NaN: `adl_midas(y * 1e77, ...)` returned NaN standard errors, `y * 1e154` a false "collinear columns" refusal and `y * 1e155` or `hf_lags * 1e154` NaN params, bse and R² as a success; each now returns the rescaled fit, as does `umidas`. Well-conditioned fits move only at roundoff (every golden holds; `adl_midas`' worst deviation from statsmodels went from 3.2e-14 to 6.9e-15), and the rows stream through the QR in blocks, so `breusch_godfrey_test` at its work cap takes 15 s where the normal equations took 29 s.
- `dfm_smooth` no longer factors its `N x N` diagonal observation covariance: the state-space builder accepted every `H` and `Q` through a dense jittered Cholesky, an unpriced `O(N^3)` one-off with about six `N x N` buffers that took 18–20 s and 3.1 GB at `N = 8192` (0.4% of the work cap) and failed under 2.5 GB of address space with an allocation error that named no argument. A diagonal with a nonnegative diagonal is now accepted as it is (any other matrix takes the factorization as before, with the same verdict): `N = 8192` takes 0.9 s and 556 MiB, and `idiosyncratic = 1e308`, whose density is representable, returns it instead of a refusal that blamed an overflow of the recursion (only that factorization overflowed). The calls at the cap that took 20–36 s at `N = 8192` now take 4–17 s (`lab/audit/wave11/dfm_smooth_cost.py` gained the wide-`N` shapes). An allocation refusal from the input layer now gives a request under 1 GiB in MiB (it read "0 GiB").
- Complex input is refused by name instead of being truncated to its real part: `dfm_smooth`'s `loadings`, `factor_ar` and `factor_cov` and `var_conditional_forecast`'s `conditions` and `condition_sd` accepted a complex array, or a list of `np.complex128` cells, and silently used the real part (a `ComplexWarning` was the only sign). They now share the element-kind check `impact` already applied, which names the argument and, for a cell, its position. A complex pandas `DataFrame` or `Series` passed to any callable is no longer cast to `float64` by the input layer (which dropped the imaginary part the same way): it reaches the boundary as the complex array it holds and is refused there, as a complex NumPy array is.
- `umidas(se_type="nonrobust", maxlags=...)` is refused, as `adl_midas` refuses it: `maxlags` is the HAC bandwidth and was ignored, whatever its value.
- Refusals that spoke of the engine's variables name the keyword: `dfm_nowcast` and `dfm_news` reported an oversized `factor_order` as the factor VAR's "lags = p" (and an explosive fitted factor VAR as "the transition matrix is not stable"), `dfm_news` an out-of-range `target_series` as "series index N", and `factor_model` `n_factors = 0` as "1 <= r <= min(n, N)". Each now names the keyword and the largest admissible value (`factor_order <= (T_b - 1) / (n_factors + 1)` on the `T_b`-row balanced block, `target_series <= N - 1`, `n_factors <= min(T, N)`).
- Absurd sizes in the structural-identification and Bayesian callables are refused by name before anything is allocated, instead of aborting the interpreter ("memory allocation of 120259084344 bytes failed" at `horizon=2**31`) or hanging (audit round 16): `horizon` in `bvar_irf_draws`, `bvar_ssvs`, `sign_restricted_svar`, `narrative_svar`, `zero_sign_svar`, `fry_pagan_svar`, `robust_svar_bounds`, `historical_decomposition(identification="sign")`, `hetero_svar`, `max_share_svar`, `proxy_svar`, `proxy_ar_sets`, `proxy_svar_bands`, `favar`, `nongaussian_svar` and `structural_fevd`; `n_draws` in `bvar_irf_draws`, `bvar_ssvs`, the sign, narrative, zero-sign and Fry-Pagan samplers, `robust_svar_bounds` and `historical_decomposition(identification="sign")`; `n_chains` in `bvar_ssvs`; `n_boot` in `proxy_svar_bands`; `rf_draws` in `proxy_ar_sets`; `n_grid` in `bvar_hierarchical` (capped at 10000); `n_weight_draws` in `narrative_svar` and `historical_decomposition`. The working set, counted as real storage (padded matrices, one RNG substream per draw and the returned lists), is budgeted at 2^28 values (2 GiB) by a shared `tsecon_bayes::budget` module; the narrative weight loop is capped at 2^35 multiply-adds (at most about a minute) and the `proxy_ar_sets` delta-method Jacobians, quadratic in `horizon`, at 2^32 (under half a minute). Each refusal names the keyword (never one already at its minimum) and the largest value that fits with the other arguments as passed, under every budget of the call at once (memory and work, or the draws and the decomposition kept with them), so the quoted value is admitted; and a draw count of 2**40 no longer reaches the RNG layer's unnamed spawn-limit error. Valid calls are bit-identical.
- Refusals in these families name the Python keyword: `n_draws=0` (it read "n_posterior_draws") and `max_tries=0` ("max_tries_per_draw") in `sign_restricted_svar`, `narrative_svar`, `zero_sign_svar`, `fry_pagan_svar` and `historical_decomposition`; `lags=0` in `bvar_ssvs` and `nongaussian_svar` ("lag length p"; `nongaussian_svar` now refuses before its FastICA iterations); `rf_draws` in `proxy_ar_sets` ("draws"); `hac_lags` in `proxy_ar_sets` and `proxy_first_stage` ("HAC bandwidth"). A sample too short for the AR(`scale_ar`) scale regressions is refused naming `scale_ar` and the largest order the sample supports in `bvar_fit`, `bvar_irf_draws` and `bvar_hierarchical`; `bvar_hierarchical` used to report it (and `scale_ar=2**31`) as a "poorly conditioned" non-convergence.
- `historical_decomposition` validates `identification` before the keywords that depend on it: a mistyped mode passed with `impact=` (`"Impact"`, `"impcat"`, `"long_run"`) is refused as an unknown identification, with a did-you-mean hint, instead of being described as a mode that "identifies its own shocks". `narrative_svar` and `historical_decomposition(identification="sign")` refuse a non-default `n_weight_draws` without `narrative_restrictions`, where every weight is 1 and it was silently ignored.
- `structural_fevd` validates `sigma` on every path and refuses it, naming it, whenever it is passed with `impact` (even as `"dfadj"`): it only scales the default Cholesky, and `sigma="bogus"` used to be accepted there. Its default is now `None`, read as `"dfadj"`, so calls that do not pass it are unchanged. `lags=0` is refused on both paths as "the FEVD needs a VAR with at least one lag" (it read "a BVAR needs at least one lag", or "lag length p" with `impact`).
- Extreme-scale impact matrices: `structural_fevd` forms its shares on row-scaled responses (a power-of-two scale, exact), so an `impact` of any finite scale gives the scale-1 shares; beyond about 1e154 they were NaN, and below about 1e-154 wrong, then refused as "degenerate". `historical_decomposition(identification="impact")` applies the `numpy.linalg.matrix_rank` rule to a unit-scaled copy, so an invertible `impact` at 1e155 is no longer called singular, and forms `shock_covariance` from unit-scaled shocks; an `impact` whose shocks or shock covariance leave the double range is refused, naming `impact` with a rescale hint, instead of returning inf or NaN.
- The input layer casts a pandas object to float64 only when its values are real numbers (bool, integer, float, or an object column of plain reals such as a nullable-float frame). A complex, datetime, string or `Decimal` frame is refused like the same ndarray, for data and for `impact` alike, instead of being truncated to its real part (with only a `ComplexWarning`), read as epoch nanoseconds or parsed from numeric strings; an object ndarray of plain reals is accepted like its frame. A negative integer inside a restriction spec is named by its path, e.g. `restrictions[0][2]=-1` or `narrative_restrictions[0]['period']=-1`, as an index, instead of the unnamed "the parameter counts something" message.
- `lp`, `lp_iv`, `lp_multiplier`, `lp_state`, `quantile_lp`, `flp` and `flp_scenario` refuse a `horizons` the sample cannot reach before anything is sized by it, and the message names the largest admissible `horizons`. Each used to reserve `horizons + 1` slots per output before its sample check, so `horizons=2**31` asked for 16 GiB and aborted the interpreter. `quantile_lp` also names `n_lag_controls` when it alone leaves even horizon 0 short; that was reported as "horizon 0 leaves nobs = 0 ... lower the maximum horizon".
- The machine-learning size arguments are checked against a 2^28-value (2 GiB) working-set budget, with checked arithmetic, before anything is allocated, and are refused by name with the largest value that fits: `boosting(n_steps)`, `kernel_ridge(rff_features)`, `lasso_path(n_lambdas)`, `mlp_regression(hidden, n_seeds, max_epochs, patience)`, `random_forest(n_trees, n_permutations)` and `cv_splits(n)`. A count of 2**31 in any of them aborted the interpreter in the allocator. `cv_splits` counts the lists it returns (40 bytes per index), and names `train`, `horizon` or `k` when not even one fold fits. `mlp_regression` no longer reserves its loss paths from `max_epochs`, so `max_epochs=2**31` with a validation split runs until early stopping; a `patience` that leaves early stopping no room to fire before such a `max_epochs` is refused by name. Its `hidden` now reaches the parser as given instead of as a float64 array: the list `[2**62]` is refused by the 2**48 pre-flight instead of raising a `PanicException` that `except Exception` does not catch, a bad width such as `-1` (bare or as an element) is named, and a 1-D array of widths is accepted.
- `lasso_path` and `pds_lasso` refuse `max_iter=0` and a zero, negative or NaN `tol` by name, as `lasso` does. They were reported as non-convergence after one sweep (or after `max_iter` sweeps), and `lasso_path(n_lambdas=1, max_iter=0)` returned. `kernel_ridge` refuses a kernel matrix with a non-finite entry, naming `degree`, `gamma` and `coef0`: `kernel="polynomial", degree=2**31` was blamed on a rank-deficient kernel that a larger `alpha` would fix, and a test row with a negative base under a non-integer `degree` came back as a NaN prediction.
- `regression_tree` and `random_forest` name `min_samples_leaf` or `min_samples_split`, with its largest admissible value, when it alone asks for more rows than `x` has, and `kernel_regression` names `block` the same way. They said only `insufficient data: N observations, at least M required`, which the new message keeps.
- A forecast horizon above 1,000,000 steps is refused by name before anything is fitted in `garch_fit`, `ccc_garch` and `dcc_garch` (`forecast_horizon`), `gas_volatility` (`horizon`), `theta_forecast` (`steps`) and `conformal_forecast` (`horizon`, every method), as `arima_fit` and `ets_fit` already refused theirs. `2**31` used to request 16 GiB and abort the interpreter in the allocator in all six. The cap sits in the Rust cores (`tsecon_garch::check_forecast_horizon`, which `GarchResults::forecast_variance` runs; `tsecon_gas::check_forecast_horizon`; the step check shared by the `tsecon-forecast` point forecasters and conformal methods), so every caller is covered. `ccc_garch` and `dcc_garch` also size their `(horizon, k, k)` forecast paths and the nested lists they are returned as against a 2^28-value (2 GiB) working set, so the largest admissible horizon shrinks with the number of series: 164,987 steps for a ten-series `dcc_garch`, where `10**7` at two series used to abort, or run past a minute, under a 4 GB memory limit. The refusal names `forecast_horizon` and the largest horizon for that `k`.
- `arima_fit` refuses an absurd ARMA specification before anything is allocated, naming `p`, `q` and `seasonal` and the largest state dimension that fits. The exact likelihood runs a Kalman filter on a state of dimension `m = max(p + s*P, q + s*Q + 1)`: one evaluation costs about `(4 n + 200) m^3` multiply-adds and holds `3 (n + 1) m^2` values, and every fit evaluates it at least `2k(k + 2) + 1` times (one gradient and the observed-information Hessian behind `bse`). The guaranteed work is capped at 2^37 multiply-adds (CSS: its recursion plus the exact filter pass behind the residuals) and the filter storage at 2^28 values (`ArimaSpec::estimation_cost`). `seasonal=(1, 0, 0, 199)` and `seasonal=(50, 0, 0, 4)` on 200 observations ran past 40 seconds with no end in sight, and `p=1000` on 2,000 observations would have held 48 GB of filter covariances per likelihood evaluation; each is now refused at once. An AR(30) on 200 observations (123 s) and a weekly SARMA(1,1)(1,1)_52 on 520 observations (227 s) stay inside the budget (`lab/arima_budget/arima_cost.py`). `auto_arima` records a candidate past the budget as `fit_failed`, and the `"arima"` conformal base reports it.
- The too-few-observations refusal of a seasonal `arima_fit` names the seasonal specification when the seasonal part consumes the series. `arima_fit(y, p=1, seasonal=(1, 0, 0, 199), method="css")` on 200 observations said "Lower p, d, or q", and lowering `p` to 0 was still refused; it now points at the seasonal orders or the period (`seasonal=(P, D, Q, s)`) and counts the residual degree of freedom in its explanation (205 = 200 presample values + 4 parameters + 1). Seasonal differencing that drops the whole series (`seasonal=(0, 3, 0, 70)`) names `D` and `s` the same way. Non-seasonal wording is unchanged.
- Size refusals in the forecasting and multivariate-volatility callables name the Python keyword and its largest admissible value instead of "series has N observations but needs at least M; ... reduce the seasonal period / horizon" or an engine variable. `conformal_forecast` / `conformal_backtest` name `calib`, `n_eval` or `horizon` (whichever asks for the most when the grid `horizon + calib (+ n_eval) + 1` does not fit, or when its first training window is shorter than the base forecaster needs: `conformal_forecast(y, horizon=2, calib=197)` on 200 observations used to say "Theta method: series has 2 observations ... reduce the seasonal period / horizon") and `lags` when the AR design's `2 * lags + 2` observations do not fit (for split/aci, in the first training window). Under `method="enbpi"` the bootstrap ensemble is sized before any random stream is drawn: a work budget of 2^34 multiply-adds and a memory budget of 2^28 values, refused naming `n_boot` and the largest that fits (or `horizon` / `n_eval` when not even two models fit). `n_boot=2**31` used to abort the interpreter allocating 154 GB of random streams, and `2**40` gave an unnamed "rng error". The ensemble's leave-one-out scans now run model-major, with bit-identical output, so the largest admissible ensemble finishes: `conformal_backtest` on 200 observations with `n_eval=20` at the quoted maximum `n_boot=3272979` took 88 s, where the row-major scan was still running after 290 s. `backtest` checks `insample_period` against the first training window before the forecaster runs (`insample_period=0` used to be reported as an internal `period`). `dcc_test` names `lags` and the largest that fits (its `(T - lags) * k(k-1)/2` stacked rows must leave one residual degree of freedom beyond the `lags + 1` coefficients, and its pooled regression stay within 2^26 normal-equation entries and 2^34 multiply-adds), where `lags + 1` could overflow and a lag length between that bound and `T - 2` failed as a non-positive-definite `X'X` that blamed a redundant column. `auto_arima` refuses a `seasonal_period` longer than half a non-constant series when `D` comes from the seasonal-strength rule, a fixed `D` whose `D * seasonal_period` differences consume the series, and, with `D=0` fixed, a `seasonal_period` the series never completes (`seasonal_period=97` on 96 observations was still searching after 290 s), naming each with its largest admissible value before the search; `max_P` / `max_Q` past 6 are refused under those names, not `max_seasonal_p` / `max_seasonal_q`. `horizon=0` in `conformal_forecast` / `conformal_backtest` is refused naming `horizon` (it read "steps = 0").
- A draw or replication count no longer sizes a vector of random streams before anything checks it. `SeedSequence::spawn` and `Stream::substreams` built one stream per draw up front, so `n_boot=2**31` asked the allocator for 154 GB and aborted the interpreter, and `2**40` was refused with a message about the RNG spawn limit rather than a budget. The bootstrap replication driver shared by `setar_test`, `threshold_var_test`, `hansen_seo_test` and the VAR bootstrap bands now derives replication `i`'s stream inside its own task (`Stream::substream(seed, i)`, NumPy's `SeedSequence(seed, spawn_key=(i,))`), as the `var_girf` / `threshold_var_girf` engine now does for its history and draw streams, and the helpers that still materialize streams refuse more than 2^24 of them with a typed error before allocating. Every seeded output is unchanged: `fixtures/rng_substreams.json` pins the lazily derived streams against NumPy 2.5 at child indices up to 2^32 - 1, and the three bootstrap tests' seeded statistics and bootstrap draws are pinned against the pre-fix build. `setar_test`, `threshold_var_test` and `hansen_seo_test` refuse `n_boot` above 1,000,000 by name before any replication runs (the p-value's Monte Carlo standard error is at most 0.0005 there).
- Size arguments of six callables that aborted the interpreter at `2**31` are refused by name before anything is allocated, each stating the largest admissible value: `star` refuses `n_gamma * n_c` above 2^20 cells per candidate delay (naming both, e.g. "at n_c = 5 the largest admissible n_gamma is 209715"); `threshold_vecm` refuses `n_grid_beta * min(n_grid_gamma, n)` above 2^20 cells, naming `n_grid_beta`, when a beta grid is searched; `bootstrap_indices` and `philox_uniforms` refuse `n` above 2^28 (a 2 GiB output); `midas_weights` refuses `k` above 2^27; and `acm_term_premium` applies the 120000-period maturity cap `jsz_fit` already had, since its price recursion tabulates every period up to the longest maturity in the same way. That refusal, shared with `jsz_fit` and `jsz_loadings`, now names `maturities[i]`, the keyword, where it read `maturity[i]`; so does the zero or non-finite maturity refusal of every term-structure callable, which also no longer blames "Nelson-Siegel loadings" in `jsz_fit` and `acm_term_premium`.
- `markov_switching_ar` refusals name `k_regimes` and `order`. `k_regimes < 2` used to read "invalid model specification: a Markov-switching model needs at least two regimes", and a state space past the 4096-state cap read "expanded state space k^(order+1) exceeds the internal cap of 4096". The second message now gives the largest admissible `k_regimes` at that `order` and the largest `order >= 1` at that `k_regimes` (`k_regimes=3, order=20`: "at k_regimes = 3 the largest admissible order is 6"), or says that no `order >= 1` fits (`k_regimes=100`).
- Every seed-like keyword (`seed`, `band_seed` and `rf_seed`, in every callable that takes one) refuses a value outside `0 <= seed <= 2**64 - 1` by name with that range, including through `VARResults.irf_bands` and `plot_irf`. `seed=2**64` used to raise a bare `OverflowError: int too big to convert`, and `seed=-1` a generic message about counts.
- `stl` and `mstl` refuse iteration counts whose work would run for hours. `inner_iter`, `outer_iter` and `mstl`'s `iterate` are fixed loop counts with no early exit: `inner_iter=2**31` on a 96-observation monthly series ran for about a day, holding the interpreter and ignoring Ctrl-C. A request of more than 32 inner passes per STL fit (`inner_iter * (outer_iter + 1)`, the robust default's count) whose LOESS work exceeds 2^32 evaluation units (about half a minute, measured at 6.8 to 8.7 ns per unit) is now refused before any smoothing, naming the count and its largest admissible value: `inner_iter <= 770397` on that series, a request that runs in 29.8 s (`lab/stl_cost/stl_cost.py`). The default counts are never refused.
- `reset_test` refuses an oversized `max_power` before building any power column. It built every fitted-value power before running its degrees-of-freedom check, so `max_power=2**31` grew memory for about 50 s and aborted the interpreter. The augmented design is now sized first, against `n > k + max_power - 1` and the Breusch-Godfrey auxiliary-regression budgets, and the refusal names `max_power` and the largest that fits (it used to report the augmented design as "k = 5001 regressors"). A fitted-value power that overflows to infinity is refused naming `max_power` and the largest finite power; it reached the OLS engine as an inf "in the design column", blaming the data.
- `arch_lm`, `adf`, `dfgls`, `ng_perron` and `zivot_andrews` (its lag search and its break-date scan) size the lag design before building it. An order the sample admits but no machine holds used to abort the interpreter in the allocator: at `n = 10^6`, `arch_lm(nlags=400000)` and `adf(maxlag=400000, autolag=None)` asked for about 1.9 TB, and `zivot_andrews(autolag=None, lags=14000)` at `n = 10^5`, inside the trimmed window, for a 9.6 GB break-date design. Past 2^26 design entries (512 MiB) or 2^35 multiply-adds of regression, lag search or break-date scan (about a minute at the measured 1.1 to 1.7 ns per multiply-add), the call is refused by name in milliseconds, with the largest order that fits (`nlags <= 67`, `maxlag <= 65` and `lags <= 68` there; `lab/unitroot_cost/lag_cost.py`). Orders up to the default cap `ceil(12 (n/100)^(1/4))` are exempt from the work budget, so a default call is refused only when its design would not fit in memory, above about 610,000 observations; `check_stationarity` and `ndiffs(test="adf")`, which take no lag keyword, say so and point to `adf` with an explicit `maxlag`.
- Lag refusals of the diagnostics name the keyword the caller passed. `arch_lm(nlags=...)`, `dfgls` and `ng_perron` (`lags`, `max_lags`) said only "series has N observations but needs at least M"; `adf` said `nlags = ...` for its `maxlag`, `zivot_andrews` and `panel_unit_root` said `nlags`/`maxlag` for `max_lags` (and `panel_unit_root` for a fixed `lags`), `cw_test`/`gw_test` said "long-run-variance lag truncation" for `lrv_lags`, and `panel_unit_root(lrv_bandwidth=-1)` blamed an internal `bandwidth`. Each now names its keyword and the largest value that fits. A `zivot_andrews` lag outside the trimmed window, `lags <= int(n*trim) - 1`, is named as `lags` when fixed and as `max_lags` when the search chose it, with the largest that fits (it read `nlags = ...`). A Levin-Lin-Chu long-run variance that vanishes because `lrv_bandwidth` reaches the sample now names `lrv_bandwidth` (the message recommended `lrv_kernel = "bartlett"` to a call already using it). A period longer than half the series in `stl`, `seasonal_strength` and `nsdiffs` is refused as `period = P needs at least 2 * period = ... observations`, with `pass period <= n // 2`. `adf(regression="n")` on an even `n` at the statsmodels bound `n//2 - 1`, which leaves no residual degree of freedom, is refused naming `maxlag` instead of "series has n observations but needs at least n + 1".
- `check_series` validates `lags` and `max_breaks` up front, by name. For 1D input `lags` must be an integer `1 <= lags <= n - 3` (it was clamped silently: -1 and 0 ran Ljung-Box to lag 1, 2**62 to lag 93 on a 96-observation series, and 2.7 was truncated to 2); for 2D input, where it caps the VAR lag search, it must be `>= 1`, and the search bound is now computed in closed form (`lags=2**62` drove a pure-Python loop of that length and hung; it now returns in 0.08 s). `lags=0` on 2D input is refused instead of reported as a skipped search. `max_breaks` must be an integer in `[1, 10]` whatever the data: `max_breaks=-1` used to be accepted on a quiet series and raise a bare `OverflowError` naming nothing when the sup-F scan escalated to `bai_perron`.
- The `dsge_solve` docstring and stub no longer say the returned `verdict` can read indeterminate or no stable solution: a returned verdict always reads "unique stable solution (...)", and the other two regimes raise `ValueError` naming the regime, as the model card says.
- Refusals that the round-16 house sweep, re-run on the fixed wheel, still found naming no keyword now name it: `bootstrap_indices` and `proxy_svar_bands` (`block_length`), `vecm` (`coint_rank`), `favar` (`n_factors`, and `slow_indices[i]` for an index past the panel's columns), `gev_fit` (`return_periods`), and an index past its bound inside a restriction spec, named by its entry (`restrictions[1][2] = 9 is out of range: it must be below 5`) in `sign_restricted_svar`, `zero_sign_svar` (`zero_restrictions`, `sign_restrictions`), `fry_pagan_svar`, `robust_svar_bounds`, `narrative_svar` and `historical_decomposition(identification="sign")`. `conformal_forecast` and `conformal_backtest` no longer blame `calib` when the base forecaster's own setting asks for more data than any training window can hold (`period=2**31` on the default Theta base was reported as "calib = 30 is too large"); the refusal says so and names the setting. `proxy_ar_sets`' delta-method budget blames an absurd `lags`, not the default `horizon`.
- `dsge_solve`'s Blanchard-Kahn refusals gave their remedies backwards: an indeterminate model (fewer unstable roots than jump variables) was told to "add a jump variable", which makes it worse, and an explosive one to "remove a jump variable". Both now say to check `n_predetermined` (a variable the past fixes is predetermined; a forward-looking one is a jump) or to change the calibration so that the model has one explosive root per jump (for a policy rule, the Taylor principle).

## [0.10.0] - 2026-09-12

The Tier-1 gaps that a forecasting library is judged on, closed in one wave:
Harvey's structural time-series models and the full ETS taxonomy for the
univariate side, the conditional forecast and the residual diagnostics every
VAR write-up needs, the model-set verdict that replaces pairwise forecast
comparisons, and the cointegrating regressions applied work actually uses.
Beside them the gallery gains its first Phase-2-gate paper, and a hygiene round
takes the panel estimators off balanced data, puts a budget on the allocations
that could kill the interpreter, and makes every refusal name the parameter it
is refusing. Thirteen new callables, 179 to 192; 44 crates; 1939 Rust and 2344
Python tests, all green.

Audit round 14 swept the thirteen new callables, the `mask=` parameter and the
Blanchard-Quah page before release (126 candidates, 77 refuted, 10 confirmed and
fixed with 34 pins, 0 severe).

Building the structural models turned up three defects in the shared
exact-diffuse Kalman filter, one of which inflated a log-likelihood by tens of
points whenever a state the observation never loads on held the diffuse period
open — exactly what a twelve-period trigonometric seasonal builds. The whole
workspace suite is green on the fix with no pinned number moved.

### Added

- `unobserved_components` — Harvey's structural time-series models by exact-diffuse maximum likelihood: every statsmodels level/trend specification, dummy and trigonometric seasonals, the damped stochastic cycle, regressors estimated jointly, and missing observations. Returns parameters with observed-information standard errors and per-parameter pile-up flags, log-likelihood, AIC/BIC on statsmodels' `k_params + k_diffuse` convention, filtered and smoothed states and components with variances, standardized residuals, and forecasts with variances. Pinned at 1e-8 against statsmodels `UnobservedComponents(use_exact_diffuse=True)` on 26 component combinations and three NaN-inserted series; the MLE pinned to the better of two optimizers on the same criterion. The Nile local level reproduces the Durbin-Koopman book values (15098.5 / 1469.18 against 15099 / 1469.1).
- `tvp_regression` — regression with random-walk coefficients on the same machinery, with the Shephard-Harvey/Stock-Watson pile-up check on every coefficient variance, filtered and smoothed coefficient paths with variances, and statsmodels `RecursiveLS` as the zero-state-variance limit.
- **ETS — the innovations state-space exponential-smoothing family** (`ets_fit`, `auto_ets`; new crate `tsecon-ets`). All 30 ETS(Error, Trend, Seasonal) models of Hyndman, Koehler, Snyder & Grose (2002) and Hyndman, Koehler, Ord & Snyder (2008) by maximum likelihood over the smoothing parameters and (by default) the initial states, with the Hyndman (2008 §2.6.1) heuristic initialisation, exact class-1 prediction intervals from the Table 6.1 closed forms and seeded simulated intervals for every other class. `auto_ets` runs R's `forecast::ets` candidate search (AICc by default) and returns the winner fitted together with the ranked candidate table. Validated at fixed parameters against statsmodels `ETSModel` at 1e-10 for the twenty models whose smoother is the innovations form (and against its `simulate` for all thirty), against an independent NumPy transcription of the published recursion at 1e-12 for all thirty, against `holtwinters.ExponentialSmoothing` for the heuristic initialisation, and match-or-beat against `ETSModel.fit()` on 21 maximum-likelihood cases under two optimizers (worst shortfall 2.67e-6 relative; better than statsmodels' boundary-stalled optimum by 0.89 on log-UKgas ETS(A,A,A)). The ten multiplicative-seasonal models differ from statsmodels by convention, not by error; the gap is measured (0.276–0.487 in log-likelihood on the airline series) and stated. The selection loop is graded by seeded Monte-Carlo recovery, as `auto_arima` is: 0.90–1.00 at T = 600.
- `var_conditional_forecast` — hard-path conditional VAR forecasts (Doan-Litterman-Sims / Waggoner-Zha closed form): conditional path, per-horizon covariance and intervals, the implied minimum-norm reduced-form and Cholesky-orthogonalised shocks, and a Mahalanobis plausibility p-value; `conditions` as a horizon×k nested list, NaN array or DataFrame with free cells. Two exact goldens: the closed form in NumPy (1e-10) and statsmodels' `VARMAX(...NaN future...).smooth(params)` Kalman-conditioning route (1e-8, the two agreeing at 1.8e-15); measured 95% conditional coverage 0.9470–0.9605.
- `var_diagnostics` — multivariate Portmanteau (unadjusted and adjusted), multivariate Jarque-Bera with skewness/kurtosis components, and the stability roots, matching statsmodels `test_whiteness` / `test_normality` / `roots` at 1e-10; measured size 4.60% / 5.40% / 4.20% at nominal 5%, power 300/300 against an omitted lag and against t(4) innovations.
- `var_select_order` — binds the existing common-sample AIC/BIC/HQIC/FPE lag-order selection (statsmodels `VAR.select_order` picks and tables at 1e-8).
- **Multiple forecast comparisons** in `tsecon-forecast`: `spa_test` (White's 2000 Reality Check and Hansen's 2005 test for Superior Predictive Ability, with the lower / consistent / upper re-centrings and their p-values), `model_confidence_set` (Hansen-Lunde-Nason 2011, the `T_R` and `T_max` statistics with the elimination order, per-step p-values and per-model MCS p-values) and `stepm_test` (Romano-Wolf 2005, which models beat the benchmark at a controlled family-wise error rate). All three consume a `T x m` loss table of the kind `backtest` produces, resample it with the library's stationary / circular-block / moving-block bootstraps, choose the block length by the Politis-White rule when `block_size=None`, and are bit-identical at any thread count. Pinned against `arch` 8.0.0 bit-for-bit on the reference's own resample indices, with the seeded path at Monte Carlo tolerance; size, power and MCS coverage measured by seeded Monte Carlo against arch's own rates on the same designs. The studentized default over-rejects at n = 200 (0.1225 at nominal 0.05, 0.0925 at n = 800) — Hansen's own construction, measured and documented in the card, the guide and the docstring.
- `fmols`, `dols`, `ccr` — Phillips-Hansen (1990) fully modified OLS, Stock-Watson (1993) dynamic OLS with AIC/BIC/HQIC lead-lag selection, and Park (1992) canonical cointegrating regression for a single cointegrating vector, with asymptotically valid (mixed-normal) inference, the long-run covariance pieces used, the bandwidth actually chosen (`"newey-west"` — `arch`'s rule — or `"andrews"`), and the plain OLS estimates beside them. `arch` 8.0-exact at 1e-10 across every trend, kernel and option (151 golden cases); super-consistency, the second-order OLS bias and t-statistic size measured by seeded Monte Carlo and quoted in the model card. Two documented deviations: the Andrews bandwidth rule (a closed form; `arch` has none) and CCR under `df_adjust` (the documented `T/(T−k)` scaling; `arch` 8.0 has an operator-precedence slip). The underdetermined default DOLS search `arch` runs silently on short samples is refused with the caps named.
- `tsecon-coint`: `long_run_covariance` / `automatic_bandwidth` (multivariate kernel long-run, one-sided and short-run covariances in `arch`'s window convention, on `tsecon-hac`'s kernels), `CointTrend`, `BandwidthRule`.
- **Blanchard-Quah (1989) replication page** — the first Phase-2-gate item: `long_run_svar` on the paper's design (1974Q1 mean break, detrended unemployment, VAR(8)) over the bundled statsmodels `macrodata` 1959–2009, a *design replication at figure-reading resolution* (the 1948–1987 GNP vintage is unreachable) that pins the published shapes — hump-shaped, vanishing demand effect on output (+1.10 at h = 3, −0.004 at h = 40), permanent supply effect (+0.48), mirror-image unemployment response, supply raising unemployment on impact, demand's 89–97% share of short-horizon output variance and 65–91% of unemployment's, recessions as demand — with seeded residual-bootstrap bands, a historical decomposition cross-checked against the library at 9e-15, a NumPy closed-form dual check on a statsmodels VAR fit (2e-13), a sensitivity table showing the design hinges on the mean break, and three house-style figures; guarded offline by `test_replication_blanchard_quah.py` on the committed `fixtures/macrodata_bq.csv`.
- Unbalanced panels: `panel_fe`, `panel_distributed_lag` and `panel_lp` take an observation mask (`mask=`, an N x T array of 0/1 or bool flags, 1 where the entity is observed in that period); cells outside the mask are ignored and may hold NaN. The within projections, the time effects (partialled out by the Frisch-Waugh route `PanelOLS` uses on unbalanced data), the effect counts and the cluster/Driscoll-Kraay score sums all run over the observed cells, and a lagged row enters only when every one of its lags is observed. Validated against `linearmodels` 7.0 `PanelOLS` at 1e-10 on the Arellano-Bond `EmplUK` panel (140 firms, 1976-1984, 1031 firm-years) and on seeded ragged panels, with `nobs`/`df_resid` exact; every balanced-panel result is pinned bit-identical to 0.9.0.
- `lp_did` and `panel_lp`'s half-panel jackknives accept `mask=` and refuse an unbalanced panel with the reason, rather than silently assuming balance.
- EnbPI and ACI conformal forecasts are now cross-checked against `mapie` 1.5.0's `TimeSeriesRegressor` (`fixtures/conformal_mapie.json`): ACI exactly (bounds 1e-12 relative, misses and the `alpha_t` trajectory exact), EnbPI statistically (coverage, width and ensemble centres). Closes the validation-matrix follow-up VM-01. The cross-check found that the reference defaults to an asymmetric conformity score, which the earlier draft comparison had silently inherited.

### Changed

- `tsecon-coint` depends on `tsecon-hac` (one HAC owner); `CointError` gains `Hac` and `InvalidSpec` variants.
- The GIRF engines (`var_girf`, `threshold_var_girf`) size their working set up front against a fixed 2 GiB budget and refuse an oversized request as a `ValueError` naming `n_draws`, the horizon and the number of histories; the large buffers are allocated with `try_reserve`, so an allocator refusal is the same error rather than a process abort.
- No parameter default renders as `Ellipsis` in `inspect.signature` any more (11 did in 0.9.0): tuple, vector and enum defaults are `None` sentinels with the effective default documented, and `adf`/`zivot_andrews`/`engle_granger` show `autolag='aic'`.
- `unobserved_components`' default `cycle_period_bounds` upper period is the sample length, deliberately unlike statsmodels: under exact-diffuse initialization the cycle log-likelihood diverges as the frequency goes to zero (measured: 25 points over four decades) and a free optimizer reports a cycle of period 10⁶.
- The gallery now lists nine replication pages; the `long_run_svar` model card, the validation matrix and the identification guide chapter link the replication.

### Fixed

- **The univariate exact-diffuse filter could take the diffuse branch on cancellation roundoff and inflate the log-likelihood by tens of points.** It surfaced whenever a state the observation never loads on held the diffuse period open, which is exactly what `freq_seasonal=[12]` (statsmodels' default six harmonics) builds: `lltrend` + `freq_seasonal(period 4)` returned −198.83 against statsmodels' −253.81 and now agrees to 1e-8. `P_inf` is also zeroed when the diffuse period ends instead of being amplified for the rest of the sample, which had made a post-diffuse forecast report an infinite variance a hundred periods later. The whole workspace suite is green on the fix with no pinned number moved.
- Every refusal now names the offending parameter: the 83 cells of audit round 13's malformed-input sweep that did not are all fixed, in the Rust messages and in the three PyO3 boundary messages the coercion layer rebuilds, with the outcome of all 673 sweep cells otherwise unchanged.
- **Two guards counted bytes where the cost counts time.** `panel_distributed_lag` on an unbalanced panel with time effects partials them out through the projected time dummies, which is exact and cubic in T: 0.11 s at T = 400 and 38 s at T = 3200 (N = 6) against 3 ms unmasked or with `time_effects=False`. And `var_conditional_forecast`'s `steps` budget is on memory, so it admits a horizon the quadratic work turns into hours — `steps=200_000` was the one cap cell of 137 that did not finish in 60 s. Neither algorithm changed (the exact routes are what the goldens pin); both costs are now measured and stated on the docstring, the stub, `api.md` and the card, with the escapes (audit round 14, M1 + M2).
- Every refusal names its parameter again: the 34 cells of audit round 14's 1563-cell malformed-input sweep that did not are down to 2 — `ets_fit`'s `smoothing_params` / `initial_states` length messages and the sample-size message a huge `seasonal_periods` triggered, the SPA/MCS automatic block-length failure (which read as a sentence spliced into a requirement slot and blamed `block_size` rather than `losses`), `freq_seasonal_harmonics`, the `panel_lp` / `lp_did` window messages and the ragged-losses message. The residue is a cascade that names the constraint that actually failed, and `alpha=1e-300`, where `1 − alpha/2` rounds to 1 and the normal quantile refuses by its own symbol (round 14, L1 + L2).
- The coercion layer could not see a bad value nested inside a list argument: a string cell in `var_conditional_forecast(conditions=…)` raised "an argument of type str is of type str", naming nothing. The offender scan now walks three levels and names the cell by position, while a shallow list keeps round 13's wording (round 14, L3).
- `fmols` / `ccr`: `df_adjust` scales the covariance by `(T−1)/(T−1−p)` with `p` the estimated coefficients — regressors **and** deterministics — not `(T−1)/(T−1−k)` as four surfaces said, nor the card's `T/(T−k)`. At the default `trend="c"` with k = 2 the stated factor was 199/197 and the actual one 199/196 (round 14, L4).
- `fmols` / `ccr`: the docstring called `False` the default of `diff`; the default is the `None` sentinel, and `diff=False` passed explicitly raises at the default trend exactly as `diff=True` does (round 14, L5).
- `band_alpha` was validated only inside the band builder, so `band_alpha=nan` with `band=None` returned in silence on `lp`, `lp_iv`, `lp_multiplier`, `lp_state`, `panel_lp` and `smooth_lp`. It is now checked unconditionally: a call passing a `band_alpha` outside (0, 1) with no band used to return and now raises (round 14, L7).
- Guide chapter 14 advertised `panel_fe(outcome, regressors, se_type="cluster", bandwidth=4.0)` — a call that raises, because `bandwidth` is refused under any `se_type` but Driscoll-Kraay — and three of the four panel signature bullets still lacked the `mask=` the release added. The `unobserved_components` card example printed `np.float64(...)` wrappers rather than the line its expected-output comment claimed (round 14, L6 + L8).
- **The bootstrap working set was guarded by `try_reserve` alone, which is not portable.** Linux's overcommit heuristic refuses a multi-terabyte request outright, so `spa_test(..., reps=10**12)` raised a teaching error there; macOS hands the reservation out lazily and the kernel kills the process when the buffer is written. The macOS CI job died that way, reproducibly, inside the very test that asserts an impossible replication count is refused rather than allocated. Every bootstrap allocation in `spa_test`, `stepm_test` and `model_confidence_set` now checks an explicit 2^28-value (2 GiB) budget *before* the allocator is asked — the convention `var_girf` and the ETS simulated intervals already use — with `try_reserve` kept as the second line of defence, and the `reps x models` product that sized one buffer is now a checked multiply. Pinned on both sides at the budget boundary rather than at a count only some allocators reject.
- **Five inputs killed the interpreter instead of raising.** A mistyped `steps` in `var_conditional_forecast`, `max_lags` in `var_select_order`, or `horizon` / `n_sim` in the ETS simulated intervals reached the Rust allocator and aborted the process — uncatchable from Python, because all of them sit below the 2^48 pre-flight the coercion layer applies. Each is now refused by name before anything is allocated, with regression tests on both sides.

## [0.9.0] - 2026-09-10

The build-later block of the roadmap, cleared: the four estimators whose
references were weaker or whose surfaces were larger than the build-next
bar — each shipped at the grade it earned, with its coverage or its exact
reduction measured rather than asserted — plus the first head-to-head
explainer chapter and a public speed dashboard rendered from measured runs.
The same release carries the first audit of the repository as a whole
rather than of the estimator surface
([findings](docs/roadmap/27-repo-audit-2026-09.md)): seven parallel
sweeps over the supply chain and CI, hygiene, every documented claim, the
test suite itself, API consistency across all 173 pre-wave callables, the security
of the Python boundary, and a ledger reconciling every finding the eleven
previous rounds recorded (275 items: 98 fixed, 104 open, 25 superseded).
Audit round 13 swept the six new callables and the changed count pre-flight before release (211 candidates, 181 refuted, 6 confirmed and fixed, 0 severe); the callable count moves from 173 to 179.

### Added

- `setar_threshold_ci` — Hansen (1997/2000) likelihood-ratio confidence sets for the SETAR threshold, on exactly the `setar` fit (grid, SSR profile and estimate bit-identical): the closed-form critical value `−2 ln(1 − √level)` (Hansen 2000 Table 1 reproduced), the set returned as possibly disjoint `intervals` with `is_connected` and its convex hull, the p-value `1 − (1 − e^{−LR/2})²` at a `null_threshold`, Hansen's η² heteroskedasticity scaling (`het_robust=True`, his programs' quadratic-regression convention; refused with a teaching error when unidentified), and the conservative slope-interval union over an 80% threshold region (`slope_level`). Closed forms pinned at 1e-14 and the construction at 1e-10 against an independent NumPy transcription (`fixtures/setar_ci.json`; no third-party threshold-CI code runs in the fixture container); coverage **measured** over 500 seeded replications per cell — 95% sets cover the true threshold 0.93–0.98 of the time at n = 100–500 on a Hansen-(2000)-style threshold regression and a SETAR(2), at or above nominal except the small-effect n = 100 cell, and the η² correction is identified in 468/500 replications (mean 0.617 vs true 0.607) with 0.938 conditional coverage on a heteroskedastic design. Rust also gains `tsecon_regime::threshold_regression_ci`, the same construction on a user-supplied sample-splitting design (Hansen 2000's estimator; Rust only).
- The **Koop-Pesaran-Potter generalized impulse-response engine** (`tsecon_var::girf`: a `GirfModel` trait and one `girf` routine with common random numbers, antithetic pairs, a Philox substream per (history, draw) so results are bit-identical at any thread count and across processes, history-conditional paths, the KPP across-history distribution and Monte-Carlo errors), with two consumers. `var_girf` runs the engine on a linear VAR and is how it is validated: with a single draw it reproduces `var_irf(orth=True)` (statsmodels) and the Pesaran-Shin (1998) generalized-IRF closed form at 1e-12 at every horizon (`fixtures/girf.json`). `threshold_var_girf` gives the two-regime threshold VAR the regime-dependent impulse responses its model card had declared deferred: simulated from the sample's own lag windows with regime selection, a seeded history subsample, orthogonal or generalized shocks of any size and sign, and regime-specific coefficients and covariances along every path; pinned at 1e-10 against an independent NumPy transcription that reproduces the engine's random streams, reduced to the linear closed form at 1e-12 when both regimes are equal, and its nonlinearity *measured* on a k = 3 TVAR at T = 600 (sign asymmetry t = 37, size non-proportionality t = 11.5, regime dependence t = 60; the 1/√n convergence ratio 4.02; antithetic variates buy no variance on a threshold model — ratio 1.00 — and the docs say so). The showcase (600 observations, 3 variables, 200 histories × 500 draws × 20 horizons) runs in 0.23 s. Point estimates only: bootstrap-over-refits bands and the tsDyn/Balke reference runs are named follow-ups.
- `jsz_fit`: the Joslin-Singleton-Zhu (2011) canonical Gaussian affine term-structure model by maximum likelihood — Q-dynamics with only the ordered eigenvalues `lambda_q` and one drift `k_inf_q`, rotation onto `N` exactly-priced yield portfolios (PCA loadings or user `w`), the P-measure VAR concentrated out by OLS (statsmodels `VAR(1)` at 1e-9), `k_inf_q` and `sigma_e` profiled analytically, a seeded multi-start BFGS/Nelder-Mead search over `(lambda_q, chol Sigma_P)` only; returns the fitted / risk-neutral / term-premium decomposition in exactly `acm_term_premium`'s convention. Fit invariant to the basis of the portfolio space (llf 1e-11, `lambda_q` 1.6e-10). Recursions golden-pinned at 1e-12, likelihood at 1e-7 absolute, MLE cross-checked against a SciPy multi-start optimum (`lambda_q` 1e-5) with measured recovery (`lambda_q` 8.7e-5, `k_inf_q` 1.2%, `sigma_e` 0.3% at T = 500), and the AFNS special case `lambda_q = (1, e^-lam, e^-lam)` shown to span the Nelson-Siegel loadings exactly and to converge at first order in the period length to the CDR closed form of `afns_adjustment` (`fixtures/jsz.json`); illustrated on the Gürkaynak-Sack-Wright 1990–2007 panel, where the likelihood is multimodal (three basins) and the multi-start is what finds the best one. Q-parameter standard errors are deliberately not claimed (profile likelihood near a unit root). `jsz_loadings` exposes the canonical Riccati recursions at given parameters (Jordan blocks at tied eigenvalues). Rust: `tsecon_termstructure::{fit_jsz, jsz_loadings, jsz_loglik}`.
- `panel_distributed_lag`: distributed-lag panel regressions — the Dell-Jones-Olken (2012) / Burke-Hsiang-Miguel (2015) climate-impact specification — with `L` lags of each regressor (and of its square for the quadratic response), entity and time effects and optional entity-specific trends, returning the cumulative long-run effect with a delta-method standard error and 95% interval and, for the quadratic response, the marginal effect at chosen points and the turning point with their standard errors. Pinned at 1e-10 against linearmodels `PanelOLS` for nine cases × three covariances (`fixtures/panel_dl.json`); cumulative-effect interval coverage measured at 0.928/0.938 (entity cluster, N = 50/200) and 0.886/0.924 (Driscoll-Kraay, T = 50/200) in seeded Monte Carlo; illustrated on the Dell-Jones-Olken panel (`docs/examples/panel_distributed_lag_djo.py`). Rust also gains `tsecon_panel::panel_ols_fe_with` / `FixedEffects`: the within estimator sweeps out time effects and entity-specific linear trends (exact closed-form projections on a balanced panel) with linearmodels' degrees-of-freedom conventions; `panel_ols_fe` is unchanged and bit-identical.
- Guide chapter 16, *LP versus VAR, Head to Head*: the Plagborg-Møller & Wolf (2021) equivalence stated precisely and checked numerically (matched-controls LP equals the recursive VAR at h = 0 to 1e-15 and at no other horizon; `lp` as shipped coincides at none, and its h = 0 gap does not vanish with T when the impulse has its own dynamics), the Li, Plagborg-Møller & Wolf (2024) bias-variance trade-off measured on a seeded Monte Carlo (500 replications, T = 240, h = 0–20: LP(4) and VAR(4) tie in RMSE through h = 2, the VAR's variance advantage opens at long horizons, VAR(1) wins RMSE at h = 8–18 while its band covers 0.154 at h = 4, LP bias ≈ −0.23 at h = 20 for every lag length), and the decision rule linked from `which-model-when.md`; every number printed by `docs/examples/lp_vs_var_head_to_head.py`.
- Public speed dashboard `docs/reference/speed.md`, rendered by `benchmarks/render_dashboard.py` from the committed `benchmarks/results/latest.json` (parity matrix first — 65/65 PASS — then timings with CPU/build/version provenance, then a reproduce block; `--check` fails when stale, `--readme` regenerates the README benchmark bullet), and `benchmarks/bench.py --json PATH` for the machine-readable run, which now also measures the Python wrapper's per-call overhead.
- **Supply-chain gates**: every GitHub Action pinned to a commit SHA with
  Dependabot (`.github/dependabot.yml`) keeping cargo, pip and actions
  current; `maturin-version`, `rust-toolchain` and `--locked` on every
  build; `persist-credentials: false` on every checkout; a new `Audit`
  workflow running `cargo audit --deny warnings` and `pip-audit --strict`
  on manifest changes, weekly, and on demand.
- Every workspace crate declares `publish = false`: the wheel is the
  product, the crates are not published to crates.io.
- The sweeps' probe scripts and summaries under `lab/audit/repo/`.

- `lab/audit/round13/` — the round's registry (all 179 callables reached), the E/F/G/H/S/C sweep scripts with their committed summaries, and `bindings/python/tests/test_audit_round13.py` (21 pins).

### Changed

- `tsecon-regime` now depends on `tsecon-var` (the GIRF engine) and `tsecon-var` on `rayon`; the TVAR docs no longer call GIRFs deferred.
- `PanelError` gains `DegreesOfFreedomAbsorbed` (Rust only; `panel_fe`'s Python surface and messages are unchanged).
- `bench.py` build-mode detection honours `$CARGO_TARGET_DIR` and matches the Linux `lib_core.so` artifact by exact size; the README benchmark summary now carries the numbers of the committed Linux release run and links the dashboard (the earlier ~11×/~21×/0.41× figures were from the macOS run kept in `benchmarks/README.md`).
- `which-model-when.md`, guide chapters 8, 9, 13 and 14, the guide index and the reference index link the new chapter, the dashboard and the new estimators.

### Fixed

- The shipped type stub (`__init__.pyi`) did not parse: the `setar_threshold_ci` and `panel_distributed_lag` entries appended by parallel slices lost their closing triple quote in the merge, so `ast.parse` raised `SyntaxError` at line 4284 and mypy reported "errors prevented further checking" for any file importing tsecon, while the regex-based `api.md` generator pasted the next entry's signature into the previous entry's prose. The closers are back, `api.md` is regenerated, `gen_api_reference.py` refuses a stub that does not parse, and `test_stub_parses_as_python` runs `ast.parse` on the stub in CI (audit round 13, M1).
- The coercion wrapper rebuilt every failed PyO3 extraction as a rank error, so a wrong-typed option — `constant=1`, `antithetic=2`, `trend=None`, `adf(y, 3)` — raised "an array argument is the wrong shape or type (got arg0: array(200, 3)) … want a 2-D array", blaming the user's correct array. Only the `ndarray` downcast is a rank error now (and it names the array by its parameter, `got data: array(200,)`); every other extraction failure names the offending argument: `setar: constant=1 is of type int, but this parameter takes a Python bool …`, `adf: maxlag=1.5 is of type float, but this parameter takes an integer …`, `setar: trim='abc' … takes a real number`, `var_girf: histories=array([1.]) is an array (a one-element list passed here is converted to an array) …`. Measured on the round's 673-cell malformed-input matrix: unnamed refusals 280 → 83 (the residue is Rust-side sufficiency text), 0 panics before and after (round 13, M2 + L1).
- `jsz_fit`: `help()`, the stub, the term-structure card's argument table and the guide-15 bullet stated the `seed` default as `0` while the signature default is `None`, and `None` silently meant seed 0. All four surfaces now say `None` means seed 0 (not fresh entropy) and that the returned `seed` key is the value used (round 13, M3).
- `var_girf` / `threshold_var_girf`: `histories` at or above the number of available windows uses all of them (reported in `n_histories`) — a clamp no surface stated; the docstrings, stub and both cards now do (round 13, L2).
- `var_girf`: the docstring promised `mc_se`/`draw_sd` "exactly zero (NaN with a single draw)"; at the default `n_draws=2` with `antithetic=True` there is one effective draw, so `mc_se` is NaN on every default call, and otherwise both are zero to rounding (≤ 1e-15). Reworded on the three surfaces (round 13, L3).
- **Every wrapped call paid ~0.1 ms for nothing.** The 2^48 count pre-flight added by the repository audit called `inspect.signature` on the compiled builtin on every call, and on a PyO3 builtin that re-tokenizes and re-parses `__text_signature__` each time; the speed dashboard measured it as a fixed 0.128 ms tax (`kpss` 0.010 ms raw, 0.115 ms wrapped — every sub-millisecond estimator "lost" to statsmodels while its core was 5× faster). Names are now resolved once per function and only when an offender has to be named: overhead 0.0006 ms after, the seal unchanged, pinned by a call-counting test.
- **The wheel now ships the third-party licence notices it always claimed
  to carry.** `THIRD-PARTY-LICENSES.md` said the verbatim copyright
  notices were generated with `cargo about` at release time; no such step
  existed, and 29 of the statically linked crates are MIT-only.
  `bindings/python/THIRD-PARTY-NOTICES.md` is now generated from
  `Cargo.lock` (`scripts/gen_third_party_notices.sh`, gated by
  `about.toml`), listed in `license-files`, and checked for staleness in
  CI. Wheels 0.1.0–0.6.0 predate it.
- **Release pipeline**: the wheel is uploaded before the smoke test
  pip-installs unpinned packages, so nothing installed there can rewrite
  the artifact PyPI attests; the macOS arm64 wheel is smoke-tested too;
  overlapping releases are refused.
- **Documentation drift** (25 items, claims sweep): guide chapter 12 no
  longer denies the 0.8.0 machine-learning wave; the chapter-6 HAR-RV
  example carries 0.8.0 numbers and the conclusion they support (weekly
  volatility is not individually significant at 5%); the structural-FEVD
  card example runs again under the 0.6.0 `var_fevd` layout; quickstart,
  model-card index, `CITATION.cff`, testing counts, README benchmark
  ratios, ROADMAP §0 and the paper's counts corrected; two phantom
  keyword/key names removed; the NaN refusal in `_inspect` now points at
  `local_level_smooth`, which imputes gaps today, instead of a roadmap.
- **API documentation** (api sweep): every dict-returning function now
  names its returned keys on both `help()` and the stub (33 named none),
  every option parameter is listed with its default (204 were unnamed in
  `help()`), `ar_loglik`'s NaN-as-missing behaviour is documented and
  tested, and the API reference states that matrix values are nested
  lists, not arrays; a parametrized tripwire test keeps both surfaces
  complete.
- **No integer argument can crash the interpreter with an uncatchable
  panic any more** (security sweep): a count at or beyond 2^48 is refused
  with a `ValueError` before the call reaches the compiled core (seeds
  exempt, any 64-bit seed is accepted), and an allocation-sizing panic
  from a product overflow (`bvar_fit(lags=2**31)`,
  `echo_state_network(reservoir_size=2**31)`) is rebuilt into a
  `ValueError` naming the argument and the size, the panic chained as
  `__cause__`. Before: 113 `PanicException` escapes across 67 callables;
  after: 0 over 4,596 adversarial cells. Seventeen pinned tests.
- **Hygiene**: `.gitignore` gaps closed (`.venv*/`, tool caches, editor
  state); six force-added round-11 logs untracked; the seven audit items
  that were fixed without their record being updated are annotated in
  their source pages.

## [0.8.0] - 2026-09-03

The machine-learning wave (roadmap Module 10, Tier 2 plus the one native
neural entry), and audit round 11. Every estimator below ships with the
grade it actually earned: kernel ridge, kernel regression, the regression
tree, post-LASSO and the exact leg of post-double-selection are pinned to
scikit-learn / statsmodels; group LASSO and L1 trend filtering carry a
convex-optimality certificate the test re-derives independently, cross-
checked against skglm and cvxpy/Clarabel; the forest, the seed-ensembled
MLP, the echo state network, PDS coverage and boosting are property /
Monte-Carlo or transcription grade and say so. Deep-learning adapters and
gradient-boosted-tree wrappers stay out of core by the module's scope
ruling; there is no reinforcement-learning surface because nothing in the
econometric workflow is a control problem.

### Added

- **`kernel_ridge`** — kernel ridge regression with scikit-learn's exact
  conventions: the dual Cholesky solve `(K + alpha I) a = y` (no `1/n`, no
  intercept — the `Ridge` scale) for the rbf `exp(-gamma ||x-y||^2)`,
  laplacian `exp(-gamma ||x-y||_1)`, polynomial `(gamma <x,y> + coef0)^degree`
  and linear kernels, `gamma=None -> 1/n_features`, `x_test` predictions, and
  `rff_features=D` for the Rahimi-Recht (2007) random-Fourier-feature primal
  approximation of the rbf kernel (`z(x) = sqrt(2/D) cos(Wx + b)`, drawn from
  a Philox stream keyed by `seed`; `O(n D^2)` instead of `O(n^3)`). Returns
  `dual_coef` (exact) or `coef` (RFF), `fitted`, `predicted` (only with
  `x_test`), `kernel`, the resolved `gamma`, `n_rff_features`. **Validated
  against scikit-learn 1.9.0 `KernelRidge`** — `dual_coef_`, `predict(X)`,
  `predict(X_test)` for two parameterizations of each kernel, asserted at
  1e-8, achieved 2.2e-12 (independent package). The RFF mode is honestly
  *not* golden-pinned (it is a seeded Monte-Carlo approximation): property
  tests pin bit-identical output under the same seed, different output
  under different seeds, and RMSE against the exact fit falling
  0.307 → 0.049 → 0.016 at `D = 20, 200, 2000`. Where scikit-learn silently
  falls back to a least-squares solve when `K + alpha I` is singular
  (`alpha=0` with duplicate rows), tsecon refuses and names `alpha`.
- **`kernel_regression`** — Nadaraya-Watson (`kind="nadaraya_watson"`) and
  local-linear (`"local_linear"`, the default) nonparametric regression with a
  product Gaussian kernel for one to three regressors, matching statsmodels
  `KernelReg(reg_type="lc"|"ll", var_type="c"*k)` exactly (the local-linear
  fit goes through the pseudoinverse with NumPy's `1e-15` cutoff, as
  statsmodels' does). Bandwidths: `bandwidth_method="fixed"` (scalar or
  per-column), `"loo_cv"` (statsmodels' leave-one-out least-squares
  criterion), and **`"block_cv"` — the leave-block-out criterion of Chu &
  Marron (1991) / Hart & Vieu (1990)** that drops the `2*block + 1`
  observations around `i` when predicting `y_i` (default
  `block = ceil(n^(1/3))`), the dependence-aware selector the roadmap calls
  for: on an AR(1)-error design (`rho = 0.9`, `n = 200`) leave-one-out drives
  the bandwidth to the search's lower wall on every seed while block-CV
  selects a 10–400× wider one on 10/10 seeds. Selection is a deterministic
  21-point log grid on a common multiple of the Scott reference, golden-
  section refinement, and per-column coordinate polishing for `k >= 2` — it
  reaches a criterion no worse than statsmodels' Nelder-Mead `fmin` on all
  four fixture cases without chasing its path. Returns `fitted`,
  `predicted` (only with `x_test`), the resolved per-column `bandwidth`,
  `bandwidth_method`, `block`, `cv_criterion` (statsmodels' `cv_loo` value
  under `"fixed"`/`"loo_cv"`), `effective_df` (`tr(S)` of the linear
  smoother: `k+1` or `1` at huge bandwidths, `n` at tiny ones), `kind`,
  `kernel`, the honesty flag `bandwidth_at_boundary` (a selected bandwidth
  on a wall of the search range — proven to fire on pure noise), and
  `n_criterion_evaluations`. **Validated against statsmodels 0.15.0
  `KernelReg`** — `fit()` at the training rows and at `x_test` for twelve
  fixed-bandwidth cases (`k = 1, 2`, both estimators) asserted at 1e-8,
  achieved 6.7e-15; `cv_loo(bw, func)` asserted at 1e-10, achieved 3.0e-15
  (independent package). The leave-block-out criterion and `effective_df`
  have no package reference and are graded honestly as documented-formula
  transcriptions (NumPy in the generator; they reproduce `cv_loo` at `l = 0`
  and `fit()` at 1e-12), pinned at 1e-10, achieved 2.7e-15 / 3.6e-15.
  **Measured speed at `n = 2000`** (local linear, `k = 1`, fixed bandwidth,
  this environment): a local-linear fit at a fixed bandwidth takes 0.16 s against statsmodels' 0.59 s `fit()` (3.6×) and already includes the LOO criterion that statsmodels' `cv_loo` needs a further 0.97 s for (5.9×); the full leave-one-out bandwidth search reaches statsmodels' `bw="cv_ls"` optimum (`h = 0.1793`, identical criterion) in 6.5 s against 22.0 s (3.4×); at `k = 2` the search takes 48 s against 59 s (1.2×, same optimum). Both implementations are bound by the same four million kernel evaluations per criterion pass, so this is a constant-factor win, not an order of magnitude — stated as measured; the exact `kernel_ridge` solve at `n = 2000` takes 0.48 s against scikit-learn's 13.8 s in this environment (a LAPACK-backend effect, agreement 2e-14). The leave-block-out criterion has no statsmodels counterpart at any speed.
- Teaching errors throughout, following the round-10 sentinel convention:
  NaN/inf refused naming `x`, `y` or `x_test`; the house
  `insufficient data: {got} observations, at least {needed} required` with
  the exact minimum (`k + 2 + 2*block` for local linear); unknown
  `kernel`/`kind`/`bandwidth_method` strings list the accepted values; a
  non-positive bandwidth names the column and the fix; `bandwidth` passed
  with a CV method, `block` with `"fixed"`/`"loo_cv"`, `block=0`, `gamma`
  with the linear kernel, `rff_features` with a non-rbf kernel, a non-zero
  `seed` in exact mode, and non-default `degree`/`coef0` with a
  non-polynomial kernel all **raise** naming the argument and the mode that
  would use it — nothing is silently ignored. `x` and `x_test` accept a 1-D
  array for a single regressor. New crate surface in `tsecon-ml`:
  `kernel_ridge`, `kernel_matrix`, `kernel_regression`, `cv_criterion`,
  with `MlError::InsufficientData`, `MlError::InvalidValue` and
  `MlError::NotPositiveDefinite`. Model card:
  [`ml-kernel.md`](docs/reference/model-cards/ml-kernel.md); fixture
  `fixtures/kernel.json`.

- **`group_lasso` — group LASSO (Yuan & Lin 2006) and sparse-group LASSO
  (Simon, Friedman, Hastie & Tibshirani 2013) with a readable optimality
  certificate.** Block coordinate descent on
  `(1/(2n))||y - Xb||^2 + alpha*[(1 - l1_ratio)*sum_g w_g||b_g||_2 +
  l1_ratio*||b||_1]` — the crate's `lasso` scaling, so `l1_ratio=1` *is*
  `lasso` and `alpha` stays on scikit-learn's scale. Each block is solved
  by proximal gradient with the exact per-block Lipschitz constant
  `lambda_max(X_g'X_g)/n` and Simon et al.'s group-zero test, the trap the
  roadmap names (a wrong constant or prox order "converges smoothly to the
  wrong answer"), and `converged` is gated on the subgradient KKT residual
  the fit returns as `kkt_violation` — a self-certificate that is rigorous
  for this convex problem. `groups` takes any integer labels, contiguous
  or not (integer arrays pass through coercion untouched);
  `group_weights` is `"sqrt_size"` (Yuan-Lin), `"none"`, or a per-group
  array. Returns `coef`, `n_iter`, `converged`, `active_groups`,
  `active_set`, `objective`, `kkt_violation`, `max_rel_change`,
  `alpha_max`. Validation: an **independent** KKT evaluation on every
  fixture case asserted ≤ 1e-8 and achieved 2.3e-13 (primary grade); cross-
  package agreement with **skglm 0.5** (`GroupLasso`, `WeightedL1GroupL2`
  + `GroupBCD`, same 1/(2n) objective, ten cases over two designs and three
  weight conventions) asserted 1e-8 and achieved 1.5e-12, bounded by
  skglm's own recorded KKT residual (5.7e-13); reductions to `lasso`
  (`l1_ratio=1`; singleton groups; weighted singletons ≡ rescaled `lasso`)
  at 1e-8, achieved ~1e-13; `alpha_max` at 1e-12; scale equivariance over
  sixteen decades at both shipped tolerances; the `converged=False` flag
  proven to fire with an honestly larger residual.
- **`post_lasso` — post-LASSO OLS (Belloni & Chernozhukov 2013), with no
  standard errors by design.** LASSO / elastic net on `elastic_net`'s
  objective, then the minimum-norm OLS refit on the selected columns.
  Returns `support`, `coef_lasso`, `coef_ols`, `n_selected`, `rss`. The
  docstring and card say why nothing resembling a standard error is
  returned (the selection event depends on the same sample; naive OLS
  standard errors after selection are invalid) and route inference to
  `pds_lasso`. Refit pinned to scikit-learn
  `LinearRegression(fit_intercept=False)` on the scikit-learn support at
  1e-10, achieved 8.4e-15; support exact.
- **`pds_lasso` — post-double-selection (Belloni, Chernozhukov & Hansen
  2014) for a treatment coefficient among high-dimensional controls, with
  Newey-West HAC inference from the shared HAC engine.** LASSO of `y` on
  `x` and of `d` on `x` (`alpha="bic"` = the per-equation BIC pick along
  `lasso_path`'s grid, or one float), union of supports, OLS of `y` on
  `[d, x_union]` with Bartlett HAC (`hac_lags=None` → the Newey-West rule
  `floor(4 (n/100)^(2/9))`; `0` → classical standard errors); the HAC
  covariance carries `n/(n-k)` and `p_value`/`conf_int` use the normal
  (statsmodels `use_correction=True`, `use_t=False`). Returns `coef`,
  `se`, `t_stat`, `p_value`, `conf_int`, `support_y`, `support_d`,
  `union_support`, `n_controls_selected`, `alpha_y`, `alpha_d`,
  `hac_lags_resolved`. Exact leg pinned to statsmodels HAC / nonrobust OLS
  on the forced-full and BIC-selected unions at 1e-8 relative, achieved
  9.8e-15 (`p_value` 1e-12). **Coverage is Monte-Carlo grade** — R `hdm`
  and Stata `pdslasso` are not runnable in the reference environment — and
  the failure it exists to fix is measured rather than asserted: on the
  seeded design (n = 400, p = 40 AR(1) controls, AR(1) errors ρ = 0.3, four
  confounders loading γ = ±1 on `d` and β = ±0.15 on `y`, 300 replications)
  the single-selection interval covers **0.003** at a nominal 0.95
  while PDS covers **0.950**, within Monte-Carlo noise of the
  infeasible oracle (**0.953**). A second, more persistent cell
  (n = 200, ρ = 0.5) shows the HAC engine's own small-sample shortfall —
  oracle **0.930**, PDS **0.903**, single **0.153** — so
  the card can separate what selection costs from what Newey-West costs.
  (The two 300-replication cells are an `#[ignore]`d release-mode test;
  the always-on cell — n = 200, p = 16, 80 replications — asserts the
  same ordering on every `cargo test`: PDS 0.938, oracle 0.963, single
  selection 0.075.)
- New teaching errors on the slice: NaN/inf refused naming the array
  (`x`, `y`, `d`); `groups` length mismatches name the expected and
  received sizes; `l1_ratio` outside `[0, 1]`; unknown `group_weights` /
  `alpha` strings list the accepted values; custom weights of the wrong
  length or not positive; negative `hac_lags` names the three valid
  choices; the house insufficiency wording (`insufficient data: {got}
  observations, at least {needed} required`) when a refit has no residual
  degrees of freedom; a singular `[d, X_union]` design surfaces the HAC
  engine's error rather than a panic. `MlError` gains `InsufficientData`
  and `Hac(HacError)`; `tsecon-ml` now depends on `tsecon-hac`.
- `_coerce._EXEMPT` gains `group_lasso: {groups}`, and the integer-
  parameter audit in `test_coerce.py` now scans every `src/*.rs` binding
  file rather than `lib.rs` alone.

- **Regression trees and random forests, native Rust (`regression_tree`,
  `random_forest`; roadmap Module 10, Tier 2 "Trees, forests, and
  boosting", "Interpretation", and Tier 3 "Quantile regression forests").**
  `regression_tree` is CART with scikit-learn's best-split conventions —
  midpoint thresholds, the 1e-7 tie window, `min_samples_leaf` on both
  sides, leaves at the training mean, impurity-based importance — and is
  **golden-pinned to scikit-learn 1.9.0 `DecisionTreeRegressor`** on eight
  `(max_depth, min_samples_leaf, min_samples_split)` settings: predictions
  at 1e-12 (achieved 1.1e-14), `n_nodes`/`n_leaves`/`depth` exact,
  `feature_importances_` at 1e-10 (achieved 3.3e-14), the sorted split
  multiset with thresholds at 1e-12 (achieved 0). Exact matching is
  possible because the fixture generator proves every stored case tie-free
  by refitting under five sklearn `random_state` values (sklearn breaks an
  exact tie by its private RNG's feature-visit order); the two candidate
  settings that exercised a tie-break are recorded in the fixture rather
  than silently dropped. `random_forest` grows those trees on iid,
  moving-block (Künsch) or stationary (Politis-Romano) row resamples —
  `block_length` required for the block schemes and refused for
  `"iid"`/`"none"` — with `max_features` in {"sqrt", "third", "all", int},
  one Philox substream per tree so the fit is bit-identical at any rayon
  thread count (asserted at 1/3/8 threads), out-of-bag predictions and
  MSE, Meinshausen (2006) quantile regression forests (`quantiles=`), and
  impurity or grouped block-permutation importance (`importance_groups`
  names the unit each column belongs to; `permutation_block` shuffles
  contiguous row blocks). `random_forest(bootstrap="none",
  max_features="all", n_trees=1)` reproduces `regression_tree`
  bit-for-bit, which is how the forest inherits the golden; the full
  forest is **property / Monte-Carlo grade**, measured and asserted with
  margins: Friedman #1 out-of-sample R² 0.79 (bar 0.70); block and
  stationary resampling keep an AR(0.9) series' lag-1 autocorrelation at
  0.84 where iid resampling leaves −0.01; **out-of-bag error is optimistic
  on time series** — on the same forest with persistent predictors the
  OOB/POOS MSE ratio is 0.84 under iid errors and 0.70 under AR(0.9)
  errors (the trap the roadmap names; the card says to report
  pseudo-out-of-sample metrics); the q10-q90 quantile band covers 0.88 of
  iid test targets for a nominal 0.80 (conservative, as Meinshausen
  reports for small leaves) and quantiles never cross; importance
  recovers the five relevant Friedman columns under both schemes. The
  default call (`n_trees=500`, n=500, p=10) takes about 0.3 s.
  **Honest downgrade, stated on the card:** the roadmap's claim that block
  permutation gives a persistent irrelevant predictor a *smaller*
  importance than single-row permutation does not hold for a row-wise
  forest scored with a row-wise loss — the mean importance depends only
  on which row each permuted value comes from, and both permutations
  pair a row with an essentially uniform other row. Measured: an
  irrelevant AR(0.95) unit scores about zero (-0.02) when the relevant
  predictors are iid but 0.11 when they are persistent (the forest uses it as a time
  proxy), and grouped single-row (0.114) vs grouped block (0.108)
  permutation agree within noise, so the test asserts the inflation and
  the agreement, not the ordering; what grouping *does* fix — per-lag
  permutation diluting a variable's importance across collinear lags
  (0.093 vs 0.114) — is measured too. Teaching errors: NaN/inf refused
  naming the array; `insufficient data: {got} observations, at least
  {needed} required`; unknown string options list the accepted values;
  `quantiles` outside (0, 1) or unsorted name the fix;
  `importance_groups` of the wrong length names both lengths; the
  inert-kwarg sentinels (`block_length`, `importance_groups`,
  `permutation_block`, `n_permutations`) refuse where they would do
  nothing. Rust: `tsecon_ml::{regression_tree, random_forest,
  resample_indices, TreeOptions, ForestOptions, MaxFeatures, Resampling,
  Importance}`; new `MlError::InsufficientData` / `InvalidBlockLength`.
  Fixture `fixtures/trees.json`; card
  `docs/reference/model-cards/ml-trees.md`.

- **L1 trend filtering (`l1_trend_filter`)** — Kim, Koh & Boyd's (2009)
  piecewise-linear trend with data-chosen knots (roadmap Module 10, Tier
  2), in `tsecon-ml`. Minimizes `(1/2)‖y − x‖² + lam·‖D x‖₁` with `D` the
  `order`-th difference operator: `order=2` gives a piecewise-linear
  trend whose kinks are the `knots`, `order=1` a piecewise-constant one
  (the fused LASSO on the level). `penalty="l2"` swaps in the squared
  penalty `(lam/2)‖D x‖²`, which for `order=2` **is** the Hodrick-Prescott
  filter under HP's own `lam` — a cross-surface identity the suite asserts
  against `hp_filter` at 1e-10. Solver: Kim-Koh-Boyd's primal-dual
  interior-point method on the **banded dual** — every Newton step is an
  O(n) banded `LDLᵀ` factorization, no n×n matrix anywhere — followed by
  an exact active-set polish that zeros the inactive differences to
  rounding; the closed-form limits `lam = 0` (the data) and `lam ≥
  lam_max = ‖(DDᵀ)⁻¹Dy‖_∞` (the least-squares polynomial of degree
  `order − 1`) are returned directly, and `lam_max` is a returned key.
  Every fit carries a **certificate**: `duality_gap` is the primal
  objective at the returned trend minus a dual-feasible dual objective,
  so `objective − optimum ≤ duality_gap` by weak duality; `converged` is
  `duality_gap ≤ tol·objective`, and a starved budget or a `tol` below
  the certificate's floating-point floor (~1e-11 relative; a stall
  detector ends the loop in ~40 iterations instead of burning the
  budget) returns `converged=False` with the honest gap. Validation,
  graded per leg: the tests re-derive the KKT certificate for the
  crate's own trend from scratch on 14 fixture cases and assert a
  relative gap ≤ 1e-8 (achieved ≤ 3.3e-10; 1e-15 on order-1 cases);
  **cvxpy 1.9.2 + Clarabel 0.11.1** third-party trends converged at 1e-14 agree at
  1e-8 (achieved 1.4e-10); `lam_max` and the polynomial limit at 1e-10 /
  1e-8 (achieved 1.4e-10); the L2 form against the dense closed form at
  1e-10 (achieved 1.7e-12). `tol` / `max_iter` are inert under
  `penalty="l2"` (a closed-form solve) and follow the sentinel
  convention: explicitly passed there raises naming the kwarg; the
  default call is bit-identical; both are live under `"l1"`. Wall time
  (release wheel): 0.12 s at `n = 10000` (49 interior-point iterations),
  4 ms for the L2 form — the O(n) structure is asserted by test.
- **Componentwise L2 boosting (`boosting`)** — Bühlmann & Yu (2003) /
  Bühlmann (2006), the R mboost `glmboost` engine (roadmap Module 10,
  Tier 2 "boosted ARDL"), in `tsecon-ml`. Single-column least-squares
  base learners, greedy RSS selection (ties to the smallest index, no
  randomness anywhere — the `selected` sequence is a deterministic,
  seedless function of the inputs), `learning_rate` × the LS fit added
  per step from `F_0 = 0` (no intercept: pass a centered `y` and centered
  columns, as everywhere in the crate). The boosting operator `B_m =
  B_{m−1} + ν H_j (I − B_{m−1})` is tracked **exactly** in a rank-`m`
  factored form — no n×n matrix — and its trace feeds Bühlmann's (2006)
  corrected AIC `log(RSS_m/n) + (1 + df_m/n)/(1 − (df_m + 2)/n)`;
  `stop="aic"` reports the minimizing step, `stop="none"` the last, with
  `coef_path`, `selected`, `rss_path`, `df_path`, `aic_path`, `best_step`,
  `fitted`, and `predicted` (from `x_test`) returned either way.
  Validation, graded honestly as a **transcription**: an independent
  dense NumPy transcription of the published algorithm with the operator
  formed explicitly (so the trace is exact by construction) pins
  `coef_path`, `df_path`, and `aic_path` at 1e-12 (achieved 6.7e-16 /
  2.7e-15 / 1.6e-15) and `selected` / `best_step` exactly on five cases;
  R mboost is not runnable in the build environment, so this is not a
  third-party run and the card says so. Properties: RSS nonincreasing,
  the small-step limit reproduces OLS on the selected support at 3.3e-14,
  AIC stopping recovers a sparse truth's support (0.09 s at `n = 500,
  p = 50, 500 steps`, release wheel), and every teaching
  error (NaN naming the array, `insufficient data: {got} observations, at
  least 3 required`, `learning_rate` outside (0, 1], unknown `stop`
  listing the accepted values, `x_test` column mismatch) is pinned from
  Python.

- **`mlp_regression` — the library's only native neural net: a one- or
  two-hidden-layer feed-forward regressor with scikit-learn `MLPRegressor`'s
  exact objective, Adam or L-BFGS, early stopping on a *temporal* validation
  split, a seed ensemble, and a leakage-safe scaler** (roadmap Module 10,
  Tier 2 "Neural"; the "NN" of Medeiros et al. 2021 / Goulet Coulombe et
  al. 2022). Objective `(1/(2n))‖y − f(x)‖² + (α/(2n))Σ_l‖W_l‖²_F`,
  intercepts unpenalized; `activation` in tanh / relu / logistic; `solver=
  "adam"` (sklearn's constants; full batch by default, seeded shuffled
  mini-batches with `batch_size`) or `"lbfgs"` (the crate-wide
  `tsecon_optim::lbfgs` with the analytic gradient). The LAST
  `floor(validation_fraction · n)` rows are the validation set — never a
  random split — with `patience` epochs and the best epoch's weights
  restored; `n_seeds` members from independent Philox substreams are
  averaged; the scaler is fit on the training rows only and replayed on the
  validation rows and `x_test` (a property test perturbs the validation rows
  and finds the scaler bit-identical). Returns `fitted`, `predicted`,
  `member_predictions`, per-member `train_loss_path` /
  `validation_loss_path` / `best_epoch` / `converged` (early-stopped vs
  ran out of epochs), `n_parameters`, `weights` in sklearn's layout, and the
  training-row scaler. No framework dependency: dense Rust loops,
  single-threaded, deterministic given `seed` — bit-identical on the same
  build, statistically reproducible across platforms (last-ulp libm
  differences). **Grade: independent package for the mechanics** —
  `fixtures/neural.json` stores sklearn 1.9.0's fitted weights for four
  (architecture, activation) cases and pins the forward pass to `predict`
  (1e-12, achieved 3.1e-15), the objective (1e-10, 3.3e-16), the analytic
  gradient to sklearn's own `_backprop` (1e-10, 1.1e-15) and to a central
  finite difference (1e-6 relative, 5.3e-8), and the gradient norm at
  sklearn's converged weights (1e-8, 5.2e-16) — designed so no optimizer
  trajectory has to match. **Property / Monte-Carlo grade for the
  estimator**: y_t = sin(2 y_{t−1}) + 0.3 e_t recovered out of sample
  (Campbell-Thompson R² 0.76–0.90 for mini-batch Adam and L-BFGS across six
  data seeds; 0.59–0.82 for the all-defaults call; 0.46–0.76 linear AR(1);
  0.78–0.90 the oracle map); the ensemble beats the mean member in 10/10
  replications (Jensen) and the median member in 7/10 (Rust draws) / 10/10
  (Python draws) on a documented overfitting DGP — a majority-of-replications
  claim, stated as such; early stopping fires on an easy problem and cannot
  at `max_epochs=1`. Default call on n = 500, p = 5: 0.7–0.8 s on the
  release wheel. Teaching errors name the array with NaN/inf, list the
  accepted activation/solver names, name the two-layer limit, count the
  validation split in `insufficient data: {got} observations, at least
  {needed} required`, and — sentinel convention — refuse `learning_rate`,
  `batch_size`, or `patience` passed explicitly under `solver="lbfgs"`
  (the default call is bit-identical to passing the Adam defaults, tested).
- **`echo_state_network` — reservoir computing (Jaeger 2001; Lukoševičius
  2012), contrib tier.** Sparse random reservoir rescaled to the requested
  spectral radius (leading-eigenvalue modulus from a dense eigenvalue
  decomposition, recomputed on the scaled matrix and returned as
  `spectral_radius_achieved` — a power iteration does not converge on the
  complex leading pair of a random reservoir), uniform input weights,
  leaky-integrator tanh states `s_t = (1 − a)s_{t−1} + a tanh(W s_{t−1} +
  W_in u_t)`, washout discard, and a ridge readout on `[1, u_t, s_t]`
  through the crate's `ridge` (scikit-learn `Ridge(fit_intercept=False)`
  objective; the constant column penalized, Lukoševičius eq. 9). `x_test`
  is the continuation of `x`. Returns `fitted`, `predicted`, `readout`,
  `spectral_radius_achieved`, `reservoir_size`, `n_washout`, `n_train`.
  **Grade, per leg**: the state path on an explicit 6-unit reservoir is a
  NumPy transcription that `reservoirpy` 0.4.2's `Reservoir` (same explicit
  `W`/`Win`/`lr`) reproduced with max abs difference 0.0 at generation time
  (recorded in `_meta.esn.reservoirpy`; Rust pinned at 1e-12, achieved
  1.7e-16); the readout is the closed form cross-checked against scikit-learn
  `Ridge` (gap 6.6e-13; Rust pinned at 1e-10, achieved 6.6e-13); the spectral
  radius against `numpy.linalg.eigvals` (1e-6, achieved 5.8e-15). Property
  grade for the estimator: NARMA-10 out-of-sample NRMSE 0.32 (mean over four
  data seeds) with `input_scaling=0.3` on 1000 training rows and 0.16–0.19
  with `reservoir_size=400` on 2000 rows — the all-defaults call averages
  0.43–0.46 because `input_scaling=1` over-drives tanh for NARMA's u ∈ [0,
  0.5], and the card says so; the achieved radius within 1e-6 of the target;
  seed contract. Default call on n = 500, p = 5: ≈ 0.1 s. `washout >= n`
  names the fix; fewer than two surviving rows reports the insufficiency
  count with the washout included.
- `tsecon-ml` gains the `tsecon-rng` and `tsecon-optim` dependencies (seeded
  draws and the shared L-BFGS) and four `MlError` variants
  (`InsufficientData`, `UnknownChoice`, `InvalidValue`, `Diverged`) the
  neural surfaces use for their teaching errors. Model card
  `docs/reference/model-cards/ml-neural.md`; validation-matrix rows under
  "Neural".

### Fixed — audit round 11 (documentation contract, seed contract, complexity ledger)

Four new class sweeps over all 162 pre-wave callables — result-object contract (summarize / JSON / pickle / documented keys), signature-vs-stub-vs-docstring drift, complexity cliffs at T = 200 / 800 / 3200, and the seed contract across process restarts — 133 candidates, 67 refuted, 14 confirmed and fixed (0 severe, 6 moderate, 8 low), 8 recorded OPEN in [the findings doc](docs/roadmap/26-audit-round-11-findings.md). The clean bills matter as much: no panic anywhere, 162/162 deterministic, 21/21 seed parameters bit-identical across a process restart, summarize/JSON/pickle clean on every result, and zero signature-vs-stub drift.

- **Five structural-identification functions' `help()` text carried none of
  their return contract** — `robust_svar_bounds`, `fry_pagan_svar`,
  `hetero_svar`, `historical_decomposition`, `narrative_svar` had one- or
  two-line runtime docstrings while the stub carried the full key list; on
  the binding surface `robust_svar_bounds` named none of its ten keys and
  its NaN-for-unrestricted-shocks convention existed only in the stub. The
  runtime docstrings now carry the contract; a regression test asserts
  every returned key is named in `fn.__doc__`.
- **`gpd_fit` / `gev_fit` runtime docstrings gained the stub's `Keys:`
  line** (7 and 6 returned keys were unnamed at `help()`).
- **Twenty-two further runtime docstrings now name every returned key the
  stub already named** (`adaptive_lasso`, `check_series`, `connectedness`,
  `factor_model`, `flp`, `flp_scenario`, `functional_pca`, `fvar_scenario`,
  `iv_gmm`, `ivx_test`, `jarque_bera`, `johansen`, `nongaussian_svar`,
  `panel_lp`, `panel_pmg`, `panel_unit_root`, `proxy_first_stage`,
  `quantile_regression`, `setar`, `smooth_lp`, `sup_f_test`,
  `var_backtest`); `proxy_first_stage`'s `mop_cv_tau20`/`mop_cv_tau30`
  were named on no surface before.
- **`max_rel_change` is documented** on `lasso`, `elastic_net` and
  `adaptive_lasso` (docstring + stub): the scale-free
  `max_j |Δb_j|·‖x_j‖/‖y‖` the stopping rule compares with `tol`, returned
  since the convergence fix but named nowhere.
- **`local_level_smooth`'s six keys, the HP/Baxter-King/Christiano-
  Fitzgerald filters' `trend`/`cycle`/`first_index`, and the unnamed keys
  of `engle_granger`, `factor_model` (`er_ratios`), `gas_volatility`
  (`converged`/`iterations`) and `zero_sign_svar` (`arw_weighted`)** are
  now named in docstring and stub.
- **`cg_regression`'s docstring named `se`/`t`/`p`, which are not keys**;
  it now names the real ones (`se_intercept`/`se_slope`, `t_slope`,
  `p_slope`).
- **`seed=None` is documented as seed 0, not fresh entropy**, on
  `conformal_forecast`/`conformal_backtest` (`seed`, EnbPI) and
  `proxy_ar_sets` (`rf_seed`); measured `None ≡ 0 ≠ 1` on all three and
  pinned. `n_boot=None` (25) and `rf_draws=None` (256) are stated too.
- **The EGARCH multi-step forecast refusal is documented and clean.**
  `vol="egarch"` accepts `forecast_horizon` 0 or 1 only in `garch_fit`,
  `ccc_garch` and `dcc_garch` (no closed-form multi-step EGARCH forecast
  exists; the simulation route is not shipped) — previously the stub
  promised `covariance_forecast` for any `forecast_horizon > 0` and the
  refusal read `... require simulation (TODO(phase0)) ...`. The message now
  states the limit and the remedies (`forecast_horizon=1`, or
  `vol="garch"`/`"gjr"`); the three docstrings, the stub and the
  volatility card state it; a test pins horizon 1 working, horizon 2
  raising, and no internal marker in the text.
- **The forecasting card's `backtest` table** showed `period` defaulting
  to `1` (an explicit `period` raises for non-seasonal forecasters since
  0.7.0) and `forecaster` to `"naive"` (the default is `None`); both rows
  now show the signature defaults and the `period` row names the refusal
  and `insample_period`.
- **The panel card's `panel_lp` / `lp_did` key lists** include the stamped
  settings keys the docstrings document.
- **Two imprecise shape claims**: `dfm_nowcast.smoothed_factors` has one
  row per balanced-panel observation (T minus the ragged-edge rows), not
  "(T, r)"; `proxy_svar.shock` has T − lags rows, not "length T" (stub).
- **`cv_splits`' docstring and stub say `train` defaults to 0, which the
  walk-forward schemes refuse** (the ML card already did) — a default call
  `cv_splits(n)` always raised without either surface saying why.

## [0.7.0] - 2026-08-28

### Added

- **The binding-suite surface gap is closed: all 162 public callables are now
  exercised through `tsecon.<name>(…)`.** `test_exercise_gap.py` adds
  binding-tier tests (marshalling, returned key sets, teaching-error
  propagation, pandas coercion) for the last three functions
  `docs/reference/testing.md` honestly listed as unexercised —
  `engle_granger`, `fvar_scenario`, and `ndiffs`. Their numeric validation was
  never in question (each is golden-pinned on the Rust side); what was
  untested was exactly the layer a Rust golden cannot see. The seven callables
  the nonlinear-dynamics slices add further down this section arrived with
  their binding tests already written, so the surface closed at 162, not at
  the 155 it stood at when that work landed. The testing page's
  run-the-check-not-assert completeness probe now prints an empty list, and
  the page keeps the check so the next unexercised export surfaces there.

### Fixed

- **SEVERE (audit round 10): `star_test` let a Rust panic escape to Python
  for a delay at or past the end of the sample** — `star_test(y, p,
  delays=[d])` with `d > T` (also an empty series, or `delays` mixing a
  valid and an out-of-sample delay) computed the usable-row count
  *before* its sufficiency check, wrapping the `usize` subtraction and
  panicking on a multi-terabyte allocation (a pyo3 `PanicException`,
  uncatchable by `except ValueError` and, in the worst case, a
  capacity-overflow abort). The battery now runs the sibling estimators'
  sufficiency check **before any design construction**, so every such
  input raises the family's teaching `ValueError` (`insufficient data:
  {got} observations, at least {needed} required`), and the `d = T-1`/`T`
  boundary — previously miscategorized as "the transition variable is
  (near-)constant" — now reports insufficiency too. `build_design` itself
  gained a `debug_assert` plus saturating arithmetic so no future caller
  can reintroduce the wrap. Regression tests cover the empty series and
  `d = T-1, T, T+1, T+50` on both the Rust and Python surfaces.
- **Audit round 10 teaching-error repairs** (each verified misdirecting or
  leaking internals; where older tests pinned the wrong text, the pins
  were updated to the corrected messages — a fix, not a weakening):
  - `threshold_vecm`/`hansen_seo_test` insufficiency now uses its own
    error variant whose minimum is **exact** in usable-row units
    (bisection-verified: the largest refused `T` names the smallest
    accepted `T`) and states the TVECM per-regime regressor count
    `m = 2 + k*k_ar_diff` instead of the Johansen per-equation formula
    (previously the T=11 refusal claimed "need at least 12 usable rows"
    while T=12 succeeds with 10). The no-feasible-candidate case (heavy
    ties in the error-correction term) now gets its own tie-specific
    message rather than a mislabeled insufficiency.
  - `threshold_vecm(k>2, beta=None)` from Python now recommends the
    Python route (`vecm(..., coint_rank=1, deterministic="co")["beta"]`)
    instead of the Rust `fit_vecm_det(.., Constant)` API; the crate-level
    message keeps the Rust route for Rust callers.
  - `proxy_ar_sets(lags=0, reduced_form_uncertainty=True)` now refuses up
    front naming `lags` and the working alternative
    (`reduced_form_uncertainty=False`) instead of leaking
    `psi_reduced_form_cov`/`pope_bias_corrected_coefs` internals.
  - `hansen_seo_test(n_grid=0)` names its own kwarg `n_grid`;
    `threshold_vecm` keeps `n_grid_gamma` — each surface names its own
    parameter.
  - `star`/`star_eval` all-cells/fixed-point singular OLS now names the
    data property (collinear or (near-)constant lag design, or a
    numerically constant transition) and a fix, instead of only "the
    concentrated STAR OLS at (gamma, c)".
  - `bn_filter` on a linear ramp (e.g. `np.arange`) now says the **first
    differences** are constant (the growth process the filter models),
    not "the series is constant"; the zero-innovation-variance path got
    the same differences-first wording (new self-describing
    `FiltersError::Degenerate` variant).
  - `ou_fit`/`spread_zscore` NaN refusals no longer reuse the
    cointegration-crate text ("would corrupt every eigenvalue and test
    statistic"); a new `CointError::NonFiniteSeries` variant names the
    index and the AR(1)/z-score consequence.
  - `spread_zscore(kappa=inf)` (and `sigma=inf`) is refused for the
    finiteness requirement it actually enforces, not "requires
    kappa > 0" (which `inf` satisfies).
  - `vecm(seasons≈T)` insufficiency now charges the seasonal dummies:
    the regressor-count sentence includes the deterministic and
    seasonal-dummy columns and the `Try k_ar_diff <= …` hint subtracts
    them before inverting the bound (previously it suggested a
    `k_ar_diff` that could never help), offering `reduce seasons` as a
    lever.
- **Audit round 10, STAR honesty-flag constructibility (sweep C's OPEN
  item) resolved: both flags are reachable from data**, and regression
  tests now construct each. `converged = False` fires via the
  Nelder-Mead ObjectiveResolution termination whenever the SSR magnitude
  exceeds the absolute `f_tol` resolution floor (~1.1e7 — e.g. a series
  measured in large units); the bottom-wall `gamma_at_boundary` fires on
  a true LSTAR whose standardized γ sits below the grid bottom (a
  deterministic construction pins the refinement at the wall inside the
  1e-9-relative detection band). Neither is a dead flag; no code change
  was required.
- **`docs/reference/testing.md` measurement-provenance paragraph corrected**:
  the suite-state counts are measured on Linux x86_64 (CPython 3.11, release
  extension build) from a single `cargo test --workspace` run with result
  lines summed — the paragraph previously claimed a macOS/Apple-silicon
  environment and a 41-crate per-crate summation, contradicting the table
  beneath it.

### Added — the nonlinear-dynamics features

- **`vecm` now supports every statsmodels deterministic case, plus
  seasonal dummies** — the ROADMAP build-later follow-up that finishes
  field-report item 12. 0.6.0 shipped `deterministic="n"|"co"` and
  refused the restricted cases with a teaching error; the refusal is now
  the feature: `"ci"`/`"li"` (constant/trend **inside** the cointegration
  relation — the term is appended to the lagged-levels block, so the
  reduced-rank step estimates a *widened* cointegrating matrix whose
  deterministic rows come back in the new `det_coef_coint` key, constant
  row first then trend row, exactly statsmodels `VECMResults`'
  `beta`/`det_coef_coint` split), `"lo"` (trend in the short-run
  equations), and the four valid combinations `"colo"`/`"coli"`/
  `"cilo"`/`"cili"` (statsmodels' `"co"`+`"ci"` and `"lo"`+`"li"`
  conflicts stay refused, now as unknown strings with a teaching error
  naming all nine cases). `seasons=`/`first_season=` add statsmodels-style
  **centered** seasonal dummies to the short-run equations (columns of
  `det_coef` in statsmodels' order: constant, seasonal dummies, trend);
  `seasons=1` is refused with a teaching error. Docstrings and the
  cointegration model card teach which case answers which model
  (Johansen's cases I–V) and the `coint_johansen` `det_order`
  correspondence (-1/0/1 ↔ `"n"`/`"co"`/`"colo"`). Crate surface:
  `VecmDeterministic` gained the seven new variants plus
  `from_code`/`code` (the statsmodels strings), `fit_vecm_seasonal`, and
  `VecmResult.det_coef_coint`/`seasons`/`first_season`.
- **Validation** (strong third-party, statsmodels): the
  `vecm_deterministic.json` fixture grew a seeded *trending* cointegrated
  dataset pinning **all nine cases** (`alpha`, `beta`, `det_coef_coint`,
  `gamma`, `det_coef`, `sigma_u`, `llf` at 1e-6; measured deviations
  ≤ ~1e-11 per case), the cross-case β cosines (the case choice visibly
  moves β on trending data), and `coint_johansen(det_order=1)` — whose
  correspondence to `"colo"` is pinned as *asymptotic* (β cosine ~1−6e-9;
  statsmodels detrends over the full sample, a different finite-sample
  projection), unlike the exact `"co"` ↔ `det_order=0` identity — plus a
  seeded quarterly pair pinning two `seasons=4` fits (including a nonzero
  `first_season` phase). The pre-existing `"n"`/`"co"` paths are pinned
  **bit-identical** to their 0.6.0 output
  (`tsecon-coint/tests/vecm_bit_identity.rs`), and the 0.6.0 fixture
  blocks regenerated byte-identical. The
  `test_vecm_unknown_deterministic_rejected` binding test, which pinned
  the 0.6.0 refusal of `"ci"`/`"colo"` as not-yet-implemented, now pins
  the new refusal surface (genuinely invalid strings only) — the one
  planned behavior change of this slice.
- **Smooth-transition autoregression (`star`, `star_eval`, `star_test`)** —
  the STAR family (ROADMAP build-later item), in `tsecon-regime` beside
  SETAR. `star` fits LSTAR (`G = 1/(1+exp(-γ(s-c)))`) or ESTAR
  (`G = 1 - exp(-γ(s-c)²)`) with transition variable `s_t = y_{t-d}`
  (single `delay` or a `delays` search) by concentrated NLS: a
  `(γ, c)` grid — standardized γ log-spaced over [0.5, 100], `c` on
  trimmed order statistics — then Nelder-Mead refinement, with
  Gauss-Newton standard errors over all `2k + 2` parameters.
  **Gamma convention**: raw γ (tsDyn's, no standardization) is reported
  alongside Teräsvirta's `gamma_standardized` (`γ·sd(s)` / `γ·var(s)`);
  the grid is standardized so the search is scale-equivariant. Honesty
  flags: `converged`, `se_valid` (NaN SEs on a degenerate `J'J` instead
  of fake curvature), and `gamma_at_boundary` (γ at the searchable
  range's edge — numerically a step at the top, unidentified from `φ₂`
  at the bottom; the garch boundary-flag precedent). `star_eval` scores
  the concentrated fit at *fixed* `(γ, c)` (SSR/loglik cross-checks
  robust to optimizer differences). `star_test` is the Teräsvirta
  modeling-cycle battery: the LM3 linearity test
  (Luukkonen-Saikkonen-Teräsvirta 1988) in χ² and small-sample F forms —
  no bootstrap needed, the auxiliary regression is linear so the null is
  standard, unlike `setar_test` — plus the H03/H02/H01 nested F sequence
  choosing LSTAR vs. ESTAR and Teräsvirta's smallest-LM3-p delay
  selection. Validation (graded honestly — R/tsDyn unreachable from the
  build sandbox, CRAN egress denied): a NumPy/SciPy transcription golden
  of every closed form at 1e-10 (`fixtures/star.json`); seeded MC size
  (0.060/0.028 at 5%, T=200/500), power (0.81/0.91 at T=250), and
  recovery (standardized-γ median 2.73 at T=500 vs. truth ≈ 2.9, with
  the documented large-γ boundary fraction reported, never hidden); and
  the LSTAR→SETAR limit property against the test's own split-OLS
  transcription. Python: `star`, `star_eval`, `star_test` bindings,
  `.pyi` stubs, `_coerce` exemptions for the integer `delays`; model-card
  sections and a validation-matrix row.
- **`threshold_vecm` + `hansen_seo_test` — Hansen-Seo (2002) threshold
  cointegration** (ROADMAP build-later item). The two-regime threshold
  VECM: the error-correction term `w_{t-1} = beta' y_{t-1}` drives the
  regime split, estimated by the paper's concentrated Gaussian MLE — grid
  search over `(beta, gamma)` with per-cell two-regime OLS minimizing
  `ln det` of the pooled residual covariance, under the paper's `pi_0`
  trimming (default `trim=0.05`, their suggestion; each regime also keeps
  `m + 1` observations so both regressions are estimable). `beta` is
  estimated on a bivariate grid centered on the linear Johansen ML
  estimate (± `beta_span` first-order SEs) or supplied fixed (any k ≥ 2;
  the (k−1)-dimensional grid is deliberately not searched and the error
  says what to pass instead). `hansen_seo_test` is their sup-LM test of
  linear vs threshold cointegration — Eicker-White coefficient-difference
  quadratic form at the null residuals, `beta` fixed at the null estimate
  — with the Section-4 **fixed-regressor bootstrap** p-value, seeded
  through the library's Philox-substream `par_replicate` contract (the
  same seeding as `setar_test`'s Hansen-1996 bootstrap): bit-identical at
  any thread count, never a chi-squared tail (Davies problem). Home:
  `tsecon-coint` (the regime variable *is* this crate's cointegration
  machinery). Validation grade stated honestly in the model card and
  fixture header: **independent NumPy transcription + seeded Monte
  Carlo** — R installs in the container but CRAN is unreachable through
  the egress proxy, so `tsDyn` could not arbitrate. Pinned at 1e-10
  (fixed beta) / 1e-8 (estimated beta, eigensolver leg); measured null
  size 0.100 → 0.065 at 5% for T = 150 → 400 (200 draws, B = 199, MC se
  ≈ 0.02 — small-sample liberality documented as a failure mode);
  recovery medians |γ̂−γ| = 0.025, |β̂₂−β₂| = 0.0046 at T = 300.
- **`threshold_var` + `threshold_var_test` — two-regime threshold VAR**
  (ROADMAP build-later item). The multivariate SETAR: the whole VAR(p)
  coefficient matrix switches when the delay-`d` lag of a chosen series
  crosses the threshold; per-regime OLS over the trimmed order-statistic
  grid minimizing `ln det SigmaHat` (delay optionally grid-searched via
  `delays=[...]` on the common sample, the `setar` convention;
  `trim=0.10` default). The linearity test is the robust **sup-Wald in
  score form** — the multivariate analogue of the Hansen-Seo sup-LM —
  with the Hansen (1996) fixed-regressor wild-bootstrap p-value (same
  reproducible-parallel seeding; R `tsDyn`'s `TVAR.LRtest` is a
  different, non-comparable convention and the docs say so). Home:
  `tsecon-regime`, next to `setar`, because it shares the concentrated
  threshold-scan machinery and the bootstrap contract — deliberately not
  `tsecon-var`, whose IRF/FEVD surface assumes a single linear regime.
  **Scope honesty:** two regimes only; regime-dependent generalized
  impulse responses (Koop-Pesaran-Potter) are named as deferred in the
  model card rather than shipped half-right. Same honest validation
  grade: NumPy-transcription golden at 1e-10 plus seeded MC (null size
  0.100 → 0.085 at 5% for T = 150 → 400; threshold median |err| = 0.008
  and coefficient |bias| ≤ 0.009 at T = 400, 200 reps each).
- Python bindings `threshold_vecm`, `hansen_seo_test`, `threshold_var`,
  `threshold_var_test` with `.pyi` stubs, teaching errors (trim/grid
  bounds, k > 2 without beta, `beta[0] = 0`, short samples, constant
  threshold series — each says what to do instead), a `_coerce` exemption
  for `threshold_var(delays=...)` (integer lags, not data), model-card
  sections with the full assumptions/failure-mode/validated-how
  treatment, and validation-matrix rows grading the evidence.

### Fixed — inert arguments now RAISE with teaching errors (audit round 10; the `garch_fit(o=…)`/cv_splits convention)

One consolidated sweep over the binding layer. Every argument below was
accepted and silently ignored under the named mode; each now **raises** when
passed *explicitly* where it cannot act, with a teaching error naming the
mode/base that would use it. Where the kwarg was not already `Option`-typed
the default became a `None` sentinel resolving to the historical value, so
every previously-working default call is **bit-identical** (tested per
surface).

- **`ccc_garch`/`dcc_garch`/`dcc_test` `o=`** — the multivariate siblings
  now honor `garch_fit`'s 0.6.0 guard their docstrings already claimed
  ("the same knobs as `garch_fit`"): explicit `o > 0` under `vol="garch"`
  raises the identical teaching error (one shared resolver so the four
  surfaces cannot drift); `o=None` is the sentinel default (no asymmetry
  term under `"garch"`, one lag under `"gjr"`/`"egarch"`).
- **`conformal_forecast`/`conformal_backtest`** — `order` when the base is
  not `"arima"` (callables included; it was parsed, validated, then
  dropped), `lags` when the base is not `"ar"` (outside EnbPI's own AR
  ensemble), `gamma` outside `method="aci"` (it is the ACI step size),
  `n_boot`/`seed`/`optimize_beta` outside `method="enbpi"` (they
  parameterize the EnbPI bootstrap ensemble), `calib` under
  `method="enbpi"` (EnbPI calibrates on out-of-bag residuals, not a
  held-out window), `conformal_forecast(n_eval=…)` under
  `"split"`/`"enbpi"` (in that entry point it is the ACI online window
  only — `conformal_backtest` keeps `n_eval` live for every method,
  verified), and `conformal_backtest(batch=…)` under `"split"`/`"aci"`
  (the EnbPI label-reveal cadence).
- **`hamilton_filter`** — `maxlags` was refused under `se=None` but
  silently swallowed under `se="nonrobust"` (the returned `maxlags` key
  was even `None`); the guard now covers every non-HAC path with the same
  message. `use_correction` (the HAC `n/(n-k)` factor) was inert
  everywhere except `se="hac"` — including `method="random_walk"`, which
  refused `se`/`maxlags` but let it through — and is now refused on all
  non-HAC paths (sentinel `None` → `True` where HAC applies).
- **`bn_filter(d0=…, dt=…)`** together with a fixed `delta=` — they lay
  out the automatic-selection grid, which a fixed delta never builds
  (sentinels resolving to 0.01/0.0005).
- **`backtest(period=…)`** under `forecaster="naive"/"drift"/"mean"` and
  any Python callable — `period` feeds only the seasonal built-ins
  (`seasonal_naive`/`theta`), never a callable (which receives only
  `(train, horizon)`), and it is NOT the MASE/RMSSE scale period (that is
  `insample_period`, unchanged and still live everywhere — re-verified by
  sweep before the refusal landed).
- **`spread_zscore(dt=…)`** with a frozen `kappa`/`mu`/`sigma` triple —
  `dt` only parameterizes the internal `ou_fit`, which never runs then.
- **`threshold_vecm(n_grid_beta=…, beta_span=…)`** with `beta=` supplied —
  the beta grid search never runs (the empty `beta_grid` was already
  documented; the refusal-on-explicit completes the convention).
- **`vecm(first_season=…)`** with `seasons=0` — no seasonal cycle exists
  to phase. Also newly *documented* (docstring + stub): `first_season` is
  taken **modulo** `seasons` (statsmodels-compatible), which was
  previously silent.

### Changed — inf proxy values are corruption, not missingness (proxy family)

- **An infinite proxy value now RAISES across the proxy family**
  (`proxy_svar`, `proxy_first_stage`, `proxy_svar_bands`,
  `proxy_ar_sets`) instead of being silently dropped as if missing.
  NaN remains the one documented missingness marker — NaN rows are dates
  where the instrument is unavailable, dropped from the moments, with
  `n_proxy` reporting the kept count (that convention is now documented on
  `proxy_ar_sets` and `proxy_first_stage` too, not just `proxy_svar`).
  ±inf is corruption (an overflow or a bad join/transform), and treating
  it as missingness silently changed the estimation sample. **Behavior
  change**: a call that previously succeeded with an inf proxy value now
  raises a teaching error naming the aligned row and the convention.
  An all-NaN proxy also now raises a teaching error naming the cause
  (previously the bare count errors "n_proxy must be positive" /
  "proxy overlap has fewer than 3 finite observations" surfaced instead).

### Changed — the statsmodels absence canary fired: `hamilton_filter` gains a third-party leg

- **statsmodels 0.15.0 added `tsa.filters.api.hamilton_filter`, and the
  absence canary that existed for exactly that moment now runs a live
  cross-check instead.** The canary in `test_bn_filters.py` is
  version-gated: where the installed statsmodels has the filter, our full
  cycle/trend decomposition is compared against it live — **measured
  4.2e-14 max abs on first contact, asserted at 1e-10** — and on older
  statsmodels the original absence assertion still holds. The fixture keeps
  its generation-time provenance (statsmodels 0.14.x, no reference — which
  is why those goldens are formula transcriptions), and the **BN** absence
  is still asserted live: statsmodels ships no Beveridge-Nelson
  decomposition in any form. `generate_bn_filters_fixtures.py` gained a
  do-not-regenerate-under-a-newer-statsmodels note, and the
  `hamilton_filter` row of the
  [validation matrix](docs/reference/validation-matrix.md) records the new
  leg. No library behavior changed — this is a validation-grade upgrade:
  `hamilton_filter`'s decomposition now has an independent-package check it
  could not have had when it shipped.

### Fixed — documentation (audit round 10)

- **The MASE/RMSSE zero-scale error is honest about the cure.** It advised
  "use a different period or an unscaled measure", but no `backtest`
  parameter selects an unscaled measure; the message now names the real
  remedies — a first training window that varies at the scale period
  (lengthen/shift `train=`), a different `insample_period`, or a
  non-constant `insample` in a direct `accuracy`/`mase` call.
  Message-only; no computation changed.
- **Documented returned keys that existed but were unlisted**: `ou_fit`'s
  `level` (the echoed CI level of `half_life_ci`) and
  `markov_switching_ar`'s `iterations` (alongside `converged`), in
  docstring + stub + the cointegration-regime card.
- **`bn_decomposition`'s stub** now carries the (previously help()-only)
  note that `p`/`q` are ignored on the fixed-coefficient path.
- **`hansen_seo_test`'s docstring** states the k > 2 contrast that was
  documented only on the `threshold_vecm` side: the test's null beta is
  the linear Johansen ML estimate (defined for any k), so k > 2 with an
  estimated beta is accepted while `threshold_vecm`'s `beta=None` grid
  *search* stays bivariate-only.
- **The cointegration card's STAR sentence** "smooth data leaves
  `gamma_at_boundary` False" is now scoped to the suite's pinned draw —
  other smooth draws can legitimately pin γ at the bottom wall with the
  flag True, which is the flag doing its job.

## [0.6.0] - 2026-08-26

### Changed — **BREAKING (behavioral)**: `cv_splits(scheme="purged_kfold")` embargo now ADDS to the purge

- **Field report item 11.** The purged K-fold right-hand exclusion after
  each test block was `max(purge, embargo)` (crate:
  `tsecon_ml::purged_kfold_splits`; Python: `cv_splits`), so the embargo
  was silently **absorbed** whenever it was no wider than the purge:
  `(purge=21, embargo=10)` returned splits bit-identical to
  `(purge=21, embargo=0)`, and `(purge=21, embargo=30)` opened a
  measured post-test gap of 30 indices instead of 51. The exclusion is
  now `purge + embargo`: measured right-hand gaps after the fix are
  `(21, 0) → 21`, `(0, 10) → 10`, `(21, 10) → 31`, `(21, 30) → 51`
  (before the fix: 21, 10, **21**, **30**). The left-hand gap is
  unchanged (purge only — there is no left embargo), as are both
  walk-forward schemes, which take no embargo at all (a nonzero
  `embargo` still raises on `"expanding"`/`"rolling"`).
- **Why additive is the correct convention.** The docstrings invoke
  López de Prado (2018, *Advances in Financial Machine Learning*, ch. 7)
  by name, and AFML defines the two exclusions sequentially: purging
  removes the training observations whose *label windows* overlap the
  test block, and the embargo then removes a *further* band of
  observations "immediately following" the test set — AFML's own
  `PurgedKFold` (Snippet 7.3) starts the right-hand training block at
  `indices[maxT1Idx + mbrg:]`, where `maxT1Idx` is the position at which
  the last test label *ends* (i.e., the end of the purged region) and
  `mbrg` is the embargo width, so the embargo is measured **from the end
  of the purged window** and the exclusions add. mlfinlab implements the
  same semantics (each test interval's end is extended by the embargo
  period *before* overlap purging), and this library's own guide
  (`docs/guide/12-machine-learning.md`, the numpy
  `purged_kfold_splits` demo) already taught the additive rule
  `keep = (rows <= lo - h) | (rows >= hi + h + embargo)`. Under the old
  `max` rule, any embargo ≤ purge did nothing — a leakage guard the user
  asked for and did not get. No compatibility flag is provided: the
  absorbed semantics were simply wrong relative to the convention the
  documentation invokes.
- Anyone who passed both a nonzero `purge` and a nonzero `embargo` to
  `purged_kfold` will see slightly smaller training sets (up to
  `min(purge, embargo)` extra excluded rows per fold) and should expect
  CV scores to move accordingly. Pinned by measured-gap tests on both
  the Rust core (`purged_kfold_right_gap_is_purge_plus_embargo`) and the
  Python surface (`test_cv_splits.py`), including embargo bands running
  past the end of the sample (the fold simply loses its right-hand
  training block; the arithmetic saturates instead of overflowing).
### Added

- **`backtest` (and the split/ACI conformal `base=`) now accept a Python
  callable forecaster** — field report item 9: the binding previously
  hardcoded five benchmark forecasters, so no real model could be evaluated
  through the library's own leakage-safe engine. `forecaster=` (and
  `base=` in `conformal_forecast`/`conformal_backtest`) take any callable
  `f(train, horizon) -> array-like of horizon point forecasts`, called with
  a **read-only float64 ndarray holding only the training window** for each
  refit origin (expanding `y[0..=t]`, rolling the `train` most recent
  observations through `t`; with `refit_every > 1` the callable is asked
  for up to `refit_every - 1 + horizon` steps to roll its block forward).
  Exceptions raised inside the callable re-raise naming the failing origin
  and training window with the original chained as `__cause__`;
  wrong-length / non-coercible / non-finite returns get teaching errors
  naming the callable, step, origin, and window. EnbPI keeps its own AR
  ensemble and refuses a callable base with a teaching error. The engine
  loop is sequential in Rust for strings and callables alike (no
  parallelism is lost; a callable costs one Python call per refit origin),
  and the string paths are **bit-identical** to the previous build — pinned
  float-hex-for-float-hex by the new self-snapshot fixture
  `fixtures/backtest_string_snapshot.json`. Validated in
  `test_backtest_callable.py`: spy-recorded training windows equal the
  documented slices exactly; a perturbation test shows moving `y[k]` moves
  no forecast whose origin precedes `k`; a Python `naive` is bit-identical
  to `forecaster="naive"`; and statsmodels `AutoReg(lags=p, trend="c")`
  reproduces the Rust `"ar"` conformal base at 1e-6 relative through both
  conformal entry points. The `forecaster`/`base` defaults are now `None`
  (meaning `"naive"`/`"theta"` — unchanged behavior); the conformal `base`
  key reports a callable as `"<callable NAME>"`.
- **`ou_fit` / `spread_zscore` — Ornstein-Uhlenbeck mean-reversion utilities
  for spreads** (field report item 8; requested by a downstream
  statistical-arbitrage project). `ou_fit(x, dt=1.0, level=0.95)` is the
  exact-discretization Gaussian MLE of `dX = kappa(mu − X)dt + sigma dW`: the
  OU observed at step `dt` is exactly the AR(1)
  `X_{t+1} = c + phi X_t + eps` (`phi = e^{−kappa dt}`), so the MLE is the
  closed-form AR(1) OLS (variance `RSS/n`) mapped back — no optimizer.
  Returns `kappa`/`mu`/`sigma` with delta-method SEs from the AR(1)
  information, `half_life = ln 2 / kappa` with a `half_life_ci`, the
  stationary sd, the AR(1) leg itself, and an honest `mean_reverting` flag:
  `phi_hat >= 1` (a "spread" with no mean reversion) is *returned* —
  `half_life = inf`, CI and stationary sd `None` — not raised, while
  `phi_hat <= 0` (unattainable by any real `kappa`) is refused with a
  teaching error. `spread_zscore` scores the spread against the stationary
  law `N(mu, sigma²/(2 kappa))` (all three parameters frozen, or fitted from
  `x`; partial sets and `kappa <= 0` refused — no stationary distribution
  exists). Lives in `tsecon-coint` (`ou.rs`): the spread is the
  cointegrating residual, and the workflow is
  `engle_granger → ou_fit → spread_zscore`. Validation grade: **closed-form
  + statsmodels AR(1) golden + MC-measured kappa bias and CI coverage** —
  the AR(1) leg is pinned to statsmodels `AutoReg` (1e-10 fixture / 1e-12
  live, achieved ~1e-15), the OU mapping is asserted bit-for-bit against a
  summation-order-identical closed form, and a 2000-rep seeded Monte Carlo
  (`docs/examples/coverage/experiments/ou_kappa_bias_coverage.py`) measures
  the well-known upward `kappa_hat` bias (~4 / time-span; Kendall 1954,
  Tang-Chen 2009 — documented in the model card, deliberately not corrected)
  and the half-life CI coverage. The CI construction was *decided by that
  measurement*: the a-priori favorite (log-scale, positive by construction)
  under-covers badly around an upward-biased center (0.21 at `kappa=0.1`,
  daily/5y), so the shipped interval is the level-scale kappa interval
  mapped through `ln 2 / kappa`, with an `inf` upper endpoint when the
  interval crosses zero ("no mean reversion cannot be ruled out") — closer
  to nominal in every measured cell (e.g. 0.713 vs 0.210 in that stress
  cell; 0.94–0.95 in healthy cells). Model card: cointegration-regime
  (with the full bias/coverage table); fixture `fixtures/ou.json` includes
  an explosive cell and a weakly-identified cell so the honest branches
  stay pinned.

- **`markov_switching_ar` now returns the estimated AR coefficients** under
  the new `ar` key — a length-`order` array `(phi_1, …, phi_p)` shared across
  regimes (the binding fits Hamilton's common-AR specification, in which the
  AR applies to deviations `y_t − mu_{S_t}`). Previously the binding
  estimated the AR block internally but never surfaced it, so a fitted model
  could not be reproduced or forecast from its own results dict. Backed by a
  new public `MsarParams::ar()` accessor in `tsecon-regime` (block shape:
  one block when shared, `k` when switching). The Hamilton (1989)
  replication now compares tsecon's common AR(4) against the published
  `(0.014, −0.058, −0.247, −0.213)` and against statsmodels on identical
  data (measured max |diff|: 0.0048 vs published, 0.0043 vs statsmodels —
  inside the documented EM-vs-exact-MLE budget; see
  `docs/examples/replication-hamilton-markov.md`).

- **Four "computed in Rust, never bound to Python" gaps closed** (adversarial
  sweep; all keys additive, every pre-existing key bit-identical; pinned in
  `bindings/python/tests/test_binding_gaps.py`):
  - **`dfm_nowcast` returns the model it fitted**: new keys `loadings`
    (N×r), `factor_ar` (r×rp, `[A_1 | … | A_p]`), `factor_cov` (r×r),
    `idiosyncratic` (length N), `center`/`scale` (length N training
    moments) — on **both** `method` routes (`"mle"`: `scale` all ones,
    `factor_cov` fixed to 1). The factor-to-series mapping is documented
    and pinned: `nowcast == center + scale * (loadings @ edge_factor)`
    (1e-10), and `center + scale * (smoothed_factors @ loadings.T)` is the
    common-component fit of the balanced panel. Previously the fitted DFM
    could not be reproduced, mapped onto series, or inspected from Python
    at all.
  - **`bvar_fit` returns its posterior uncertainty**: new keys `omega_bar`
    (k×k), `s_bar` (K×K), `v_bar` — the full conjugate NIW posterior
    (`vec(B)|Σ,Y ~ N(vec(Bbar), Σ ⊗ Ωbar)` with *column-stacked* vec, i.e.
    `np.kron(sigma, omega_bar)`; `Σ|Y ~ IW(Sbar, vbar)`). The docstring
    carries the exact marginal coefficient posterior-sd one-liner
    (`np.sqrt(np.outer(np.diag(omega_bar), np.diag(s_bar)) / (v_bar - K - 1))`),
    the Bayesian model card a worked example, and a seeded 40,000-draw NIW
    Monte Carlo validates the formula per coefficient within 5% relative.
    Previously the posterior mean shipped with no uncertainty whatsoever.
  - **`var_fit` returns its residual surface**: new keys `resid` ((T, k),
    statsmodels `results.resid`), `fitted` ((T, k), defined as
    `data[lags:] - resid` — the OLS projection `Z @ B`, so
    `fitted + resid` reproduces `data[lags:]` exactly), `nobs`, and
    `df_resid` (`sigma_u`'s divisor). Residual diagnostics (`ljung_box`,
    `arch_lm`) now run on the model's own residuals instead of a user
    re-derivation.
  - **`dcc_garch` returns the stage-1 remainder**: new keys `univariate`
    (list of k per-series dicts with exactly `garch_fit`'s keys — params,
    param_names/params_named, **`se_mle`/`se_robust`**/se_valid,
    boundary/boundary_note, loglik/aic/bic, converged,
    conditional_volatility, std_residuals — built by the same shared
    constructor as `garch_fit` and asserted **bit-identical** to it per
    series under the same spec, default and non-default), `std_residuals`
    ((T, k) — the stacked `z[t][i] = eps_{i,t}/sqrt(sigma2[t][i])` driving
    the correlation recursion; bitwise `returns/np.sqrt(sigma2)` under the
    default zero-mean spec), and `nbar` (`variant="adcc"` only — the (k, k)
    asymmetric targeting matrix `Nbar = (1/T) Σ n_t n_t'`, `n_t = min(z_t, 0)`).
    Previously the per-series GARCH estimates and their standard errors were
    computed and discarded.

### Fixed

- **IVX localizing sequence now indexed by the regression sample size** `N =
  n − 1`, per Kostakis-Magdalinos-Stamatogiannis (2015): `ivx` and
  `ivx_multi` built the instrument with `Rz = 1 + cz/n^alpha` using the raw
  series length `n` while every other ingredient (`sigma2_u`, the instrument
  path, `nobs`) used `N`. Both call sites now use `N`, so `Rz` is very
  slightly smaller (less persistent instrument). Measured effect on the
  committed goldens: `beta_ivx` moves by 8.8e-6 relative (scalar, n = 500)
  and 6.2e-6 / 5.6e-5 relative (two-predictor, n = 600); the scalar Wald by
  3.4e-5 relative. The independent NumPy fixture generator
  (`fixtures/generate_predreg_fixtures.py`) shared the raw-`n` convention —
  it was fixed identically and `fixtures/predreg.json` regenerated; all
  golden tolerances are unchanged (1e-9), and the Monte-Carlo
  size/power/Bonferroni property suites pass unchanged.
### Added

- **`ccc_garch(..., forecast_horizon=)` and the in-sample covariance
  surface** — `ccc_garch` gains the forecast horizon it always had in the
  Rust core: `covariance_forecast` (`(h, k, k)`) and `variance_forecast`
  (`(h, k)`), analytic and *exact at every horizon* (Bollerslev 1990 — the
  correlation never moves, so no DCC-style h ≥ 2 approximation enters), with
  the variance forecasts identical to each series' own
  `garch_fit(..., forecast_horizon=h)` path. Both `ccc_garch` and
  `dcc_garch` now also return the in-sample conditional covariance path
  `covariance` (`(T, k, k)`, `H_t = D_t R_t D_t`) and the per-series
  conditional variance path `sigma2` (`(T, k)`), previously computed in
  `tsecon-mgarch` but never exposed. `H_t` follows the documented `R_t`
  filter timing (information through t−1 in both factors — stated
  identically in both docstrings), and the factorization is asserted
  *bitwise* against the returned correlation path and `sigma2` in the test
  suite. All keys additive; default outputs verified bit-identical.
- **Configurable univariate first stage for
  `ccc_garch`/`dcc_garch`/`dcc_test`** — the first stage is no longer
  hard-wired to a zero-mean Normal GARCH(1,1): the same
  `vol`/`mean`/`p`/`o`/`q` kwargs as `garch_fit` thread through, plus
  **`univariate_dist`** (`"normal"`|`"t"`), the per-series innovation
  density — deliberately named apart from `dcc_garch`'s existing `dist=`,
  which configures the *second-stage correlation likelihood* (the two mix
  freely, and the teaching `ValueError` on a bad `univariate_dist` spells
  the distinction out). Defaults unchanged and verified bit-identical
  (in-process bitwise assertions plus a cross-build `f64`-bytes snapshot
  against the 0.5.0 baseline).
- **`garch_fit` returns `params_named`** — exactly
  `dict(zip(param_names, params))`, in estimator order, on every fit path
  (boundary and Student-t fits included). Closes the raw-dict named-access
  trap (`fit["omega"]` is a `KeyError` and a `.get("omega")` guard reads
  like a failed fit); the results facade's `GARCHResults.params_named()`
  returns the same mapping. `gas_volatility` and `dcs_local_level` already
  return flat named scalars and deliberately gain no such key.
### Added — the trend-cycle / Beveridge-Nelson stream

- **`hamilton_filter` extensions** (defaults bit-identical, asserted):
  `method="random_walk"` — the short-sample variant Hamilton (2018)
  recommends, `cycle = y_t − y_{t−h}` with no regression — and
  `se="hac"`/`"nonrobust"` — standard errors on the regression
  coefficients through the shared `tsecon-hac` engine
  (`hamilton_filter_with_se` in the crate). The overlapping h-step
  residuals are MA(h−1) by construction, so the HAC default bandwidth is
  the h-overlap rule `maxlags = h` (documented: generic plug-in rules can
  land below h−1 here); `bse`/`tvalues` pinned against statsmodels
  `OLS(cov_type="HAC")` on the identical design (measured ≤ 6.8e-8, see
  the validation matrix). Frequency-aware `(h, p)` table — quarterly
  (8, 4), monthly (24, 12), annual (2, 1) — now in the docstring and card.
- **`bn_decomposition`** — the classic Beveridge-Nelson (1981)
  trend-cycle decomposition from an ARIMA(p, 1, q) fit by the library's
  own exact MLE (default the Morley-Nelson-Zivot (2, 2)), or at fixed
  coefficients via `ar`/`ma`/`drift`. Closed-form long-run multiplier
  ψ(1) = θ(1)/φ(1) (pinned to statsmodels' cumulative
  `arma_impulse_response`), random-walk-with-drift trend
  Δτ = μ + ψ(1)ε (asserted observation-by-observation), companion-form
  cycle (Morley 2002), exact ARIMA(0,1,1) textbook closed form, and
  teaching refusals for unit-circle AR/MA fits (the MA-boundary pile-up
  names the cure: lower q). Rust: `tsecon-arima::bn`.
- **`bn_filter`** — the Kamber-Morley-Wong (2018, REStat) BN filter:
  output-gap estimation from a demeaned AR(p) on growth with the
  signal-to-noise ratio δ pinned by their amplitude-to-noise criterion
  (first local max on the reference grid `d0=0.01, dt=0.0005`), the
  reference code's Bayesian `N(0, 0.5/j²)` Dickey-Fuller shrinkage prior,
  and its fixed cycle standard-error band. **Reference-run validated
  against the authors' own R replication code** (bnfiltering.com lineage
  via `kletts/bnfilter@8af7924`, run at fixture generation): Rust matches
  the R runs at ≤ 2.9e-15 elementwise and selects the identical δ grid
  point; the classic-vs-KMW amplitude contrast (37.6× cycle variance on
  the fixture's simulated series) is asserted. Rust:
  `tsecon-filters::bn_filter`.
- New fixture `fixtures/bn_filters.json` (+ generators
  `generate_bn_filters_fixtures.py` / `generate_bn_filter_fixtures.R`)
  with a statsmodels absence canary: as of statsmodels 0.14.x it shipped
  neither a Hamilton filter nor any BN decomposition. (The canary did its
  job: statsmodels 0.15.0 added `tsa.filters.api.hamilton_filter`, and
  0.7.0 replaced the Hamilton half of this absence claim with a live
  cross-check. The BN half is still true and still asserted.) New model-card section
  (diagnostics.md) and three validation-matrix rows with honest grades.
### Added

- **`vecm(..., deterministic=)`** (field item 12) — the VECM now accepts
  the deterministic-terms case by name: `"n"` (default — no deterministic
  terms, the historical behavior, unchanged) and `"co"` (an unrestricted
  constant outside the cointegration relation, statsmodels
  `deterministic="co"` — **the case `johansen`'s `det_order=0` convention
  assumes**). Under `"co"` each short-run equation gains an intercept
  (returned in the new `det_coef` key; `k x 0` under `"n"`) and the
  reduced-rank step partials the constant out alongside the lagged
  differences, so the estimated cointegrating space matches the Johansen
  rank test's exactly. The restricted statsmodels cases
  (`"ci"`/`"li"`/`"lo"`, seasons) are refused with an error naming what is
  supported (a documented follow-up in ROADMAP build-later). Golden-pinned
  against statsmodels `VECM` under both cases (α/β/Γ/`det_coef`/Σᵤ/llf at
  1e-6) on seeded drifting cointegrated data
  (`fixtures/vecm_deterministic.json`), plus the reconciliation the field
  reporter asked for: `deterministic="co"`'s β spans the `johansen`
  eigenvector direction at cosine 1 ± 1e-10, while the `"n"` default's β
  diverges on drifting data (cosine ~0.63 on the pinned draw; the report
  measured ~0.57) — pinned as documented behavior in both Rust and Python
  regression tests. Rust core: `fit_vecm_det` + `VecmDeterministic`
  (`fit_vecm` unchanged as the `"n"` case).
- **`johansen` now returns `evec`** — the S₁₁-orthonormal eigenvector
  matrix (k×k, columns in decreasing-eigenvalue order, sign-arbitrary),
  so the cointegrating directions the test works with are inspectable and
  directly comparable to a `vecm(..., deterministic="co")` fit; validated
  against statsmodels `coint_johansen.evec` up to column sign.

### Fixed

- **`vecm` / `johansen` deterministic-case documentation** (field item 12,
  the correctness trap): `vecm`'s docstring never said *which* statsmodels
  deterministic case it fits while `johansen`'s documented `det_order=0`
  (an unrestricted constant) — a caller reading the two against each other
  on drifting log levels got cointegrating vectors a cosine of ~0.57 apart
  with no warning. Both docstrings (and `.pyi` stubs, the model card, and
  the statsmodels migration table) now name their exact case —
  `vecm` defaults to statsmodels `deterministic="n"` (no deterministic
  terms; verified live against statsmodels 0.14.6 at ~1e-13, with `"co"`,
  `"ci"`, `"colo"`, `"cili"` all rejected at O(1)) and `johansen` is the
  unrestricted-constant `det_order=0` — and each carries a cross-reference
  warning that the other's case differs, naming `deterministic="co"` as
  the matching fit. The model-card example now routes
  `johansen -> vecm(..., deterministic="co")` instead of silently
  demonstrating the trap.
### Fixed — docs-vs-cited-paper defects (audit round 9)

- **`bns_jump_test` is now the Huang-Tauchen (2005) statistic it always
  cited.** Through 0.5.0 the ratio jump z-statistic was assembled from the
  *unadjusted* BNS-2004 bipower variation and tripower quarticity, omitting
  the finite-sample factors Huang & Tauchen's construction carries —
  `M/(M-1)` on BV (for the `M-1` products summed) and `M/(M-2)` on TQ (for
  the `M-2`) — while the docs claimed the HT "best sized in finite samples"
  ratio form. The factors are now applied **inside** the statistic; the
  exported `bipower_variation` / `tripower_quarticity` (and
  `realized_measures`) values are unchanged, remaining the documented
  BNS-2004 quantities. **Outputs move**: on a seeded `M = 78` day with one
  modest (5-sigma-bar) jump, z shifts from **1.689 (unadjusted) to 1.564
  (HT)** — straddling the one-sided 5% critical value 1.645, so marginal
  jump calls can flip (pinned as a permanent regression test). The
  adjustment shrinks with `M`: at `M = 78` the numerator's relative-jump
  term drops by `BV/(77·RV)`. Null size of the corrected statistic,
  measured: 0.053 at nominal one-sided 5% (`M = 78`, 4000 seeded Gaussian
  reps, committed test). The Python `test_realized_extras` transcription and
  the realized-vol model card / guide examples were re-derived against the
  corrected statistic.
- **The Coibion-Gorodnichenko revision builder now offers the paper's
  fixed-event construction, and the old single-series path is documented as
  the approximation it is.** CG (2015) define the revision as
  `F_t x_{t+h} - F_{t-1} x_{t+h}` — two forecasts of the **same** target
  from adjacent vintages — and it is for that revision that
  `beta = lambda/(1-lambda)` and `implied_rigidity = beta/(1+beta) = lambda`
  hold. `cg_series` instead differenced one fixed-horizon series,
  `F_t x_{t+h} - F_{t-1} x_{t+h-1}` (targets differ), while the docs claimed
  the paper's identification. New Rust builder **`cg_series_fixed_event`**
  (`forecast_h`, `forecast_h1`, `actual`, `h`) constructs the fixed-event
  pair; `cg_series` is kept for single-horizon data but re-documented as a
  fixed-horizon **approximation** whose slope is not the CG estimand in
  general (the two coincide for random-walk/horizon-free forecasts, where
  `F_{t-1} x_{t+h} = F_{t-1} x_{t+h-1}`). Measured on an exact
  sticky-information DGP (AR(1) fundamentals `rho = 0.5`, `lambda = 0.5`,
  true `beta = 1`, T = 400k, committed test): the fixed-event slope recovers
  **1.013** (implied rigidity 0.503 vs true 0.5, MC tolerance ±0.02); the
  fixed-horizon slope converges to its distinct plim `beta·(1+rho)/2` —
  measured **0.765**, implied "rigidity" 0.433. Golden fixture gains a
  `cg_build_fixed_event` block (documented-formula construction; existing
  blocks byte-identical); the expectations model card and forecasting guide
  now state the fixed-event requirement and the fixed-horizon caveat.
### Fixed — convergence signaling (audit: four adversarially-verified defects)

- **`panel_pmg` no longer hard-fails textbook I(1) panels.** Measured on
  a stable N=10, T=150 error-correction DGP (20 seeds): 14/20 hard
  failures with I(1) x, 0/20 with I(0) x, 16/20 with the same I(1) x
  scaled ×100. Tracing the failures showed the mechanism: from the pinned
  `θ = 0` start the PSS back-substitution *diverges* on those panels
  (θ walks away from the fixed point at ~0.7 per iteration; a stopping
  tolerance cannot repair that — a relative rule at 1e-9 still failed
  14–16/20). Two-part fix: (1) the stopping rule is now *relative*,
  `|dθ|_inf <= tol * (1 + |θ|_inf)`, with `tol=` and `max_iter=` exposed
  as kwargs — an absolute rule can never be met when θ is large. The
  default `tol=3e-13` is the historical absolute 1e-12's *measured
  effective relative stringency* on the O(1)-θ panels it was validated
  on: on the golden fixture (|θ|_inf = 1.506) the old rule stopped at
  iteration 29 with relative updates rel₂₈ = 5.890e-13 and
  rel₂₉ = 1.947e-13, so any default in [1.95e-13, 5.89e-13) keeps the
  stopping iterate — and the golden — bit-identical; 3e-13 sits
  mid-window, and the I(1) battery converges 0/20-failures at every
  tolerance down to 1e-14, so it is nowhere near a noise floor.
  (2) When and only when the `θ = 0` pass fails, the identical iteration
  is rerun once from the Pesaran-Shin-Smith unrestricted-ARDL start
  (their own recommended initialization — a consistent estimator, hence
  inside the fixed point's basin). Measured post-fix: 0/20 failures on
  all three variants, θ recovered near the true value on every panel,
  and the `fixtures/pmg.json` golden is bit-identical (converging panels
  never reach pass 2, and the stopping iterate is unchanged).
  `PmgNotConverged` stays reachable for genuine non-convergence and its
  message now teaches the knobs instead of blaming the data.
- **`arima_fit` / `auto_arima` now emit `converged`** (the crate tracked
  it all along; the binding dropped it) **and the garch-pattern boundary
  flags**: per-parameter `boundary` marks AR/MA blocks whose fitted
  polynomial has a root within 0.1% of the unit circle (`auto_arima`'s
  admissibility epsilon), those `bse` entries are NaN'd with per-parameter
  `se_valid`, and `boundary_note` teaches the diagnosis (an MA root at the
  unit circle = over-differencing). Previously an over-differenced
  ARIMA(0,1,1) piled up at θ = −1 and reported a finite, confident-looking
  SE with `cov_ok=True`. Tier-1 honesty: interior `bse` still come from
  the full-vector observed information (degraded at a boundary — the note
  says so); reduced-Hessian interior SEs over the free directions are a
  stated follow-up.
- **`quantile_lp` and `growth_at_risk` now emit `converged`** — the IRLS
  engine's per-fit flag (`[tau][h]`-shaped for the LP, per-tau for GaR),
  previously dropped by both bindings while `quantile_regression` kept
  its aggregate flag. A False entry is the 1000-iteration cap without the
  1e-6 coefficient tolerance: the last iterate, not a verified check-loss
  minimum. Not hypothetical — an ordinary AR(1)-plus-shock LP design
  exhausts the cap at one (τ, h) cell (pinned in the tests; statsmodels
  `QuantReg` emits a ConvergenceWarning on the identical design, which
  the binding used to swallow).
- **`dfm_nowcast(method="mle")` now emits `converged` and `iterations`**:
  the certificate of the optimizer stage whose point is reported (BFGS
  polish when it improves on the Nelder-Mead optimum, else Nelder-Mead)
  and the total iterations across both stages. The default two-step route
  runs no iterative optimizer and deliberately carries neither key.
### Fixed — BREAKING (behavioral): the output/default now matches what the docs always claimed

- **`var_fevd` now actually returns the `[h][variable][shock]` layout its
  docstring, stub, and model card have always claimed.** The emitted list was
  VARIABLE-major — `fevd[i][h][j]`, the Rust core's internal per-variable
  storage (statsmodels' own `decomp` layout) leaking straight through — so at
  k=3 variables and horizon=6 the shape was `(3, 6, 3)` where every piece of
  documentation, and the sibling convention (`var_irf`, `structural_fevd`,
  both `[h][var][shock]`), promised `(6, 3, 3)`. Worse, at `k == horizon` the
  two layouts silently alias: same shape, transposed meaning, no error
  anywhere. The emission is now horizon-first; the numbers themselves are
  unchanged (`new[h][i][j] == old[i][h][j]`). **Migration:** code that indexed
  `fevd[i][h]` reads `fevd[h][i]` now (or `np.transpose(old_code_array,
  (1, 0, 2))` once). Comparing against statsmodels:
  `VARResults.fevd(h).decomp` is variable-major — one `(1, 0, 2)` transpose
  away, stated in the docstring. A k≠horizon shape test plus an
  impact-share cross-check against `var_irf` now pin the axis meaning so the
  layouts can never silently alias again; guide/migration examples were
  re-run under the new indexing (printed values unchanged by construction).
- **`periodogram` / `welch` / `coherence` now default `detrend="constant"`,
  matching the `scipy.signal` parity their docstrings claim.** All three
  documented "matches scipy.signal.…" while defaulting `detrend="none"`;
  SciPy's default is `"constant"` (mean removal), so the two *default* calls
  disagreed enormously on any non-zero-mean series — measured
  default-vs-default Welch gap **1678.1 at frequency 0** on a mean-5 series.
  The defaults flipped to SciPy's, so reality matches the documented parity;
  a default-equals-SciPy-default parity test now pins each of the three on a
  deliberately mean-shifted series. **Migration:** pass `detrend="none"`
  explicitly to reproduce old default outputs (for the full-series boxcar
  `periodogram`, only the frequency-0 ordinate moves; Welch/coherence demean
  per segment, so low frequencies move generally). Golden fixtures pass
  `detrend` explicitly and are byte-identical; `check_series`' periodogram
  scan reads only positive frequencies and is unaffected.

### Fixed — inert arguments now RAISE with teaching errors (the cv_splits convention)

- **`garch_fit(o=…)` can no longer be silently discarded under
  `vol="garch"`.** `o` is the asymmetry order and plain GARCH has no
  asymmetry term, so `garch_fit(y, p=1, o=1, q=1)` fit a symmetric
  GARCH(1,1) while looking exactly like the `arch` call
  `arch_model(y, p=1, o=1, q=1)` — which silently *switches* to GJR-GARCH:
  the precise porting trap the docstring's arch-parity paragraph exists to
  prevent, now with the trap in the opposite direction removed. Explicit
  `o > 0` with `vol="garch"` **raises**, naming the remedy (`vol="gjr"`, or
  `vol="egarch"`; `o=0`/omitted for symmetric GARCH) — deliberately NOT an
  auto-switch: tsecon keeps the model choice explicit. The default is now
  the sentinel `o=None` (no asymmetry term under `vol="garch"`, one
  asymmetry lag under `vol="gjr"`/`"egarch"`), so every previously-working
  default call is bit-identical.
- **`panel_fe`/`panel_lp` can no longer silently absorb `bandwidth`.**
  `bandwidth` is the Driscoll-Kraay kernel truncation and acts ONLY under
  `se_type="driscoll_kraay"` — and `panel_fe`'s default `se_type` is
  `"cluster"`, so `panel_fe(..., bandwidth=8)` was a complete no-op that
  looked like a serial-correlation correction. An explicitly passed
  `bandwidth` with `se_type="cluster"`/`"nonrobust"` now **raises** in both
  functions, saying why and naming the escape hatches. The default became
  the sentinel `bandwidth=None` (the pyo3 signature could not otherwise
  distinguish "passed the default value" from "omitted"), which under
  `driscoll_kraay` resolves to the historical `4.0` — the Driscoll-Kraay
  path is verified bit-identical, omitted-vs-explicit-4.0.

### Added

- **`proxy_ar_sets(rf_method="second_order_bc")`** — the roadmap-note-21
  follow-up on `second_order`'s residual ~2pp at `h=12`: the same seeded
  second-order simulation with the coefficient draws centred at Pope (1990)
  bias-corrected coefficients (Kilian stationarity shrinkage), implemented as
  `tsecon_ident::proxy_ar::pope_bias_corrected_coefs`. Measured on the same
  500 seeded replications as `second_order`: the only arm at-or-above nominal
  at every horizon on both DGPs (`h=12`: 0.889 → 0.964 → **0.982** on the
  card VAR(2); 0.830 → 0.932 → **0.966** on the routine VAR(1)), at a further
  width price (median ~1.8x the delta width at `h=12`, vs ~1.45x) — a
  conservative floor, not a calibration, and documented as such. Boundedness
  is bit-identical across all three `rf_method`s; the default remains
  `"delta"`. Crate tests pin the AR(1) closed form `-(1+3a)/T` exactly and
  the experiment harness's NumPy transcription at 1e-10.

### Measured

- **The interval-coverage audit now measures the five families it previously
  listed as unmeasured** — a new registry module
  (`docs/examples/coverage/proxy_garch_tail.py`, 13 probes; the registry
  grows 50 → 63) covering `growth_at_risk` (`bse` vs `bse_powell` on an
  exact-truth overlap design), `proxy_svar_bands` (moving-block Hall/Efron
  and the wild reproduction arm), `proxy_ar_sets` (all three `rf_method`s,
  paired), `garch_fit` (`se_mle` vs `se_robust` under Gaussian and t(5)
  QMLE), `flp`/`flp_scenario` (the generated-regressor warning, priced
  against the external-score and `w'beta` exempt routes), plus verified
  no-interval rows for `nongaussian_svar` and the GARCH `variance_forecast`
  (key-set tripwires). Headline findings are on the
  [interval-coverage page](docs/examples/interval-coverage.md).
- **The registry's HAR family was re-transcribed to the 0.5.0 Corsi windows
  and re-measured.** `regression_se.py`'s HAR DGP and hand-built reference
  design still used the pre-0.5.0 windows (`mean(RV[t-6..t-2])` /
  `mean(RV[t-23..t-2])`), so after the 0.5.0 window correction its "truth"
  was misspecified against the shipped `har_rv` and the family failed its
  own assertions (b_daily "coverage" fell to 0.35 — an artifact of the
  stale transcription, not a `har_rv` defect; the design-match check
  caught it at |Δparams| ≈ 0.13). The module now builds the inclusive
  Corsi windows (`mean(RV[t-1..t-5])` / `mean(RV[t-1..t-22])`), matches
  the shipped design again at ≤ 2e-16, and the re-measured page rows
  moved by at most 0.7pp (e.g. the heteroskedastic-innovations constant
  at maxlags=0: 0.910 → 0.917).

## [0.5.0] - 2026-08-25

### Added — conformal forecast intervals

- **`conformal_forecast`** — distribution-free conformal prediction
  intervals around an arbitrary point forecaster (`base` = theta, naive,
  drift, mean, seasonal_naive, ar, or arima), three methods:
  **split conformal** (residual-quantile calibration on held-out origins
  with the finite-sample correction `ceil((m+1)(1−α))/m`, symmetric and
  asymmetric signed-residual modes), **EnbPI** (Xu-Xie, ICML 2021
  Algorithm 1 / IEEE TPAMI 2023: bootstrap-ensemble AR least-squares
  learners on a lagged design, leave-one-out aggregated residuals, the
  width-minimizing β line search, seeded through the library's Philox
  substreams), and **ACI** (Gibbs-Candès, NeurIPS 2021: the online level
  recursion `α_{t+1} = α_t + γ(α − err_t)`, γ default 0.005 from the
  paper, with the paper's infinite/empty-interval conventions and
  horizon-h update delays). Calibration reuses the backtest engine's
  rectangular `(origin, horizon, target)` grid — expanding windows,
  refit every origin — so calibration never sees the future by
  construction (guarded by exact-recompute leakage tests).
- **`conformal_backtest`** — the online evaluator: per-origin intervals
  formed from information available at each origin, miss indicators, and
  realized coverage; ACI reports its `alpha_trajectory`, EnbPI runs the
  published sliding-residual-window batch mode. Grades in the model
  card: split/EnbPI/ACI all cover ≈ 0.90 nominal on iid-noise AR and
  GARCH-noise DGPs; under a variance shift ACI recovers post-shift
  coverage where fixed-level split conformal degrades (measured numbers
  in `docs/reference/model-cards/forecasting.md`), and the split
  exactness anchor verifies the ≥ 1−α finite-sample guarantee at small
  calibration sizes where the correction bites. A `mapie`
  cross-implementation check pins the corrected quantile arithmetic
  (non-gating).
- Rust core in `tsecon-forecast::conformal` (`conformal_quantile`,
  `split_conformal(_online)`, `enbpi(_online)`, `aci`, `ar_forecast`),
  with teaching errors for calibration sets too small for the level,
  singular AR designs, and degenerate parameters.


### Added

- **`panel_lp(..., band=, band_alpha=)`** — the closed-form simultaneous
  bands (`"pointwise"`, `"sidak"`, `"bonferroni"`) over the horizons of the
  panel local projection, completing the LP family's band surface with the
  default (`band=None`) unchanged. Same contract as `lp_iv`/`lp_multiplier`/
  `lp_state`: the extra keys (`lower`/`upper`, `critical_value`,
  `pointwise_critical_value`, `band_scope`, `n_cells`, `n_cells_used`, …)
  appear only when a band is requested, and `band="sup-t"` is **refused with
  an error naming the reason** — no cross-horizon covariance is estimated
  for the panel LP (building one is a documented follow-up in
  `tsecon-panel`), so a sup-t number would be fabricated. Joint coverage of
  the closed forms is measured on a seeded known-truth panel MC in
  `test_simultaneous_bands.py` and quoted, with the honest pointwise
  contrast, in the docstring and the panel model card.
- **`tsecon-lp`: the independence algebraic anchor for sup-t** — a crate
  test that zeroes the cross-horizon covariances of a real LP path and
  checks the simulated sup-t critical value reproduces the closed-form
  Šidák value from both sides (Šidák is exact under independence), closing
  the one sanity check the sup-t release asserted only one-sidedly.
- **`ng_perron`** — the Ng-Perron (2001) M unit-root tests (MZa, MZt, MSB,
  MPT): the same GLS-detrending engine as `dfgls` (bitwise-pinned), the
  paper's MAIC lag selection on the detrended series, and the
  autoregressive spectral density estimator at frequency zero, with the
  transcribed Table 1 asymptotic critical values (statistic-only — no
  p-value surface exists for the M tests and none is fabricated). No
  runnable independent implementation exists anywhere (statsmodels, arch,
  and CRAN all lack the M tests — a canary test pins the absence), so the
  validation is the ROADMAP's planned table+MC grade: seeded Monte-Carlo
  size at the asymptotic critical values (lag-0 T=1000: 5% size measured
  0.039–0.058 across all eight statistic/trend rows; MAIC T=250:
  0.027–0.045, slightly conservative per the paper's own Table 2), power
  ordering, the MAIC negative-MA mechanism (mean lag 0.9 i.i.d. vs 7.8
  under MA(−0.8)), the exact MZt = MZa × MSB identity, and an independent
  NumPy re-implementation re-pinned through the binding at 1e-9. The
  Perron-Qu (2007) far-from-null power reversal is pinned as documented
  behavior and taught in the model card.
- **`mstl`** — Multiple Seasonal-Trend decomposition using LOESS
  (Bandara-Hyndman-Bergmeir 2021): STL iterated over several seasonal
  periods (e.g. `periods=[24, 168]` for hourly data with daily and weekly
  cycles), matching `statsmodels.tsa.seasonal.MSTL`'s algorithm and
  defaults — ascending period sort with paired windows (default rule
  7 + 4·k → 11, 15, 19, …), the period ≥ n/2 drop rule (reported in
  `dropped_periods`), `iterate=2` refinement rounds, and full forwarding
  of the STL knobs to every pass. Returns per-period seasonal components
  keyed `seasonal_<period>`, trend/resid/weights, the resolved
  periods/windows, and per-period Wang-Smith-Hyndman
  `seasonal_strength` (withheld as `None` on a constant series).
  Box-Cox `lmbda` is deliberately not implemented (pre-transform
  instead); empty/duplicate periods, `iterate=0`, and all-periods-dropped
  are teaching refusals where statsmodels crashes or degrades silently.
  Pinned **elementwise** against statsmodels 0.14.6 MSTL
  (`fixtures/mstl.json`; components ≤ ~5e-11 observed at a 1e-8 gate),
  with the degenerate single-period case additionally required to
  reproduce tsecon's own `stl` bit-for-bit.
- **`auto_arima`** — Hyndman-Khandakar (2008) automatic ARIMA order
  selection, built as pure composition over shipped pieces: `d` from the
  successive-KPSS `ndiffs` sequence, `D` from the seasonal-strength
  `nsdiffs` rule, then the stepwise AICc search (AIC/BIC selectable;
  `stepwise=False` exhaustive grid for small caps) over
  `(p, q, P, Q, constant)` at fixed differencing orders, with R's default
  caps (`max_p=max_q=5`, `max_P=max_Q=2`, `max_order=5`, 94-model
  budget), near-unit-root admissibility guards (roots within 0.1% of the
  unit circle are recorded but never selected), and every candidate fit
  by the exact-MLE engine behind `arima_fit` — deterministic end to end.
  Returns the fitted winner (same keys as `arima_fit`), the full search
  trace (every candidate with its criterion and status), and the
  `ndiffs`/`nsdiffs` evidence behind `d`/`D`. Graded honestly per the
  roadmap: **MC order recovery** (seeded study in
  `scripts/mc_auto_arima_recovery.py`, rates quoted in the model card)
  plus candidate-level statsmodels pins (`fixtures/auto_arima.json`:
  fixed-parameter loglik/AICc at 1e-8, free fits match-or-beat) and
  exact internal-consistency invariants (refitting the reported orders
  reproduces the reported criterion bit-for-bit; identical traces across
  runs); the selection loop itself deliberately has **no gating
  R/pmdarima parity** — a pmdarima cross-run is reported as a non-gating
  note. No exogenous regressors in this slice (the engine has no ARIMAX
  yet); no Box-Cox lambda argument (use `box_cox_lambda` first).

### Fixed — reported from the field

- **`garch_fit(dist="t")` no longer fails on ordinary short samples.** A
  gradient stage started within a finite-difference step of the persistence
  bound — a near-IGARCH point, routine for `dist="t"` on a couple of hundred
  observations — could not evaluate its starting gradient and raised
  `optimization failure: gradient at x0 contains NaN or infinity`. Measured
  on a seeded GARCH(1,1)-t battery (ω=.05, α=.08, β=.90, ν=6, T=252, 40
  seeds): **7/40 fits raised before, 0/40 after**. The optimizer now carries a
  deterministic derivative-free fallback from the same starting point, so an
  optimizer error from `garch_fit` again means genuinely degenerate input.
- **`har_rv`'s weekly and monthly aggregates now match Corsi (2009).** The
  windows excluded the daily lag — `mean(RV[t-6..t-2])` and
  `mean(RV[t-23..t-2])` — while the module cited Corsi, whose aggregates
  *include* `RV_{t-1}`: `mean(RV_{t-1}..RV_{t-5})` and
  `mean(RV_{t-1}..RV_{t-22})`. The fixture was regenerated against the
  corrected design (statsmodels OLS+HAC, unchanged method), so **`har_rv`
  coefficients move**; the window definition is now pinned by its own
  regression test.
- **`markov_switching_ar`'s transition matrix orientation is documented.**
  The returned matrix is *column*-stochastic — `P[i][j] = P(next = i |
  current = j)`, matching statsmodels — so the forward step is `P @ p`.
  Neither the docstring nor the card said so, leaving users to guess against
  the row-stochastic textbook convention; a test now pins the claim. The
  smoothed/filtered paragraph also gained an explicit warning that
  `smoothed_prob` conditions on the full sample (Kim 1994) and must not be
  used for real-time regime dating.
- **`garch_fit`'s filter timing is stated.** `conditional_volatility[t]` is
  the one-step-ahead volatility *for* period t formed from information
  through t−1 (matching `arch`), and `variance_forecast` is the post-sample
  continuation — documented rather than left to be inferred.

### Changed — a default flipped on measured evidence

- **`ivx_test`'s `joint` default is now `"bonferroni"`** (was `"chi2"`).
  The library's own measurements make the old default indefensible: at
  ρ = 1, endogeneity −0.9, n = 250, the nominal-5% chi-square joint test
  rejects ~0.05 / 0.10 / 0.17 / **0.28** at k = 1/3/5/8, and n does not
  repair it (still ~0.22 at k = 8, n = 256000). The union-intersection
  alternative measures 0.011–0.050 across the same grid — never above
  nominal — with power on par against a sparse alternative. Under the
  roadmap's "the statistically-recommended choice is the default"
  principle, the size-controlled test is now what you get by default;
  `joint="chi2"` remains available and documented, and its golden tests
  now pin that branch explicitly.

### Fixed — audit round 8 (docs/roadmap/23-audit-round-8-findings.md)

- **`theta_forecast`'s statsmodels claim is now qualified**: the docstring,
  `.pyi`, and forecasting card say it matches
  `ThetaModel(deseasonalize=True, use_test=False)` — statsmodels' *default*
  additionally runs a seasonality pre-test and skips deseasonalization when
  it fails, so the two defaults diverge on weakly-seasonal data declared
  with `period > 1` (measured: 29/30 iid draws at `period=12`, worst 2.6%
  relative). Was: an unqualified "Matches statsmodels ThetaModel."
- **The copula invariance claim now says strictly *increasing*, not
  "strictly monotone"**: a strictly decreasing margin transform reverses
  that margin's ranks (`u -> 1 - u` absent ties) and flips the sign of the
  fitted dependence — demonstrated and now property-tested in Rust and
  Python (`pseudo_obs`/`copula_fit` docstrings, `.pyi`, the copulas card,
  and the crate docs corrected).
- **`acm_term_premium` documents its echoed-input keys**
  (`maturities`/`n_factors`/`periods_per_year`, returned but previously
  absent from the docstring and card key list), with a returned-keys
  docstring tripwire test.

### Added — the DCC build-out

- **`dcc_garch` variants and second stage** — `variant="cdcc"` (Aielli 2013
  corrected DCC: the `z*_t = diag(Q_t)^{1/2} z_t` driver that makes
  correlation targeting consistent; `qbar` is then Aielli's exactly-unit-
  diagonal `S`) and `variant="adcc"` (Cappiello-Engle-Sheppard 2006
  asymmetric DCC: the `g·min(z,0)min(z,0)'` term under the CES positivity
  constraint `a + b + δ·g < 1`), plus `dist="t"` (standardized multivariate
  Student-t second stage, jointly estimated `nu`). The default call is
  **bit-identical** to 0.4.0 — verified by `f64::to_bits` on every default
  CCC/DCC fixture output across the refactor, pinned at 1e-7 in
  `test_dcc_buildout.py`, and the ADCC(g=0) ≡ DCC / cDCC(0,0) ≡ CCC nesting
  identities are asserted at 1e-10.
- **`dcc_garch` in-sample correlation path and h-step forecasts** — new
  `correlation` key (`(T, k, k)`: the full conditional correlation path,
  with the timing convention now documented on the function: `R_t` conditions
  on information through `t−1`, `correlation_last` is the last *in-sample*
  matrix, and the one-step-ahead forecast additionally uses `z_T`), and
  `forecast_horizon=h` returning `correlation_forecast`/`covariance_forecast`
  (`(h, k, k)`) and `variance_forecast` by the Engle-Sheppard (2001)
  `Q`-recursion convention — h=1 exact (bitwise equal to the legacy one-step)
  and h ≥ 2 the documented `E[Q]` approximation converging geometrically to
  `corr(qbar)`.
- **`dcc_test`** — the Engle-Sheppard (2001) test of constant conditional
  correlation (CCC vs DCC): symmetric-inverse-root joint standardization,
  pooled AR on the stacked off-diagonal outer products, χ²(lags+1). Measured
  MC: size 3.7% @ nominal 5% (CCC null, T=1000, 300 reps), power 69% @ 5%
  (a=0.05, b=0.90, T=1000, 200 reps). No third-party implementation exists;
  the statistic is pinned to an in-crate brute-force OLS transcription at
  1e-8. (The pip `mgarch` package was attempted as a non-gating DCC cross
  reference and found unusable — see the validation matrix.)

## [0.4.0] - 2026-08-18

### Added — the weak-proxy workstream

- **`proxy_first_stage`** — the Montiel Olea-Pflueger effective first-stage F
  (equal to the robust F in the just-identified single-proxy case, Windmeijer
  2025) under classical/HC1/HAC-Bartlett variance, with the τ-based
  noncentral-χ² critical values (**23.11** for the conventional 10%-bias bar —
  not the folklore 10), the implied worst-case-bias bound `tau_bound`, and
  weak-verdict flags; stamped into every `proxy_svar` result as `first_stage`.
  Pinned against statsmodels (rtol 1e-9) and scipy's `ncx2.ppf` (1e-6);
  reproduces the published `weakivtest` table (37.418/23.109/15.062).
- **Gertler-Karadi (2015) replication** — `proxy_svar` upgraded to a
  published-result golden on the authors' AEJ dataset
  (`fixtures/gertler_karadi.csv`): first-stage F **21.5499 vs the paper's
  21.55** and robust F 17.50 vs ~17.5, the Figure-1 IRF shapes under the
  +20bp normalization, the wild-vs-moving-block band contrast (GK's
  significance pattern reproduced under their own asymptotically invalid
  method, mostly undone by the valid Jentsch-Lunsford bands), and the
  Doko Tchatoka-Haque post-1984 weakening reproduced end to end — with the
  new diagnostic flagging that even GK's baseline effective F fails the MOP
  τ=10% bar while passing folklore F>10.

### Added — estimators

- **`acm_term_premium`** (Adrian-Crump-Moench 2013): the three-step
  regression-based Gaussian affine term-structure estimator — PCA factors,
  factor VAR(1), excess-return regressions with convexity-adjusted λ₀/λ₁,
  and affine recursions decomposing fitted yields into risk-neutral yields
  and the term premium. Golden-gated at 1e-8 against an independent NumPy
  pipeline (measured ≤1e-11) on a simulated affine DGP (known-truth premium
  recovery corr 0.98) and the vendored 1961–2014 GSW panel; validated
  against the NY Fed's published ACMTP10 (corr 0.985, RMSE 0.31pp; the
  documented estimation-sample sensitivity demonstrated, not hidden).
- **`copula_fit` / `copula_select` / `pseudo_obs`** — static bivariate
  copulas (new crate `tsecon-copula`): Gaussian/Student-t/Clayton/Gumbel/
  Frank by full MLE (observed-information SEs) or Kendall-tau inversion
  (t's ν profiled), AIC/BIC selection with a teaching verdict, closed-form
  tau maps (Frank via exact Debye D1) and tail-dependence coefficients.
  Golden-pinned to statsmodels 0.14.6 densities/CDFs at 1e-10, a
  scipy-polished MLE of the statsmodels log-density (statsmodels exposes no
  copula MLE), kendalltau at 1e-15, and Owen's-T/quad for the CDFs
  statsmodels lacks. Validation-first found a **fourth reference defect**:
  statsmodels' `StudentTCopula.dependence_tail` operator-precedence bug
  (0.1438 where the true Demarta-McNeil value is 0.2532) — recorded, the
  correct closed form pinned by numeric copula limits. Bivariate this
  slice; d>2, rotations, and dynamic copulas deferred and stated.
- **`lp_did`** — LP-DiD (Dube-Girardi-Jordà-Taylor): clean-control
  event-study difference-in-differences on the panel core — not-yet/never-
  treated/stabilized controls, pre-trend horizons, equally-weighted-ATT
  reweighting, pooled ATTs, non-absorbing treatments, entity-clustered SEs
  in the authors' fixest convention. **Reference-run golden**: pinned at
  1e-10 against an actual R/fixest execution of the authors' example code
  (`fixtures/lpdid.json`; independent NumPy cross-check at 5.3e-15), with
  the clean-control condition asserted in CI — a naive all-controls variant
  loses 56.5% of a heterogeneous-cohort effect where LP-DiD lands within
  0.1%. The first Python implementation.
- **`scale_ar`** — the GLP-exact residual-scale convention on
  `bvar_fit`/`bvar_irf_draws`/`bvar_hierarchical` (default 4, unchanged and
  verified bit-identical to 0.3.0 by an out-of-band wheel-hash comparison):
  `scale_ar=1` matches Giannone-Lenza-Primiceri's own `setpriors.m`. With
  it, the GLP *design* replication becomes a **point replication**: on
  GLP's own Stock-Watson panel (now committed from the public FRBNY mirror
  with its redistribution notice kept) the selected tightness lands on the
  published Figure-1 modes — 0.420 vs 0.449±0.03 (small VAR), 0.1716 vs
  0.172±0.01 (medium) — where the AR(4) default selects 0.260/0.142.

### Fixed — audit round 7 (docs/roadmap/22-audit-round-7-findings.md)

- **`garch_fit` no longer returns silent all-NaN standard errors at a
  parameter boundary** (open since round 1; 24 of 50 boundary-battery fits).
  The SE path now uses a reduced Hessian over the interior directions with
  per-parameter `se_valid`/`boundary` flags, a `boundary_note`, and an
  exposed `converged` — 24/50 silent NaN rows → 0, all flagged with finite
  interior SEs; the arch-pinned fixture cases are bit-identical pre/post.
- **`garch_fit` and `dcs_local_level` estimation is now scale-adaptive**
  (standardize-and-map-back, the arch `rescale` trick): cross-scale
  disagreements 0/320 on the well-identified battery (was 93/320 on the
  boundary-attracted one, now 75/320 — every one flag-covered,
  loglik-equivalent ridge landings); power-of-two rescalings commute
  **bit-exactly**, pinned as a same-run invariant. The finder half caught
  the week-old DCS-Laplace path converging to unit-dependent points
  (11/20 seeded series, κ moving up to 57%, all certified converged) —
  fixed by the same route, 11/20 → 4/20 irreducible kink-surface rounding.
- **Nelder-Mead's mixed-scale initial simplex — the brief's oldest
  theoretical item, realized and fixed**: a near-zero coordinate's simplex
  edge could fall below `x_tol`, pre-converging before iteration 1; edges
  are now floored at scipy's `zdelt` (bit-identical vertices for
  |x0| ≥ 0.005).
- **Negative integer arguments now raise a teaching `ValueError`
  library-wide** (naming the function and parameter, chaining the original)
  instead of PyO3's raw `OverflowError: can't convert negative int to
  unsigned` — fixed once at the `_coerce` choke-point.
- Cosmetic: `forecasting.md` still called `gpd_fit` unshipped; a stale
  printed digit in the volatility card.

### Fixed — caught by CI (Windows) after the 0.4.0 freeze

- **The Student-t log-density constant is now cancellation-safe at large
  `nu`** (new `tsecon_stats::special::ln_gamma_half_ratio`, asymptotic
  branch above `x = 1e3`; used by `StudentT::ln_pdf`, the Hansen skew-t,
  and both `tsecon-gas` models). The literal `lnΓ((ν+1)/2) − lnΓ(ν/2)`
  difference turns into rounding noise as `nu` rides toward the Gaussian
  boundary — measured: a clean-data `dcs_local_level(density="t")` fit
  reported `loglik = +54230` on a series whose Gaussian log-likelihood is
  `−744`, and the optimizer climbed that noise to `nu ≈ 1e16`. Post-fix
  the t fit's loglik matches the Gaussian fit's to `1e-12` on the clean
  fixtures (the mathematical nesting bound), pinned by new Rust and
  Python regression tests. Interior optima (Nile `nu = 20.3`,
  contaminated fixtures `nu ≈ 2`) are bit-identical pre/post: the literal
  difference is kept below the seam.
- **`converged` is now deterministic on the `nu → ∞` Gaussian ridge**
  (`dcs_local_level` and `gas_volatility`, Student-t density). Whether
  the simplex happens to collapse on that flat ridge is a libm rounding
  accident — windows-latest CI certified `converged=True` on the exact
  fixture where Linux reported `False`, failing the documented
  "honest flag" contract. Past `tsecon_gas::kernel::NU_GAUSSIAN_RIDGE`
  (`nu > 1e3`, far above any genuine interior optimum observed and far
  below any tolerance stop on the stable ridge) the flag is forced
  `False` on every platform; the estimates themselves are untouched.

## [0.3.0] - 2026-08-18

### Added — the replication gallery, opened wide

Five published-paper replications on public data committed to the repository,
each upgrading a validation grade that previously rested on a transcription or
an internal oracle. Every page follows the Ramey-Zubairy pattern: a vendored
CSV with full attribution, an executable doc, and a CI test pinning the
published numbers at stated tolerances.

- **Hamilton (1989) — `markov_switching_ar` upgraded to a dual golden.** The
  founding Markov-switching paper, run offline on Hamilton's own GNP-growth
  series (`fixtures/hamilton_gnp.csv`, vendored from statsmodels' test suite):
  regime means +1.165/−0.344 vs the published +1.16/−0.36, persistences
  0.902/0.763 vs 0.9049/0.7550, ~10/~4-quarter expected durations — while a
  statsmodels cross-fit on identical data (itself pinned to its E-views
  benchmark) agrees to ≤0.016 on every parameter and produces bit-identical
  NBER recession calls (120/131 quarters). The CI guard also deliberately pins
  the binding's non-exposure of the common AR coefficients so the comparison
  extends the day that key appears.
- **Uhlig (2005) — `sign_restricted_svar` upgraded from property-only to a
  published-result replication** on the paper's own monthly dataset
  (`fixtures/uhlig2005.csv`, via VARsignR): VAR(12), his K=5 restriction set —
  **no price puzzle** (deflator 84% quantile negative through month 60) and
  the **ambiguous output response** (68% band straddling zero at every
  horizon 6–60, within the paper's ~±0.2% range) reproduce with a 5.9%
  acceptance rate in ~3 s. Sampler-lineage differences (pure-sign rejection
  matched; Minnesota-NIW vs flat posterior) documented, not hidden.
- **Bai & Perron (2003) — `bai_perron` validated on the paper's own
  application** (`fixtures/realint_bai_perron.csv`, the US ex-post real
  interest rate 1961Q1–1986Q3): break dates **exact at every reported
  partition size** (1972Q3/1980Q3; +1966Q4 at m=3), segment means at
  published rounding, the published 5% sequential critical values verbatim,
  the SSR path matching R strucchange to every printed digit and the
  classical supF sequence matching Perron's own mbreaks to 3 d.p. (both run
  during development for corroboration). Honest gaps stated: the paper's
  HAC-robust supF (which selects 3 breaks where classical F and their own
  BIC select 2) and heterogeneity-robust CIs are out of scope.
- **Hansen (1999) — `setar` anchored to a published fit of real data**
  (`fixtures/sunspots_tong.csv`, the Wolf sunspots 1700–1988 under the
  Ghaddar-Tong transform): common-order p=11 SETAR — delay exact (d=2),
  threshold 7.4234 printing as the published 7.4 (identified up to one order
  statistic), and the seeded bootstrap linearity test rejecting at 0.02–0.03
  vs the paper's ~0.03. The regime-specific-order Tong-Lim fits the common-p
  design cannot express are named, not fudged.
- **GLP (2015) — `bvar_hierarchical` grounded in the published application
  *design*** (`fixtures/glp_smallvar.csv` — macrodata stand-ins, **not**
  GLP's Stock-Watson panel; stated in bold everywhere): their
  transformations, sample span, five lags, and Gamma hyperprior (verified
  against the authors' own `setpriors.m`, publicly mirrored) reproduce the
  paper's behavioural claims — tightness of a few tenths, looser than the
  0.2 folklore for the small VAR, tightening as the cross-section grows,
  dominance over fixed references. A development-time run on GLP's own data
  attributes the remaining level gap entirely to the documented AR(4)-vs-AR(1)
  residual-scale convention: switching it reproduces their published
  Figure-1 modes (0.449/0.172).

### Added — risk backtesting

- **`var_backtest`** — Kupiec (1995) unconditional coverage, Christoffersen
  (1998) independence and conditional coverage (with 0·ln 0 continuity for
  empty Markov cells), and the Engle-Manganelli (2004) dynamic quantile test,
  with a teaching verdict. One documented sign convention (return scale;
  violation = return < VaR); pre-computed hit sequences accepted. The DQ
  degrees of freedom are the **design rank**: a constant VaR path (collinear
  with the intercept) is dropped with honest df — statsmodels' pinv would
  silently miscount it — and unidentifiable designs raise. Golden-pinned to
  first-principles closed forms and a statsmodels-OLS DQ construction
  (`fixtures/var_backtest.json`), including a hand-derived n=250/5 case
  (LR_uc = 6.0715) and Jorion's J.P. Morgan-1998 example (LR_uc = 3.91);
  seeded size/power suites assert ≈-nominal size and the LR_ind/DQ-vs-Kupiec
  separation on clustered violations.

### Added — robust filtering (the lab's first graduation)

- **`dcs_local_level(y, density="t"|"laplace"|"gaussian")`** — the
  score-driven robust local level (Harvey 2013; Harvey-Luati 2014),
  graduated from the lab's strongest result: a bounded redescending t-score
  (−23%/−31% level RMSE vs the Gaussian control at 5/10% additive
  contamination, zero clean-data tax, the gain-collapse mechanism asserted),
  a Laplace sign filter, and a Gaussian case that is exactly the
  steady-state Kalman local level — golden-pinned to statsmodels
  `UnobservedComponents('llevel')` through the derived mapping
  `kappa = p/(1+p)`, `p = (q+sqrt(q²+4q))/2`, `scale² = σ²_ε/(1−kappa)`
  (loglik 1e-8, path 1e-6, fitted params 1e-4 vs a scipy same-criterion MLE)
  in `fixtures/tsecon-dcs.json`; t/Laplace are MC-recovery graded (no
  runnable reference exists — stated). Returns observed-information SEs and
  an honest `converged` (t on clean Gaussian data reports non-convergence at
  the ν → ∞ boundary rather than certifying it).

### Added — split-panel jackknife for panel local projections

- **`panel_lp(bias_correction="spj")`** — the Mei-Sheng-Shi (2026, J. Int.
  Economics) split-panel jackknife: median-split halves with full-panel
  leads/lags, `2F−(A+B)/2` corrected points, and — unlike the existing
  Dhaene-Jochmans `jackknife` flag, which the round-2 audit measured costing
  8pp of coverage by keeping the plug-in SE — **standard errors recomputed
  for the corrected estimator** (adjusted-score cluster/Driscoll-Kraay
  sandwiches per the authors' pLP reference implementation, transcribed
  verbatim; `nonrobust` refused). Transcription golden at 1e-10
  (`fixtures/panel_spj.json`) + seeded MC: at T=20, h=2 the FE Nickell bias
  −0.137 falls to +0.009 and coverage improves 0.74 → 0.82 (neither reaches
  nominal at T=20 — documented, with the residual attributed to
  Driscoll-Kraay's own short-T approximation). `jackknife=True` keeps its
  exact semantics (`bias_correction="dj"` alias); combining both raises;
  the result stamps `se_type`/`cumulative`/`jackknife`/`bias_correction`.

### Added — the interval-coverage audit closes the unmeasured-seven list

- The registry grows **40 → 50 outputs (21 → 28 functions)**: `quantile_lp`
  (near nominal on the canonical identified-iid-shock design — the card's
  transferred overlap warning does not bind there; the persistent-regressor
  hazard measured with and without the whitening lag controls, 0.909 vs
  0.758), `panel_lp` Driscoll-Kraay over (N, T) (T drives it, N does not;
  the naive cluster covariance on the same draws covers 0.20 — the DK
  default is doing real work), the SPJ correction re-measured at 8× the
  card's replications (bias removal corroborated exactly; the short-T
  coverage gain is +2.5pp, smaller than the card's 300-rep point numbers
  suggested — card softened), the official post-fix `lp(cumulative="both")`
  numbers (0.507 → **0.920** at T=400, h=12), FAVAR two-step bands priced
  against a true-factor oracle (**0.673** at N=20, T=800 — more T makes the
  generated-regressor cost worse, matching the guide's warning), `umidas`
  HAC intervals (slopes hold; the intercept 0.829 under AR(1) errors — the
  disclosed kernel regime), and verified ships-no-interval rows for
  `weighted_midas`/`dfm_nowcast`/`nelson_siegel` (key-set tripwire, so a
  future interval cannot appear unmeasured). `run_all.py --markdown` now
  emits the page's tables from the harvested results — nothing on the page
  is typed by hand, and `check_page.py` enforces it.

### Added — measured repairs for the two open inference problems

- **`proxy_ar_sets(..., rf_method="second_order", rf_draws=, rf_seed=)`** —
  second-order reduced-form propagation (`psi_reduced_form_cov_mc`: seeded
  antithetic coefficient draws through the exact MA recursion, equal to the
  delta method to first order plus the horizon-growing convexity the audit's
  one-sided misses traced to). Measured on the audit's own harnesses (500
  reps, estimand validated at T=200k): h=12 coverage **0.889 → 0.964** on the
  card DGP and **0.830 → 0.932** on the harder VAR(1), at ~1.15×/~1.45×
  median width (h=8/h=12), with weak-instrument boundedness bit-identical.
  The default stays `"delta"` (a default flip needs its own audit round);
  the card carries the six-arm comparison, including the structurally doomed
  bootstrap-critical-values direction (it *raises* the unbounded share —
  the bootstrap truth is the under-persistent fit itself).
- **`ivx_test(..., joint="bonferroni")`** — a joint verdict built from the
  scalar IVX tests (reject at level/k), leaning on the scalar test's measured
  deep-tail calibration. Measured over a 64-cell k×ρ×δ×n grid (2000
  reps/cell): size **0.011–0.059 everywhere**, where the chi-square default
  reaches 0.28–0.34 at k=8 — with power ~equal on sparse alternatives and
  ~20% lower on diffuse ones (stated on the card). The demeaned-variance and
  FM-normaliser directions were verified and discarded (worse and inert,
  respectively); the wild bootstrap fixes k=8 but breaks k=1 — all recorded
  in `docs/roadmap/21-long-horizon-and-joint-inference.md` with the seeded
  harnesses committed under `docs/examples/coverage/experiments/`. The
  default stays `"chi2"`; the card's advice now routes many-predictor joint
  tests to `"bonferroni"` instead of the old `alpha=0.50` workaround.

### Added — the unit-root battery completed (DF-GLS, Zivot-Andrews)

- **`dfgls`** — the DF-GLS unit-root test (Elliott-Rothenberg-Stock 1996):
  GLS detrending at the ERS local alternative (c̄ = −7 constant / −13.5 trend),
  AIC/BIC/t-stat lag selection on the GLS-detrended series, and the trendless
  ADF regression — statistic, selected lag, and nobs match `arch.unitroot.DFGLS`
  to < 1e-12 on `fixtures/dfgls.json` (Nile, seeded walks, trend-stationary,
  noise, fixed-lag/max-lags paths). P-values and critical values transcribe
  arch's DF-GLS response surfaces bit-for-bit, with the constants re-exported
  in the fixture so upstream drift is visible (attribution recorded in
  `THIRD-PARTY-LICENSES.md`, which now also documents the pre-existing
  MacKinnon-surface transcriptions). The GLS-detrending engine is shared
  internal machinery the Ng-Perron M-tests will reuse.
- **`zivot_andrews(y, regression=, trim=, max_lags=, autolag=, lags=)`** — the
  Zivot-Andrews (1992) unit-root test with one endogenous break (intercept /
  trend / both): minimum-t over trimmed candidate break dates, statsmodels'
  Baum single up-front autolag convention matched exactly (break-dummy timing,
  `int(n*trim)` trimming, the `"t"`-model ramp quirk — all documented in the
  module), `break_index` reported as the last pre-break observation.
  P-values/critical values interpolate the statsmodels-simulated null table
  (transcribed, BSD-3). Golden-pinned in `fixtures/zivot_andrews.json`:
  24 cases at 1e-10 relative on the statistic with break/lag exact; arch 8.0.0
  agrees on every expressible case (same Baum lineage — corroboration, not an
  independent derivation). The card flags the break-only-under-the-alternative
  criticism and points to Lee-Strazicich.

### Added — STL and the seasonal workflow

- **`stl(y, period, ...)`** — Cleveland et al. (1990) seasonal-trend
  decomposition using LOESS, a statement-for-statement port of the netlib
  `stl.f` semantics statsmodels preserves: cycle-subseries seasonal LOESS,
  3×MA + LOESS low pass, bisquare outer robustness loop, and the jump speedups
  replicated exactly. Parameters, defaults (trend/low-pass window rules; 2/15
  vs 5/0 inner/outer under `robust`) and the resolved `config` mirror
  `statsmodels.tsa.seasonal.STL`; pinned elementwise at 1e-8 (observed ~1e-12)
  across 20 cases in `fixtures/stl.json`. Requires `n >= 2*period` — R's
  `stl()` bound, where statsmodels silently misbehaves.
- **`seasonal_strength(y, period)`** — the Wang-Smith-Hyndman trend/seasonal
  strength measures from the STL fit, and **`nsdiffs(y, period)`** — the
  Hyndman-Khandakar seasonal-differencing advisor (D = 1 iff seasonal strength
  ≥ 0.64, the `forecast::nsdiffs(test="seas")` rule), in the `ndiffs` house
  style: per-order evidence, stop reason, teaching interpretation.

### Added — threshold autoregression

- **`setar(y, p, delay=1, trim=0.15, delays=None, ic="aic", constant=True)`** —
  the two-regime self-exciting threshold AR (Tong-Lim 1980) by concentrated
  least squares (Hansen 1997): trimmed order-statistic threshold grid with a
  `max(k+1, ceil(trim·n))` per-regime minimum, optional joint delay search on
  a common sample, per-regime coefficients with classical SEs, pooled and
  per-regime variances, AIC/BIC, and the full SSR profile. Golden-pinned at
  1e-10 against an independent NumPy transcription of the published algorithm
  (`fixtures/setar.json` — graded honestly: no third-party SETAR reference
  runs in the test environment); MC-validated threshold recovery (median
  absolute error 0.008 at T=400 over 200 seeded replications, reported on the
  card).
- **`setar_test(y, p, delay=1, trim=0.15, n_boot=499, seed=0)`** — the Hansen
  (1996) sup-F linearity test with the fixed-regressor wild bootstrap; the
  threshold is unidentified under the null (the Davies problem), so no
  chi-squared p-value exists or is reported. Rayon-parallel, one seeded Philox
  substream per replication — bit-identical at any thread count. Statistic
  golden-pinned; null rejection rate 0.08 at nominal 5% over 200 seeded series.

### Added — EVT tails (the first E11 slice)

- **`gpd_fit`** / **`gev_fit`** — extreme value theory, in the new
  `tsecon-evt` crate. Peaks-over-threshold GPD MLE over a default 0.90-quantile
  threshold with observed-information SEs and McNeil-Frey (2000) VaR/ES at the
  empirical exceedance rate; GEV MLE on block maxima (pre-computed, or series +
  `block_size`) with return levels. A shared `ln(1+ξx)/ξ` kernel switches to
  the documented Gumbel/exponential-limit branch below |ξ| = 1e-8 (continuity
  property-tested); the ξ ≤ −0.5 irregularity is reported but not certified
  (`se_valid`), and ξ ≤ −1 non-existence (uniform tails) is documented and
  tested. Golden-pinned to polished `scipy.stats.genpareto`/`genextreme` fits
  in `fixtures/tsecon-evt.json`: params at 1e-6, log-likelihood at the optimum
  at 1e-10, SEs at 1e-4, VaR/ES/return levels at 1e-5, on t(3), exponential
  (ξ = 0 boundary), negative-ξ, and real absolute-log-return data.

### Added — repository (not part of the wheel)

- **`lab/`** — a frontier-methods research bench outside the released surface:
  a from-scratch Taylor-Letham decomposable forecaster, asymmetric-Laplace
  score-driven quantiles, DCS robust local levels, LAD-ARMA, and a seeded
  five-experiment study against the shipped baselines with the losses reported
  as prominently as the wins (`lab/REPORT.md`). Graduation candidates named:
  the DCS-t robust local level and a VaR backtest battery.
- **`docs/roadmap/19-research-contributions.md`** — a ranked
  research-contribution scan (ten opportunities, a next-quarter shortlist, a
  venue map), sequenced against the JOSS six-month public-history gate.

### Added — seasonal ARIMA

- **`arima_fit(..., seasonal=(P, D, Q, s))`** — the multiplicative
  SARIMA(p,d,q)(P,D,Q)_s, closing the gap the docs have been honest about
  since 0.1.0. The seasonal and regular lag polynomials are multiplied into a
  single dense ARMA and run through the existing exact-MLE state-space engine;
  seasonal differencing follows the statsmodels order (seasonal first, then
  regular; `simple_differencing=True` semantics, `d + D*s` observations lost);
  forecasts are re-cumulated to levels through the augmented state — one
  cumulator per regular difference, one `s`-long delay line per seasonal
  difference — so the reported forecast variance is the exact cumulative one,
  seasonal stages included (the pure seasonal random walk reproduces
  `se_h = sigma * sqrt(ceil(h/s))` bit-for-bit). Seasonal parameters are named
  statsmodels-style (`ar.S.L12`, `ma.S.L12`), stationarity/invertibility is
  enforced per factor polynomial through the same Monahan transform, and
  Hannan-Rissanen starting values gain the seasonal lags. Golden-pinned to
  statsmodels `SARIMAX` in `fixtures/sarima.json`: the airline model
  `(0,1,1)(0,1,1)_12` on the real log Series G (fixed-parameter log-likelihood
  at 1e-8 relative, fit at the textbook `theta ~ -0.40`, `Theta ~ -0.56`,
  `cov_type='approx'` standard errors at 1e-4, 24-step levels forecasts against
  the statsmodels levels state-space form at 1e-6), a quarterly
  SAR(1)x(1)_4-with-constant, and the mixed `(1,1,1)(1,1,1)_4`. The Rust
  `ArimaSpec` gains `seasonal(P, D, Q, s)` and the results object
  `seasonal_ar()` / `seasonal_ma()`; CSS (`fit_css`) conditions on the expanded
  `p + s*P` presample.

### Fixed — audit findings (rounds 2–5)

- **`panel_fe` / `panel_lp` now refuse a design the fixed effects have
  absorbed** instead of returning a publishable t-statistic for it. The old
  guard was a Cholesky positive-definiteness test that fired only when the
  within-demeaned residue was bit-exactly zero: entity constants stored as
  ordinary doubles (log land area, a share in `[0, 1]`) slipped through, and
  the default cluster covariance turned the `O(1e-16)` residue into
  t-statistics that reached nominal 5% significance in 19.2% of audit draws —
  a statistic that moved when a constant was added to the data. The guard is
  now two scale-invariant checks (per-column absorption of the demeaned norm
  relative to the raw norm, plus the numpy/linearmodels singular-value rank
  criterion), matching the linearmodels `AbsorbingEffectError` refusal the
  docstring promises — and, unlike its predecessor, it is monotone: a merely
  ill-conditioned near-duplicate still fits while an exact duplicate raises.
  `panel_lp` additionally rejects an infeasible `max_horizon` up front as a
  sample-size error, rather than tripping over whatever symptom the shrunken
  per-horizon window produced first.
- **`engle_granger` raises instead of panicking when the sample has no more
  rows than step-1 design columns** — the `(0, k)` / `(1, k)` shapes escaped
  `except Exception` as `PanicException` through the Python boundary.
- **`proxy_svar_bands`'s proxy alignment can no longer panic** when `lags`
  exceeds the observation count (the same `PanicException` class).
- **`proxy_ar_sets(hac_lags=...)` with the default `variance="hc0"` now
  raises** instead of silently ignoring the argument — output used to be
  bit-identical with and without it. `hac_lags` parameterizes only the
  `variance="hac"` route, and the structural-identification model card now
  says so instead of implying `hac_lags` itself switches the estimator.
- **The `bvar_fit` model card had its two shrinkage dials swapped**: it called
  `lambda0` "overall tightness" and `lambda1` the "own-lag scale", while in
  the implementation (deliberately, and consistently with the conjugate
  Kronecker form) `lambda0` scales only the intercept prior and `lambda1` is
  the overall tightness on every lag coefficient, own and cross alike. A
  card-following user lowering `lambda0` for shrinkage got a pinned intercept
  and untouched dynamics. The card now matches the code, and states that the
  conjugate form cannot express the classic cross-variable `lambda2`.
- **The ARIMA model card mis-stated `arima_fit`'s defaults** (`p`, `d`, `q`
  "all default 0", `constant = False`): the shipped defaults are `p = 1` and
  `constant = True`, so with `d >= 1` the default fits a drift. The card now
  matches the code and says to turn the constant off deliberately.
- **`VARResults.irf_bands` and `var_irf_bands` now share the same default
  `band_seed` (20260807)**: the facade defaulted to 0, so the two documented
  routes to the same sup-t band returned different critical values for
  identical inputs. A regression test pins the two routes bit-identical at
  their defaults. Also swept the sup-t release's own doc surface:
  `testing.md` no longer claims "no function reports a simultaneous band"
  (the feature it was released alongside), and its stale tallies (`49`
  files / `13` unlisted, the RZ replication's test count, the
  "16 of the 40" validation split) are corrected or replaced with
  references to surfaces that cannot go stale.
### Fixed — the confirmed-open audit backlog (rounds 1–4)

- **`lp(se="hac", band=…)` now returns the `cov_se_max_rel_diff` the model
  card always promised** (the largest relative gap between the band's
  cross-horizon covariance diagonal and the per-horizon SEs — measured up to
  9.7% on a routine design, so not a promise about a number that is always
  ~0). `smooth_lp(band="sup-t")` returns it too; closed-form band routes
  report `None`.
- **`growth_at_risk` returns `bse_powell`** — computed, golden-pinned, and
  walked through the card's "How to read the output" since the feature
  shipped, but dropped at the binding. At `horizon=4` (where `hac_lags=3`)
  it differs from `bse` elementwise and was unrecoverable.
- **`markov_switching_ar` returns the full `(n, k)` smoothed and filtered
  probability matrices** the docs promised, not just the last regime's
  column (unrecoverable at `k >= 3`). `smoothed_prob_last_regime` is kept,
  bit-identical to the last column.
- **`gmm_nonlinear` now blames the moment function, not `initial`, when the
  callback's return has the wrong shape** — the old message told the user to
  reshape `initial`, and following that advice made things worse. The
  callback's return is validated before the Rust boundary: a bad return names
  `moments_fn`, states the `(n_obs, n_moments)` 2-D contract, and shows the
  `return g.reshape(-1, 1)` remedy (which now, verified, converges).
- **The interval-coverage page is generated-checked against the runner.** The
  published tables had silently dropped the `ols se_type="hc3"` row (the one
  estimator 0.2.0 added because of the previous audit — restored with its
  honest 0.863 UNDER verdict) and carried a second stale row (`iv_gmm` HAC
  stress at the pre-0.2.0 0.632 where the shipped default measures 0.842).
  Tables are regenerated from a full fresh run; a new
  `docs/examples/coverage/check_page.py` + binding-suite test now diff every
  page row against the runner's probe registry, so a dropped row fails CI
  instead of a promise.
- **The functional-shock family now carries the generated-regressor warning
  the library already prints for FAVAR and dynamic Nelson-Siegel**: `flp`'s
  per-element `se` conditions on `functional_pca` scores as if they were data
  (measured se/sd ≈ 0.66, and one-fifth of the truth on one column of the
  card's own worked example); externally supplied scores are unaffected and
  `flp_scenario`'s `w'beta` contrasts are algebraically immune — the card,
  guide, and docstring now say exactly that, and the coverage page's
  "not measured" list names it.
- **`ivx_test`'s joint-Wald size caveat is documented where the advice was.**
  Measured: size 0.056/0.105/0.164/0.269 at k=1/3/5/8 (n=250, ρ=1, δ=−0.9),
  non-convergent in n (0.22 at n=256000). The card's "keep the defaults" is
  scoped to the single-predictor test, the horse-race advice now names
  `alpha=0.50` beyond a few predictors, and `which-model-when.md`'s
  self-contradiction is resolved. Behaviour is unchanged (bit-identical
  probe pre/post) — this round documents; a size-restoring joint test is
  future work.
- **`panel_lp(jackknife=True)`'s cookbook advice matched the regime where it
  costs most.** The Dhaene-Jochmans correction fixes the bias but inflates the
  estimator's variance (+36–53% measured) while the reported `se` comes from
  the uncorrected fit, costing 6–8pp of coverage at short T — precisely where
  the cookbook recommended it. The cookbook, card, guide, and docstring now
  recommend it at moderate-to-long T and say what the `se` ignores at short T.
- **`iv_gmm`'s docstring leads with its `(x, z, y)` positional order** — three
  same-shaped float arrays, so a swap coerces cleanly and returns
  plausible-looking garbage; keywords recommended.
- **Two stale runtime docstrings fixed, with a tripwire.** `long_memory_d.__doc__`
  called `se` "asymptotic" — the exact label of the quantity round 1 proved
  ~25% too narrow; `predictive_regression.__doc__` named a `rho` key that does
  not exist. Both now name every returned key with the cards' semantics, and a
  new `test_docstring_keys.py` diffs `sorted(fn(...).keys())` against the
  docstring for these functions so this drift class fails a test.
- **`results.plot_estimates` (predictive regressions) renders the "naive
  normal intervals" caveat on the figure** that `summary()` already printed,
  so the forest plot can no longer circulate without the warning.
- **`docs/quickstart.md` no longer ships literal harness markup**, and the
  stale test-count claims in `README.md`/`testing.md` were re-measured and
  corrected (README now uses resilient phrasing).

### Fixed — audit round 6 (run against this release's own merged tree)

- **`seasonal_strength` refuses a constant series** instead of returning a
  float-noise variance ratio that measured ≈ 0.61–0.67 on flat lines —
  coincidentally straddling the 0.64 `nsdiffs` threshold, so a zero-variance
  series read as "seasonality dominates". The refusal matches the
  constant-series behaviour of every sibling diagnostic; `nsdiffs` and
  `check_series` were already guarded.
- **`bvar_ssvs` no longer blames missing values for its own internal
  overflow.** On all-finite data of extreme magnitude (observed from
  max|y| ≈ 6e11 on explosive series) the Gibbs sampler's overflow escaped
  through the shared linear-algebra guard, whose message says "drop or impute"
  values that do not exist. The error now names the real cause and the real
  remedy (rescale/standardize; `bvar_fit`'s closed form may tolerate
  magnitudes the sampler cannot).
- **`har_rv`'s docstring halved its own breaking change** — it said the
  correction moves `bse` by +0.17% at the fixture where the true factor
  `sqrt(577/573)` is +0.35% (the CHANGELOG entry below was already correct).
- **`zivot_andrews`'s documented `trim` range is now `(0, 1/3]`** — `trim=0`
  was structurally unreachable (the candidate window must hold `lags + 1`
  observations), so the documented lower endpoint could never run.
- **`proxy_ar_sets`' `kind` enumeration is aligned across surfaces** (the
  docstring and stub omitted `"ray_below"`/`"ray_above"`), and its
  **long-horizon coverage is now disclosed**: the propagated sets' measured
  coverage keeps declining past the card's h≤8 table — 0.876–0.894 at the
  default `horizon=12` on the card's own DGP, 0.80–0.85 on a routine VAR(1)
  at T=250, one-sided (the truth sits above the set), fading in T. The card,
  docstring, and failure modes now carry the numbers, mirroring the
  disclosure `proxy_svar_bands` already made.
- **The seasonal-strength saturation hazard is documented**: below ~4 full
  cycles the STL cycle-subseries interpolates noise into the seasonal and
  `nsdiffs` flags D=1 on 100% of white-noise series at n ≤ 28 (period 12),
  38% at four cycles — identical in R's `forecast::nsdiffs`, so a disclosure,
  not a divergence.
- Full round record — including the Bayesian-calibration sweep that found the
  conjugate `bvar_fit` core machine-exact against an independent oracle and
  the checker pass that verified no test was weakened across the release's
  ten merged branches — in `docs/roadmap/20-audit-round-6-findings.md`.

### Changed — BREAKING

- **`bvar_hierarchical` now defaults `hyperprior="glp"`.** Audit round 6 drew
  data from the model's own prior and measured the old pure-ML-II default
  collapsing `lambda1_opt` to the search-box floor on 15–24% of datasets —
  and 90% credible IRF bands refit at a collapsed selection covered **5.7%**.
  The marginal-likelihood profile genuinely peaks at λ→0 there (classic
  empirical-Bayes variance-component collapse), so the card's old "check the
  profile" advice would reassure exactly when it should alarm. The GLP Gamma
  hyperprior (mode 0.2, sd 0.4) — the guard GLP (2015) themselves recommend —
  eliminated the floor collapse entirely in the same experiment (verified
  post-fix on the finder's own seed stream: 0.000 vs 0.220 below 1e-3).
  `hyperprior="none"` remains the pure ML-II escape hatch; selected lambdas
  and posteriors move wherever the two objectives disagree. The card now also
  states the measured plug-in calibration of the GLP route itself (90% bands
  cover 0.82–0.85; selection uncertainty is not propagated) and the mild
  long-horizon conservatism of the AR(4) scale rule.
- **`lp(cumulative="both")` and `lp_state(cumulative="both")` no longer pair
  the cumulative-shock regressor with lag-augmented standard errors.** The
  regressor is `Σ_{j=0..h} shock_{t+j}`, so nearby base times share *future*
  shocks that past-lag augmentation cannot project out; the audit measured
  nominal-95% coverage of **0.472–0.550 at h=12, flat in T**, with the
  shortfall matching the omitted overlapping-score autocovariance in closed
  form — and every `band=` route reused that `se`, making a sup-t band
  narrower than an honest pointwise interval. The default `se` for this mode
  is now **HAC** with `maxlags >= h` (measured coverage 0.882 at T=400 rising
  to 0.920 at T=1600), the result stamps `se_method`, and an explicit
  `se="lag_augmented"` with `cumulative="both"` **raises** — in Rust and in
  Python — with the closed-form reason and the escape hatch named. Defaults
  everywhere else are unchanged.
- **`smooth_lp`'s default CV λ grid is now scale-relative** — the old fixed
  `1e-2…1e6` ladder was compared against `X'X`, which carries data units
  squared, so rescaling the shock ×100 pinned `lambda_used` at the grid
  maximum and changed the unit-normalized IRF by up to 7.6×. The default grid
  is the same 17-point half-decade ladder anchored to the penalized spline
  block's mean diagonal (`tr(S'S)/k`) — which transforms exactly as the CV
  optimum does — making λ selection invariant across eight decades of shock
  or outcome scale (verified: λ/c² constant to 1e-9, unit IRF drift ≤ 2e-11).
  Explicitly supplied grids remain absolute and are documented as such.
- **`bvar_ssvs`'s scale-carrying hyperpriors are now semi-automatic.**
  `gamma_b` was an absolute Gamma rate on an error *precision* (units 1/y²)
  and `kappa0`/`kappa1` absolute spike/slab sds on covariance off-diagonals
  (units 1/y) — so changing the units of `y` (percent → decimal) moved
  posterior inclusion probabilities by up to 0.543 and flipped 8 selection
  decisions on the audit's probe, while a Rust doc claimed scale-invariance.
  The defaults now resolve per equation against the unrestricted-OLS residual
  variance (`rate = 0.01·s2_j`; sds `0.1/√s2_i`, `10/√s2_i`), exactly
  reproducing the old semantics at unit-variance data and making the posterior
  equivariant across eight decades (verified to MC-noise zero: max
  |Δinclusion| 0.0000, 0 flips). Explicit floats remain the absolute escape
  hatch and reproduce the old build bit-for-bit.
- **`har_rv` now defaults `use_correction=True`**, so the whole library takes
  the finite-sample `n/(n−k)` HAC scaling by default. It was the one HAC
  surface defaulting `False`, and the docs told the story backwards —
  `expectations.md` said tsecon's `True` default *matched* statsmodels when
  statsmodels `cov_type="HAC"` defaults `False` (its `cov_hac_simple` helper,
  inconsistently, defaults `True`). `bse` and `tvalues` move by exactly
  `sqrt(n/(n−k))` — +0.35% at the golden fixture's n=577, k=4;
  `use_correction=False` restores the old numbers and is the bit-for-bit
  match for a *default* statsmodels `cov_type="HAC"` call. Every docstring,
  card, cookbook, and migration-guide claim now states which way each library
  defaults.
- **`cv_splits(purge=…, embargo=…)` can no longer be silently ignored.**
  On `expanding`/`rolling`, `purge` now acts — the last `purge` rows are
  dropped from the end of each training window (the López de Prado purge
  adapted to walk-forward; test geometry unchanged) — and nonzero `embargo`
  **raises**: a walk-forward training window ends before its own test block by
  construction, so an embargo has nothing to remove, and implementing it would
  be a permanent no-op wearing an argument's name. The guide's claim that
  these schemes "handle leakage automatically" was false for h-step labels
  and is rewritten.

- **`long_memory_d`'s `se` changed meaning, and the number it reports moves.**
  It used to be the large-*m* asymptotic closed form — `pi/sqrt(24m)` for GPH,
  `1/(2*sqrt(m))` for local Whittle — a **constant that ignored the data**
  entirely: two different series with the same bandwidth got the same standard
  error. The data-dependent one was computed and then discarded. `se` is now
  the standard error at the bandwidth actually used, and the closed form is
  reported alongside it as `se_asymptotic` (plus `se_regression` for GPH).

  This matters because the old value was too **narrow**. Measured at `n=512`,
  `m=22`: `se` = 0.17037 against `se_asymptotic` = 0.13672, so intervals built
  from the old number were about **25% too tight at the library's own default
  bandwidth** — and the model card claimed the opposite, telling readers the
  bands were conservatively wide. Verified against exact ARFIMA(0,d,0) draws
  (Davies-Harte circulant embedding, 3000 replications): the new `se` tracks
  the realised sampling dispersion at a ratio of 0.99–1.04 with 94.5–95.7%
  coverage, where `se_asymptotic` ran 0.76–0.88 and covered 87–92%.

  If you were reading `se`, your intervals were too narrow and will now widen.
  If you need the old value for continuity, it is `se_asymptotic`.

- **`var_irf_bands(bias_correct=True)` now raises on `method="asymptotic"`**
  instead of silently discarding the flag. Kilian's correction re-centres
  bootstrap draws and the delta-method arm draws none, so the flag never had
  anything to act on — and this library's own coverage audit *instructed*
  callers to set it, without saying `method="bootstrap"` was required. Both
  instructions now name the method, and the flag is echoed in the result.

- **`historical_decomposition` rejects the five sampling arguments the
  `identification="cholesky"` path never reads** (`n_draws`, `max_tries`,
  `seed`, `lambda1`, `n_weight_draws`), naming the ones that were set. An
  accepted-and-inert `seed` makes a single point decomposition look like a
  seeded draw from a set-identified posterior.

- **`zero_sign_svar(weighted=True)` raises on a zero at horizon >= 1.** The ARW
  importance weight was hardcoded to 1.0 on every path, so the flag could never
  change the output, while the docstring implied non-impact patterns received a
  non-unit weight. The volume element for those patterns is not implemented;
  the refusal is now loud rather than a silent downgrade. New `arw_weighted`
  key says whether the weighting actually applied.

- **`panel_unit_root(test="llc", lrv_kernel="truncated")` raises** instead of
  returning `statistic=nan, p_value=nan`. The truncated kernel is not positive
  semi-definite, so the long-run variance can come out negative and `sqrt`
  mints a NaN — it did on 57 of 60 test panels. The error names the kernel and
  the PSD alternatives.

---

`proxy_svar` identified an impulse response and told you nothing about how
precisely. This release attaches uncertainty to it — twice, because one answer
is not enough. When the instrument is strong you want a band; when it is weak a
band is the wrong object no matter how you build it, and you want a set.

### Added — proxy-SVAR inference

- **`proxy_svar_bands`** — Jentsch-Lunsford moving-block bootstrap confidence
  bands for the external-instrument SVAR impulse response. The joint pair
  `(u_t, m_t)` is resampled under **one** set of block starts, and inside every
  draw the VAR is reconstructed, re-estimated, re-identified, and the unit-effect
  normalization is re-imposed. Returns the Hall/basic band (`lower`/`upper`,
  recommended) alongside the Efron percentile band (`lower_efron`/`upper_efron`)
  that Mertens-Ravn and Gertler-Karadi report; the two separate when the
  bootstrap distribution is skewed.

  **The `h = 0` cell of `norm_var` is degenerate at `unit` by construction** —
  verified `[1.000000, 1.000000]`. That is not a bug, it is the free proof that
  the normalization is re-imposed inside the loop rather than hoisted out of it.

  **`bands="wild"` reproduces the published Mertens-Ravn / Gertler-Karadi bands
  and is not asymptotically valid.** With the common Rademacher draw those papers
  use, `e_t` hits the residuals and the proxy alike, so `m*_t u*_t' = e_t^2 m_t
  u_t' = m_t u_t'` and the identifying moment is **bit-identical in every draw** —
  verified 200/200, maximum deviation exactly `0.000e+00`. The step that does the
  identifying contributes no variance at all. Measured on a known-truth DGP at
  nominal 0.90, the wild arm covers **0.113** at impact against the moving
  block's 0.860, with a mean width of 0.018 against 0.173. The arm is shipped
  because reproducing a published figure is a legitimate thing to want; it sets
  `asymptotically_valid=False` and carries a `validity_note`, and it is not
  inference.

  Failed draws are **counted by reason, never dropped**: six counters
  (`too_few_proxy_obs`, `zero_proxy_variance`, `near_zero_gamma_norm`,
  `refit_failed`, `identification_failed`, `non_finite`), a total in `n_failed`,
  and a `failure_warning`. Dropping them would trim exactly the
  near-zero-denominator tail and shrink the interval precisely when the
  instrument is weakest. A nonzero `n_failed` means reach for `proxy_ar_sets`
  instead.

  These are strong-instrument asymptotics. The moving-block arm's own shortfall
  at longer horizons (0.78-0.81 for a nominal 0.90) is inherited from the
  reduced-form VAR bootstrap, not introduced by the proxy layer — the Cholesky
  reference lands within 0.07 at every horizon on the same replications — and
  there is no Kilian bias correction on this path.

- **`proxy_ar_sets`** — weak-instrument-robust Anderson-Rubin confidence **sets**
  for the same impulse response, inverted in closed form rather than searched
  over a grid. Under weak identification no bounded set can be honest (Dufour
  1997), so a cell may come back as a bounded `"interval"`, an `"exterior"` set
  (the **complement** of a rejected middle region — two rays), the `"whole"`
  line, `"empty"`, a degenerate `"point"`, or a one-sided ray. The shape is the
  answer. Branch on `kind`: an `"exterior"` set reports `lower`/`upper` as
  ±infinity precisely so it cannot be mistaken for an interval, and
  **`excludes_zero` on an unbounded set does not establish a sign** — both signs
  can be members while zero sits in the rejected middle.

  **Reduced-form (VAR coefficient) uncertainty is propagated by default**,
  because omitting it is not a drift but a collapse. Measured at nominal 0.95 on
  an estimated VAR, `T = 300`, VAR(2), excluding the degenerate `(norm_var, 0)`
  cell, coverage at `h = 0..8` runs `.952 .529 .458 .315 .247 .195 .163 .135
  .119` omitted against `.952 .953 .954 .947 .941 .936 .930 .922 .913`
  propagated. **The propagation is conservative under a weak instrument**: the
  weak arm goes from `.9413` omitted to **`.9908`** propagated, because the extra
  variance turns exterior sets into the whole line. That is the correct direction
  to err, and it is disclosed rather than tuned. The price is width — the paired
  median set-width ratio at `h = 8` is **13.5x**. With
  `reduced_form_uncertainty=False` the returned `level` is `None`: a set
  conditional on the reduced form has no honest 1-alpha label.

### Validation, and what kind it is

Neither function is pinned to an independent package, and neither is described
as if it were. No external package implements Jentsch-Lunsford moving-block
proxy-SVAR bands, so the band golden is a **documented-formula NumPy
transcription** with the block starts pinned in the fixture (the RNG becomes a
shared input, and everything downstream is compared cell for cell); it pins the
arithmetic, and the theory is carried by property tests and seeded Monte-Carlo
coverage. The Anderson-Rubin "golden" is likewise a **co-derived NumPy
transcription by the same author from the same specification** — not a
third-party reference. Its load-bearing validation is instead a **brute-force
grid inversion** that re-tests `AR(lambda) <= c` directly at thousands of
candidate values per cell for every shape the set can take, plus a numerical
Jacobian check on the reduced-form correction. See the
[validation matrix](docs/reference/validation-matrix.md) for the row-by-row
grading.

### Not in this release

Named so they are not read into the above: **simultaneous (joint) bands** — both
new surfaces are **pointwise**, covering each `(horizon, variable)` cell at the
nominal rate and saying nothing about the path as a whole, and every other band
in the library is pointwise too. Also still absent: SARIMA seasonal orders
`(P, D, Q, s)`; Angrist-Pischke, Cragg-Donald, and Kleibergen-Paap statistics;
and bootstrap bands for the other point-identification schemes (`long_run_svar`,
`max_share_svar`, `hetero_svar`, `nongaussian_svar` remain point-only).
### Added — simultaneous (sup-t) bands

- **A band you can read as a statement about a whole path.** Every band this
  library produced was **pointwise**: it covered one horizon, or one
  `(horizon, series)` cell, at the level you asked for and promised nothing
  about the path a reader actually traces with their eye. The
  [interval-coverage audit](docs/examples/interval-coverage.md) measured what
  that costs — a nominal 90% pointwise IRF band contained the whole `h = 0..12` path
  in **72.2%** of samples at T=500, and nominal 95% forecast bands contained
  every horizon of every series at once in **40.9%** at T=100 and still only
  **48.1%** at T=800. The gap is **multiplicity, not sample size**: it does not
  shrink as the data grows, which is what makes it a design gap rather than a
  small-sample caveat. `var_irf_bands`, `var_forecast`, `lp` and `smooth_lp` now
  take a band selector — `band="sup-t"`, `"sidak"` or `"bonferroni"` — that
  changes the multiplier and **nothing else**: same point estimate, same
  standard errors, a larger `c` in `point ± c·se` chosen so the whole declared
  family is covered at once. The sup-t construction is Montiel Olea and
  Plagborg-Møller's. **Nothing that already reads these functions changes
  meaning**: `var_irf_bands` and `var_forecast` keep returning pointwise
  `lower`/`upper` whatever you pass and hand the simultaneous edges back as
  extra `sim_lower`/`sim_upper` keys (with `critical_value`,
  `pointwise_critical_value`, `band_scope`, `n_cells` and `n_cells_used`), and
  the LP family returns no band at all unless `band` is set. `lp` and
  `smooth_lp` take their own `band_alpha`; the sup-t simulation is a pure
  function of `band_seed` and `band_n_sim`.
- **Measured, with both arms scored on the same replications** — joint coverage
  of the whole family, pointwise band against sup-t band:

```text
  object                        nominal  design                                pointwise   sup-t
  var_forecast                      95%  T=100, 12 horizons x 2 series, 6000    41.2+-0.6   90.5+-0.4
  var_irf_bands (asymptotic)        90%  T=500, h=0..12, 3000 reps              70.4+-0.8   84.8+-0.7
  lp (lag-augmented)                90%  T=240, 13 horizons, 400 reps           36.5        81.8
  lp (lag-augmented)                90%  T=720, 13 horizons, 400 reps           42.7        89.5
```

Tripling T moved LP's *pointwise* joint rate from 36.5% to 42.7%. It is not
converging.

- **Neither VAR simultaneous rate reaches nominal — 84.8% against 90%, 90.5%
  against 95% — and the tests say so rather than tuning.** A sup-t band fixes
  multiplicity and **inherits every other defect of the band it widens**,
  because it reuses the same standard errors. The IRF band's own *marginal*
  coverage on that design is 88.7% at h=0 falling to 85.2% at h=12, so what that
  cell needs is a better standard error, not a bigger multiplier; `var_forecast`
  is a plug-in band that ignores coefficient sampling error, so its marginal
  rate is 93.3% rather than 95%. LP is the clean case and it demonstrates the
  mechanism: at T=720, where the marginals sit on nominal, sup-t lands on
  nominal.
- **The cell family is a user-visible choice, not a detail.** "Simultaneous over
  what?" has several defensible answers that give different critical values, and
  a band whose scope is ambiguous is worse than no band. `var_irf_bands` takes
  `band_scope="horizon"` (the default: `K = horizon+1`, one family per
  response-shock pair — the object the audit measured), `"shock"`
  (`K = k(horizon+1)`), or `"all"` (`K = k²(horizon+1)`); `var_forecast` takes
  `"all"` (the default, `K = steps·k`) or `"horizon"` (`K = steps`); `lp` and
  `smooth_lp` band the horizons of the one response. **Every result reports its
  scope and its `K`.**
- **`lp_iv`, `lp_multiplier` and `lp_state` get Šidák and Bonferroni only.**
  `band="sup-t"` is **refused with an error naming the reason** — no
  cross-horizon covariance exists for them, and none was invented. Their bands
  must not be described as sup-t.
- **What the four routes cost.** At `K = 13` and `alpha = 0.10`: pointwise
  1.6449, sup-t 2.20–2.65 depending on the persistence of the path, Šidák
  2.6490, Bonferroni 2.6653. Only sup-t uses the dependence across cells, which
  is why it is the one that moves; the closed forms pay for a worst case that a
  smooth response path does not present.
- **Two shapes that must not be blurred.** On `var_irf_bands(method="bootstrap")`
  the simultaneous band is symmetric `point ± c·se`, while the reported
  percentile band is asymmetric Efron. The simultaneous band is therefore **not**
  guaranteed to lie outside `lower`/`upper` cell by cell — only outside the
  symmetric `point ± z·se`.
- **Nothing you already plotted changed.** The pointwise output is
  bit-identical, verified rather than assumed:
  FNV-1a fingerprints of the raw f64 bit patterns were captured against the
  unmodified tree and re-checked after every edit, and the statsmodels goldens
  still pass.
- **Measured again, from Python, by the audit that asked for this.** The
  interval-coverage harness now carries a simultaneous arm in
  `docs/examples/coverage/irf_bands.py` and
  `docs/examples/coverage/forecast_intervals.py`. Both read the pointwise and
  the simultaneous arm off the **same call** — the pointwise band is
  bit-identical whether or not a band is requested, and the harness asserts
  that — so the comparison is paired and every replication that gains the whole
  path gains it because the multiplier grew, never because the point estimate
  moved. It reproduces the crate numbers: joint coverage 42.0% → 90.5% for
  `var_forecast` (K=24, 2000 reps) and 71.7% → 85.2% for `var_irf_bands` (K=13,
  1000 reps), with the shortfall-to-nominal asserted rather than smoothed. The
  closed forms are worth a look there too: on the IRF cell Šidák and Bonferroni
  land at 91.7% and 92.0% against a nominal 90%, over the line because
  over-widening cancelled a marginal shortfall of a different origin. `lp` and
  `smooth_lp` have no harness arm yet.
- **Implementation.** One owner for the critical value, `tsecon_stats::simultaneous`,
  with four routes (sup-t from bootstrap draws, sup-t from a covariance by
  Gaussian simulation, Šidák, Bonferroni). LP's cross-horizon covariance was
  **built**, not faked — the Frisch-Waugh-Lovell influence representation, with
  `sqrt(diag)` matching the reported standard errors to 1.3e-15 and ragged
  samples handled so the matrix is PSD by construction. `smooth_lp` already
  computed a joint covariance and discarded all but the diagonal, so its band is
  exact and nearly free.

## [0.2.0] - 2026-08-05

An interval-coverage audit took the library's interval-producing surfaces,
pointed each at its own nominal level, and measured what fraction of intervals
actually covered. It found four real defects. This release fixes them. **One
fix is breaking**: it changes numbers callers were already getting, and
changing those numbers is the point of the release.

### Changed — BREAKING
- **`iv_gmm(weight="hac")` was a silent no-op, and its standard errors will
  move.** `bandwidth` defaulted to `0.0`, and a Bartlett kernel truncated at
  zero lags *is* the White estimator — so `weight="hac"` returned results
  bit-identical to `weight="robust"` (max |Δ se| = 0.000e+00 over 3000
  replications) while the caller believed they had bought serial-correlation
  robustness. `bandwidth` now defaults to `None`, which selects the
  Newey-West rule of thumb `floor(4 * (n/100)^(2/9))`; an **explicit**
  `bandwidth=0.0` now raises instead of silently degrading to White; and the
  truncation actually used comes back as `hac_bandwidth`. On an AR(1)-error
  design at n = 250 the slope standard error moves from 0.10522 (`robust`, and
  the old `hac`) to 0.09393 (`hac`, automatic bandwidth 4) or 0.09228 (`hac`,
  `bandwidth=10`). If you passed `weight="hac"` before, you were reporting
  White standard errors under a HAC label and your numbers will change.
  **This does not restore coverage.** The audit measured 0.868 ± 0.006 against
  a nominal 0.95 at `bandwidth=10`, and the automatic rule picks *fewer* lags
  (4 at T = 250). A defensible default is not a remedy: those intervals are
  still too narrow, and the fix is that you can now see and set the bandwidth
  rather than that the bandwidth is now right.
- **`iv_gmm(method="2sls", weight="hac")` now raises.** 2SLS fixes its weight
  matrix at `(Z'Z/n)^-1` by construction, so accepting a weight argument there
  was the same silent no-op in a second place.

### Added — inference
- **`ols(se_type="hc2")` and `ols(se_type="hc3")`** — the leverage-corrected
  heteroskedasticity-robust standard errors, matched to statsmodels HC2/HC3 to
  2.96e-15 on the audit's own T = 25 chi2(1)-regressor high-leverage design. On
  that design tsecon's own slope standard error runs 0.1749746 (nonrobust),
  0.1751173 (hc0), 0.1825724 (hc1), 0.2095910 (hc2), 0.2629148 (hc3): HC3 is
  44% larger than HC1, which is exactly the leverage correction that hc1's
  `n/(n-k)` factor does not buy. An observation whose leverage is numerically
  equal to 1 is refused, not returned as a near-infinite standard error.
- **`iv_gmm` returns `first_stage`** — a list of dicts with keys `regressor`,
  `fstat`, `dof_num`, `dof_den`, `pval`: a heteroskedasticity-robust
  per-regressor first-stage F. Entries are **omitted** where the statistic is
  undefined (an exogenous regressor, no excluded instruments, a regressor the
  instruments reproduce exactly, rank-deficient `Z`, a non-finite statistic),
  so the list can be shorter than the regressor count and must be indexed by
  `regressor`, never by position; a missing entry is not a failed fit. **With
  two or more endogenous regressors this is not a weak-identification test** —
  every regressor can clear 10 while the system is under-identified, because
  the instruments may predict only one common combination of them. The right
  objects are Angrist-Pischke (per regressor) and Cragg-Donald /
  Kleibergen-Paap against Stock-Yogo (joint), and none of those are
  implemented. Even with a single endogenous regressor, F > 10 is not a safety
  threshold: the audit measured 0.915 coverage at a median first-stage F of
  10.5.
- **`arima_fit(drift_uncertainty=True)`** — with `d >= 1` and `constant=True`
  the h-step forecast contains an estimated drift whose uncertainty grows like
  h², and the default omits it entirely (the reported se is exactly
  `sigma*sqrt(h)`). Opt in and the se matches the closed form
  `sigma*sqrt(h + h²/(T-1))` to 5.22e-09. It is **opt-in** so the default path
  stays bit-identical and keeps matching the statsmodels `get_forecast` golden
  at 1e-6: the two are different estimands, not a right one and a wrong one.
- **`arima_fit` returns `bse`, `param_cov`, and `cov_ok`** — parameter standard
  errors from the observed information (statsmodels `cov_type="approx"`).
  ARIMA previously reported no parameter standard errors at all. `bse` and
  `param_cov` are `None` with `cov_ok=False` when that matrix is too
  ill-conditioned to invert honestly, rather than reporting a number the
  numerics do not support.

### Added — ergonomics
- **Forgiving input**: every estimator now accepts a pandas `DataFrame`/`Series`
  (or any `.to_numpy` array-like), off-dtype/non-contiguous float arrays,
  **integer and boolean arrays** (data read as `int`, a 0/1 dummy, a `y > 0`
  mask), and a **plain list of numbers**. All are converted to `float64` at the
  boundary instead of raising. Coercion is *parameter-aware*, so it never
  touches an argument that is not data: the four audited integer label/index
  parameters (`hetero_svar.regime_labels`, `var_granger.caused`/`causing`,
  `favar.slow_indices`), restriction-tuple specs, tuple-valued options, and
  callables pass through untouched, and ragged panel lists keep their container
  while each per-unit array is converted. A *nested* Python list is
  deliberately left alone — `[(0, 1), (0, 2)]` is a restriction spec and
  `[[1.0, 2.0], [3.0, 4.0]]` is a matrix, and the values are indistinguishable.
- **Errors that teach**: the messages a first run is most likely to hit now say
  what happened, why, and what to try, with the offending numbers included. For
  example, too few observations for the requested lags now reports the required
  row count and the degrees-of-freedom arithmetic behind it, and suggests a
  concrete smaller `lags`. A wrong-rank array argument reports the shapes it
  received instead of the low-level `'ndarray' object is not an instance of
  'ndarray'`.
- **`tsecon.summarize(result)`**: a uniform, opt-in renderer for *any* function's
  output. Plain dicts get a generic aligned `.summary()`; the six bespoke
  `tsecon.results` objects pass through unchanged. Still a `dict` subclass, so
  the plain-data contract is preserved.
- **Cookbook**: short single-task recipes under `docs/cookbook/`, each a
  self-contained page with executed output.

### Added — estimators
- `ndiffs` — how many differences a series needs, with the per-order test
  evidence rather than just the integer.
- `box_cox_lambda` — variance-stabilising Box-Cox lambda (MLE, matched to
  `scipy.stats.boxcox_normmax`; Guerrero as a documented-formula alternative).
- `engle_granger` — the two-step cointegration test now returns p-values and
  critical values from the MacKinnon response surfaces, not just the statistic.

### Fixed

The four defects the interval-coverage audit found, with measured coverage
before and after (nominal 0.95 throughout):

- **`ols` robust intervals under-covered badly under high leverage.** On the
  T = 25 chi2(1) design: **hc1 0.682 → hc3 0.863**. Fixed by adding hc2/hc3.
  hc1 is still available and is still the wrong choice on that design; hc3 does
  not reach nominal there either, and the honest reading is that a T = 25
  tail-heavy design is hard, not that hc3 solves it.
- **`arima_fit` forecast intervals ignored drift uncertainty.** With `d >= 1`
  and `constant=True`, at h = 24 and T = 60: **0.902 → 0.945** with
  `drift_uncertainty=True`.
- **`iv_gmm(weight="hac")` never applied a HAC correction** (bit-identical to
  `weight="robust"`, max |Δ se| = 0.000e+00 over 3000 replications). See the
  breaking note above. **Not fixed by this release:** coverage on the audited
  AR(1)-error design is 0.868 at `bandwidth=10`, and the new automatic default
  picks fewer lags than that.
- **`iv_gmm` reported no first-stage evidence at all.** Now returns
  `first_stage`, with the caveats above — this is a diagnostic, not a
  weak-identification test.

### Not in this release

Named so they are not read into the above: SARIMA seasonal orders `(P, D, Q, s)`;
Anderson-Rubin and other weak-IV-robust confidence sets for `iv_gmm`;
Angrist-Pischke, Cragg-Donald, and Kleibergen-Paap statistics; and simultaneous
(joint) bands anywhere — every band in the library is pointwise.

## [0.1.0] - 2026-07-23

First tagged release, published to PyPI as `tsecon`. Pre-1.0 and under active
development: minor versions may make breaking changes, patch versions are
fixes, until 1.0.

### Added — foundations and first model classes
- **Foundations**: Philox RNG (bit-identical to NumPy), special functions and
  the distribution zoo, structured linear algebra (Levinson-Durbin, Toeplitz,
  discrete Lyapunov), the resampling/bootstrap engine, the exact-diffuse
  linear-Gaussian state-space (Kalman) engine, the numerical optimizer suite
  with the Monahan stationarity transform, and the HAC/robust-inference module.
- **Diagnostics**: ACF/PACF, Ljung-Box, Jarque-Bera, ARCH-LM; the full
  unit-root workflow (ADF with MacKinnon p-values, KPSS, `check_stationarity`);
  the semiparametric Phillips family — `phillips_perron` (Z-tau/Z-alpha
  unit-root test) and `phillips_ouliaris` (single-equation residual
  cointegration test), matched to `arch` to < 1e-10 with MacKinnon
  response-surface p-values; spectral analysis (periodogram, Welch, coherence).
- **One-call battery**: `check_series` — the Module 01 flagship — runs the
  diagnostic families in order (outlier screen, ADF+KPSS quadrant with
  analysis-scale routing, Ljung-Box/ACF/PACF, ARCH-LM, Jarque-Bera, a
  sup-F/Bai-Perron mean-shift scan, GPH long memory, seasonality evidence;
  for a 2D panel: per-series integration, Johansen, and VAR lag selection
  with a stability check) and ends in recommendations that route to concrete
  tsecon calls — every hypothesis test on the record in `tests_run` with the
  multiple-testing arithmetic shown, never silently corrected.
  `tsecon.results.check_series` adds `.summary()` and `.plot_diagnostics()`.
- **Univariate models**: exact-MLE ARIMA; GARCH/GJR/EGARCH with normal and
  Student-t QMLE, Bollerslev-Wooldridge robust standard errors, and a fused
  allocation-free likelihood with analytic gradients; GAS/DCS score-driven
  volatility (Gaussian and Student-t); Markov-switching AR; trend-cycle
  filters (HP, one-sided HP, Baxter-King, Christiano-Fitzgerald, Hamilton);
  long memory (fractional differencing/integration, GPH, local Whittle).
- **Multivariate and structural**: reduced-form VAR with IRF/FEVD/Granger/
  forecasting, frequentist IRF confidence bands (`var_irf_bands` — Lütkepohl
  (1990) delta-method SEs validated against statsmodels to machine precision,
  and a Kilian (1998) residual bootstrap with optional bias correction), and an
  honest stability block (`is_stable`/`min_root`); sign-restricted Bayesian
  SVARs; `zero_sign_svar` — the corrected Rubio-Ramírez-Waggoner-Zha (2010) /
  Arias-Rubio-Ramírez-Waggoner (2018) **zero + sign** restricted SVAR (a
  superset of the sign-only sampler that reproduces the recursive Cholesky IRF
  as its degenerate impact-only-zero corner, with the weight-invariant
  identified-set envelope as the prior-robust deliverable); and four closed-form
  point-identification schemes —
  `long_run_svar` (Blanchard-Quah long-run restrictions), `max_share_svar`
  (Uhlig/Francis maximum-FEV-share and Barsky-Sims news shocks), `proxy_svar`
  (external-instrument SVAR-IV with a first-stage-F report and NaN-window
  handling), and `hetero_svar` (Rigobon two-regime identification through
  heteroskedasticity, with a Box's-M covariance-equality gate); FAVAR;
  Diebold-Yilmaz connectedness; the PCA factor model with Bai-Ng selection;
  Johansen cointegration and VECM; multivariate GARCH (CCC/DCC).
- **Statistical (non-Gaussian) SVAR identification**: `nongaussian_svar` —
  independent-component / ICA identification (Lanne-Meitz-Saikkonen 2017;
  Gouriéroux-Monfort-Renne 2017) that point-identifies the *whole* structural
  impact matrix from the reduced-form residuals alone — no sign, zero, long-run,
  proxy, or variance-regime restriction — by exploiting the mutual independence
  and non-Gaussianity of the shocks. A deterministic symmetric FastICA fixed
  point (Hyvärinen log-cosh contrast, identity-initialized — bit-reproducible, no
  RNG) rotates the whitened residuals to maximal non-Gaussianity and returns
  `B = Σ_u^{1/2} Q`; column sign and order are conventions, and the scheme
  **fails under Gaussianity** — a boundary the returned `shock_kurtosis`
  diagnostic flags (near zero ⇒ weakly identified). Validated by an independent
  NumPy FastICA golden (itself cross-checked to `sklearn.decomposition.FastICA`)
  for the core, plus seeded Monte-Carlo recovery of the true `B` up to sign and
  permutation.
- **Post-identification and prior-robust SVAR tools**: a layer that *takes* an
  identification (any impact matrix `A0`, or a sign-restricted set) and answers
  what comes after — `structural_fevd` (forecast-error variance decomposition
  for an arbitrary structural `A0`, the gap the recursive-only `var_fevd`
  leaves; reproduces `var_fevd`/statsmodels exactly for the Cholesky case,
  rows sum to 1 by the rotation-invariant-denominator identity);
  `historical_decomposition` (per-`(time, variable, shock)` contributions with
  the exact `y = baseline + Σ_j hd` adding-up identity, in a Cholesky point mode
  and an importance-weighted sign-identified set mode); `fry_pagan_svar`
  (Fry-Pagan 2011 median-target — the single accepted, coherent draw closest to
  the pointwise-median band, the answer to "medians mix models");
  `robust_svar_bounds` (Giacomini-Kitagawa 2021 prior-robust identified-set
  bounds via the Gafarov-Meier-Montiel-Olea 2018 active-set closed form, exact
  for a single restricted shock and a conservative marginal outer bound for
  jointly-restricted shocks — removing the Haar-prior artifact that pointwise
  sign-restricted bands carry); and `narrative_svar` (Antolín-Díaz-Rubio-Ramírez
  2018 narrative sign restrictions — shock-sign and "most/least important
  contributor" episode statements imposed by importance-reweighting with weight
  `1/P̂(N|S)`, reporting `ess`/`min_ptilde`; a strict superset of
  `sign_restricted_svar` that reproduces it bit-for-bit with no narrative
  restrictions).
- **Local projections**: `lp` (lag-augmented inference by default), `lp_iv`
  with a per-horizon first-stage F, state-dependent `lp_state`, a three-valued
  `cumulative` mode, and `lp_multiplier` — the one-step Ramey-Zubairy integral
  multiplier as a first-class entry point (because outcome-only cumulation is
  a cumulative IRF, not a multiplier).
- **Bayesian**: a Minnesota-NIW Bayesian VAR with closed-form posterior,
  posterior impulse-response draws, and ArviZ-exact convergence diagnostics;
  `bvar_hierarchical` — empirical-Bayes (ML-II / GLP MAP-II) selection of
  the prior tightness by maximizing the Giannone-Lenza-Primiceri (2015)
  marginal likelihood, then refitting the posterior at the optimum; and
  `bvar_ssvs` — the George-Sun-Ni (2008) spike-and-slab **stochastic-search
  variable selection** BVAR (a four-block Gibbs sampler returning per-coefficient
  posterior inclusion probabilities, optional error-precision selection, and
  Cholesky-orthogonalized IRF draws), MC-recovery-validated on a sparse VAR.
- **Forecasting and evaluation**: Diebold-Mariano (HLN), Clark-West,
  Giacomini-White, Theta, accuracy measures, and the rolling/expanding
  backtest engine.
- **GMM**: linear IV-GMM (2SLS/two-step/iterated, Hansen J) and nonlinear GMM
  with Python-callback moment conditions.
- **Predictive regressions**: OLS/Stambaugh/IVX in one call plus the joint
  IVX test — Monte-Carlo-validated to hold size through an exact unit root.
- **Panels**: fixed effects with clustered/Driscoll-Kraay SEs, panel LP,
  mean-group VAR, the heterogeneous-panel trio (mean group, CCE-MG, PMG), and
  `panel_unit_root` — the three first-generation panel unit-root tests
  (Levin-Lin-Chu, Im-Pesaran-Shin, Fisher/Maddala-Wu-Choi) of the joint
  unit-root null, validated to R `plm::purtest` (and, for Fisher, statsmodels).
- **Nowcasting and mixed frequencies**: MIDAS (weights/U-MIDAS/weighted),
  DFM nowcasting (two-step and exact one-step MLE) with a ragged edge and the
  Bańbura-Modugno news decomposition.
- **Term structure**: Nelson-Siegel, Svensson, dynamic Nelson-Siegel, and the
  arbitrage-free (AFNS) yield adjustment of Christensen-Diebold-Rudebusch.
- **Applied-macro extensions**: recession-probability models (static and
  Kauppi-Saikkonen dynamic probit/logit); survey-expectations tools
  (Coibion-Gorodnichenko, Mincer-Zarnowitz, disagreement); the specification
  and stability battery (White, Koenker-Breusch-Pagan, RESET, Chow, CUSUM);
  and a linear rational-expectations (DSGE-lite) solver via Blanchard-Kahn.
- **Python layer**: maturin mixed layout (`tsecon._core` + a pure-Python
  package); the opt-in `tsecon.results` rendering layer — `dict` subclasses
  with `.summary()`/`.plot_*()` that preserve the plain-dict contract;
  complete type stubs with `py.typed`.
- **Configurable inference**: a uniform `se_type=` on regression estimators;
  configurable interval coverage; cumulative IRF views.
- **Evidence beyond fixtures**: a seeded Monte Carlo validation suite (size /
  coverage / consistency) and frontier experiments (LP vs VAR; weak-IV LP-IV);
  a 25-case cross-library parity benchmark harness (statsmodels, SciPy,
  scikit-learn, `arch`) that gates CI; two replications of published results —
  Ramey-Zubairy (2018) government-spending multipliers and Estrella-Mishkin
  (1998) yield-curve recession prediction — running offline from committed
  public data; Rust and Python coverage tooling.
- **Docs**: a 15-chapter teaching guide, model cards for every estimator
  family, a generated API reference with a drift guard, a validation matrix,
  a testing-and-validation map, migration guides (statsmodels/R/Stata) with a
  Rosetta glossary, a worked figure gallery, and an interactive demo.
- **Packaging**: complete `pyproject.toml` metadata, abi3-py39 wheels tested
  on Python 3.9 and 3.13 in CI, GitHub Actions CI (Rust gates, a three-OS
  wheel matrix, a mypy stub check, and an evidence job running the Monte Carlo
  suites and the parity gate), and a tag-triggered release pipeline with PyPI
  trusted publishing.

### Removed
- **Data-fetching loaders** (`tsecon.datasets`): built, then deliberately
  removed before release. A library that hardcodes external data URLs owns
  their breakage (the widely-cited FRED-MD URL had already moved), so tsecon
  ships no network code — the only runtime dependency is NumPy, and the
  replications run on small public datasets committed to the repository.

Every estimator is validated against a reference implementation (statsmodels,
SciPy, NumPy, `arch`, `linearmodels`, scikit-learn, ArviZ) or a documented
closed form in the test suite.
