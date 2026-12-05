"""Golden fixtures for the probabilistic-forecast evaluation slice of
tsecon-forecast (`fixtures/scoring.json`): `crps`, `log_score`,
`quantile_score`, `interval_score`, `pit`, `pit_test`, `energy_score`,
`variogram_score` and `reliability_diagram`.

VALIDATION STRATEGY
===================
Every number written here comes from an INDEPENDENT reference — a separate
library, or a documented formula transcribed below in NumPy/SciPy. This
generator NEVER imports tsecon.

1. CRPS, closed forms. REFERENCE: `scoringrules` 0.12 (the Python port of
   R's scoringRules; Jordan, Krüger & Lerch 2019) — `crps_normal`,
   `crps_t`, `crps_logistic`, `crps_laplace`, `crps_lognormal` and
   `crps_mixnorm`. SECOND LEG, independent of every closed form: the CRPS
   DEFINITION integrated numerically, CRPS(F, y) = int_{-inf}^{y} F(z)^2 dz
   + int_{y}^{inf} (1 - F(z))^2 dz, with `scipy.integrate.quad` on the
   SciPy distribution functions (stored as `quad`; it agrees with
   scoringrules to the `quad_vs_sr` recorded per block). The lognormal
   cases with y <= 0 (outside the support, where scoringrules returns NaN
   because it takes log(y)) are pinned by quadrature alone. `properscoring`
   `crps_gaussian` is a third leg for the normal.

2. CRPS, ensembles. REFERENCE: scoringrules `crps_ensemble` with
   estimator "nrg" (the exact CRPS of the empirical distribution — also
   scoringrules' default "qd" and "int", asserted equal here), "fair"
   (Ferro 2014) and "pwm" (Taillardat et al. 2016); `properscoring`
   `crps_ensemble` as a second leg for "nrg"; `twcrps_ensemble(a, b)` for
   the threshold-weighted CRPS with the chaining function
   v(z) = min(max(z, a), b) (Allen, Ginsbourger & Ziegel 2023).

3. Log score. REFERENCE: scoringrules `logs_normal`, `logs_t`,
   `logs_logistic`, `logs_laplace`, `logs_lognormal`, `logs_mixnorm` and
   `logs_ensemble` (Gaussian KDE, Silverman bandwidth
   1.06 min(sd_{m-1}, IQR/1.34) m^(-1/5) with NumPy linear-interpolation
   quantiles, or a given bandwidth); SECOND LEG: `-scipy.stats.<dist>.logpdf`
   and a SciPy `logsumexp` of the mixture.

4. Quantile score. REFERENCE: scoringrules `quantile_score` (pinball loss
   (1{y < q} - tau)(q - y), no factor 2) elementwise; the rearranged case
   scores each row's SORTED quantiles (Chernozhukov, Fernández-Val &
   Galichon 2010 on a finite grid is sorting).

5. Interval score. REFERENCE: scoringrules `interval_score` (width +
   (2/alpha)(l - y)1{y<l} + (2/alpha)(y - u)1{y>u}); the coverage tests are
   a NumPy transcription of Kupiec (1995) LR_uc and Christoffersen (1998)
   LR_ind / LR_cc on the miss sequence, 0 ln 0 = 0.

6. PIT. REFERENCE: `scipy.stats.<dist>.cdf`; the normal mixture as a
   weighted sum of `scipy.stats.norm.cdf`; the non-randomised ensemble PIT
   (b + (e + 1)/2) / (m + 1) with b = #{x < y}, e = #{x == y} in NumPy.

7. PIT tests. REFERENCE (documented formulas, NumPy/SciPy):
   * histogram: `scipy.stats.chisquare` on the equal-width bin counts;
   * Berkowitz (2001) LR3 at h = 1: the EXACT Gaussian AR(1) log-likelihood
     (stationary first observation), maximised by
     `scipy.optimize.minimize_scalar(method="bounded", xatol=1e-13)` over
     rho on the profile with the GLS mean and ML variance concentrated out;
     LR3 = 2 (ll_hat - ll(0, 1, 0)), LR_ind = 2 (ll_hat - ll_iid).
     CROSS-CHECK on a different code path: statsmodels
     `ARIMA(z, order=(1, 0, 0), trend="c").fit()` (state-space exact MLE)
     — its `llf` and parameters are stored as `statsmodels_*` and the Rust
     tests hold them at a looser tolerance (an iterative optimizer);
   * Berkowitz LR2 at h > 1: 2 (ll_iid - ll(0, 1)), closed form;
   * Knüppel (2015): x = sqrt(12)(u - 1/2) (or Phi^-1(u)), d_t = (x_t^r -
     m_r)_{r=1..R}, W = n dbar' Omega^-1 dbar. At h = 1 Omega is the exact
     iid null covariance m_{r+s} - m_r m_s and W ~ chi2(R)
     (`scipy.stats.chi2.sf`); at h > 1 (and the forced `ewc9` key) Omega is
     the equal-weighted-cosine estimate (1/B) sum_j L_j L_j' with
     L_j = sqrt(2/n) sum_t cos(pi j (t - 1/2) / n) (d_t - dbar), B =
     round(0.4 n^(2/3)) (Lazarus, Lewis, Stock & Watson 2018), and
     F = W (B - R + 1) / (B R) ~ F(R, B - R + 1) by `scipy.stats.f.sf`.
   PITs are clipped to [1e-12, 1 - 1e-12] before Phi^-1.

8. Energy and variogram scores. REFERENCE: scoringrules `es_ensemble` and
   `vs_ensemble` (estimators "nrg" and "fair"; p and pair weights as
   stored).

9. CORP reliability diagram (Dimitriadis, Gneiting & Jordan 2021).
   REFERENCE: scikit-learn `IsotonicRegression(increasing=True)` (PAV; tied
   forecasts are pooled to their weighted mean) for the recalibrated values;
   the decomposition S = MCB - DSC + UNC from its definition in NumPy (mean
   squared error / Brier score of the forecast, of the recalibrated
   forecast, and of the climatology ybar).
"""
import json
import platform
from pathlib import Path

import numpy as np
import properscoring
import scipy
import scoringrules as sr
import sklearn
import statsmodels
from scipy import integrate, optimize, special, stats
from sklearn.isotonic import IsotonicRegression
from statsmodels.tsa.arima.model import ARIMA

OUT = Path(__file__).with_name("scoring.json")


def quad_crps(cdf, y, lo=-np.inf):
    """CRPS by numerical integration of its definition."""
    left = integrate.quad(lambda z: cdf(z) ** 2, lo, y, epsabs=1e-13, epsrel=1e-12, limit=400)[0] if y > lo else 0.0
    right = integrate.quad(lambda z: (1.0 - cdf(z)) ** 2, max(y, lo), np.inf, epsabs=1e-13, epsrel=1e-12, limit=400)[0]
    # Below the support (F = 0 on [y, lo]) the integrand (1 - F)^2 is 1.
    return left + right + max(lo - y, 0.0)


def tolist(a):
    return np.asarray(a, dtype=float).tolist()


def parametric_block(rng):
    n = 12
    y = rng.normal(0.3, 1.5, n)
    y[0], y[1] = 9.0, -11.0  # far tails
    loc = rng.normal(0.0, 1.0, n)
    scale = rng.uniform(0.4, 2.5, n)
    df = rng.uniform(1.5, 12.0, n)
    df[2] = 30.0
    ylog = rng.lognormal(0.2, 0.6, n)
    ylog[0], ylog[1], ylog[2] = 0.0, -0.7, 25.0  # 0 and negative: outside the support
    loclog = rng.normal(0.1, 0.4, n)
    scalelog = rng.uniform(0.2, 1.2, n)

    dists = {
        "normal": (y, loc, scale, None, lambda i: stats.norm(loc[i], scale[i])),
        "t": (y, loc, scale, df, lambda i: stats.t(df[i], loc[i], scale[i])),
        "logistic": (y, loc, scale, None, lambda i: stats.logistic(loc[i], scale[i])),
        "laplace": (y, loc, scale, None, lambda i: stats.laplace(loc[i], scale[i])),
        "lognormal": (ylog, loclog, scalelog, None, lambda i: stats.lognorm(s=scalelog[i], scale=np.exp(loclog[i]))),
    }
    out = {}
    for name, (yy, mu, sg, dd, frozen) in dists.items():
        if name == "normal":
            crps_sr = sr.crps_normal(yy, mu, sg)
            logs_sr = sr.logs_normal(yy, mu, sg)
        elif name == "t":
            crps_sr = sr.crps_t(yy, dd, mu, sg)
            logs_sr = sr.logs_t(yy, dd, mu, sg)
        elif name == "logistic":
            crps_sr = sr.crps_logistic(yy, mu, sg)
            logs_sr = sr.logs_logistic(yy, mu, sg)
        elif name == "laplace":
            crps_sr = sr.crps_laplace(yy, mu, sg)
            logs_sr = sr.logs_laplace(yy, mu, sg)
        else:
            with np.errstate(all="ignore"):
                crps_sr = sr.crps_lognormal(yy, mu, sg)
                logs_sr = sr.logs_lognormal(yy, mu, sg)
        quad = []
        for i in range(n):
            f = frozen(i)
            lo = 0.0 if name == "lognormal" else -np.inf
            quad.append(quad_crps(f.cdf, yy[i], lo=lo))
        quad = np.array(quad)
        crps_sr = np.asarray(crps_sr, dtype=float)
        ok = np.isfinite(crps_sr)
        logpdf = np.array([frozen(i).logpdf(yy[i]) for i in range(n)])
        block = {
            "y": tolist(yy),
            "loc": tolist(mu),
            "scale": tolist(sg),
            "df": tolist(dd) if dd is not None else None,
            # scoringrules where it is defined, else (lognormal, y <= 0) the quadrature.
            "crps": tolist(np.where(ok, crps_sr, quad)),
            "crps_quad": tolist(quad),
            "quad_vs_sr": float(np.max(np.abs(quad[ok] - crps_sr[ok]) / np.maximum(1.0, np.abs(crps_sr[ok])))),
            # null marks +inf: a lognormal outcome y <= 0 has zero predictive density.
            "log_score": [float(v) if np.isfinite(lp) else None for v, lp in zip(np.asarray(logs_sr, dtype=float), logpdf)],
            "neg_logpdf_scipy": [float(-lp) if np.isfinite(lp) else None for lp in logpdf],
            "pit": tolist([frozen(i).cdf(yy[i]) for i in range(n)]),
        }
        if name == "normal":
            block["crps_properscoring"] = tolist(properscoring.crps_gaussian(yy, mu, sg))
        out[name] = block
    return out


def mixture_block(rng):
    n, k = 8, 5
    y = rng.normal(0, 1.2, n)
    y[0] = 7.5
    m = rng.normal(0, 0.8, (n, k))
    s = rng.uniform(0.3, 1.4, (n, k))
    w = rng.uniform(0.1, 1.0, (n, k))
    wn = w / w.sum(axis=1, keepdims=True)
    crps = np.asarray(sr.crps_mixnorm(y, m, s, wn), dtype=float)
    crps_eq = np.asarray(sr.crps_mixnorm(y, m, s), dtype=float)
    logs = np.asarray(sr.logs_mixnorm(y, m, s, wn), dtype=float)
    lse = -np.array([special.logsumexp(stats.norm.logpdf(y[i], m[i], s[i]), b=wn[i]) for i in range(n)])
    quad = np.array([quad_crps(lambda z, i=i: float(np.sum(wn[i] * stats.norm.cdf((z - m[i]) / s[i]))), y[i]) for i in range(n)])
    pit = np.array([np.sum(wn[i] * stats.norm.cdf((y[i] - m[i]) / s[i])) for i in range(n)])
    return {
        "y": tolist(y), "loc": m.tolist(), "scale": s.tolist(), "weights": w.tolist(),
        "crps": tolist(crps), "crps_equal_weights": tolist(crps_eq), "crps_quad": tolist(quad),
        "quad_vs_sr": float(np.max(np.abs(quad - crps))),
        "log_score": tolist(logs), "log_score_logsumexp": tolist(lse), "pit": tolist(pit),
    }


def ensemble_block(rng):
    n, m = 10, 9
    y = rng.normal(0, 1, n)
    X = rng.normal(0.2, 1.1, (n, m))
    X[0, :4] = y[0]  # ties with the outcome
    X[1, 3] = X[1, 5]  # tied members
    X[2] = np.round(X[2], 1)
    y[2] = X[2, 4]
    out = {"y": tolist(y), "ensemble": X.tolist()}
    for est in ("nrg", "fair", "pwm"):
        out[f"crps_{est}"] = tolist(sr.crps_ensemble(y, X, estimator=est))
    for est in ("qd", "int"):
        assert np.allclose(sr.crps_ensemble(y, X, estimator=est), out["crps_nrg"], rtol=1e-13, atol=1e-14)
    out["crps_nrg_properscoring"] = tolist(properscoring.crps_ensemble(y, X))
    tw = {}
    for key, (a, b) in {"both": (-0.5, 0.8), "upper_tail": (0.3, np.inf), "lower_tail": (-np.inf, -0.2)}.items():
        tw[key] = {
            "lower": None if np.isinf(a) else a, "upper": None if np.isinf(b) else b,
            "nrg": tolist(sr.twcrps_ensemble(y, X, a, b, estimator="nrg")),
            "fair": tolist(sr.twcrps_ensemble(y, X, a, b, estimator="fair")),
        }
    out["twcrps"] = tw
    # Single-member and two-member edge cases.
    out["crps_nrg_m1"] = tolist(sr.crps_ensemble(y, X[:, :1], estimator="nrg"))
    out["crps_fair_m2"] = tolist(sr.crps_ensemble(y, X[:, :2], estimator="fair"))
    # Log score through the KDE.
    out["log_score_silverman"] = tolist(sr.logs_ensemble(y, X))
    sd = X.std(axis=1, ddof=1)
    iqr = np.quantile(X, 0.75, axis=1) - np.quantile(X, 0.25, axis=1)
    out["bandwidth_silverman"] = tolist(1.06 * np.minimum(sd, iqr / 1.34) * m ** (-0.2))
    bw = rng.uniform(0.2, 0.9, n)
    out["bandwidth_given"] = tolist(bw)
    out["log_score_given_bw"] = tolist(sr.logs_ensemble(y, X, bw=bw))
    out["log_score_given_bw_logsumexp"] = tolist(
        [-special.logsumexp(stats.norm.logpdf(y[i], X[i], bw[i]), b=np.full(m, 1.0 / m)) for i in range(n)])
    # Non-randomised rank PIT.
    b = (X < y[:, None]).sum(axis=1)
    e = (X == y[:, None]).sum(axis=1)
    out["pit_midrank"] = tolist((b + 0.5 * (e + 1)) / (m + 1))
    out["pit_bounds_lower"] = tolist(b / (m + 1))
    out["pit_bounds_upper"] = tolist((b + e + 1) / (m + 1))
    return out


def quantile_block(rng):
    n = 15
    levels = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    y = rng.normal(0, 1, n)
    base = rng.normal(0, 0.3, n)
    q = base[:, None] + stats.norm.ppf(levels)[None, :] * rng.uniform(0.6, 1.5, (n, 1))
    q[3] = q[3][[0, 2, 1, 3, 4]]  # crossed
    q[7] = q[7][::-1]  # fully reversed
    raw = np.asarray(sr.quantile_score(y[:, None], q, levels[None, :]), dtype=float)
    qs = np.sort(q, axis=1)
    rearr = np.asarray(sr.quantile_score(y[:, None], qs, levels[None, :]), dtype=float)
    return {
        "y": tolist(y), "levels": tolist(levels), "quantiles": q.tolist(),
        "scores_raw": raw.tolist(), "scores_rearranged": rearr.tolist(),
        "mean_rearranged": float(rearr.mean()), "mean_raw": float(raw.mean()),
        "mean_by_level_rearranged": tolist(rearr.mean(axis=0)),
        "crossings": int(sum(np.any(np.diff(r) < 0) for r in q)),
        "hit_rate_rearranged": tolist((y[:, None] < qs).mean(axis=0)),
    }


def kupiec_christoffersen(hits, alpha):
    def xlogy(c, p):
        return 0.0 if c == 0 else c * np.log(p)
    n = len(hits)
    n1 = int(hits.sum()); n0 = n - n1
    pi = n1 / n
    lr_uc = max(-2 * ((xlogy(n0, 1 - alpha) + xlogy(n1, alpha)) - (xlogy(n0, 1 - pi) + xlogy(n1, pi))), 0.0)
    prev, cur = hits[:-1], hits[1:]
    n00 = int(np.sum((prev == 0) & (cur == 0))); n01 = int(np.sum((prev == 0) & (cur == 1)))
    n10 = int(np.sum((prev == 1) & (cur == 0))); n11 = int(np.sum((prev == 1) & (cur == 1)))
    p01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    p11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    p2 = (n01 + n11) / (n - 1)
    ll0 = xlogy(n00 + n10, 1 - p2) + xlogy(n01 + n11, p2)
    ll1 = xlogy(n00, 1 - p01) + xlogy(n01, p01) + xlogy(n10, 1 - p11) + xlogy(n11, p11)
    lr_ind = max(-2 * (ll0 - ll1), 0.0)
    return {
        "lr_uc": lr_uc, "p_uc": float(stats.chi2.sf(lr_uc, 1)),
        "lr_ind": lr_ind, "p_ind": float(stats.chi2.sf(lr_ind, 1)),
        "lr_cc": lr_uc + lr_ind, "p_cc": float(stats.chi2.sf(lr_uc + lr_ind, 2)),
    }


def interval_block(rng):
    cases = []
    for n, alpha, shrink in ((60, 0.1, 1.0), (80, 0.2, 0.6), (40, 0.05, 3.0)):
        y = rng.normal(0, 1, n)
        z = stats.norm.ppf(1 - alpha / 2) * shrink
        mid = rng.normal(0, 0.2, n)
        lower, upper = mid - z, mid + z
        s = np.asarray(sr.interval_score(y, lower, upper, alpha), dtype=float)
        hits = ((y < lower) | (y > upper)).astype(float)
        case = {
            "y": tolist(y), "lower": tolist(lower), "upper": tolist(upper), "alpha": alpha,
            "scores": tolist(s), "mean": float(s.mean()), "coverage": float(1 - hits.mean()),
            "mean_width": float((upper - lower).mean()),
            "n_below": int((y < lower).sum()), "n_above": int((y > upper).sum()),
        }
        case.update(kupiec_christoffersen(hits, alpha))
        cases.append(case)
    return cases


def ar1_profile(z, rho):
    n = len(z)
    a = 1 - rho * rho
    num = a * z[0] + (1 - rho) * np.sum(z[1:] - rho * z[:-1])
    den = a + (n - 1) * (1 - rho) ** 2
    mu = num / den
    e = np.concatenate([[np.sqrt(a) * (z[0] - mu)], z[1:] - mu - rho * (z[:-1] - mu)])
    s2 = np.sum(e * e) / n
    ll = -0.5 * n * (np.log(2 * np.pi) + np.log(s2) + 1) + 0.5 * np.log(a)
    return ll, mu, s2


def ewc_default_b(n):
    # round(0.4 n^(2/3)), Lazarus, Lewis, Stock & Watson (2018).
    return int(np.floor(0.4 * n ** (2 / 3) + 0.5))


def knuppel(u, z, moments, transform, b):
    """Knüppel (2015) raw-moment test. b=None: the exact iid-uniform null
    covariance m_{r+s} - m_r m_s and a chi2(R) reference; else the EWC
    long-run covariance with b cosines (LLSW 2018) and the fixed-b
    F(R, b - R + 1) reference of F = W (b - R + 1) / (b R)."""
    n = len(u)
    x = np.sqrt(12) * (u - 0.5) if transform == "uniform" else z

    def mom(r):
        if r % 2:
            return 0.0
        return 3 ** (r // 2) / (r + 1) if transform == "uniform" else float(np.prod(np.arange(1, r, 2)))

    target = np.array([mom(r) for r in range(1, moments + 1)])
    d = np.column_stack([x ** r for r in range(1, moments + 1)]) - target
    dbar = d.mean(axis=0)
    if b is None:
        omega = np.array([[mom(r + s) - mom(r) * mom(s) for s in range(1, moments + 1)]
                          for r in range(1, moments + 1)])
        stat = float(n * dbar @ np.linalg.solve(omega, dbar))
        pvalue, df2 = float(stats.chi2.sf(stat, moments)), None
    else:
        dc = d - dbar
        t = np.arange(1, n + 1)
        lam = np.array([np.sqrt(2 / n) * np.cos(np.pi * j * (t - 0.5) / n) @ dc for j in range(1, b + 1)])
        omega = lam.T @ lam / b
        w = float(n * dbar @ np.linalg.solve(omega, dbar))
        df2 = b - moments + 1
        stat = w * df2 / (b * moments)
        pvalue = float(stats.f.sf(stat, moments, df2))
    return {"stat": stat, "pvalue": pvalue, "df_denom": df2, "ewc_b": b,
            "moments": tolist(dbar + target), "target": tolist(target)}


def pit_test_block(rng):
    cases = []
    designs = [
        ("calibrated_iid", 1, lambda n: stats.norm.cdf(rng.standard_normal(n))),
        ("too_narrow", 1, lambda n: stats.norm.cdf(1.4 * rng.standard_normal(n) + 0.2)),
        ("ar_dependent", 1, None),
        ("multistep_h4", 4, None),
        ("with_extremes", 1, None),
    ]
    for name, h, gen in designs:
        n = 240
        if name == "ar_dependent":
            e = rng.standard_normal(n); zz = np.empty(n); zz[0] = e[0]
            for t in range(1, n):
                zz[t] = 0.5 * zz[t - 1] + np.sqrt(1 - 0.25) * e[t]
            u = stats.norm.cdf(zz)
        elif name == "multistep_h4":
            e = rng.standard_normal(n + 3)
            zz = (e[3:] + e[2:-1] + e[1:-2] + e[:-3]) / 2.0
            u = stats.norm.cdf(zz)
        elif name == "with_extremes":
            u = stats.norm.cdf(rng.standard_normal(n))
            u[5], u[17], u[40] = 0.0, 1.0, 1e-15
        else:
            u = gen(n)
        uc = np.clip(u, 1e-12, 1 - 1e-12)
        z = stats.norm.ppf(uc)
        bins = 10
        counts = np.minimum(np.floor(u * bins).astype(int), bins - 1)
        counts = np.bincount(counts, minlength=bins)
        chi = stats.chisquare(counts)
        ll0 = -0.5 * n * np.log(2 * np.pi) - 0.5 * np.sum(z * z)
        zbar = z.mean(); s2 = np.mean((z - zbar) ** 2)
        ll_iid = -0.5 * n * (np.log(2 * np.pi) + np.log(s2) + 1)
        case = {
            "name": name, "horizon": h, "pit": tolist(u), "bins": bins,
            "hist_counts": counts.tolist(), "hist_stat": float(chi.statistic), "hist_pvalue": float(chi.pvalue),
            "n_clipped": int(np.sum(uc != u)),
        }
        if h == 1:
            res = optimize.minimize_scalar(lambda r: -ar1_profile(z, r)[0], bounds=(-1 + 1e-9, 1 - 1e-9),
                                           method="bounded", options={"xatol": 1e-13})
            # Guard against a local optimum: compare with a fine grid.
            grid = np.linspace(-0.999, 0.999, 4001)
            gbest = grid[np.argmax([ar1_profile(z, r)[0] for r in grid])]
            assert abs(gbest - res.x) < 1e-3, (name, gbest, res.x)
            ll, mu, s2h = ar1_profile(z, res.x)
            lr3 = max(2 * (ll - ll0), 0.0); lrind = max(2 * (ll - ll_iid), 0.0)
            fit = ARIMA(z, order=(1, 0, 0), trend="c").fit()
            case.update({
                "berkowitz_stat": lr3, "berkowitz_df": 3, "berkowitz_pvalue": float(stats.chi2.sf(lr3, 3)),
                "berkowitz_mu": mu, "berkowitz_sigma": float(np.sqrt(s2h)), "berkowitz_rho": float(res.x),
                "berkowitz_loglik": ll, "berkowitz_ind_stat": lrind,
                "berkowitz_ind_pvalue": float(stats.chi2.sf(lrind, 1)),
                "statsmodels_llf": float(fit.llf), "statsmodels_const": float(fit.params[0]),
                "statsmodels_ar": float(fit.params[1]), "statsmodels_sigma2": float(fit.params[2]),
            })
        else:
            lr2 = max(2 * (ll_iid - ll0), 0.0)
            case.update({
                "berkowitz_stat": lr2, "berkowitz_df": 2, "berkowitz_pvalue": float(stats.chi2.sf(lr2, 2)),
                "berkowitz_mu": float(zbar), "berkowitz_sigma": float(np.sqrt(s2)), "berkowitz_loglik": ll_iid,
            })
        kn = {}
        b_default = None if h == 1 else ewc_default_b(n)
        for transform in ("uniform", "normal"):
            for moments in (2, 4):
                kn[f"{transform}_{moments}"] = knuppel(u, z, moments, transform, b_default)
        kn["uniform_4_ewc9"] = knuppel(u, z, 4, "uniform", 9)
        case["knuppel"] = kn
        cases.append(case)
    return cases


def multivariate_block(rng):
    n, m, d = 6, 8, 4
    y = rng.normal(0, 1, (n, d))
    L = np.linalg.cholesky(0.5 * np.eye(d) + 0.5)
    X = rng.normal(0, 1, (n, m, d)) @ L.T
    w = rng.uniform(0.0, 1.0, (d, d))
    w[1, 2] = 0.0
    out = {"y": y.tolist(), "ensemble": X.tolist(), "weights": w.tolist()}
    for est in ("nrg", "fair"):
        out[f"energy_{est}"] = tolist(sr.es_ensemble(y, X, estimator=est))
        out[f"variogram_{est}_p05"] = tolist(sr.vs_ensemble(y, X, p=0.5, estimator=est))
        out[f"variogram_{est}_p1_weighted"] = tolist(sr.vs_ensemble(y, X, w=w, p=1.0, estimator=est))
    return out


def reliability_block(rng):
    cases = []
    # Binary event, probability forecasts on a 0.05 grid (ties), mildly overconfident.
    n = 400
    p_true = rng.uniform(0.02, 0.98, n)
    yb = (rng.uniform(size=n) < p_true).astype(float)
    p_fc = np.clip(np.round((0.5 + 1.3 * (p_true - 0.5)) / 0.05) * 0.05, 0.0, 1.0)
    # Real-valued outcome with biased mean forecasts.
    xr = rng.normal(0, 1, 300)
    yr = 0.3 + 0.7 * xr + rng.normal(0, 0.5, 300)
    for name, x, yy in (("binary", p_fc, yb), ("real", xr, yr)):
        iso = IsotonicRegression(increasing=True).fit(x, yy)
        fitted = iso.predict(x)
        ux = np.unique(x)
        recal = iso.predict(ux)
        score = np.mean((x - yy) ** 2)
        s_c = np.mean((fitted - yy) ** 2)
        s_r = np.mean((yy.mean() - yy) ** 2)
        cases.append({
            "name": name, "forecast": tolist(x), "outcome": tolist(yy), "x": tolist(ux),
            "recalibrated": tolist(recal), "fitted": tolist(fitted), "score": float(score),
            "mcb": float(score - s_c), "dsc": float(s_r - s_c), "unc": float(s_r),
        })
    return cases


def main():
    rng = np.random.default_rng(20261203)
    fixture = {
        "parametric": parametric_block(rng),
        "mixture": mixture_block(rng),
        "ensemble": ensemble_block(rng),
        "quantile": quantile_block(rng),
        "interval": interval_block(rng),
        "pit_test": pit_test_block(rng),
        "multivariate": multivariate_block(rng),
        "reliability": reliability_block(rng),
        "_meta": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scoringrules": sr.__version__,
            "properscoring": "0.1",
            "statsmodels": statsmodels.__version__,
            "scikit-learn": sklearn.__version__,
            "python": platform.python_version(),
            "seed": 20261203,
            "references": {
                "crps_closed_forms": "scoringrules crps_<dist> (Jordan, Krüger & Lerch 2019), second leg scipy.integrate.quad of the CRPS definition",
                "crps_ensemble": "scoringrules crps_ensemble nrg/fair/pwm, twcrps_ensemble; properscoring crps_ensemble",
                "log_score": "scoringrules logs_<dist>/logs_mixnorm/logs_ensemble; scipy.stats logpdf and logsumexp",
                "quantile_interval": "scoringrules quantile_score/interval_score; Kupiec/Christoffersen NumPy transcription",
                "pit_test": "scipy.stats.chisquare; exact AR(1) profile by scipy.optimize.minimize_scalar; statsmodels ARIMA(1,0,0) cross-check; Knüppel NumPy transcription",
                "multivariate": "scoringrules es_ensemble/vs_ensemble",
                "reliability": "sklearn.isotonic.IsotonicRegression (PAV) + the CORP decomposition by definition",
            },
        },
    }
    with open(OUT, "w") as fh:
        json.dump(fixture, fh, indent=1, allow_nan=False)
        fh.write("\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
