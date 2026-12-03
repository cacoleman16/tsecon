"""Probabilistic-forecast evaluation through the Python surface: `crps`,
`log_score`, `pit`, `quantile_score`, `interval_score`, `pit_test`,
`energy_score`, `variogram_score` and `reliability_diagram`.

Re-pins fixtures/scoring.json (scoringrules 0.12, properscoring, SciPy
quadrature, statsmodels and scikit-learn goldens; see
fixtures/generate_scoring_fixtures.py) through the bindings, so the argument
plumbing — scalar broadcasting, the mixture and ensemble dispatch, the
estimator names, the threshold bounds, the dict keys — is held to the same
numbers as the Rust core. Then the refusals: every misuse names the argument
and says what to pass instead.
"""
import json
from pathlib import Path

import numpy as np
import pytest

import tsecon

FIX = json.loads((Path(__file__).parents[3] / "fixtures" / "scoring.json").read_text())


def _arr(v):
    return np.array([np.inf if x is None else x for x in v], dtype=float)


@pytest.mark.parametrize("dist", ["normal", "t", "logistic", "laplace", "lognormal"])
def test_parametric_scores_and_pit_match_the_goldens(dist):
    c = FIX["parametric"][dist]
    y = np.array(c["y"])
    kw = {"dist": dist}
    if c["df"] is not None:
        kw["df"] = np.array(c["df"])
    loc, scale = np.array(c["loc"]), np.array(c["scale"])
    np.testing.assert_allclose(tsecon.crps(y, loc, scale, **kw), c["crps_quad"], rtol=0, atol=1e-10)
    ls = tsecon.log_score(y, loc, scale, **kw)
    want = _arr(c["log_score"])
    np.testing.assert_array_equal(np.isinf(ls), np.isinf(want))
    fin = np.isfinite(want)
    np.testing.assert_allclose(ls[fin], want[fin], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(tsecon.pit(y, loc, scale, **kw), c["pit"], rtol=0, atol=1e-13)


def test_scalar_parameters_broadcast_to_every_outcome():
    y = np.array([-1.0, 0.0, 2.5])
    a = tsecon.crps(y, 0.0, 1.0)
    b = tsecon.crps(y, np.zeros(3), np.ones(3))
    np.testing.assert_array_equal(a, b)
    # Integer arrays and plain lists are data too.
    np.testing.assert_array_equal(tsecon.crps([-1, 0, 2.5], [0, 0, 0], [1, 1, 1]), a)


def test_normal_mixture_dispatches_on_two_dimensional_loc():
    c = FIX["mixture"]
    y, m, s, w = (np.array(c[k]) for k in ("y", "loc", "scale", "weights"))
    np.testing.assert_allclose(tsecon.crps(y, m, s, weights=w), c["crps"], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(
        tsecon.crps(y, m, s, dist="mixture_normal", weights=w), c["crps"], rtol=1e-12, atol=1e-13
    )
    np.testing.assert_allclose(tsecon.crps(y, m, s), c["crps_equal_weights"], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(tsecon.log_score(y, m, s, weights=w), c["log_score"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(tsecon.pit(y, m, s, weights=w), c["pit"], rtol=0, atol=1e-13)


def test_one_weight_vector_is_shared_by_every_outcome():
    rng = np.random.default_rng(3)
    y = rng.standard_normal(6)
    m, s = rng.standard_normal((6, 3)), np.full((6, 3), 0.8)
    w = np.array([0.2, 0.3, 0.5])
    np.testing.assert_array_equal(tsecon.crps(y, m, s, weights=w), tsecon.crps(y, m, s, weights=np.tile(w, (6, 1))))


def test_ensemble_crps_estimators_and_threshold_weighting():
    c = FIX["ensemble"]
    y, x = np.array(c["y"]), np.array(c["ensemble"])
    np.testing.assert_allclose(tsecon.crps(y, ensemble=x), c["crps_fair"], rtol=1e-12, atol=1e-13)
    for est in ("nrg", "fair", "pwm"):
        np.testing.assert_allclose(tsecon.crps(y, ensemble=x, estimator=est), c[f"crps_{est}"], rtol=1e-12, atol=1e-13)
    for case in c["twcrps"].values():
        for est in ("nrg", "fair"):
            got = tsecon.crps(y, ensemble=x, estimator=est, lower=case["lower"], upper=case["upper"])
            np.testing.assert_allclose(got, case[est], rtol=1e-12, atol=1e-13)


def test_ensemble_log_score_and_midrank_pit():
    c = FIX["ensemble"]
    y, x = np.array(c["y"]), np.array(c["ensemble"])
    np.testing.assert_allclose(tsecon.log_score(y, ensemble=x), c["log_score_silverman"], rtol=1e-12, atol=1e-12)
    bw = np.array(c["bandwidth_given"])
    np.testing.assert_allclose(tsecon.log_score(y, ensemble=x, bandwidth=bw), c["log_score_given_bw"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(tsecon.pit(y, ensemble=x, randomize=False), c["pit_midrank"], rtol=0, atol=1e-15)
    u = tsecon.pit(y, ensemble=x, seed=7)
    assert np.all(u >= np.array(c["pit_bounds_lower"])) and np.all(u <= np.array(c["pit_bounds_upper"]))
    np.testing.assert_array_equal(u, tsecon.pit(y, ensemble=x, seed=7))
    assert not np.array_equal(u, tsecon.pit(y, ensemble=x, seed=8))


def test_quantile_and_interval_scores():
    c = FIX["quantile"]
    r = tsecon.quantile_score(np.array(c["y"]), np.array(c["quantiles"]), np.array(c["levels"]))
    np.testing.assert_allclose(r["scores"], c["scores_rearranged"], rtol=1e-12, atol=1e-14)
    assert r["crossings"] == c["crossings"] and r["rearranged"]
    assert r["crps_approx"] == pytest.approx(2 * r["mean"], rel=1e-15)
    raw = tsecon.quantile_score(np.array(c["y"]), np.array(c["quantiles"]), np.array(c["levels"]), rearrange=False)
    np.testing.assert_allclose(raw["scores"], c["scores_raw"], rtol=1e-12, atol=1e-14)
    for c in FIX["interval"]:
        r = tsecon.interval_score(np.array(c["y"]), np.array(c["lower"]), np.array(c["upper"]), c["alpha"])
        np.testing.assert_allclose(r["scores"], c["scores"], rtol=1e-12, atol=1e-13)
        for k in ("coverage", "mean_width", "n_below", "n_above", "lr_uc", "p_uc", "lr_cc", "p_cc"):
            assert r[k] == pytest.approx(c[k], rel=1e-10, abs=1e-12), k
        assert r["nominal"] == pytest.approx(1 - c["alpha"])


def test_pit_test_matches_the_goldens_and_switches_covariance_with_the_horizon():
    for c in FIX["pit_test"]:
        u = np.array(c["pit"])
        r = tsecon.pit_test(u, horizon=c["horizon"], bins=c["bins"])
        assert r["hist_counts"].tolist() == c["hist_counts"]
        assert r["berkowitz_stat"] == pytest.approx(c["berkowitz_stat"], rel=1e-9, abs=1e-9)
        assert r["n_clipped"] == c["n_clipped"]
        if c["horizon"] == 1:
            assert r["knuppel_covariance"] == "null" and r["knuppel_df_denom"] is None
            want = c["knuppel"]["uniform_4"]
        else:
            assert r["knuppel_covariance"] == "ewc" and np.isnan(r["berkowitz_rho"])
            want = c["knuppel"]["uniform_2"]
            assert r["knuppel_ewc_b"] == want["ewc_b"] and r["knuppel_df_denom"] == want["df_denom"]
        assert r["knuppel_stat"] == pytest.approx(want["stat"], rel=1e-9)
        assert r["knuppel_pvalue"] == pytest.approx(want["pvalue"], rel=1e-8, abs=1e-12)
        n4 = tsecon.pit_test(u, horizon=c["horizon"], transform="normal", moments=4)
        assert n4["knuppel_stat"] == pytest.approx(c["knuppel"]["normal_4"]["stat"], rel=1e-9)
        forced = tsecon.pit_test(u, horizon=c["horizon"], moments=4, ewc_b=9)
        assert forced["knuppel_covariance"] == "ewc"
        assert forced["knuppel_stat"] == pytest.approx(c["knuppel"]["uniform_4_ewc9"]["stat"], rel=1e-9)


def test_multivariate_scores():
    c = FIX["multivariate"]
    y, x, w = np.array(c["y"]), np.array(c["ensemble"]), np.array(c["weights"])
    np.testing.assert_allclose(tsecon.energy_score(y, x), c["energy_fair"], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(tsecon.energy_score(y, x, estimator="nrg"), c["energy_nrg"], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(tsecon.variogram_score(y, x), c["variogram_fair_p05"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        tsecon.variogram_score(y, x, p=1.0, weights=w, estimator="nrg"), c["variogram_nrg_p1_weighted"], rtol=1e-12, atol=1e-12
    )


def test_reliability_diagram_matches_sklearn_and_resamples_only_binary_problems():
    for c in FIX["reliability"]:
        f, y = np.array(c["forecast"]), np.array(c["outcome"])
        r = tsecon.reliability_diagram(f, y, n_boot=0)
        np.testing.assert_allclose(r["recalibrated"], c["recalibrated"], rtol=0, atol=1e-14)
        np.testing.assert_allclose(r["fitted"], c["fitted"], rtol=0, atol=1e-14)
        for k in ("score", "mcb", "dsc", "unc"):
            assert r[k] == pytest.approx(c[k], rel=1e-12, abs=1e-14), k
        assert r["score"] == pytest.approx(r["mcb"] - r["dsc"] + r["unc"], abs=1e-14)
        d = tsecon.reliability_diagram(f, y)
        assert d["n_boot"] == (1000 if d["binary"] else 0)
        if d["binary"]:
            assert 0 < d["mcb_pvalue"] <= 1
            assert np.all(d["band_lower"] <= d["band_upper"])
        else:
            assert np.isnan(d["mcb_pvalue"])
            with pytest.raises(ValueError, match="n_boot"):
                tsecon.reliability_diagram(f, y, n_boot=100)


@pytest.mark.parametrize(
    "call, match",
    [
        (lambda: tsecon.crps(np.zeros(3)), "loc= and scale="),
        (lambda: tsecon.crps(np.zeros(3), 0.0, 1.0, dist="cauchy"), "dist"),
        (lambda: tsecon.crps(np.zeros(3), 0.0, 1.0, dist="t"), "df="),
        (lambda: tsecon.crps(np.zeros(3), 0.0, 1.0, df=4.0), "df belongs"),
        (lambda: tsecon.crps(np.zeros(3), np.zeros(2), 1.0), "one value per"),
        (lambda: tsecon.crps(np.zeros(3), 0.0, 1.0, lower=0.0), "threshold"),
        (lambda: tsecon.crps(np.zeros(3), 0.0, 1.0, estimator="nrg"), "scored exactly"),
        (lambda: tsecon.crps(np.zeros(3), ensemble=np.zeros((3, 4)), estimator="mean"), "estimator"),
        (lambda: tsecon.crps(np.zeros(3), 0.0, ensemble=np.zeros((3, 4))), "loc"),
        (lambda: tsecon.crps(np.zeros(3), ensemble=np.zeros(4)), "2-D"),
        (lambda: tsecon.crps(np.zeros(3), np.zeros((3, 2)), np.ones((3, 2)), dist="normal"), "mixture"),
        (lambda: tsecon.crps(np.zeros(3), 0.0, 1.0, weights=np.ones(2)), "mixture weights"),
        (lambda: tsecon.crps(np.zeros(3), ensemble=np.zeros((3, 1))), "two members"),
        (lambda: tsecon.log_score(np.zeros(3), 0.0, 1.0, bandwidth=0.5), "bandwidth"),
        (lambda: tsecon.pit_test(np.full(20, 0.5), transform="logit"), "transform"),
        (lambda: tsecon.pit_test(np.linspace(0.01, 0.99, 20), moments=7), "moments"),
        (lambda: tsecon.pit_test(np.linspace(0.01, 0.99, 20), horizon=2, moments=4, ewc_b=3), "ewc_b"),
        (lambda: tsecon.pit_test(np.linspace(-0.1, 0.9, 20)), "PIT is a probability"),
        (lambda: tsecon.energy_score(np.zeros((3, 2)), np.zeros((3, 4, 2)), estimator="pwm"), "univariate"),
        (lambda: tsecon.variogram_score(np.zeros((3, 2)), np.zeros((3, 4, 2)), p=0.0), "order"),
        (lambda: tsecon.interval_score(np.zeros(3), -np.ones(3), np.ones(3), 1.5), "alpha"),
    ],
)
def test_misuse_is_refused_by_name(call, match):
    with pytest.raises((ValueError, TypeError), match=match):
        call()


def test_pit_of_a_calibrated_forecast_passes_and_a_narrow_one_fails():
    rng = np.random.default_rng(11)
    y = rng.standard_normal(400)
    good = tsecon.pit_test(tsecon.pit(y, 0.0, 1.0))
    bad = tsecon.pit_test(tsecon.pit(y, 0.0, 0.6))
    assert good["knuppel_pvalue"] > 0.05 and good["berkowitz_pvalue"] > 0.05
    assert bad["knuppel_pvalue"] < 1e-6 and bad["berkowitz_pvalue"] < 1e-6
