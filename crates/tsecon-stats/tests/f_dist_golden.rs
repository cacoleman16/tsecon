//! Golden-value tests for the F p-value helpers [`f_sf`] and [`f_cdf`]
//! against `fixtures/f_dist.json` (SciPy 1.17.1 `scipy.stats.f.sf` /
//! `scipy.stats.f.cdf`; see `fixtures/generate_f_dist_fixtures.py`), plus the
//! edge-case contract every crate that refers a statistic to `F(d1, d2)`
//! relies on.
//!
//! Tolerances, measured on this grid (and cross-checked against mpmath at 60
//! digits, which agrees with the SciPy reference wherever the two are
//! compared below):
//!
//! * **Small tail** (the function's value `<= 1/2`), relative: `1e-12`
//!   (measured max `1.9e-13`, at `F(4, 1000)`), down to `sf = 1e-200` and
//!   `cdf = 1e-100`. The exception is the large-df case `F(3, 1e5)`: `1e-9`
//!   (measured `2.7e-10`). There the incomplete beta's prefactor
//!   `ln Γ(a+b) - ln Γ(a) - ln Γ(b) + ...` cancels terms of size `~5e5`, so
//!   it loses about that many ulps.
//! * **Large tail** (value `> 1/2`), absolute, against 1 minus SciPy's
//!   *small* tail. SciPy evaluates the small tail accurately, but its large
//!   tail can round: at `F(1, 1)`, `f.sf` is exactly 1 at `x = 2.5e-20` and
//!   `f.cdf` exactly 1 at `x = 4e19`, each `1e-10` from the truth. The
//!   tolerance is the small-tail one, plus, for [`f_sf`] only, the
//!   conditioning slack of [`sf_near_one_slack`].

use serde_json::Value;
use tsecon_stats::{f_cdf, f_sf, StatsError};

fn fixture() -> Value {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/f_dist.json");
    let text = std::fs::read_to_string(path).expect("fixture file readable");
    serde_json::from_str(&text).expect("fixture is valid JSON")
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}

/// One `(d1, d2)` block of the fixture: the statistics and SciPy's two tails.
struct Case {
    d1: f64,
    d2: f64,
    x: Vec<f64>,
    sf: Vec<f64>,
    cdf: Vec<f64>,
}

fn cases(block: &Value) -> Vec<Case> {
    block
        .as_array()
        .expect("array of cases")
        .iter()
        .map(|c| {
            let case = Case {
                d1: c["d1"].as_f64().expect("d1"),
                d2: c["d2"].as_f64().expect("d2"),
                x: f64s(&c["x"]),
                sf: f64s(&c["sf"]),
                cdf: f64s(&c["cdf"]),
            };
            assert!(case.x.len() == case.sf.len() && case.x.len() == case.cdf.len());
            case
        })
        .collect()
}

/// Relative tolerance of a small tail; see the module docs for the measured
/// errors behind both values.
fn small_tail_rtol(d1: f64, d2: f64) -> f64 {
    if d1 + d2 > 10_000.0 {
        1e-9
    } else {
        1e-12
    }
}

/// The extra absolute error [`f_sf`] carries where its value is near 1. It
/// forms its incomplete-beta argument `z = d2 / (d2 + d1 x)` in double
/// precision, so `1 - z` carries a relative error of about `eps / (1 - z)`,
/// which the complement `cdf ~ (1 - z)^(d1/2)` magnifies to about
/// `(d1/2) cdf eps / (1 - z)`. It is never more than `cdf` itself: once `z`
/// rounds to exactly 1, so does `f_sf`. On this grid, outside the large-df
/// case (whose `1e-9` base tolerance covers it), the measured error reaches
/// at most 0.4 of this bound. The largest is `1.05e-8`, at `F(0.5, 3)`,
/// `x = 3.5e-12`, where the p-value is 0.999. The expression is the one the
/// per-crate copies used, kept so that no existing p-value moved.
fn sf_near_one_slack(d1: f64, d2: f64, x: f64, cdf: f64) -> f64 {
    let one_minus_z = d1 * x / (d2 + d1 * x);
    (0.5 * d1 * cdf * f64::EPSILON / one_minus_z).min(cdf)
}

fn assert_rel(actual: f64, expected: f64, rtol: f64, ctx: &str) {
    let rel = ((actual - expected) / expected).abs();
    assert!(
        rel <= rtol,
        "{ctx}: actual {actual:e}, expected {expected:e}, rel err {rel:e} > {rtol:e}"
    );
}

fn assert_abs(actual: f64, expected: f64, atol: f64, ctx: &str) {
    let err = (actual - expected).abs();
    assert!(
        err <= atol,
        "{ctx}: actual {actual}, expected {expected}, abs err {err:e} > {atol:e}"
    );
}

#[test]
fn f_sf_matches_scipy() {
    let fx = fixture();
    let mut checked_small = 0;
    for c in cases(&fx["cases"]) {
        let rtol = small_tail_rtol(c.d1, c.d2);
        for i in 0..c.x.len() {
            let (x, sf, cdf) = (c.x[i], c.sf[i], c.cdf[i]);
            let got = f_sf(x, c.d1, c.d2).expect("valid arguments");
            let ctx = format!("f_sf({x:e}; {}, {})", c.d1, c.d2);
            if sf <= 0.5 {
                assert_rel(got, sf, rtol, &ctx);
                checked_small += 1;
            } else {
                let atol = rtol + sf_near_one_slack(c.d1, c.d2, x, cdf);
                assert_abs(got, 1.0 - cdf, atol, &ctx);
            }
        }
    }
    assert!(
        checked_small > 150,
        "only {checked_small} upper-tail points"
    );
}

#[test]
fn f_cdf_matches_scipy() {
    let fx = fixture();
    let mut checked_small = 0;
    for c in cases(&fx["cases"]) {
        let rtol = small_tail_rtol(c.d1, c.d2);
        for i in 0..c.x.len() {
            let (x, sf, cdf) = (c.x[i], c.sf[i], c.cdf[i]);
            let got = f_cdf(x, c.d1, c.d2).expect("valid arguments");
            let ctx = format!("f_cdf({x:e}; {}, {})", c.d1, c.d2);
            if cdf <= 0.5 {
                assert_rel(got, cdf, rtol, &ctx);
                checked_small += 1;
            } else {
                assert_abs(got, 1.0 - sf, rtol, &ctx);
            }
        }
    }
    assert!(
        checked_small > 100,
        "only {checked_small} lower-tail points"
    );
}

/// The grid must keep reaching the tails it exists to pin: a regenerated
/// fixture that silently lost its tiny p-values would still pass the value
/// checks above.
#[test]
fn fixture_reaches_tiny_tail_probabilities() {
    let fx = fixture();
    let all = cases(&fx["cases"]);
    let min_sf = all
        .iter()
        .flat_map(|c| c.sf.iter().copied())
        .fold(f64::INFINITY, f64::min);
    let min_cdf = all
        .iter()
        .flat_map(|c| c.cdf.iter().copied())
        .fold(f64::INFINITY, f64::min);
    assert!(min_sf <= 1e-199, "smallest sf in the fixture is {min_sf:e}");
    assert!(
        min_cdf <= 1e-99,
        "smallest cdf in the fixture is {min_cdf:e}"
    );
}

/// At `x = 0` and negative `x` both helpers agree with SciPy exactly:
/// `sf = 1`, `cdf = 0`.
#[test]
fn non_positive_statistics_match_scipy_exactly() {
    let fx = fixture();
    for c in cases(&fx["edges"]) {
        for i in 0..c.x.len() {
            let x = c.x[i];
            assert_eq!(f_sf(x, c.d1, c.d2), Ok(c.sf[i]), "f_sf({x:e})");
            assert_eq!(f_cdf(x, c.d1, c.d2), Ok(c.cdf[i]), "f_cdf({x:e})");
            assert_eq!(c.sf[i], 1.0);
            assert_eq!(c.cdf[i], 0.0);
        }
    }
    // -inf is a non-positive statistic too (JSON cannot store it).
    assert_eq!(f_sf(f64::NEG_INFINITY, 2.0, 100.0), Ok(1.0));
    assert_eq!(f_cdf(f64::NEG_INFINITY, 2.0, 100.0), Ok(0.0));
}

/// A statistic of `+inf` is a p-value of exactly 0, not an error and not 1.
#[test]
fn infinite_statistic_is_a_zero_p_value() {
    for (d1, d2) in [(1.0, 1.0), (2.0, 100.0), (0.5, 3.0), (30.0, 200.0)] {
        assert_eq!(f_sf(f64::INFINITY, d1, d2), Ok(0.0));
        assert_eq!(f_cdf(f64::INFINITY, d1, d2), Ok(1.0));
    }
}

/// A finite statistic whose `d1 x` overflows still has a CDF of 1. `f_cdf`
/// branches on the upper-tail argument `z = d2 / (d2 + d1 x)`, which is then
/// exactly 0, rather than on `w = d1 x / (d2 + d1 x)`, which would be NaN.
#[test]
fn f_cdf_survives_an_overflowing_statistic() {
    assert_eq!(f_cdf(1e308, 30.0, 1.0), Ok(1.0));
    assert_eq!(f_cdf(f64::MAX, 2.0, 100.0), Ok(1.0));
}

/// NaN is an error, never a p-value of 1: a broken statistic must not come
/// back dressed as "no evidence against the null". The error is
/// `Domain { name: "x" }`, the contract the consuming crates map to their own
/// "non-finite statistic" errors.
#[test]
fn nan_statistic_is_an_error() {
    for f in [f_sf, f_cdf] {
        let err = f(f64::NAN, 2.0, 100.0).expect_err("NaN statistic");
        assert!(
            matches!(err, StatsError::Domain { name: "x", value, .. } if value.is_nan()),
            "{err:?}"
        );
    }
}

/// Degrees of freedom must be finite and positive, and they are checked
/// before the statistic, so no short-circuit (`x <= 0`, `x = inf`, NaN) can
/// return a value for an undefined distribution.
#[test]
fn invalid_degrees_of_freedom_are_errors() {
    let bad = [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
    for f in [f_sf, f_cdf] {
        for &d in &bad {
            for x in [2.0, 0.0, -1.0, f64::INFINITY, f64::NAN] {
                let e1 = f(x, d, 10.0).expect_err("invalid d1");
                assert!(
                    matches!(e1, StatsError::InvalidParameter { name: "d1", .. }),
                    "d1 = {d}, x = {x}: {e1:?}"
                );
                let e2 = f(x, 3.0, d).expect_err("invalid d2");
                assert!(
                    matches!(e2, StatsError::InvalidParameter { name: "d2", .. }),
                    "d2 = {d}, x = {x}: {e2:?}"
                );
            }
        }
    }
}
