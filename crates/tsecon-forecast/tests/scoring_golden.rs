//! Golden tests for the probabilistic-forecast evaluation slice: proper
//! scores, PITs and calibration tests, multivariate scores, and the CORP
//! reliability diagram.
//!
//! Goldens come from `fixtures/scoring.json`
//! (`fixtures/generate_scoring_fixtures.py`): `scoringrules` 0.12 for every
//! score, with the CRPS closed forms additionally pinned to a numerical
//! integration of the CRPS definition (an independent leg); SciPy/NumPy
//! transcriptions for the PIT tests, cross-checked against statsmodels'
//! exact AR(1) MLE; scikit-learn's PAV for the reliability diagram.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use serde_json::Value;
use tsecon_forecast::{
    crps_ensemble, crps_mixture_normal, crps_parametric, energy_score, interval_score,
    log_score_ensemble, log_score_mixture_normal, log_score_parametric, pit_ensemble,
    pit_mixture_normal, pit_parametric, pit_test, quantile_score, reliability_diagram,
    variogram_score, EnsembleEstimator, FamilyParams, PitTestOptions, PitTransform,
    PredictiveFamily, ReliabilityOptions,
};

fn fixture() -> Value {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/scoring.json");
    let text = std::fs::read_to_string(path).expect("fixture file readable");
    serde_json::from_str(&text).expect("fixture is valid JSON")
}

fn v1(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap_or(f64::INFINITY))
        .collect()
}

fn v2(v: &Value) -> Vec<Vec<f64>> {
    v.as_array().unwrap().iter().map(v1).collect()
}

fn v3(v: &Value) -> Vec<Vec<Vec<f64>>> {
    v.as_array().unwrap().iter().map(v2).collect()
}

fn assert_close(got: &[f64], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        if w.is_infinite() {
            assert_eq!(g, w, "{what}[{i}]");
            continue;
        }
        let err = (g - w).abs() / w.abs().max(1.0);
        assert!(
            err <= tol,
            "{what}[{i}]: got {g}, want {w}, rel err {err:e}"
        );
    }
}

fn family(name: &str) -> PredictiveFamily {
    match name {
        "normal" => PredictiveFamily::Normal,
        "t" => PredictiveFamily::StudentT,
        "logistic" => PredictiveFamily::Logistic,
        "laplace" => PredictiveFamily::Laplace,
        "lognormal" => PredictiveFamily::LogNormal,
        other => panic!("unknown family {other}"),
    }
}

#[test]
fn parametric_crps_log_score_and_pit_match_scoringrules_and_quadrature() {
    let f = fixture();
    for (name, b) in f["parametric"].as_object().unwrap() {
        let y = v1(&b["y"]);
        let loc = v1(&b["loc"]);
        let scale = v1(&b["scale"]);
        let df = if b["df"].is_null() {
            None
        } else {
            Some(v1(&b["df"]))
        };
        let p = FamilyParams {
            loc: &loc,
            scale: &scale,
            df: df.as_deref(),
        };
        let fam = family(name);
        let crps = crps_parametric(&y, fam, &p).unwrap();
        // scoringrules' closed form where defined (the quadrature below the
        // lognormal support), and the CRPS definition integrated by quad.
        assert_close(&crps, &v1(&b["crps"]), 1e-12, &format!("{name} crps"));
        assert_close(
            &crps,
            &v1(&b["crps_quad"]),
            1e-11,
            &format!("{name} crps vs quad"),
        );
        if name == "normal" {
            assert_close(
                &crps,
                &v1(&b["crps_properscoring"]),
                1e-12,
                "normal crps vs properscoring",
            );
        }
        let ls = log_score_parametric(&y, fam, &p).unwrap();
        assert_close(
            &ls,
            &v1(&b["log_score"]),
            1e-12,
            &format!("{name} log score"),
        );
        assert_close(
            &ls,
            &v1(&b["neg_logpdf_scipy"]),
            1e-12,
            &format!("{name} log score vs scipy"),
        );
        let pit = pit_parametric(&y, fam, &p).unwrap();
        assert_close(&pit, &v1(&b["pit"]), 1e-13, &format!("{name} pit"));
    }
}

#[test]
fn mixture_crps_log_score_and_pit_match() {
    let f = fixture();
    let b = &f["mixture"];
    let y = v1(&b["y"]);
    let m = v2(&b["loc"]);
    let s = v2(&b["scale"]);
    let w = v2(&b["weights"]);
    let crps = crps_mixture_normal(&y, &m, &s, Some(&w)).unwrap();
    assert_close(&crps, &v1(&b["crps"]), 1e-12, "mixture crps");
    assert_close(&crps, &v1(&b["crps_quad"]), 1e-11, "mixture crps vs quad");
    let crps_eq = crps_mixture_normal(&y, &m, &s, None).unwrap();
    assert_close(
        &crps_eq,
        &v1(&b["crps_equal_weights"]),
        1e-12,
        "mixture crps, equal weights",
    );
    let ls = log_score_mixture_normal(&y, &m, &s, Some(&w)).unwrap();
    assert_close(&ls, &v1(&b["log_score"]), 1e-12, "mixture log score");
    assert_close(
        &ls,
        &v1(&b["log_score_logsumexp"]),
        1e-12,
        "mixture log score vs logsumexp",
    );
    let pit = pit_mixture_normal(&y, &m, &s, Some(&w)).unwrap();
    assert_close(&pit, &v1(&b["pit"]), 1e-13, "mixture pit");
}

#[test]
fn ensemble_crps_estimators_and_twcrps_match_scoringrules() {
    let f = fixture();
    let b = &f["ensemble"];
    let y = v1(&b["y"]);
    let x = v2(&b["ensemble"]);
    for (est, key) in [
        (EnsembleEstimator::Nrg, "crps_nrg"),
        (EnsembleEstimator::Fair, "crps_fair"),
        (EnsembleEstimator::Pwm, "crps_pwm"),
    ] {
        let got = crps_ensemble(&y, &x, est, None).unwrap();
        assert_close(&got, &v1(&b[key]), 1e-13, key);
    }
    let nrg = crps_ensemble(&y, &x, EnsembleEstimator::Nrg, None).unwrap();
    assert_close(
        &nrg,
        &v1(&b["crps_nrg_properscoring"]),
        1e-13,
        "nrg vs properscoring",
    );
    for (key, tw) in b["twcrps"].as_object().unwrap() {
        let lo = tw["lower"].as_f64().unwrap_or(f64::NEG_INFINITY);
        let hi = tw["upper"].as_f64().unwrap_or(f64::INFINITY);
        for (est, k2) in [
            (EnsembleEstimator::Nrg, "nrg"),
            (EnsembleEstimator::Fair, "fair"),
        ] {
            let got = crps_ensemble(&y, &x, est, Some((lo, hi))).unwrap();
            assert_close(&got, &v1(&tw[k2]), 1e-13, &format!("twcrps {key} {k2}"));
        }
    }
    let x1: Vec<Vec<f64>> = x.iter().map(|r| r[..1].to_vec()).collect();
    let got = crps_ensemble(&y, &x1, EnsembleEstimator::Nrg, None).unwrap();
    assert_close(
        &got,
        &v1(&b["crps_nrg_m1"]),
        1e-15,
        "single member = absolute error",
    );
    let x2: Vec<Vec<f64>> = x.iter().map(|r| r[..2].to_vec()).collect();
    let got = crps_ensemble(&y, &x2, EnsembleEstimator::Fair, None).unwrap();
    assert_close(&got, &v1(&b["crps_fair_m2"]), 1e-14, "two-member fair");
    assert!(crps_ensemble(&y, &x1, EnsembleEstimator::Fair, None).is_err());
}

#[test]
fn ensemble_log_score_and_rank_pit_match() {
    let f = fixture();
    let b = &f["ensemble"];
    let y = v1(&b["y"]);
    let x = v2(&b["ensemble"]);
    let (ls, bw) = log_score_ensemble(&y, &x, None).unwrap();
    assert_close(
        &bw,
        &v1(&b["bandwidth_silverman"]),
        1e-13,
        "silverman bandwidth",
    );
    assert_close(&ls, &v1(&b["log_score_silverman"]), 1e-12, "kde log score");
    let given = v1(&b["bandwidth_given"]);
    let (ls2, bw2) = log_score_ensemble(&y, &x, Some(&given)).unwrap();
    assert_eq!(bw2, given);
    assert_close(
        &ls2,
        &v1(&b["log_score_given_bw"]),
        1e-12,
        "kde log score, given bw",
    );
    assert_close(
        &ls2,
        &v1(&b["log_score_given_bw_logsumexp"]),
        1e-12,
        "kde vs logsumexp",
    );

    let mid = pit_ensemble(&y, &x, false, 0).unwrap();
    assert_close(&mid, &v1(&b["pit_midrank"]), 1e-15, "midrank pit");
    let rnd = pit_ensemble(&y, &x, true, 7).unwrap();
    let (lo, hi) = (v1(&b["pit_bounds_lower"]), v1(&b["pit_bounds_upper"]));
    for i in 0..y.len() {
        assert!(
            rnd[i] >= lo[i] && rnd[i] < hi[i],
            "randomised pit {i} outside its rank cell"
        );
    }
    assert_eq!(
        rnd,
        pit_ensemble(&y, &x, true, 7).unwrap(),
        "seeded pit reproduces"
    );
}

#[test]
fn quantile_score_matches_with_and_without_rearrangement() {
    let f = fixture();
    let b = &f["quantile"];
    let y = v1(&b["y"]);
    let q = v2(&b["quantiles"]);
    let levels = v1(&b["levels"]);
    let r = quantile_score(&y, &q, &levels, true).unwrap();
    let want = v2(&b["scores_rearranged"]);
    for (g, w) in r.scores.iter().zip(want.iter()) {
        assert_close(g, w, 1e-14, "rearranged pinball");
    }
    assert!((r.mean - b["mean_rearranged"].as_f64().unwrap()).abs() < 1e-14);
    assert_close(
        &r.mean_by_level,
        &v1(&b["mean_by_level_rearranged"]),
        1e-14,
        "by level",
    );
    assert_close(&r.hit_rate, &v1(&b["hit_rate_rearranged"]), 0.0, "hit rate");
    assert_eq!(r.crossings as u64, b["crossings"].as_u64().unwrap());
    assert!((r.crps_approx - 2.0 * r.mean).abs() == 0.0);
    let raw = quantile_score(&y, &q, &levels, false).unwrap();
    let want = v2(&b["scores_raw"]);
    for (g, w) in raw.scores.iter().zip(want.iter()) {
        assert_close(g, w, 1e-14, "raw pinball");
    }
    // Rearrangement never increases the loss (Chernozhukov et al. 2010).
    assert!(r.mean <= raw.mean + 1e-15);
}

#[test]
fn interval_score_and_coverage_tests_match() {
    let f = fixture();
    for c in f["interval"].as_array().unwrap() {
        let r = interval_score(
            &v1(&c["y"]),
            &v1(&c["lower"]),
            &v1(&c["upper"]),
            c["alpha"].as_f64().unwrap(),
        )
        .unwrap();
        assert_close(&r.scores, &v1(&c["scores"]), 1e-14, "interval score");
        for (got, key, tol) in [
            (r.mean, "mean", 1e-13),
            (r.coverage, "coverage", 0.0),
            (r.mean_width, "mean_width", 1e-13),
            (r.lr_uc, "lr_uc", 1e-12),
            (r.p_uc, "p_uc", 1e-12),
            (r.lr_ind, "lr_ind", 1e-12),
            (r.p_ind, "p_ind", 1e-12),
            (r.lr_cc, "lr_cc", 1e-12),
            (r.p_cc, "p_cc", 1e-12),
        ] {
            let w = c[key].as_f64().unwrap();
            assert!(
                (got - w).abs() <= tol * w.abs().max(1.0),
                "{key}: {got} vs {w}"
            );
        }
        assert_eq!(r.n_below as u64, c["n_below"].as_u64().unwrap());
        assert_eq!(r.n_above as u64, c["n_above"].as_u64().unwrap());
    }
}

#[test]
fn pit_tests_match_the_transcriptions_and_statsmodels() {
    let f = fixture();
    for c in f["pit_test"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let pit = v1(&c["pit"]);
        let horizon = c["horizon"].as_u64().unwrap() as usize;
        let base = PitTestOptions {
            horizon,
            bins: c["bins"].as_u64().unwrap() as usize,
            ..PitTestOptions::default()
        };
        let r = pit_test(&pit, &base).unwrap();
        let counts: Vec<u64> = r.hist_counts.iter().map(|&v| v as u64).collect();
        let want: Vec<u64> = c["hist_counts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(counts, want, "{name} histogram");
        assert!((r.hist_stat - c["hist_stat"].as_f64().unwrap()).abs() < 1e-11);
        assert!((r.hist_pvalue - c["hist_pvalue"].as_f64().unwrap()).abs() < 1e-12);
        assert_eq!(
            r.n_clipped as u64,
            c["n_clipped"].as_u64().unwrap(),
            "{name} clipped"
        );
        assert_eq!(r.berkowitz_df as u64, c["berkowitz_df"].as_u64().unwrap());
        // The scipy profile maximisation and ours both converge to 1e-12 in
        // rho; the likelihood is flat at the top, so the LR agrees tighter
        // than rho does.
        for (got, key, tol) in [
            (r.berkowitz_stat, "berkowitz_stat", 1e-9),
            (r.berkowitz_pvalue, "berkowitz_pvalue", 1e-9),
            (r.berkowitz_mu, "berkowitz_mu", 1e-7),
            (r.berkowitz_sigma, "berkowitz_sigma", 1e-8),
            (r.berkowitz_loglik, "berkowitz_loglik", 1e-11),
        ] {
            let w = c[key].as_f64().unwrap();
            assert!(
                (got - w).abs() <= tol * w.abs().max(1.0),
                "{name} {key}: {got} vs {w}"
            );
        }
        if horizon == 1 {
            let rho = c["berkowitz_rho"].as_f64().unwrap();
            assert!((r.berkowitz_rho - rho).abs() < 1e-7, "{name} rho");
            let ind = c["berkowitz_ind_stat"].as_f64().unwrap();
            assert!(
                (r.berkowitz_ind_stat - ind).abs() < 1e-9 * ind.max(1.0),
                "{name} ind"
            );
            // statsmodels' state-space exact MLE: a different code path and
            // an iterative optimizer that stops short. Match or beat its
            // likelihood (measured: ours is higher by 0.8e-8 to 5.6e-8 on
            // these four cases), and agree on the parameters to the
            // precision its stopping rule leaves (rho 5e-6, sigma^2 3e-5).
            let llf = c["statsmodels_llf"].as_f64().unwrap();
            assert!(
                r.berkowitz_loglik >= llf - 1e-10,
                "{name}: below statsmodels' optimum"
            );
            assert!(r.berkowitz_loglik - llf < 1e-6, "{name} vs statsmodels llf");
            assert!((r.berkowitz_rho - c["statsmodels_ar"].as_f64().unwrap()).abs() < 1e-4);
            let s2 = c["statsmodels_sigma2"].as_f64().unwrap();
            assert!((r.berkowitz_sigma.powi(2) - s2).abs() < 1e-4 * s2);
        } else {
            assert!(r.berkowitz_rho.is_nan() && r.berkowitz_ind_stat.is_nan());
        }
        for (key, kc) in c["knuppel"].as_object().unwrap() {
            let (transform, moments) = if key.starts_with("normal") {
                (PitTransform::Normal, key[7..].parse::<usize>().unwrap())
            } else if key == "uniform_4_ewc9" {
                (PitTransform::Uniform, 4)
            } else {
                (PitTransform::Uniform, key[8..].parse::<usize>().unwrap())
            };
            let want_b = kc["ewc_b"].as_u64().map(|b| b as usize);
            let want_d2 = kc["df_denom"].as_u64().map(|b| b as usize);
            let opts = PitTestOptions {
                transform,
                moments: Some(moments),
                ewc_b: if key == "uniform_4_ewc9" {
                    Some(9)
                } else {
                    None
                },
                ..base
            };
            let k = pit_test(&pit, &opts).unwrap();
            assert_eq!(k.knuppel_ewc_b, want_b, "{name} {key} default B");
            assert_eq!(k.knuppel_df_denom, want_d2, "{name} {key} denominator df");
            let ws = kc["stat"].as_f64().unwrap();
            assert!(
                (k.knuppel_stat - ws).abs() < 1e-9 * ws.max(1.0),
                "{name} {key} stat"
            );
            assert!((k.knuppel_pvalue - kc["pvalue"].as_f64().unwrap()).abs() < 1e-10);
            assert_close(&k.knuppel_moments, &v1(&kc["moments"]), 1e-12, "moments");
            assert_close(&k.knuppel_target, &v1(&kc["target"]), 0.0, "target");
        }
        // The default moment count: 4 at one step, 2 at longer horizons.
        let dkey = if horizon == 1 {
            "uniform_4"
        } else {
            "uniform_2"
        };
        let ws = c["knuppel"][dkey]["stat"].as_f64().unwrap();
        assert_eq!(r.knuppel_df, if horizon == 1 { 4 } else { 2 }, "{name}");
        assert!(
            (r.knuppel_stat - ws).abs() < 1e-9 * ws.max(1.0),
            "{name} default"
        );
    }
}

#[test]
fn energy_and_variogram_scores_match_scoringrules() {
    let f = fixture();
    let b = &f["multivariate"];
    let y = v2(&b["y"]);
    let x = v3(&b["ensemble"]);
    let w = v2(&b["weights"]);
    for (est, k) in [
        (EnsembleEstimator::Nrg, "nrg"),
        (EnsembleEstimator::Fair, "fair"),
    ] {
        let es = energy_score(&y, &x, est).unwrap();
        assert_close(&es, &v1(&b[&format!("energy_{k}")]), 1e-13, "energy");
        let vs = variogram_score(&y, &x, 0.5, None, est).unwrap();
        assert_close(
            &vs,
            &v1(&b[&format!("variogram_{k}_p05")]),
            1e-12,
            "variogram p=0.5",
        );
        let vs = variogram_score(&y, &x, 1.0, Some(&w), est).unwrap();
        assert_close(
            &vs,
            &v1(&b[&format!("variogram_{k}_p1_weighted")]),
            1e-12,
            "variogram weighted",
        );
    }
}

#[test]
fn reliability_diagram_matches_sklearn_pav_and_the_decomposition() {
    let f = fixture();
    for c in f["reliability"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let fc = v1(&c["forecast"]);
        let y = v1(&c["outcome"]);
        let opts = ReliabilityOptions {
            n_boot: 0,
            level: 0.9,
            seed: 0,
        };
        let r = reliability_diagram(&fc, &y, &opts).unwrap();
        assert_close(&r.x, &v1(&c["x"]), 0.0, "distinct forecasts");
        assert_close(&r.recalibrated, &v1(&c["recalibrated"]), 1e-13, "pav");
        assert_close(&r.fitted, &v1(&c["fitted"]), 1e-13, "pav per observation");
        for (got, key) in [
            (r.score, "score"),
            (r.mcb, "mcb"),
            (r.dsc, "dsc"),
            (r.unc, "unc"),
        ] {
            let w = c[key].as_f64().unwrap();
            assert!((got - w).abs() < 1e-13, "{name} {key}: {got} vs {w}");
        }
        assert!((r.score - (r.mcb - r.dsc + r.unc)).abs() < 1e-14);
        assert_eq!(r.binary, name == "binary");
        assert!(r.mcb_pvalue.is_nan() && r.band_lower.iter().all(|v| v.is_nan()));
    }
}
