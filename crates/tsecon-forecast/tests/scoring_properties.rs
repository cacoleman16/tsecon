//! Seeded Monte Carlo properties of the probabilistic-evaluation slice: the
//! size and power of the PIT tests at one and several steps, the bias of the
//! `nrg` ensemble CRPS that the `fair` estimator removes, the size of the
//! CORP calibration test, and thread-count invariance. The rates printed
//! here (`--nocapture`) are the ones the forecasting model card quotes.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use tsecon_forecast::{
    crps_ensemble, crps_parametric, energy_score, pit_test, quantile_score, reliability_diagram,
    EnsembleEstimator, FamilyParams, PitTestOptions, PredictiveFamily, ReliabilityOptions,
};
use tsecon_rng::Stream;
use tsecon_stats::special::inv_norm_cdf;

fn normals(st: &mut Stream, n: usize) -> Vec<f64> {
    (0..n)
        .map(|_| {
            let u = st.uniform_f64().max(1e-300);
            inv_norm_cdf(u).unwrap()
        })
        .collect()
}

fn phi(z: f64) -> f64 {
    0.5 * tsecon_stats::special::erfc(-z / std::f64::consts::SQRT_2)
}

/// Rejection rates at 5% of (histogram, Berkowitz, Knüppel) over `reps`
/// PIT sequences from `gen`.
fn rates(
    reps: usize,
    seed: u64,
    opts: &PitTestOptions,
    gen: impl Fn(&mut Stream) -> Vec<f64>,
) -> (f64, f64, f64) {
    let (mut h, mut b, mut k) = (0usize, 0usize, 0usize);
    for r in 0..reps {
        let mut st = Stream::substream(seed, r as u32);
        let u = gen(&mut st);
        let t = pit_test(&u, opts).unwrap();
        h += usize::from(t.hist_pvalue < 0.05);
        b += usize::from(t.berkowitz_pvalue < 0.05);
        k += usize::from(t.knuppel_pvalue < 0.05);
    }
    let f = reps as f64;
    (h as f64 / f, b as f64 / f, k as f64 / f)
}

#[test]
fn pit_tests_hold_size_at_one_step_and_detect_a_too_narrow_forecast() {
    let n = 200;
    let reps = 2000;
    let opts = PitTestOptions::default();
    let (h, b, k) = rates(reps, 11, &opts, |st| {
        normals(st, n).into_iter().map(phi).collect()
    });
    println!("h=1 null, n={n}: hist {h:.4}, Berkowitz LR3 {b:.4}, Knuppel {k:.4}");
    for (name, r) in [("hist", h), ("berkowitz", b), ("knuppel", k)] {
        assert!((0.03..=0.075).contains(&r), "{name} size {r}");
    }
    // A forecast whose spread is 30% too small: z = 1.3 * N(0, 1).
    let (h, b, k) = rates(1000, 12, &opts, |st| {
        normals(st, n).into_iter().map(|z| phi(1.3 * z)).collect()
    });
    println!("h=1 too narrow (x1.3), n={n}: hist {h:.4}, Berkowitz {b:.4}, Knuppel {k:.4}");
    assert!(b > 0.8 && k > 0.5, "power: Berkowitz {b}, Knuppel {k}");
}

#[test]
fn knuppel_holds_size_at_four_steps_where_the_iid_tests_do_not() {
    // Overlapping 4-step PITs: z_t = (e_t + e_{t-1} + e_{t-2} + e_{t-3}) / 2,
    // exactly N(0, 1) marginally but MA(3)-dependent, as under the null of a
    // correct 4-step forecast.
    let reps = 2000;
    let opts = PitTestOptions {
        horizon: 4,
        ..PitTestOptions::default()
    };
    let gen = |n: usize, scale: f64| {
        move |st: &mut Stream| {
            let e = normals(st, n + 3);
            (0..n)
                .map(|t| phi(scale * (e[t] + e[t + 1] + e[t + 2] + e[t + 3]) / 2.0))
                .collect::<Vec<f64>>()
        }
    };
    let (h, b, k) = rates(reps, 21, &opts, gen(200, 1.0));
    println!("h=4 null, n=200: hist {h:.4}, Berkowitz LR2 {b:.4}, Knuppel (EWC, R=2) {k:.4}");
    assert!(
        h > 0.2 && b > 0.3,
        "the iid tests over-reject at h=4: {h}, {b}"
    );
    // The fixed-b EWC reference leaves a residual over-rejection at n = 200
    // (measured 0.08 in the NumPy prototype) that shrinks with n.
    assert!(k < 0.11, "Knuppel at h=4, n=200: {k}");
    let (_, _, k400) = rates(reps, 22, &opts, gen(400, 1.0));
    println!("h=4 null, n=400: Knuppel (EWC, R=2) {k400:.4}");
    assert!(k400 < 0.085, "Knuppel at h=4, n=400: {k400}");
    // Four moments cost denominator degrees of freedom: worse size.
    let r4 = PitTestOptions {
        moments: Some(4),
        ..opts
    };
    let (_, _, k4) = rates(reps, 21, &r4, gen(200, 1.0));
    println!("h=4 null, n=200: Knuppel (EWC, R=4) {k4:.4}");
    // Power against a forecast whose spread is 30% too small.
    let (_, _, kp) = rates(1000, 23, &opts, gen(200, 1.3));
    let (_, _, kp4) = rates(1000, 23, &r4, gen(200, 1.3));
    println!("h=4 too narrow (x1.3), n=200: Knuppel R=2 {kp:.4}, R=4 {kp4:.4}");
    assert!(kp > 0.3, "power {kp}");
}

#[test]
fn fair_crps_removes_the_small_ensemble_bias_of_nrg() {
    // Draws from the predictive N(0, 1) itself, scored at y ~ N(0, 1): the
    // fair estimator is unbiased for the closed-form CRPS, nrg exceeds it by
    // E|X - X'| / (2m) = 1/(m sqrt(pi)).
    let (n, m) = (4000, 5);
    let mut st = Stream::new(31);
    let y = normals(&mut st, n);
    let ens: Vec<Vec<f64>> = (0..n).map(|_| normals(&mut st, m)).collect();
    let zeros = vec![0.0; n];
    let ones = vec![1.0; n];
    let exact = crps_parametric(
        &y,
        PredictiveFamily::Normal,
        &FamilyParams {
            loc: &zeros,
            scale: &ones,
            df: None,
        },
    )
    .unwrap();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let e = mean(&exact);
    let fair = mean(&crps_ensemble(&y, &ens, EnsembleEstimator::Fair, None).unwrap());
    let nrg = mean(&crps_ensemble(&y, &ens, EnsembleEstimator::Nrg, None).unwrap());
    let bias = 1.0 / (m as f64 * std::f64::consts::PI.sqrt());
    println!("m={m}: exact {e:.4}, fair {fair:.4}, nrg {nrg:.4}, theory nrg bias {bias:.4}");
    assert!((fair - e).abs() < 0.02, "fair {fair} vs {e}");
    assert!((nrg - e - bias).abs() < 0.02, "nrg bias {}", nrg - e);
}

#[test]
fn corp_calibration_test_holds_its_size_and_detects_overconfidence() {
    let (n, reps) = (300, 400);
    let mut rej = 0usize;
    let mut rej_bad = 0usize;
    for r in 0..reps {
        let mut st = Stream::substream(41, r as u32);
        let p: Vec<f64> = (0..n).map(|_| 0.05 + 0.9 * st.uniform_f64()).collect();
        let y: Vec<f64> = p
            .iter()
            .map(|&pi| if st.uniform_f64() < pi { 1.0 } else { 0.0 })
            .collect();
        let opts = ReliabilityOptions {
            n_boot: 199,
            level: 0.9,
            seed: r as u64,
        };
        let res = reliability_diagram(&p, &y, &opts).unwrap();
        rej += usize::from(res.mcb_pvalue < 0.05);
        // The same outcomes, forecast overconfidently: p pushed to the ends.
        let bad: Vec<f64> = p
            .iter()
            .map(|&pi| (0.5 + 1.6 * (pi - 0.5)).clamp(0.0, 1.0))
            .collect();
        let res = reliability_diagram(&bad, &y, &opts).unwrap();
        rej_bad += usize::from(res.mcb_pvalue < 0.05);
    }
    let (size, power) = (rej as f64 / reps as f64, rej_bad as f64 / reps as f64);
    println!("CORP MCB test, n={n}: size {size:.4}, power (x1.6 overconfident) {power:.4}");
    assert!((0.02..=0.09).contains(&size), "size {size}");
    assert!(power > 0.8, "power {power}");
}

#[test]
fn rearrangement_never_increases_the_quantile_score() {
    let levels = [0.1, 0.3, 0.5, 0.7, 0.9];
    let mut st = Stream::new(51);
    for _ in 0..200 {
        let y = normals(&mut st, 20);
        let q: Vec<Vec<f64>> = (0..20).map(|_| normals(&mut st, 5)).collect();
        let raw = quantile_score(&y, &q, &levels, false).unwrap();
        let fixed = quantile_score(&y, &q, &levels, true).unwrap();
        for (a, b) in raw.scores.iter().zip(fixed.scores.iter()) {
            assert!(b.iter().sum::<f64>() <= a.iter().sum::<f64>() + 1e-12);
        }
    }
}

#[test]
fn parallel_scores_are_bit_identical_at_any_thread_count() {
    let mut st = Stream::new(61);
    let (n, m, d) = (40, 30, 3);
    let y: Vec<Vec<f64>> = (0..n).map(|_| normals(&mut st, d)).collect();
    let x: Vec<Vec<Vec<f64>>> = (0..n)
        .map(|_| (0..m).map(|_| normals(&mut st, d)).collect())
        .collect();
    let p: Vec<f64> = (0..300).map(|_| st.uniform_f64()).collect();
    let yb: Vec<f64> = p
        .iter()
        .map(|&pi| if st.uniform_f64() < pi { 1.0 } else { 0.0 })
        .collect();
    let opts = ReliabilityOptions {
        n_boot: 300,
        level: 0.9,
        seed: 5,
    };
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let es = energy_score(&y, &x, EnsembleEstimator::Fair).unwrap();
            let rd = reliability_diagram(&p, &yb, &opts).unwrap();
            (es, rd.band_lower, rd.band_upper, rd.mcb_pvalue)
        })
    };
    let a = run(1);
    let b = run(4);
    assert_eq!(a.0, b.0);
    assert_eq!(a.1, b.1);
    assert_eq!(a.2, b.2);
    assert_eq!(a.3.to_bits(), b.3.to_bits());
}
