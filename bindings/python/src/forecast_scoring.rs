//! Python bindings for the probabilistic-forecast evaluation slice of
//! `tsecon-forecast`: proper scores (`crps`, `log_score`, `quantile_score`,
//! `interval_score`, `energy_score`, `variogram_score`), calibration (`pit`,
//! `pit_test`) and the CORP `reliability_diagram`. Registered into `_core`
//! through [`register`].

use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::{to_py, vec1};
use tsecon_forecast::{
    EnsembleEstimator, FamilyParams, PitTestOptions, PitTransform, PredictiveFamily,
    ReliabilityOptions,
};

fn type_name(obj: &Bound<'_, PyAny>) -> String {
    obj.get_type()
        .name()
        .map(|s| s.to_string())
        .unwrap_or_default()
}

/// A per-outcome parameter: a scalar (broadcast to all `n` outcomes) or a
/// length-`n` 1-D array / sequence.
fn per_outcome(callable: &str, name: &str, obj: &Bound<'_, PyAny>, n: usize) -> PyResult<Vec<f64>> {
    if let Ok(v) = obj.extract::<f64>() {
        return Ok(vec![v; n]);
    }
    let v = if let Ok(a) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        vec1(&a)
    } else if let Ok(v) = obj.extract::<Vec<f64>>() {
        v
    } else {
        return Err(PyTypeError::new_err(format!(
            "{callable}: {name} must be a float (one value for every outcome) or a 1-D array \
             with one value per outcome; got {}",
            type_name(obj)
        )));
    };
    if v.len() != n {
        return Err(PyValueError::new_err(format!(
            "{callable}: {name} has {} values but y has {n} outcomes; pass one value per \
             outcome or a single float",
            v.len()
        )));
    }
    Ok(v)
}

/// A 2-D array (or a list of equal-length lists) as rows; `None` when the
/// object is not two-dimensional.
fn try_rows(obj: &Bound<'_, PyAny>) -> Option<Vec<Vec<f64>>> {
    if let Ok(a) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let v = a.as_array();
        return Some(v.rows().into_iter().map(|r| r.to_vec()).collect());
    }
    if obj.extract::<f64>().is_ok() || obj.extract::<PyReadonlyArray1<'_, f64>>().is_ok() {
        return None;
    }
    obj.extract::<Vec<Vec<f64>>>().ok()
}

fn rows(
    callable: &str,
    name: &str,
    shape: &str,
    obj: &Bound<'_, PyAny>,
) -> PyResult<Vec<Vec<f64>>> {
    try_rows(obj).ok_or_else(|| {
        PyTypeError::new_err(format!(
            "{callable}: {name} must be a 2-D {shape} array; got {} (for a single outcome \
             pass a[None, :])",
            type_name(obj)
        ))
    })
}

/// A 3-D `n x m x d` array (or nested lists) as `[outcome][member][variable]`.
fn panel3(callable: &str, obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<Vec<f64>>>> {
    if let Ok(a) = obj.extract::<PyReadonlyArray3<'_, f64>>() {
        let v = a.as_array();
        return Ok(v
            .outer_iter()
            .map(|m| m.rows().into_iter().map(|r| r.to_vec()).collect())
            .collect());
    }
    obj.extract::<Vec<Vec<Vec<f64>>>>().map_err(|_| {
        PyTypeError::new_err(format!(
            "{callable}: ensemble must be a 3-D n x m x d array (outcome, member, variable); \
             got {}",
            type_name(obj)
        ))
    })
}

fn estimator(callable: &str, s: &str) -> PyResult<EnsembleEstimator> {
    match s {
        "fair" => Ok(EnsembleEstimator::Fair),
        "nrg" => Ok(EnsembleEstimator::Nrg),
        "pwm" => Ok(EnsembleEstimator::Pwm),
        other => Err(PyValueError::new_err(format!(
            "{callable}: estimator = {other:?} is invalid: expected \"fair\" (Ferro 2014, \
             unbiased for the score of the distribution the members were drawn from — the \
             default), \"nrg\" (the score of the ensemble's empirical distribution) or \"pwm\" \
             (the probability-weighted-moment form of \"fair\")"
        ))),
    }
}

/// A parsed predictive distribution.
enum Spec {
    Param {
        family: PredictiveFamily,
        loc: Vec<f64>,
        scale: Vec<f64>,
        df: Option<Vec<f64>>,
    },
    Mixture {
        means: Vec<Vec<f64>>,
        sds: Vec<Vec<f64>>,
        weights: Option<Vec<Vec<f64>>>,
    },
    Ensemble(Vec<Vec<f64>>),
}

impl Spec {
    fn is_ensemble(&self) -> bool {
        matches!(self, Spec::Ensemble(_))
    }

    fn params(&self) -> Option<(PredictiveFamily, FamilyParams<'_>)> {
        match self {
            Spec::Param {
                family,
                loc,
                scale,
                df,
            } => Some((
                *family,
                FamilyParams {
                    loc,
                    scale,
                    df: df.as_deref(),
                },
            )),
            _ => None,
        }
    }
}

const DISTS: &str = "\"normal\", \"t\", \"logistic\", \"laplace\", \"lognormal\", \
                     \"mixture_normal\" or \"ensemble\"";

#[allow(clippy::too_many_arguments)]
fn parse_spec(
    callable: &str,
    n: usize,
    loc: Option<&Bound<'_, PyAny>>,
    scale: Option<&Bound<'_, PyAny>>,
    dist: Option<&str>,
    df: Option<&Bound<'_, PyAny>>,
    weights: Option<&Bound<'_, PyAny>>,
    ensemble: Option<&Bound<'_, PyAny>>,
) -> PyResult<Spec> {
    if let Some(e) = ensemble {
        if !matches!(dist, None | Some("ensemble")) {
            return Err(PyValueError::new_err(format!(
                "{callable}: ensemble= was given with dist = {:?}; an ensemble forecast is \
                 scored from its members, so leave dist unset (or \"ensemble\")",
                dist.unwrap_or_default()
            )));
        }
        for (name, given) in [
            ("loc", loc.is_some()),
            ("scale", scale.is_some()),
            ("df", df.is_some()),
            ("weights", weights.is_some()),
        ] {
            if given {
                return Err(PyValueError::new_err(format!(
                    "{callable}: {name} describes a parametric or mixture predictive and cannot \
                     be combined with ensemble=; pass one forecast description"
                )));
            }
        }
        return Ok(Spec::Ensemble(rows(
            callable,
            "ensemble",
            "n x m (outcome, member)",
            e,
        )?));
    }
    if dist == Some("ensemble") {
        return Err(PyValueError::new_err(format!(
            "{callable}: dist=\"ensemble\" needs the members in ensemble= (an n x m array)"
        )));
    }
    let (Some(loc), Some(scale)) = (loc, scale) else {
        return Err(PyValueError::new_err(format!(
            "{callable}: describe the forecast with loc= and scale= (and dist=, one of {DISTS}), \
             or pass an n x m array of draws as ensemble="
        )));
    };
    let loc_rows = try_rows(loc);
    let mixture = match dist {
        Some("mixture_normal") => true,
        None => loc_rows.is_some(),
        Some(_) => false,
    };
    if mixture {
        if df.is_some() {
            return Err(PyValueError::new_err(format!(
                "{callable}: df belongs to dist=\"t\"; a normal mixture has none"
            )));
        }
        let means = match loc_rows {
            Some(r) => r,
            None => rows(callable, "loc", "n x K (outcome, component)", loc)?,
        };
        let sds = rows(callable, "scale", "n x K (outcome, component)", scale)?;
        let weights = match weights {
            None => None,
            Some(w) => Some(match try_rows(w) {
                Some(r) => r,
                None => {
                    // One weight vector shared by every outcome.
                    let v = if let Ok(a) = w.extract::<PyReadonlyArray1<'_, f64>>() {
                        vec1(&a)
                    } else {
                        w.extract::<Vec<f64>>().map_err(|_| {
                            PyTypeError::new_err(format!(
                                "{callable}: weights must be an n x K array or one length-K \
                                 vector shared by every outcome; got {}",
                                type_name(w)
                            ))
                        })?
                    };
                    vec![v; means.len()]
                }
            }),
        };
        return Ok(Spec::Mixture {
            means,
            sds,
            weights,
        });
    }
    if loc_rows.is_some() {
        return Err(PyValueError::new_err(format!(
            "{callable}: loc is two-dimensional, which describes a mixture; pass \
             dist=\"mixture_normal\" (or leave dist unset) for an n x K normal mixture, or one \
             loc per outcome for dist = {:?}",
            dist.unwrap_or_default()
        )));
    }
    if weights.is_some() {
        return Err(PyValueError::new_err(format!(
            "{callable}: weights are mixture weights; they need dist=\"mixture_normal\" with \
             n x K loc and scale"
        )));
    }
    let family = match dist.unwrap_or("normal") {
        "normal" => PredictiveFamily::Normal,
        "t" => PredictiveFamily::StudentT,
        "logistic" => PredictiveFamily::Logistic,
        "laplace" => PredictiveFamily::Laplace,
        "lognormal" => PredictiveFamily::LogNormal,
        other => {
            return Err(PyValueError::new_err(format!(
                "{callable}: dist = {other:?} is invalid: expected {DISTS}"
            )))
        }
    };
    let df = match (family, df) {
        (PredictiveFamily::StudentT, Some(d)) => Some(per_outcome(callable, "df", d, n)?),
        (PredictiveFamily::StudentT, None) => {
            return Err(PyValueError::new_err(format!(
                "{callable}: dist=\"t\" needs its degrees of freedom: pass df= (a float or one \
                 per outcome)"
            )))
        }
        (_, Some(_)) => {
            return Err(PyValueError::new_err(format!(
                "{callable}: df belongs to dist=\"t\"; dist = {:?} has no degrees of freedom",
                family.name()
            )))
        }
        (_, None) => None,
    };
    Ok(Spec::Param {
        family,
        loc: per_outcome(callable, "loc", loc, n)?,
        scale: per_outcome(callable, "scale", scale, n)?,
        df,
    })
}

/// The continuous ranked probability score of a predictive distribution at
/// each outcome (negatively oriented: lower is better).
///
/// `CRPS(F, y) = E|X - y| - 0.5 E|X - X'|` with `X, X' ~ F` independent;
/// for a point forecast it is the absolute error, so it is on the scale of
/// `y` and comparable with the MAE. The forecast is described one of three
/// ways:
///
/// * **parametric** — `dist` one of "normal" (default), "t", "logistic",
///   "laplace", "lognormal" with `loc` and `scale` (floats or one per
///   outcome; for "t" also `df`; for "lognormal" `loc`/`scale` are the mean
///   and standard deviation of `log Y`). Closed forms of Jordan, Krüger &
///   Lerch (2019).
/// * **normal mixture** — `loc` and `scale` as `n x K` arrays of component
///   means and standard deviations (with optional `weights`, `n x K` or one
///   length-K vector, normalised per row): the predictive of a model whose
///   posterior draws each carry a conditional mean and standard deviation.
///   Closed form of Grimit et al. (2006), exact in `O(n K^2)`.
/// * **ensemble** — `ensemble` an `n x m` array of draws (posterior,
///   bootstrap or simulation paths at one horizon). `estimator="fair"`
///   (default; Ferro 2014) is unbiased for the CRPS of the distribution the
///   draws came from; "nrg" is the CRPS of the empirical distribution itself,
///   which exceeds it by `E|X - X'| / (2m)` (measured on N(0, 1) draws with
///   m = 5: fair 0.5541, nrg 0.6676 against the closed form 0.5529); "pwm"
///   equals "fair". With `lower`/`upper` the score is the threshold-weighted
///   CRPS on `[lower, upper]` (chaining function `v(z) = min(max(z, lower),
///   upper)`, Allen, Ginsbourger & Ziegel 2023), for evaluating tails;
///   either bound may be omitted.
///
/// Validation: every closed form against `scoringrules` 0.12 and,
/// independently, the CRPS definition integrated by `scipy.integrate.quad`
/// (agreement ~1e-12); the lognormal below its support by quadrature alone;
/// ensembles against `scoringrules` `crps_ensemble` (all three estimators)
/// and `twcrps_ensemble`, and `properscoring` (see the forecasting model
/// card).
///
/// Further arguments, with defaults: `dist` (None: "normal", or
/// "mixture_normal" for 2-D `loc`, or "ensemble" with `ensemble`), `df`,
/// `weights`, `ensemble` (None), `estimator` ("fair"), `lower`, `upper`
/// (None: unbounded).
///
/// Returns a 1-D array with one score per outcome.
#[pyfunction]
#[pyo3(signature = (y, loc = None, scale = None, dist = None, df = None, weights = None, ensemble = None, estimator = "fair", lower = None, upper = None))]
#[allow(clippy::too_many_arguments)]
fn crps<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    loc: Option<Bound<'py, PyAny>>,
    scale: Option<Bound<'py, PyAny>>,
    dist: Option<&str>,
    df: Option<Bound<'py, PyAny>>,
    weights: Option<Bound<'py, PyAny>>,
    ensemble: Option<Bound<'py, PyAny>>,
    estimator: &str,
    lower: Option<f64>,
    upper: Option<f64>,
) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
    const C: &str = "crps";
    let y = vec1(&y);
    let est = self::estimator(C, estimator)?;
    let spec = parse_spec(
        C,
        y.len(),
        loc.as_ref(),
        scale.as_ref(),
        dist,
        df.as_ref(),
        weights.as_ref(),
        ensemble.as_ref(),
    )?;
    if !spec.is_ensemble() {
        if lower.is_some() || upper.is_some() {
            return Err(PyValueError::new_err(
                "crps: lower/upper threshold-weight an ensemble forecast; pass draws from the \
                 predictive as ensemble= to score a region",
            ));
        }
        if est != EnsembleEstimator::Fair {
            return Err(PyValueError::new_err(format!(
                "crps: estimator = {estimator:?} chooses between finite-ensemble estimators; a \
                 parametric or mixture forecast is scored exactly"
            )));
        }
    }
    let out = match &spec {
        Spec::Ensemble(m) => {
            let thr = match (lower, upper) {
                (None, None) => None,
                (lo, hi) => Some((lo.unwrap_or(f64::NEG_INFINITY), hi.unwrap_or(f64::INFINITY))),
            };
            tsecon_forecast::crps_ensemble(&y, m, est, thr)
        }
        Spec::Mixture {
            means,
            sds,
            weights,
        } => tsecon_forecast::crps_mixture_normal(&y, means, sds, weights.as_deref()),
        Spec::Param { .. } => {
            let (f, p) = spec.params().ok_or_else(|| PyValueError::new_err("crps"))?;
            tsecon_forecast::crps_parametric(&y, f, &p)
        }
    }
    .map_err(to_py)?;
    Ok(out.into_pyarray(py))
}

/// The logarithmic score `-ln f(y)` of a predictive density at each outcome
/// (negatively oriented; the only local strictly proper score).
///
/// The forecast is described as for `crps`: a parametric `dist` with `loc`,
/// `scale` (and `df` for "t"), an `n x K` normal mixture, or an `n x m`
/// `ensemble`, whose density is a Gaussian kernel density estimate with
/// Silverman's bandwidth `1.06 min(sd, IQR/1.34) m^(-1/5)` per outcome
/// unless `bandwidth` (a float or one per outcome) is given — the
/// `scoringrules` convention. Mixture and kernel densities are accumulated
/// with a log-sum-exp, so a far-tail outcome gets a large finite score, not
/// `inf`; a lognormal outcome at or below zero scores `inf` (zero density).
/// The log score punishes a missed tail without bound, which is its point
/// and its fragility: compare it with the CRPS before ranking models on it.
///
/// Validation: `scoringrules` `logs_*` and `logs_ensemble`, and
/// `-scipy.stats.<dist>.logpdf` / a SciPy `logsumexp` of the mixture.
///
/// Further arguments, with defaults: `dist`, `df`, `weights`, `ensemble`,
/// `bandwidth` (None: Silverman).
///
/// Returns a 1-D array with one score per outcome.
#[pyfunction]
#[pyo3(signature = (y, loc = None, scale = None, dist = None, df = None, weights = None, ensemble = None, bandwidth = None))]
#[allow(clippy::too_many_arguments)]
fn log_score<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    loc: Option<Bound<'py, PyAny>>,
    scale: Option<Bound<'py, PyAny>>,
    dist: Option<&str>,
    df: Option<Bound<'py, PyAny>>,
    weights: Option<Bound<'py, PyAny>>,
    ensemble: Option<Bound<'py, PyAny>>,
    bandwidth: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
    const C: &str = "log_score";
    let y = vec1(&y);
    let spec = parse_spec(
        C,
        y.len(),
        loc.as_ref(),
        scale.as_ref(),
        dist,
        df.as_ref(),
        weights.as_ref(),
        ensemble.as_ref(),
    )?;
    if bandwidth.is_some() && !spec.is_ensemble() {
        return Err(PyValueError::new_err(
            "log_score: bandwidth sets the kernel density of an ensemble forecast; a \
             parametric or mixture forecast has its density in closed form",
        ));
    }
    let out = match &spec {
        Spec::Ensemble(m) => {
            let bw = match &bandwidth {
                Some(b) => Some(per_outcome(C, "bandwidth", b, y.len())?),
                None => None,
            };
            tsecon_forecast::log_score_ensemble(&y, m, bw.as_deref()).map(|(s, _)| s)
        }
        Spec::Mixture {
            means,
            sds,
            weights,
        } => tsecon_forecast::log_score_mixture_normal(&y, means, sds, weights.as_deref()),
        Spec::Param { .. } => {
            let (f, p) = spec.params().ok_or_else(|| PyValueError::new_err(C))?;
            tsecon_forecast::log_score_parametric(&y, f, &p)
        }
    }
    .map_err(to_py)?;
    Ok(out.into_pyarray(py))
}

/// Probability integral transforms `u_t = F_t(y_t)` of a predictive
/// distribution at each outcome: uniform on [0, 1] (and, one step ahead,
/// independent) exactly when the forecast is calibrated. Feed them to
/// `pit_test`.
///
/// The forecast is described as for `crps`. For an `n x m` `ensemble` the
/// PIT is the rank of the outcome among the members: with `b` members below
/// `y` and `e` equal to it, `(b + V (e + 1)) / (m + 1)` with `V ~ U(0, 1)`
/// drawn from a seeded Philox stream (`randomize=True`, default; Czado,
/// Gneiting & Held 2009), which is exactly uniform for a calibrated
/// ensemble, or the midpoint `V = 1/2` (`randomize=False`), which is
/// deterministic but discrete.
///
/// Validation: `scipy.stats.<dist>.cdf` for every family, a weighted sum of
/// `scipy.stats.norm.cdf` for the mixture, and a NumPy rank count for the
/// midpoint ensemble PIT; the randomized PIT is held inside its rank bounds
/// `[b/(m + 1), (b + e + 1)/(m + 1)]` and reproduced by its seed.
///
/// Further arguments, with defaults: `dist`, `df`, `weights`, `ensemble`,
/// `randomize` (True; ensembles only), `seed` (0).
///
/// Returns a 1-D array of PITs.
#[pyfunction]
#[pyo3(signature = (y, loc = None, scale = None, dist = None, df = None, weights = None, ensemble = None, randomize = true, seed = 0))]
#[allow(clippy::too_many_arguments)]
fn pit<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    loc: Option<Bound<'py, PyAny>>,
    scale: Option<Bound<'py, PyAny>>,
    dist: Option<&str>,
    df: Option<Bound<'py, PyAny>>,
    weights: Option<Bound<'py, PyAny>>,
    ensemble: Option<Bound<'py, PyAny>>,
    randomize: bool,
    seed: u64,
) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
    const C: &str = "pit";
    let y = vec1(&y);
    let spec = parse_spec(
        C,
        y.len(),
        loc.as_ref(),
        scale.as_ref(),
        dist,
        df.as_ref(),
        weights.as_ref(),
        ensemble.as_ref(),
    )?;
    let out = match &spec {
        Spec::Ensemble(m) => tsecon_forecast::pit_ensemble(&y, m, randomize, seed),
        Spec::Mixture {
            means,
            sds,
            weights,
        } => tsecon_forecast::pit_mixture_normal(&y, means, sds, weights.as_deref()),
        Spec::Param { .. } => {
            let (f, p) = spec.params().ok_or_else(|| PyValueError::new_err(C))?;
            tsecon_forecast::pit_parametric(&y, f, &p)
        }
    }
    .map_err(to_py)?;
    Ok(out.into_pyarray(py))
}

/// The quantile (pinball) score of a set of quantile forecasts.
///
/// `quantiles` is `n x K` (outcome, level) and `levels` the K probability
/// levels in (0, 1). The score of level `tau` is `(1{y < q} - tau)(q - y)`
/// (no factor 2; the `scoringrules` convention); `crps_approx` is twice the
/// mean over levels and outcomes, which approximates the mean CRPS when the
/// levels form a fine, evenly spaced grid. Crossed quantiles (a row that
/// decreases in the level) are sorted first — the monotone rearrangement of
/// Chernozhukov, Fernández-Val & Galichon (2010), which never increases the
/// score — unless `rearrange=False`; `crossings` counts the rows that
/// crossed either way, and `hit_rate` is the share of outcomes below each
/// quantile (`tau` for a calibrated forecast).
///
/// Validation: `scoringrules` `quantile_score` elementwise, with and
/// without the rearrangement.
///
/// Further arguments, with defaults: `rearrange` (True).
///
/// Returned keys: `scores` (n x K), `mean_by_level`, `mean`, `crps_approx`,
/// `crossings`, `rearranged`, `hit_rate`, `levels`, `n`.
#[pyfunction]
#[pyo3(signature = (y, quantiles, levels, rearrange = true))]
fn quantile_score<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    quantiles: Bound<'py, PyAny>,
    levels: PyReadonlyArray1<'py, f64>,
    rearrange: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let y = vec1(&y);
    let levels = vec1(&levels);
    let q = rows(
        "quantile_score",
        "quantiles",
        "n x K (outcome, level)",
        &quantiles,
    )?;
    let r = tsecon_forecast::quantile_score(&y, &q, &levels, rearrange).map_err(to_py)?;
    let d = PyDict::new(py);
    let k = levels.len();
    let flat: Vec<f64> = r.scores.iter().flatten().copied().collect();
    let scores = numpy::ndarray::Array2::from_shape_vec((y.len(), k), flat).map_err(to_py)?;
    d.set_item("scores", scores.into_pyarray(py))?;
    d.set_item("mean_by_level", r.mean_by_level.into_pyarray(py))?;
    d.set_item("mean", r.mean)?;
    d.set_item("crps_approx", r.crps_approx)?;
    d.set_item("crossings", r.crossings)?;
    d.set_item("rearranged", r.rearranged)?;
    d.set_item("hit_rate", r.hit_rate.into_pyarray(py))?;
    d.set_item("levels", levels.into_pyarray(py))?;
    d.set_item("n", y.len())?;
    Ok(d)
}

/// The interval score of central `(1 - alpha)` prediction intervals, with
/// their coverage tests.
///
/// `IS = (u - l) + (2/alpha)(l - y) 1{y < l} + (2/alpha)(y - u) 1{y > u}`
/// per outcome (Gneiting & Raftery 2007, eq. 43): the width, plus a penalty
/// for each miss proportional to its size. Lower is better, and it rewards
/// the narrowest interval that still covers at the nominal rate. Alongside
/// the score: the empirical coverage, the misses below and above, and the
/// Kupiec unconditional-coverage, Christoffersen independence and
/// conditional-coverage likelihood ratios on the miss sequence — the same
/// computation as `var_backtest`, so the two never disagree. The
/// independence test is a one-step diagnostic: misses of overlapping
/// multi-step intervals are dependent even for a correct forecast.
///
/// Validation: the score against `scoringrules` `interval_score`; the
/// coverage LRs against a NumPy transcription of Kupiec (1995) and
/// Christoffersen (1998).
///
/// Returned keys: `scores`, `mean`, `nominal` (`1 - alpha`), `coverage`,
/// `mean_width`, `n_below`, `n_above`, `lr_uc`, `p_uc`, `lr_ind`, `p_ind`,
/// `lr_cc`, `p_cc`, `alpha`, `n`.
#[pyfunction]
#[pyo3(signature = (y, lower, upper, alpha))]
fn interval_score<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    lower: PyReadonlyArray1<'py, f64>,
    upper: PyReadonlyArray1<'py, f64>,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let y = vec1(&y);
    let r =
        tsecon_forecast::interval_score(&y, &vec1(&lower), &vec1(&upper), alpha).map_err(to_py)?;
    let d = PyDict::new(py);
    d.set_item("scores", r.scores.into_pyarray(py))?;
    d.set_item("mean", r.mean)?;
    d.set_item("nominal", r.nominal)?;
    d.set_item("coverage", r.coverage)?;
    d.set_item("mean_width", r.mean_width)?;
    d.set_item("n_below", r.n_below)?;
    d.set_item("n_above", r.n_above)?;
    d.set_item("lr_uc", r.lr_uc)?;
    d.set_item("p_uc", r.p_uc)?;
    d.set_item("lr_ind", r.lr_ind)?;
    d.set_item("p_ind", r.p_ind)?;
    d.set_item("lr_cc", r.lr_cc)?;
    d.set_item("p_cc", r.p_cc)?;
    d.set_item("alpha", alpha)?;
    d.set_item("n", y.len())?;
    Ok(d)
}

/// Calibration tests on a sequence of PITs (from `pit`): the histogram
/// chi-squared, the Berkowitz likelihood ratio and the Knüppel raw-moment
/// test.
///
/// * **Histogram** — Pearson's chi-squared on `bins` equal-width bins,
///   `chi2(bins - 1)` under iid uniformity.
/// * **Berkowitz (2001)** — `z = Phi^-1(u)` (PITs clipped to [1e-12,
///   1 - 1e-12], counted in `n_clipped`). At `horizon=1` the Gaussian AR(1)
///   is fitted by EXACT maximum likelihood (profile over rho, so no start
///   values and no early stop) and `LR3 ~ chi2(3)` tests mean 0, variance 1
///   and no autocorrelation jointly, with the independence LR alone in
///   `berkowitz_ind_stat`. At `horizon > 1` the PITs are dependent under the
///   null, so only the marginal `LR2 ~ chi2(2)` is reported, and its iid
///   reference over-rejects.
/// * **Knüppel (2015)** — a Wald test that the first `R = moments` raw
///   moments of `sqrt(12)(u - 1/2)` (`transform="uniform"`) or of `z`
///   (`"normal"`) are those of a calibrated forecast. At `horizon=1` the
///   covariance is the moments' exact null covariance (iid uniform PITs) and
///   the statistic is `chi2(R)`. At `horizon > 1` it is the
///   equal-weighted-cosine long-run covariance with `B = ewc_b` cosines
///   (default `round(0.4 n^(2/3))`; Lazarus, Lewis, Stock & Watson 2018) and
///   the statistic is the fixed-b `F = W (B - R + 1)/(B R) ~ F(R, B - R +
///   1)` — the test to read for overlapping multi-step density forecasts.
///   `moments` defaults to 4 at one step and 2 beyond, because each moment
///   costs the F reference a denominator degree of freedom.
///
/// Measured size at 5% (seeded Monte Carlo, n = 200, 2000 replications; the
/// forecasting model card has the tables): one step — histogram 0.055,
/// Berkowitz 0.058, Knüppel 0.054; four steps with MA(3)-dependent PITs —
/// histogram 0.283 and Berkowitz 0.415 (their iid references fail), Knüppel
/// 0.082 with R = 2, 0.112 with R = 4, and 0.056 at n = 400 with R = 2.
///
/// Validation: `scipy.stats.chisquare`; the exact AR(1) likelihood
/// maximised by `scipy.optimize.minimize_scalar` (LR to 1e-9), with
/// statsmodels `ARIMA(1, 0, 0)` as a second optimizer (ours matches or beats
/// its log-likelihood); a NumPy transcription of Knüppel with the null and
/// EWC covariances and `scipy.stats.chi2.sf` / `f.sf`.
///
/// Further arguments, with defaults: `horizon` (1), `bins` (10), `moments`
/// (None: 4 at one step, 2 otherwise), `transform` ("uniform"), `ewc_b`
/// (None: the null covariance at one step, `round(0.4 n^(2/3))` cosines
/// otherwise; an integer forces the EWC covariance at any horizon).
///
/// Returned keys: `n`, `horizon`, `hist_counts`, `hist_stat`, `hist_df`,
/// `hist_pvalue`, `berkowitz_stat`, `berkowitz_df`, `berkowitz_pvalue`,
/// `berkowitz_mu`, `berkowitz_sigma`, `berkowitz_rho` (NaN at horizon > 1),
/// `berkowitz_loglik`, `berkowitz_ind_stat`, `berkowitz_ind_pvalue`,
/// `knuppel_stat`, `knuppel_df`, `knuppel_df_denom` (None with the null
/// covariance), `knuppel_pvalue`, `knuppel_moments`, `knuppel_target`,
/// `knuppel_covariance` ("null" or "ewc"), `knuppel_ewc_b`, `transform`,
/// `n_clipped`.
#[pyfunction]
#[pyo3(signature = (pit, horizon = 1, bins = 10, moments = None, transform = "uniform", ewc_b = None))]
fn pit_test<'py>(
    py: Python<'py>,
    pit: PyReadonlyArray1<'py, f64>,
    horizon: usize,
    bins: usize,
    moments: Option<usize>,
    transform: &str,
    ewc_b: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let transform = match transform {
        "uniform" => PitTransform::Uniform,
        "normal" => PitTransform::Normal,
        other => {
            return Err(PyValueError::new_err(format!(
                "pit_test: transform = {other:?} is invalid: expected \"uniform\" (moments of \
                 sqrt(12)(u - 1/2), Knüppel's recommendation and the default) or \"normal\" \
                 (moments of Phi^-1(u))"
            )))
        }
    };
    let opts = PitTestOptions {
        horizon,
        bins,
        moments,
        transform,
        ewc_b,
    };
    let r = tsecon_forecast::pit_test(&vec1(&pit), &opts).map_err(to_py)?;
    let d = PyDict::new(py);
    d.set_item("n", r.n)?;
    d.set_item("horizon", r.horizon)?;
    let counts: Vec<i64> = r.hist_counts.iter().map(|&c| c as i64).collect();
    d.set_item("hist_counts", counts.into_pyarray(py))?;
    d.set_item("hist_stat", r.hist_stat)?;
    d.set_item("hist_df", r.hist_df)?;
    d.set_item("hist_pvalue", r.hist_pvalue)?;
    d.set_item("berkowitz_stat", r.berkowitz_stat)?;
    d.set_item("berkowitz_df", r.berkowitz_df)?;
    d.set_item("berkowitz_pvalue", r.berkowitz_pvalue)?;
    d.set_item("berkowitz_mu", r.berkowitz_mu)?;
    d.set_item("berkowitz_sigma", r.berkowitz_sigma)?;
    d.set_item("berkowitz_rho", r.berkowitz_rho)?;
    d.set_item("berkowitz_loglik", r.berkowitz_loglik)?;
    d.set_item("berkowitz_ind_stat", r.berkowitz_ind_stat)?;
    d.set_item("berkowitz_ind_pvalue", r.berkowitz_ind_pvalue)?;
    d.set_item("knuppel_stat", r.knuppel_stat)?;
    d.set_item("knuppel_df", r.knuppel_df)?;
    d.set_item("knuppel_df_denom", r.knuppel_df_denom)?;
    d.set_item("knuppel_pvalue", r.knuppel_pvalue)?;
    d.set_item("knuppel_moments", r.knuppel_moments.into_pyarray(py))?;
    d.set_item("knuppel_target", r.knuppel_target.into_pyarray(py))?;
    d.set_item(
        "knuppel_covariance",
        if r.knuppel_ewc_b.is_some() {
            "ewc"
        } else {
            "null"
        },
    )?;
    d.set_item("knuppel_ewc_b", r.knuppel_ewc_b)?;
    d.set_item("transform", r.transform.name())?;
    d.set_item("n_clipped", r.n_clipped)?;
    Ok(d)
}

/// The energy score of an ensemble forecast of a d-vector at each outcome
/// (negatively oriented): the multivariate CRPS, `E||X - y|| - 0.5
/// E||X - X'||` (Gneiting & Raftery 2007).
///
/// `y` is `n x d` (outcome, variable) and `ensemble` `n x m x d` (outcome,
/// member, variable) — joint draws of several variables, or of one
/// variable's path over d horizons. `estimator="fair"` (default) divides the
/// spread term by `m(m - 1)` and is unbiased for the score of the
/// distribution the members came from; "nrg" divides by `m^2`. The energy
/// score is proper but has little power against a misspecified
/// correlation (Pinson & Tastu 2013); pair it with `variogram_score`.
///
/// Validation: `scoringrules` `es_ensemble` (both estimators).
///
/// Further arguments, with defaults: `estimator` ("fair").
///
/// Returns a 1-D array with one score per outcome.
#[pyfunction]
#[pyo3(signature = (y, ensemble, estimator = "fair"))]
fn energy_score<'py>(
    py: Python<'py>,
    y: PyReadonlyArray2<'py, f64>,
    ensemble: Bound<'py, PyAny>,
    estimator: &str,
) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
    const C: &str = "energy_score";
    let est = self::estimator(C, estimator)?;
    let y: Vec<Vec<f64>> = y
        .as_array()
        .rows()
        .into_iter()
        .map(|r| r.to_vec())
        .collect();
    let x = panel3(C, &ensemble)?;
    let out = tsecon_forecast::energy_score(&y, &x, est).map_err(to_py)?;
    Ok(out.into_pyarray(py))
}

/// The variogram score of order `p` of an ensemble forecast at each outcome
/// (negatively oriented; Scheuerer & Hamill 2015).
///
/// `VS_p = sum_{i,j} w_ij (|y_i - y_j|^p - E|X_i - X_j|^p)^2` over all
/// ordered pairs of the d variables: it compares the forecast's pairwise
/// variogram with the outcome's, so — unlike the energy score — it sees a
/// wrong correlation. `y` is `n x d`, `ensemble` `n x m x d`, `weights` an
/// optional non-negative `d x d` matrix (all ones by default; with
/// symmetric weights each unordered pair counts twice, as in `scoringrules`)
/// and `p` the order (0.5, the authors' recommendation, by default).
/// `estimator="fair"` (default) subtracts the sampling variance of the
/// ensemble's variogram, `s^2/m` per pair, making the score unbiased for the
/// distribution the members came from; "nrg" scores the ensemble itself.
///
/// Validation: `scoringrules` `vs_ensemble` (both estimators, with and
/// without weights).
///
/// Further arguments, with defaults: `p` (0.5), `weights` (None: all ones),
/// `estimator` ("fair").
///
/// Returns a 1-D array with one score per outcome.
#[pyfunction]
#[pyo3(signature = (y, ensemble, p = 0.5, weights = None, estimator = "fair"))]
fn variogram_score<'py>(
    py: Python<'py>,
    y: PyReadonlyArray2<'py, f64>,
    ensemble: Bound<'py, PyAny>,
    p: f64,
    weights: Option<PyReadonlyArray2<'py, f64>>,
    estimator: &str,
) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
    const C: &str = "variogram_score";
    let est = self::estimator(C, estimator)?;
    let y: Vec<Vec<f64>> = y
        .as_array()
        .rows()
        .into_iter()
        .map(|r| r.to_vec())
        .collect();
    let x = panel3(C, &ensemble)?;
    let w: Option<Vec<Vec<f64>>> = weights.map(|w| {
        w.as_array()
            .rows()
            .into_iter()
            .map(|r| r.to_vec())
            .collect()
    });
    let out = tsecon_forecast::variogram_score(&y, &x, p, w.as_deref(), est).map_err(to_py)?;
    Ok(out.into_pyarray(py))
}

/// The CORP reliability diagram and score decomposition of probability or
/// mean forecasts (Dimitriadis, Gneiting & Jordan 2021).
///
/// `forecast` holds probabilities of a binary event (with 0/1 `outcome`) or
/// mean forecasts of a real-valued outcome. The calibration curve
/// `E[Y | forecast]` is the isotonic (pool-adjacent-violators) regression of
/// the outcome on the forecast — no bins to choose, the maximum-likelihood
/// non-decreasing curve, and the optimal binning — returned at each distinct
/// forecast in `x` / `recalibrated` and per observation in `fitted`. It
/// yields the exact decomposition `score = mcb - dsc + unc` of the Brier
/// score (probabilities) or the squared error (means): `mcb`, the
/// miscalibration that recalibration would remove; `dsc`, the
/// discrimination the forecast's ranking buys over the climatology; `unc`,
/// the climatology's own score.
///
/// For binary outcomes `n_boot` consistency resamples draw `y* ~
/// Bernoulli(forecast)` — outcomes generated as if the forecast were
/// calibrated — and refit, giving pointwise consistency bands at `level`
/// (`band_lower`, `band_upper`; a curve outside them is miscalibrated
/// there) and the calibration test p-value `mcb_pvalue` = (1 + #{MCB* >=
/// MCB}) / (1 + n_boot). Measured at n = 300 with 400 seeded replications:
/// size 0.043 at 5%, power 0.968 against forecasts 60% too confident. The
/// resampling assumes conditionally independent outcomes (a one-step
/// diagnostic). Resamples run on Philox substreams, bit-identical at any
/// thread count.
///
/// Validation: scikit-learn `IsotonicRegression` for the PAV fit (ties
/// pooled) and the decomposition from its definition in NumPy, to 1e-14.
///
/// Further arguments, with defaults: `n_boot` (None: 1000 for binary
/// outcomes with probability forecasts, else 0), `level` (0.9), `seed` (0).
///
/// Returned keys: `x`, `recalibrated`, `fitted`, `band_lower`, `band_upper`
/// (NaN without resampling), `score`, `mcb`, `dsc`, `unc`, `mcb_pvalue`
/// (NaN without resampling), `binary`, `n`, `n_boot`, `level`.
#[pyfunction]
#[pyo3(signature = (forecast, outcome, n_boot = None, level = 0.9, seed = 0))]
fn reliability_diagram<'py>(
    py: Python<'py>,
    forecast: PyReadonlyArray1<'py, f64>,
    outcome: PyReadonlyArray1<'py, f64>,
    n_boot: Option<usize>,
    level: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let f = vec1(&forecast);
    let y = vec1(&outcome);
    let binary =
        y.iter().all(|&v| v == 0.0 || v == 1.0) && f.iter().all(|&p| (0.0..=1.0).contains(&p));
    let opts = ReliabilityOptions {
        n_boot: n_boot.unwrap_or(if binary { 1000 } else { 0 }),
        level,
        seed,
    };
    let r = tsecon_forecast::reliability_diagram(&f, &y, &opts).map_err(to_py)?;
    let d = PyDict::new(py);
    d.set_item("x", r.x.into_pyarray(py))?;
    d.set_item("recalibrated", r.recalibrated.into_pyarray(py))?;
    d.set_item("fitted", r.fitted.into_pyarray(py))?;
    d.set_item("band_lower", r.band_lower.into_pyarray(py))?;
    d.set_item("band_upper", r.band_upper.into_pyarray(py))?;
    d.set_item("score", r.score)?;
    d.set_item("mcb", r.mcb)?;
    d.set_item("dsc", r.dsc)?;
    d.set_item("unc", r.unc)?;
    d.set_item("mcb_pvalue", r.mcb_pvalue)?;
    d.set_item("binary", r.binary)?;
    d.set_item("n", r.n)?;
    d.set_item("n_boot", r.n_boot)?;
    d.set_item("level", r.level)?;
    Ok(d)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(crps, m)?)?;
    m.add_function(wrap_pyfunction!(log_score, m)?)?;
    m.add_function(wrap_pyfunction!(pit, m)?)?;
    m.add_function(wrap_pyfunction!(quantile_score, m)?)?;
    m.add_function(wrap_pyfunction!(interval_score, m)?)?;
    m.add_function(wrap_pyfunction!(pit_test, m)?)?;
    m.add_function(wrap_pyfunction!(energy_score, m)?)?;
    m.add_function(wrap_pyfunction!(variogram_score, m)?)?;
    m.add_function(wrap_pyfunction!(reliability_diagram, m)?)?;
    Ok(())
}
