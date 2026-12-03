# tsecon

**A high-performance time series econometrics library — a Rust core with a
Python-first API — built to be the centralized home for macro and financial
time series work.**

[![CI](https://github.com/cacoleman16/tsecon/actions/workflows/ci.yml/badge.svg)](https://github.com/cacoleman16/tsecon/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)

> Pre-1.0 and moving fast. The name is settled (`tsecon`), but the API may
> still change before 1.0 — see [ROADMAP.md](ROADMAP.md).

Most of what economists actually do — structural identification, honest
inference, Bayesian VARs, local projections, nowcasting, volatility, panels —
is scattered across slow, unmaintained, non-interoperable packages. `tsecon`
brings it together in one library, fast enough for simulation work, with
**every estimator validated against a golden reference** (statsmodels, `arch`,
`linearmodels`, scikit-learn, ArviZ, SciPy) so the numbers are trustworthy, not
just present.

## Status

Phases 0–1 complete; Phases 2–4 substantially landed. **44 Rust crates,
2000+ Rust and 4000+ Python tests — all green and golden-fixture-gated**
(exact counts move with development and are measured in
[testing.md](docs/reference/testing.md)). The whole
library builds and tests from a clean checkout on every push (CI matrix on
Linux/macOS/Windows), and a strict-built docs site keeps the documentation
honest. See [ROADMAP.md §0](ROADMAP.md#0-current-build-status) for the live
snapshot of what's built and what's next.

## Try it without installing anything

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cacoleman16/tsecon/blob/main/notebooks/01_tour.ipynb)
&nbsp;**[tsecon in five minutes](notebooks/01_tour.ipynb)** — screen a series, fit a VAR, read an impulse response off it, and put honest bands on it.

Two more runnable notebooks: **[IRF bands and the LP-vs-VAR question](notebooks/02_irf_bands_and_lp_vs_var.ipynb)**
(where the bands actually fail a coverage check, and when local projections beat
a VAR) and **[a Blanchard-Quah replication](notebooks/03_blanchard_quah.ipynb)**
on real data. See [`notebooks/`](notebooks/README.md).

## Install

```sh
pip install tsecon
```

That is the whole install: a single self-contained wheel whose only runtime
dependency is NumPy — no Rust toolchain, no system BLAS. Prebuilt wheels cover
Linux (`x86_64` and `aarch64`), macOS on Apple Silicon (`arm64`), and Windows
(`x64`), for every Python ≥ 3.9 (one abi3 wheel per platform). Plotting is an
optional extra:

```sh
pip install 'tsecon[plots]'    # adds matplotlib for the .plot_*() methods
```

Verify what you got:

```python
import tsecon
print(tsecon.__version__)                                       # 0.11.0
print(sum(callable(getattr(tsecon, n)) for n in dir(tsecon)     # 215
          if not n.startswith("_")))
```

**From source (contributors, and Intel Macs).** There is no prebuilt wheel for
Intel macOS (`x86_64`); on that platform pip builds from the sdist, which needs
a [Rust toolchain](https://rustup.rs/) and Python ≥ 3.9. The same path is how
contributors build a working copy from a checkout, with
[maturin](https://www.maturin.rs/):

```sh
pip install maturin
maturin develop --release -m bindings/python/Cargo.toml   # builds + installs into the active venv
```

## Quickstart

```python
import numpy as np
import tsecon

rng = np.random.default_rng(0)

# Is my series stationary? (ADF + KPSS, with a verdict)
y = np.cumsum(rng.standard_normal(200))          # a random walk
tsecon.check_stationarity(y)["quadrant"]          # -> "UnitRoot"
tsecon.check_stationarity(np.diff(y))["quadrant"] # -> "Stationary"

# A small macro panel: fit a VAR and read an impulse response.
data = np.cumsum(rng.standard_normal((200, 3)), axis=0)
fit = tsecon.var_fit(data, lags=2)
irf = tsecon.var_irf(data, lags=2, horizon=12)   # orthogonalized IRF
```

The **[Quickstart](docs/quickstart.md)** and the symptom-driven
**[Which model when?](docs/which-model-when.md)** guide are the fastest way in.

## Documentation

- **[The Guide](docs/guide/README.md)** — a free 16-chapter course in time
  series econometrics, beginner to research-grade, mirroring the library.
- **[Which model when?](docs/which-model-when.md)** — start from your problem,
  get routed to the right function.
- **[Model cards & API reference](docs/reference/README.md)** — the
  assumptions, defaults, failure modes, and validation target of every
  estimator, plus the full 215-function reference.
- **[Migration guides](docs/migration/from-statsmodels.md)** — from
  statsmodels, R, and Stata, with a Rosetta glossary.
- **[Gallery](docs/examples/README.md)** — worked figures in a professional
  house style.

The docs render as a site with `pip install -r docs/requirements.txt &&
mkdocs serve`.

## What's inside

215 functions callable from Python today: diagnostics, unit-root and
specification tests (White/Breusch-Pagan, RESET, Chow, CUSUM); STL/MSTL
seasonal decomposition and automatic ARIMA order selection; ARIMA, GARCH, and
GAS score-driven volatility; VAR/SVAR with sign-restricted identification,
FAVAR, and Diebold-Yilmaz connectedness; threshold and smooth-transition
dynamics (SETAR, STAR, threshold VAR, threshold VECM); local projections
(state-dependent, LP-IV, and LP-DiD); Bayesian VARs; GMM/IV-GMM and IVX
predictive regressions; the heterogeneous-panel trio (mean-group, CCE-MG,
PMG); DFM nowcasting (two-step and one-step MLE) with a ragged edge and a news
decomposition; MIDAS; realized volatility; extreme-value tails and copulas;
the Nelson-Siegel term structure; conformal forecast intervals; forecast
backtesting; proper scoring rules and calibration tests for density, quantile
and ensemble forecasts (CRPS, log, energy and variogram scores, PIT tests,
CORP reliability diagrams); and leakage-safe machine learning.

## Architecture

- **Rust core, Python API.** 44 domain crates behind one PyO3/`abi3` bindings crate;
  a single self-contained wheel with no heavy runtime dependencies.
- **Validation-gated.** Nothing lands without a golden target — a reference
  value, a documented formula, or a Monte-Carlo size/power check. Reference
  libraries are used *only* to generate fixtures offline, never at runtime.
- **Single owner.** Shared capabilities (RNG, HAC, state space, distributions,
  bootstrap) are implemented once and consumed everywhere (ROADMAP §5).
- **Reproducible.** All randomness flows through NumPy-bit-compatible Philox
  substreams; results are identical at any thread count.

## Development

```sh
cargo test --workspace --exclude tsecon-python      # Rust tests (golden + property)
cargo clippy --workspace --all-targets -- -D warnings
maturin develop -m bindings/python/Cargo.toml && pytest bindings/python/tests
python fixtures/generate_fixtures.py                # regenerate goldens (pinned versions in each JSON)
```

(On macOS the `tsecon-python` crate's test binary can't find `libpython`, which
aborts the run and truncates the count — hence `--exclude`. Linux CI runs
everything. The bindings are covered by the pytest suite.)

## Correctness and performance

Two independent kinds of evidence, both reproducible:

- **[Validation matrix](docs/reference/validation-matrix.md)** — what each family
  is checked against (statsmodels, SciPy, `arch`, `linearmodels`, scikit-learn,
  ArviZ, or a documented closed form), with fixture, test, and tolerance.
- **[Monte Carlo suite](docs/examples/monte-carlo.md)** — the statistical
  properties a fixture match can't prove: IVX holds its 5% size at an exact unit
  root where the OLS t-test rejects 28% of the time; HAC restores CI coverage;
  the AR(1) estimator is consistent with the textbook finite-sample bias.
- **[Benchmarks](benchmarks/)** — a parity-first harness: estimates must match a
  reference *before* anything is timed. All 65 parity metrics across 25
  operations pass. On a release build in the Linux CI-style container
  (Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores) tsecon is faster on 22 of 25 operations —
  ADF 17.1×, VAR(2) 6.6×, Jarque-Bera 133.0× and the Christiano-Fitzgerald
  filter 15.6× the speed of statsmodels — and slower on 3, which we publish
  too: GARCH(1,1) QMLE at 0.34× the speed of `arch` (about 3× *slower*), EGARCH at
  0.12×.
  The parity matrix and every timing live on the
  [speed dashboard](docs/reference/speed.md), rendered from the
  committed [`benchmarks/results/latest.json`](benchmarks/results/latest.json).

## Contributing

Contributions are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md) for the
build, the validation-first discipline (no estimator merges without a named
golden target), and the CI gates. Participation is governed by our
[Code of Conduct](CODE_OF_CONDUCT.md); project decision-making is described in
[GOVERNANCE.md](GOVERNANCE.md).

## Citation

If you use tsecon in research, please cite it via [CITATION.cff](CITATION.cff)
(GitHub's "Cite this repository" button renders it). A software paper draft
lives in [`paper/`](paper/).

## License

Dual-licensed under either of [MIT](LICENSE-MIT) or
[Apache-2.0](LICENSE-APACHE), at your option.
