"""Golden fixtures for the F-distribution p-value helpers in tsecon-stats
(`tsecon_stats::f_sf` and `tsecon_stats::f_cdf`).

    PYTHONPATH=<dir with mpmath> .venv/bin/python fixtures/generate_f_dist_fixtures.py

Reference: SciPy's `scipy.stats.f.sf` and `scipy.stats.f.cdf`, which evaluate
the two tails as separate special functions (`scipy.special.fdtrc` / `fdtr`),
so a small tail probability is a reference value with full relative accuracy,
not `1 - (something near 1)`.

The functions under test are the F survival function

    P(F(d1, d2) > x) = I_{d2 / (d2 + d1 x)}(d2 / 2, d1 / 2),

evaluated directly as that incomplete beta (never as `1 - cdf`), and the CDF

    P(F(d1, d2) <= x) = I_{d1 x / (d1 x + d2)}(d1 / 2, d2 / 2),

evaluated directly where it is the small tail.

The reference is audited before anything is written: every stored *small*
tail (`min(sf, cdf)`, the only values the Rust test compares relatively, and
the ones it derives the large tails from) is recomputed with mpmath's
regularized incomplete beta at 60 significant digits, from the exact stored
double `x`, and must agree to 1e-12 relative, the Rust test's own tolerance.
The worst measured disagreement is recorded in `_meta`.

The grid, per (d1, d2) pair:

* a fixed ladder of statistics from 1e-6 to 1e4;
* the statistics whose upper tail is p, for targets p from 0.1 down to
  1e-200, so the small p-values a strong test produces are pinned at their
  relative accuracy (a target whose statistic overflows, or whose survival
  probability leaves the normal double range, is dropped);
* the statistics whose lower tail is p, for targets down to 1e-100, so
  `f_cdf` is pinned in its small tail too.

The target statistics are only grid points, and the reference values are
always `f.sf` / `f.cdf` at the stored `x`, so how a target is found does not
enter the golden. It is found by inverting the incomplete beta directly
(`scipy.special.betaincinv`, small tail in the small argument), not with
`f.isf`: SciPy computes `f.isf(p)` as `f.ppf(1 - p)`, which saturates once p
drops below the double spacing near 1 and would collapse every target below
~1e-16 onto the same statistic.

Degrees of freedom cover the integer pairs the crates' tests produce (one or
a few restrictions against tens to thousands of residual degrees of freedom),
the fractional pairs the helpers accept, and a large-d2 pair close to the
chi-squared limit.

`edges` stores SciPy's own values at x = 0 and at negative x, where both
helpers must agree with it exactly (sf = 1, cdf = 0). The infinite and NaN
statistics and the invalid degrees of freedom are not stored: JSON has no
infinity, and there tsecon deliberately differs from SciPy (which returns NaN
for a NaN statistic or an invalid df, where tsecon returns an error). The Rust
test asserts those cases directly.

This generator NEVER imports tsecon. Doubles are written with json's shortest
round-trip repr.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import mpmath
import numpy as np
import scipy
from scipy.special import betaincinv
from scipy.stats import f as f_dist

OUT = Path(__file__).parent / "f_dist.json"

mpmath.mp.dps = 60
# The reference must be at least as accurate as the Rust test's tolerance.
AUDIT_RTOL = 1e-12

DF_PAIRS = [
    (1.0, 1.0),
    (1.0, 10.0),
    (1.0, 100.0),
    (2.0, 100.0),
    (3.0, 30.0),
    (4.0, 1000.0),
    (5.0, 5.0),
    (10.0, 50.0),
    (30.0, 200.0),
    (0.5, 3.0),
    (2.5, 17.5),
    (7.3, 0.8),
    (3.0, 100000.0),
]

X_LADDER = [1e-6, 1e-3, 0.05, 0.25, 0.5, 0.9, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0, 1e4]
UPPER_TARGETS = [1e-1, 1e-2, 1e-3, 1e-6, 1e-10, 1e-16, 1e-25, 1e-50, 1e-100, 1e-150, 1e-200]
LOWER_TARGETS = [1e-3, 1e-10, 1e-30, 1e-100]

# A row is kept only while its smaller tail is at least TINY. Near the bottom
# of the double range the reference itself degrades: against mpmath, SciPy
# 1.18.1's f.sf (as 1.17.1's) is good to 1e-13 relative down to 1e-200 on this
# grid, but is off by 4e-8 at F(10, 50) and by 7e-4 to 2e-3 at F(30, 200) once
# the tail reaches 1e-300, and `audit` would refuse those rows. A golden is
# only as good as its reference.
TINY = 1e-250


def upper_target(p: float, d1: float, d2: float) -> float:
    """The statistic x with P(F > x) = p: sf = I_z(d2/2, d1/2), z = d2/(d2 + d1 x)."""
    z = float(betaincinv(d2 / 2.0, d1 / 2.0, p))
    return d2 * (1.0 - z) / (d1 * z) if z > 0.0 else float("inf")


def lower_target(p: float, d1: float, d2: float) -> float:
    """The statistic x with P(F <= x) = p: cdf = I_w(d1/2, d2/2), w = d1 x/(d1 x + d2)."""
    w = float(betaincinv(d1 / 2.0, d2 / 2.0, p))
    return d2 * w / (d1 * (1.0 - w))


def block(d1: float, d2: float) -> dict:
    xs = set(X_LADDER)
    for p in UPPER_TARGETS:
        xs.add(upper_target(p, d1, d2))
    for p in LOWER_TARGETS:
        xs.add(lower_target(p, d1, d2))
    rows = []
    for x in sorted(xs):
        if not (np.isfinite(x) and x > 0.0):
            continue
        sf = float(f_dist.sf(x, d1, d2))
        cdf = float(f_dist.cdf(x, d1, d2))
        if not (np.isfinite(sf) and np.isfinite(cdf)):
            raise RuntimeError(f"non-finite reference at d1={d1} d2={d2} x={x}")
        # Each tail must be pinnable in its own right where it is the small
        # one; drop only rows whose *smaller* tail has left the normal range.
        if min(sf, cdf) < TINY:
            continue
        rows.append((x, sf, cdf))
    return {
        "d1": d1,
        "d2": d2,
        "x": [r[0] for r in rows],
        "sf": [r[1] for r in rows],
        "cdf": [r[2] for r in rows],
    }


def small_tail_mp(x: float, d1: float, d2: float, upper: bool) -> mpmath.mpf:
    """60-digit P(F > x) (upper) or P(F <= x), from the exact double x."""
    d1m, d2m, xm = mpmath.mpf(d1), mpmath.mpf(d2), mpmath.mpf(x)
    if upper:
        return mpmath.betainc(d2m / 2, d1m / 2, 0, d2m / (d2m + d1m * xm), regularized=True)
    return mpmath.betainc(d1m / 2, d2m / 2, 0, d1m * xm / (d1m * xm + d2m), regularized=True)


def audit(cases: list[dict]) -> float:
    """Worst relative error of SciPy's stored small tails against mpmath."""
    worst = 0.0
    for c in cases:
        for x, sf, cdf in zip(c["x"], c["sf"], c["cdf"]):
            upper = sf <= cdf
            stored = sf if upper else cdf
            exact = small_tail_mp(x, c["d1"], c["d2"], upper)
            rel = float(abs((mpmath.mpf(stored) - exact) / exact))
            if rel > AUDIT_RTOL:
                tail = "sf" if upper else "cdf"
                raise RuntimeError(
                    f"SciPy {tail} at d1={c['d1']} d2={c['d2']} x={x!r} is {stored!r}; "
                    f"mpmath says {mpmath.nstr(exact, 17)} (rel err {rel:.2e})"
                )
            worst = max(worst, rel)
    return worst


def edges() -> list[dict]:
    out = []
    for d1, d2 in [(1.0, 1.0), (2.0, 100.0), (2.5, 17.5)]:
        xs = [0.0, -0.0, -1.0, -1e300]
        out.append(
            {
                "d1": d1,
                "d2": d2,
                "x": xs,
                "sf": [float(f_dist.sf(x, d1, d2)) for x in xs],
                "cdf": [float(f_dist.cdf(x, d1, d2)) for x in xs],
            }
        )
    return out


def main() -> None:
    cases = [block(d1, d2) for d1, d2 in DF_PAIRS]
    worst = audit(cases)
    smallest_sf = min(min(c["sf"]) for c in cases)
    smallest_cdf = min(min(c["cdf"]) for c in cases)
    fixture = {
        "_meta": {
            "generator": "fixtures/generate_f_dist_fixtures.py",
            "reference": "scipy.stats.f.sf / scipy.stats.f.cdf",
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "mpmath": mpmath.__version__,
            "mp_dps": mpmath.mp.dps,
            "python": platform.python_version(),
            "audit_small_tail_max_rel_err_vs_mpmath": worst,
            "smallest_sf": smallest_sf,
            "smallest_cdf": smallest_cdf,
        },
        "cases": cases,
        "edges": edges(),
    }
    OUT.write_text(json.dumps(fixture, indent=1) + "\n", encoding="utf-8")
    n = sum(len(c["x"]) for c in cases)
    print(
        f"wrote {OUT} ({n} points; smallest sf {smallest_sf:.3e}, smallest cdf "
        f"{smallest_cdf:.3e}; SciPy small tails within {worst:.2e} of mpmath)"
    )


if __name__ == "__main__":
    main()
