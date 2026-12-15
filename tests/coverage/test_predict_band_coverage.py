"""Pointwise coverage of ``Fit.predict``'s profile-likelihood band.

On an independent binomial fit with one estimated asymptote, the 95% band at a severity ``x0``
is a profile-likelihood interval for ``P(x0)``. This file measures how often it contains the true
``P(x0)`` when the data come from the fitted model, at severities inside the tested range, at its
edge and three times beyond it, and (for the designs with a fixed asymptote on the baseline side)
sixteen times below the smallest tested severity.

Marked ``slow``; run with ``pytest -m slow --no-cov -n auto --dist loadgroup -rP``. Each
(design, severity) pair is its own ``xdist_group`` and runs its own simulation, so the pairs run
on separate workers. The replicates are the same data for every severity of a design (one seed
per design).

**Designs** (slug: link, direction, estimated asymptote): ``logit`` (logit, decreasing, upper),
``cloglog`` (cloglog, decreasing, upper), ``logit_lower`` (logit, decreasing, lower, upper fixed
at 1), ``probit`` (probit, decreasing, upper), ``increasing`` (logit, increasing, upper, lower
fixed at 0) and ``increasing_fixed_lower`` (logit, increasing, upper, lower fixed at 0.1). The
CI default runs ``logit`` and ``cloglog``; the one-off study runs all six. ``logit_lower`` costs
about 13 s per replicate at 200 replicates on an idle core, against 3 to 4.4 s for ``logit`` and
``cloglog``, which exceeds the CI budget below; select it with ``RM_PREDICT_COVERAGE_DESIGNS``.

**Environment variables.**

* ``RM_PREDICT_COVERAGE_REPLICATES``: replicates per design (default 200, the CI value).
* ``RM_PREDICT_COVERAGE_DESIGNS``: comma-separated slugs, or ``all`` (default: the CI subset).

The study: ``RM_PREDICT_COVERAGE_REPLICATES=1000 RM_PREDICT_COVERAGE_DESIGNS=all pytest -m slow
--no-cov -n auto --dist loadgroup -rP tests/coverage/test_predict_band_coverage.py``.

**What is asserted (pre-registered, one-sided).** With ``k`` covered out of ``n`` counted
replicates, the test fails when ``P(Bin(n, 0.95) <= k) < 0.01``, i.e. the exact (Clopper-Pearson)
one-sided 99% upper confidence bound on the coverage is below the nominal 0.95. Over-coverage
never fails (at a tail the lower bound is pinned at the edge of the attainable range, so a band
that includes 0 around a true value of ``1e-9`` is correct and conservative). At ``n = 200``
this rejects when ``k <= 181`` (coverage 0.905 or less). Operating characteristics, exact
binomial:

* false-alarm rate at true coverage 0.95: 0.0058 per test (at most 0.01 by construction);
* power against true coverage 0.90: 0.63; against 0.92: 0.25. It is a screen for gross
  under-coverage, not a test of 0.95: a true coverage of 0.92 usually passes at n = 200;
* at ``n = 1000`` (the study) it rejects when ``k <= 932``: false alarm 0.0074, power 0.9998
  against 0.90 and 0.93 against 0.92.

**What the CI screen does not detect.** For this file's seeds, the 1000-replicate study fails
the rule on two cloglog pairs: edge, coverage 713/776 = 0.919 (p = 0.00015), and beyond,
716/776 = 0.923 (p = 0.0007). Every high miss is a replicate with zero successes at the largest
tested severity. The first 200 replicates of the same stream, which is what CI runs, give
150/164 = 0.915 (p = 0.036) and 152/164 = 0.927 (p = 0.12), both passing at alpha 0.01. So the
study command is expected to fail those two pairs and CI is not expected to. This is a property
of the chi2_1-calibrated profile interval, not of the search: the bands were checked against an
independent optimisation.

The false-alarm rate is per test; over the CI subset's six tests it is about 0.046 if every
true coverage were exactly nominal. The seeds are fixed, so a given run is deterministic. A
failure is a finding about the band, not flakiness.

Replicates whose fit is not ``OK`` are tallied as ``failed`` and are not part of the coverage
denominator. A replicate whose ``predict`` raises (a profile that cannot be computed) counts as a
miss: it is in the denominator and not covered, and is also tallied as ``predict_failed`` and
printed. Poor coverage is a recorded finding.

**Cost.** The profile band alone, on one idle core, per evaluation (the fit is extra): logit
0.7 to 1.7 s, cloglog 0.05 to 3.4 s, probit 2.4 to 12 s, logit_lower 9 to 34 s, increasing 8 to
33 s; within a design the cost rises from inside to edge to beyond, with distance from the tested
range. The full study (1000 replicates per pair, 11 workers on a 16-core machine with other
load) took 12:48:18 wall time; a pair took 6116 s (cloglog, beyond) to 39976 s
(increasing_fixed_lower, beyond), i.e. about 6 to 40 s per replicate including the fit. The CI
default is 6 (design, severity) pairs of 200 replicates; on 4 workers they run in two rounds of
at most ``200 * c`` for a per-replicate cost ``c``, so the 45 minute target holds for
``c <= 6.7`` s. The logit and cloglog cells measured about 6.1 to 8.6 s per replicate under the
study's load: at the edge of that budget on a loaded machine and below it on an idle one. The
study (6 designs, 17 pairs, 1000 replicates per pair, 17000 replicates) is a one-off, not a CI
job.

Seeds are recorded below; changing one changes the reported numbers.
"""

from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pytest
from scipy.special import expit
from scipy.stats import binomtest, norm

from robustmargin import Axis, Observations, Status, fit_dose_response

Link = Literal["logit", "probit", "cloglog"]
Direction = Literal["increasing", "decreasing"]

_REPLICATES = int(os.environ.get("RM_PREDICT_COVERAGE_REPLICATES", "200"))
_LEVEL = 0.95
_ALPHA = 0.01
_AXIS = Axis(name="severity", unit="unit", scale="log")
_SEVERITY = np.array([1.0, 2.0, 4.0, 8.0, 16.0])


@dataclass(frozen=True)
class _Design:
    """``estimated`` names the asymptote the fit estimates: ``"upper"`` (``lower`` fixed at its
    true value, ``upper`` estimated) or ``"lower"`` (``upper`` fixed at its true value, ``lower``
    estimated). ``direction`` is the direction in which ``P`` moves with severity."""

    name: str
    slug: str
    link: Link
    mu: float
    s: float
    upper: float
    trials: int
    seed: int
    lower: float = 0.0
    estimated: Literal["upper", "lower"] = "upper"
    direction: Direction = "decreasing"

    def truth(self, severity: float) -> float:
        """``P(x) = l + (u - l) G(x)``, with ``G = 1 - F(z)`` decreasing and ``G = F(z)``
        increasing, ``z = (log x - mu) / s``."""
        z = (math.log(severity) - self.mu) / self.s
        if self.link == "logit":
            cdf = float(expit(z))
        elif self.link == "probit":
            cdf = float(norm.cdf(z))
        else:
            cdf = 1.0 - math.exp(-math.exp(z))
        if self.direction == "decreasing":
            cdf = 1.0 - cdf
        return self.lower + (self.upper - self.lower) * cdf


# One seed per design, recorded here so a reported number can be reproduced exactly.
_LOGIT = _Design(
    "logit u=0.90", "logit", "logit", mu=math.log(6.0), s=0.5, upper=0.90, trials=80, seed=20261214
)
_CLOGLOG = _Design(
    "cloglog u=0.95", "cloglog", "cloglog", mu=1.8, s=0.7, upper=0.95, trials=80, seed=20261215
)
# Lower asymptote estimated (truly 0.10), upper fixed at 1.
_LOGIT_LOWER = _Design(
    "logit l=0.10 (lower estimated, upper fixed at 1)",
    "logit_lower",
    "logit",
    mu=math.log(2.0),
    s=0.4,
    upper=1.0,
    lower=0.10,
    estimated="lower",
    trials=80,
    seed=20261216,
)
_PROBIT = _Design(
    "probit u=0.92",
    "probit",
    "probit",
    mu=math.log(5.0),
    s=0.6,
    upper=0.92,
    trials=80,
    seed=20261217,
)
_INCREASING = _Design(
    "logit increasing u=0.90 (lower fixed at 0)",
    "increasing",
    "logit",
    mu=math.log(4.0),
    s=0.5,
    upper=0.90,
    trials=80,
    seed=20261218,
    direction="increasing",
)
_INCREASING_FIXED_LOWER = _Design(
    "logit increasing u=0.90 (lower fixed at 0.1)",
    "increasing_fixed_lower",
    "logit",
    mu=math.log(4.0),
    s=0.5,
    upper=0.90,
    lower=0.10,
    trials=80,
    seed=20261219,
    direction="increasing",
)

_DESIGNS = {
    d.slug: d
    for d in (_LOGIT, _CLOGLOG, _LOGIT_LOWER, _PROBIT, _INCREASING, _INCREASING_FIXED_LOWER)
}
_CI_DESIGNS = "logit,cloglog"

_RANGE_MAX = float(_SEVERITY.max())
_POINTS = {
    "inside": 4.0,
    "edge": _RANGE_MAX,
    "beyond": 3.0 * _RANGE_MAX,
    # Sixteen times below the smallest tested severity: the curve is within ~1e-4 of the
    # asymptote on the baseline side, where the band's far side is a distance from that asymptote.
    "baseline": float(_SEVERITY.min()) / 16.0,
}
_WHERE = {
    "logit": ("inside", "edge", "beyond"),
    "cloglog": ("inside", "edge", "beyond"),
    "logit_lower": ("inside", "baseline"),
    "probit": ("inside", "edge", "beyond"),
    "increasing": ("inside", "edge", "beyond"),
    "increasing_fixed_lower": ("inside", "baseline", "beyond"),
}


def _selected() -> list[_Design]:
    raw = os.environ.get("RM_PREDICT_COVERAGE_DESIGNS", _CI_DESIGNS).strip()
    slugs = list(_DESIGNS) if raw == "all" else [t.strip() for t in raw.split(",") if t.strip()]
    unknown = [t for t in slugs if t not in _DESIGNS]
    if unknown:
        raise ValueError(
            f"unknown RM_PREDICT_COVERAGE_DESIGNS entries {unknown}; use {list(_DESIGNS)}"
        )
    return [_DESIGNS[t] for t in slugs]


def _group(design: _Design, where: str) -> pytest.MarkDecorator:
    return pytest.mark.xdist_group(f"test_predict_band_coverage_{design.slug}_{where}")


@functools.cache
def _simulate(design: _Design, severity: float, replicates: int = _REPLICATES) -> dict[str, float]:
    rng = np.random.default_rng(design.seed)
    truth = design.truth(severity)
    probability = np.array([design.truth(float(x)) for x in _SEVERITY])
    covered = low_miss = high_miss = failed = predict_failed = 0
    for _ in range(replicates):
        successes = rng.binomial(design.trials, probability)
        obs = Observations.from_counts(
            _AXIS,
            severity=_SEVERITY.tolist(),
            successes=successes.tolist(),
            trials=[design.trials] * len(_SEVERITY),
            outcome="success",
            direction=design.direction,
        )
        if design.estimated == "upper":
            fit = fit_dose_response(
                obs, model="binomial", link=design.link, upper="estimate", lower=design.lower
            )
        else:
            fit = fit_dose_response(
                obs, model="binomial", link=design.link, upper=design.upper, lower="estimate"
            )
        if fit.status is not Status.OK:
            failed += 1
            continue
        try:
            band = fit.predict(severity, level=_LEVEL)
        except ValueError:
            predict_failed += 1
            continue
        lo, hi = float(band.lo), float(band.hi)
        if truth < lo:
            low_miss += 1
        elif truth > hi:
            high_miss += 1
        else:
            covered += 1
    usable = covered + low_miss + high_miss + predict_failed
    # One-sided exact p-value of P(Bin(usable, 0.95) <= covered); equivalent to the exact
    # one-sided (1 - _ALPHA) upper bound on coverage falling below nominal.
    pvalue = binomtest(covered, usable, _LEVEL, alternative="less").pvalue if usable else 1.0
    return {
        "coverage": covered / usable if usable else float("nan"),
        "pvalue": float(pvalue),
        "usable": usable,
        "low_miss": low_miss,
        "high_miss": high_miss,
        "failed": failed,
        "predict_failed": predict_failed,
        "truth": truth,
        "replicates": replicates,
    }


def _report(design: _Design, where: str, severity: float, result: dict[str, float]) -> None:
    print(
        f"\npredict band | {design.name} | {where} (x0 = {severity:g})\n"
        f"  true P(x0)      : {result['truth']:.6g}\n"
        f"  coverage        : {result['coverage']:.4f} of {int(result['usable'])} usable "
        f"replicates (nominal {_LEVEL}; one-sided p for coverage < nominal "
        f"{result['pvalue']:.4g}, reject below {_ALPHA})\n"
        f"  missed low/high : {int(result['low_miss'])} / {int(result['high_miss'])}\n"
        f"  fit failed      : {int(result['failed'])}\n"
        f"  predict raised  : {int(result['predict_failed'])}\n"
        f"  seed            : {design.seed}, replicates {int(result['replicates'])}"
    )


def _cases() -> list[object]:
    return [
        pytest.param(design, where, id=f"{design.slug}-{where}", marks=_group(design, where))
        for design in _selected()
        for where in _WHERE[design.slug]
    ]


@pytest.mark.slow
@pytest.mark.parametrize(("design", "where"), _cases())
def test_profile_band_pointwise_coverage(design: _Design, where: str) -> None:
    severity = _POINTS[where]
    result = _simulate(design, severity)
    _report(design, where, severity, result)

    assert result["pvalue"] >= _ALPHA, (
        f"coverage {result['coverage']:.4f} of {int(result['usable'])} at {where}: the exact "
        f"one-sided p-value {result['pvalue']:.4g} for coverage below nominal {_LEVEL} is under "
        f"{_ALPHA} (the band under-covers)"
    )
