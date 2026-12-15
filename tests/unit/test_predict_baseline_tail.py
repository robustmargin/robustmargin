"""``Fit.predict`` in the tail next to a fixed baseline asymptote.

Reported against the profile band: with the baseline asymptote fixed (an increasing fit with
``lower=0`` and ``upper`` estimated, or its decreasing mirror with ``upper=1`` and ``lower``
estimated), ``predict`` raised ``ValueError`` ("the inner optimiser may have beaten the reported
MLE") once the curve's distance to the fixed edge fell to 1e-9 or less, although the fit is fine
and the band exists: the true band at severity 1e-3 is [6e-15, 1.379e-8] and the distance of its
far bound to the edge stays finite and positive for every severity below.

The oracle comparison of those bounds lives in
``tests/reference/test_predict_profile_band_oracle.py``; this file asserts what needs no oracle.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest

from robustmargin import Axis, Fit, Observations, Prediction, Status, fit_dose_response

_LOG = Axis(name="severity", unit="unit", scale="log")
_SEVERITY = [1.0, 2.0, 4.0, 8.0, 16.0]
_EVENTS = [1, 6, 30, 60, 70]
_TAIL = [1e-3, 1e-4, 1e-6, 1e-9]


def _increasing() -> Fit:
    obs = Observations.from_counts(
        _LOG,
        severity=_SEVERITY,
        successes=_EVENTS,
        trials=[80] * 5,
        outcome="events",
        direction="increasing",
    )
    fit = fit_dose_response(obs, model="binomial", link="logit", upper="estimate", lower=0.0)
    assert fit.status is Status.OK
    return fit


def _decreasing_mirror() -> Fit:
    obs = Observations.from_counts(
        _LOG,
        severity=_SEVERITY,
        successes=[80 - k for k in _EVENTS],
        trials=[80] * 5,
        outcome="success",
        direction="decreasing",
    )
    fit = fit_dose_response(obs, model="binomial", link="logit", upper=1.0, lower="estimate")
    assert fit.status is Status.OK
    return fit


def _assert_ordered_and_finite(prediction: Prediction) -> None:
    lo, est, hi = prediction.lo, prediction.estimate, prediction.hi
    assert np.isfinite(lo).all() and np.isfinite(est).all() and np.isfinite(hi).all()
    assert (0.0 <= lo).all() and (lo <= est).all() and (est <= hi).all() and (hi <= 1.0).all()


@pytest.mark.parametrize("severity", _TAIL)
def test_increasing_fit_with_fixed_lower_has_a_finite_ordered_band_in_the_baseline_tail(
    severity: float,
) -> None:
    prediction = _increasing().predict(severity, level=0.95)

    _assert_ordered_and_finite(prediction)


@pytest.mark.parametrize("severity", _TAIL)
def test_decreasing_fit_with_fixed_upper_has_a_finite_ordered_band_in_the_baseline_tail(
    severity: float,
) -> None:
    prediction = _decreasing_mirror().predict(severity, level=0.95)

    _assert_ordered_and_finite(prediction)


def test_increasing_baseline_tail_band_has_a_positive_upper_bound_above_the_estimate() -> None:
    prediction = _increasing().predict(_TAIL, level=0.95)

    assert (prediction.lo >= 0.0).all()
    assert (prediction.hi > 0.0).all()
    assert (prediction.hi >= prediction.estimate).all()


def test_baseline_tail_band_is_the_same_mirrored_for_the_decreasing_orientation() -> None:
    increasing = _increasing().predict(_TAIL, level=0.95)
    decreasing = _decreasing_mirror().predict(_TAIL, level=0.95)

    assert increasing.hi == pytest.approx(1.0 - decreasing.lo, rel=1e-6, abs=1e-15)
    assert increasing.lo == pytest.approx(1.0 - decreasing.hi, rel=1e-6, abs=1e-15)


def test_baseline_tail_lower_bound_of_an_increasing_fit_is_positive_where_it_is_resolvable() -> (
    None
):
    """At severity 1e-3 the curve is 2.6e-11 and its lower bound about 6e-15: far above the
    smallest double, so a positive number, not the edge 0.0 that a linear resolution of 1e-9 (or
    1e-10) of the distance to the edge would report."""
    prediction = _increasing().predict(1e-3, level=0.95)

    assert float(prediction.lo) > 0.0
    assert float(prediction.lo) < float(prediction.estimate)


_FIXED_LOWER_EVENTS = {
    0.1: [9, 14, 34, 56, 64],
    0.3: [25, 30, 46, 62, 68],
}


@pytest.mark.parametrize("severity", [1e-6, 1e-12, 1e-30, 3.0])
@pytest.mark.parametrize("link", ["probit", "logit", "cloglog"])
@pytest.mark.parametrize("lower", [0.1, 0.3])
def test_increasing_fit_with_positive_fixed_lower_band_contains_estimate_in_baseline_tail(
    lower: float, link: Literal["probit", "logit", "cloglog"], severity: float
) -> None:
    """Regression (review defect B2): the increasing fit's bounds are built from the mirror's
    gaps as ``l + gap`` while the estimate is ``1 - estimate_mirror``; the widening to the
    estimate happens on the mirror scale and did not survive the complement, giving
    ``lo = hi = l`` with the estimate one ulp off (``hi < estimate`` for l = 0.3, ``lo > estimate``
    for l = 0.1)."""
    obs = Observations.from_counts(
        _LOG,
        severity=_SEVERITY,
        successes=_FIXED_LOWER_EVENTS[lower],
        trials=[80] * 5,
        outcome="events",
        direction="increasing",
    )
    fit = fit_dose_response(obs, model="binomial", link=link, upper="estimate", lower=lower)
    assert fit.status is Status.OK

    prediction = fit.predict(severity, level=0.95)

    lo, est, hi = float(prediction.lo), float(prediction.estimate), float(prediction.hi)
    assert np.isfinite([lo, est, hi]).all()
    assert lo <= est <= hi, (lo, est, hi)
