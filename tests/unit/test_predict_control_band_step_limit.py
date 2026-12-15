"""``Fit.predict`` at the log-axis control (severity 0.0) must agree with its own s -> 0 limit.

On a log axis the control level is the limit ``P(0) = upper`` of the decreasing curve (or the
increasing curve's ``lower``). Its band is the profile interval of that asymptote, computed from
refits with the asymptote fixed at ``p``. Where the step curve (the scale ``s -> 0`` supremum of
the likelihood) beats every finite-scale refit, the refit does not converge, but the profile
likelihood there *is* the step supremum, so the band exists and must not raise.

Reported by a no-regression sweep: ``predict(0.0)`` raised ``ValueError: ... the inner fit
failed while searching for the bound`` while ``predict(1e-12)`` and ``predict(1e-6)`` returned a
band on the same fit.

The two bands are not the same interval. The control band profiles ``P(0) = upper``. The band
at 1e-12 profiles ``P(1e-12)``, which also admits curves that sit at ``p`` across every positive
severity, 1e-12 included, and climb to ``upper`` only below log-severity about -27. In the limit as
severity tends to 0 it is a superset of the control profile, so the control band lies inside the
1e-12 band up to rounding, and the two bands coincide only where no such competing flat curve
beats the control profile. On the ``decreasing-logit-lower-fixed`` design one does: a flat curve
at 0.83 with a free control level has log-likelihood -10.8476, against the control profile's
-11.78 at ``upper = 0.83``. The tolerances are ``1e-6`` on the estimate and ``1e-4`` relative on
a bound. The estimates agree only where the fitted curve has reached ``upper`` by 1e-12; with a
large fitted scale it has not, and the 1e-12 estimate is the fitted curve there while the control
estimate is exactly ``upper``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Literal

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import binom

from robustmargin import Axis, Fit, Observations, Prediction, Status, fit_dose_response

_LOG = Axis(name="severity", unit="unit", scale="log")
_TINY = 1e-12
_BOUND_RTOL = 1e-4
_ESTIMATE_RTOL = 1e-6


@dataclass(frozen=True)
class _Design:
    severity: tuple[float, ...]
    successes: tuple[int, ...]
    trials: int
    direction: Literal["decreasing", "increasing"]
    link: Literal["probit", "logit", "cloglog"]
    upper: float | Literal["estimate"]
    lower: float | Literal["estimate"]

    def fit(self) -> Fit:
        obs = Observations.from_counts(
            _LOG,
            severity=list(self.severity),
            successes=list(self.successes),
            trials=[self.trials] * len(self.severity),
            outcome="success" if self.direction == "decreasing" else "events",
            direction=self.direction,
        )
        fit = fit_dose_response(
            obs,
            model="binomial",
            link=self.link,
            upper=self.upper,
            lower=self.lower,
        )
        assert fit.status is Status.OK
        return fit


@cache
def _fit(design: _Design) -> Fit:
    return design.fit()


@cache
def _control_band(design: _Design) -> Prediction:
    return _fit(design).predict(0.0, level=0.95)


@cache
def _tiny_band(design: _Design) -> Prediction:
    return _fit(design).predict(_TINY, level=0.95)


def _group(name: str) -> pytest.MarkDecorator:
    # One xdist group per design, so the tests of a design run on one worker and share the
    # cached fit and bands above.
    return pytest.mark.xdist_group(f"test_predict_control_band_step_limit_{name}")


_LOWER_FIXED = _Design(
    (0.0, 0.74, 0.741, 2.512, 7.52, 92.967),
    (19, 19, 18, 16, 19, 15),
    20,
    "decreasing",
    "logit",
    "estimate",
    0.0,
)

_DESIGNS = [
    pytest.param(
        _Design(
            (0.0, 0.616, 5.561, 34.698, 83.204, 142.033, 155.751),
            (87, 86, 81, 15, 10, 12, 12),
            100,
            "decreasing",
            "logit",
            "estimate",
            "estimate",
        ),
        id="decreasing-logit-both-estimated",
        marks=_group("decreasing-logit-both-estimated"),
    ),
    pytest.param(
        _Design(
            (0.55, 1.282, 3.349, 9.808, 11.353),
            (16, 15, 19, 16, 16),
            20,
            "decreasing",
            "probit",
            "estimate",
            0.0,
        ),
        id="decreasing-probit-no-control-level-in-data",
        marks=_group("decreasing-probit-no-control-level-in-data"),
    ),
    pytest.param(
        _Design(
            (0.0, 5.304, 15.534, 45.382, 47.036, 51.884, 101.215),
            (2, 5, 11, 10, 11, 14, 12),
            20,
            "increasing",
            "probit",
            "estimate",
            "estimate",
        ),
        id="increasing-probit-both-estimated",
        marks=_group("increasing-probit-both-estimated"),
    ),
    pytest.param(
        _LOWER_FIXED,
        id="decreasing-logit-lower-fixed",
        marks=_group("decreasing-logit-lower-fixed"),
    ),
]

_AGREEING_DESIGNS = [d for d in _DESIGNS if d.id != "decreasing-logit-lower-fixed"]


@pytest.mark.slow
@pytest.mark.parametrize("design", _DESIGNS)
def test_control_band_is_finite_and_ordered_where_the_step_curve_dominates(
    design: _Design,
) -> None:
    prediction = _control_band(design)

    lo, est, hi = float(prediction.lo), float(prediction.estimate), float(prediction.hi)
    assert 0.0 <= lo <= est <= hi <= 1.0


@pytest.mark.slow
@pytest.mark.parametrize("design", _AGREEING_DESIGNS)
def test_control_estimate_equals_the_vanishing_severity_estimate_where_the_curve_has_reached_upper(
    design: _Design,
) -> None:
    at_control = _control_band(design)
    at_tiny = _tiny_band(design)

    assert float(at_control.estimate) == pytest.approx(float(at_tiny.estimate), rel=_ESTIMATE_RTOL)


@pytest.mark.slow
@_group("decreasing-logit-lower-fixed")
def test_control_estimate_is_upper_and_tiny_severity_estimate_is_the_fitted_curve() -> None:
    # The fitted scale is large (s about 2.6, mu about 8.3 on the log axis), so the curve is still
    # about 1.2e-6 relative below ``upper`` at 1e-12: continuity holds only as severity tends to 0.
    fit = _fit(_LOWER_FIXED)
    assert fit.params is not None
    upper = fit.params["upper"].value
    mu = fit.params["mu"].value
    scale = fit.params["s"].value
    curve = upper * expit(-(np.log(_TINY) - mu) / scale)

    at_control = _control_band(_LOWER_FIXED)
    at_tiny = _tiny_band(_LOWER_FIXED)

    assert float(at_control.estimate) == pytest.approx(upper, rel=1e-12)
    assert float(at_tiny.estimate) == pytest.approx(curve, rel=1e-9)


@pytest.mark.slow
@pytest.mark.parametrize("design", _DESIGNS)
def test_control_band_is_contained_in_the_band_at_a_vanishing_severity(design: _Design) -> None:
    at_control = _control_band(design)
    at_tiny = _tiny_band(design)

    assert float(at_tiny.lo) <= float(at_control.lo) * (1 + _BOUND_RTOL)
    assert float(at_control.hi) <= float(at_tiny.hi) * (1 + _BOUND_RTOL)


@pytest.mark.slow
@pytest.mark.parametrize("design", _AGREEING_DESIGNS)
def test_control_band_equals_the_vanishing_severity_band_without_a_competing_flat_curve(
    design: _Design,
) -> None:
    at_control = _control_band(design)
    at_tiny = _tiny_band(design)

    assert float(at_control.lo) == pytest.approx(float(at_tiny.lo), rel=_BOUND_RTOL)
    assert float(at_control.hi) == pytest.approx(float(at_tiny.hi), rel=_BOUND_RTOL)


def test_flat_curve_with_a_free_control_level_beats_the_control_profile_on_lower_fixed_design() -> (
    None
):
    # The band at 1e-12 profiles P(1e-12) = p, which admits a curve flat at p over every positive
    # severity that climbs to a free upper level only below log-severity about -27. The control
    # profile pins the upper level at p, so that curve is outside it.
    p = 0.83
    ks = np.array([19, 18, 16, 19, 15])
    flat_free_control = binom.logpmf(ks, 20, p).sum() + binom.logpmf(19, 20, 0.95)

    positive = np.array([0.74, 0.741, 2.512, 7.52, 92.967])

    def negative_ll(theta: np.ndarray) -> float:
        a, log_b = theta
        curve = p / (1.0 + np.exp(-(a - np.exp(log_b) * np.log(positive))))
        return float(-binom.logpmf(ks, 20, curve).sum())

    starts = [(a, b) for a in (-3.0, 0.0, 3.0, 8.0) for b in (-6.0, -2.0, 0.0, 2.0)]
    best = min(minimize(negative_ll, s, method="Nelder-Mead").fun for s in starts)
    control_profile = binom.logpmf(19, 20, p) - best

    assert flat_free_control == pytest.approx(-10.8476, abs=1e-4)
    assert control_profile == pytest.approx(-11.7814, abs=1e-3)
    assert flat_free_control > control_profile
