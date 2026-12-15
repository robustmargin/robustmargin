"""Duality between ``threshold(..., interval_method="profile")`` and ``Fit.predict``'s band.

On an independent binomial fit with an estimated asymptote both are the same deviance cut-off
read on two axes. The profile threshold interval for ``Definition.absolute(p)`` is
``{x0 : p is inside the profile band of P(x0)}``, so at its ends ``p`` sits on the edge of the
band: for a decreasing fit the curve is above ``p`` to the left of the estimate and below it to
the right, hence

* at ``t.lo`` the band's **lower** edge is ``p`` (``p`` is below the estimate there);
* at ``t.hi`` the band's **upper** edge is ``p``.

Tolerance. Both ends are roots located by the same profile machinery, so they agree to the root
finders' tolerance. ``1e-5`` absolute on a probability is two to three orders looser than that and
three orders tighter than any difference between the profile and the delta band, which is what
this test exists to tell apart.

Thresholds next to a tested level are excluded (``_NEAR_TESTED_LEVEL``). The profile is
discontinuous at a tested level: just above it the step-curve supremum makes the deviance flat in
``p``, so the band's edge is not continuous in ``x`` there and duality cannot hold to ``1e-5``.

A profile call costs seconds, so the example count is small and the deadline is off.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
from hypothesis import HealthCheck, Phase, assume, given, settings
from hypothesis import strategies as st

from robustmargin import (
    Axis,
    Censoring,
    Definition,
    Observations,
    Status,
    fit_dose_response,
    threshold,
)

_AXIS = Axis(name="severity", unit="unit", scale="log")
_SEVERITIES = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
_TOLERANCE = 1e-5
_CASES = [("estimate", 0.0), ("estimate", "estimate")]
# A threshold bound within this relative distance of a tested level is outside the property.
_NEAR_TESTED_LEVEL = 1e-6


def _near_a_tested_level(x: float, severity: list[float]) -> bool:
    return any(abs(x - level) <= _NEAR_TESTED_LEVEL * level for level in severity)


@st.composite
def _decreasing_counts(draw: st.DrawFn) -> tuple[list[float], list[int], list[int]]:
    """Counts falling from near ``top`` to near ``bottom`` across a log-spaced grid, with a
    midpoint and a width drawn, and every level keeping a success and a failure."""
    n_levels = draw(st.integers(min_value=5, max_value=6))
    severity = _SEVERITIES[:n_levels]
    trials = draw(
        st.lists(st.integers(min_value=60, max_value=120), min_size=n_levels, max_size=n_levels)
    )
    top = draw(st.floats(min_value=0.80, max_value=0.97))
    bottom = draw(st.floats(min_value=0.03, max_value=0.20))
    middle = draw(st.floats(min_value=math.log(2.0), max_value=math.log(16.0)))
    width = draw(st.floats(min_value=0.3, max_value=1.0))
    successes = []
    for x, n in zip(severity, trials, strict=True):
        falling = 1.0 / (1.0 + math.exp((math.log(x) - middle) / width))
        k = round(n * (bottom + (top - bottom) * falling))
        successes.append(min(max(k, 1), n - 1))
    return severity, successes, trials


def _profile_threshold(
    upper: str,
    lower: str | float,
    link: str,
    target: float,
    successes: list[int],
    trials: list[int],
) -> tuple[Any, Any]:
    severity = _SEVERITIES[: len(successes)]
    obs = Observations.from_counts(
        _AXIS,
        severity=severity,
        successes=successes,
        trials=trials,
        outcome="success",
        direction="decreasing",
    )
    fit = fit_dose_response(obs, model="binomial", link=link, upper=upper, lower=lower)
    t = threshold(
        fit,
        definition=Definition.absolute(target),
        interval_method="profile",
        level=0.95,
    )
    return fit, t


@pytest.mark.slow
@pytest.mark.parametrize(("upper", "lower"), _CASES, ids=["upper", "upper-and-lower"])
@given(
    counts=_decreasing_counts(),
    link=st.sampled_from(["probit", "logit", "cloglog"]),
    target=st.sampled_from([0.3, 0.5]),
)
@settings(
    max_examples=4,
    deadline=None,
    # A failing example is reported as drawn: shrinking would repeat multi-second profile calls.
    phases=[Phase.explicit, Phase.reuse, Phase.generate],
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)
def test_predict_band_edge_at_a_profile_threshold_bound_is_the_target(
    upper: str,
    lower: str | float,
    counts: tuple[list[float], list[int], list[int]],
    link: str,
    target: float,
) -> None:
    severity, successes, trials = counts
    obs = Observations.from_counts(
        _AXIS,
        severity=severity,
        successes=successes,
        trials=trials,
        outcome="success",
        direction="decreasing",
    )
    fit = fit_dose_response(obs, model="binomial", link=link, upper=upper, lower=lower)
    assume(fit.status is Status.OK)
    level = 0.95
    t = threshold(
        fit,
        definition=Definition.absolute(target),
        interval_method="profile",
        level=level,
    )
    assume(t.status is Status.OK and t.censoring is Censoring.NONE)
    assume(t.lo is not None and t.hi is not None and 0.0 < t.lo < t.hi)
    assert t.lo is not None and t.hi is not None
    assume(not _near_a_tested_level(t.lo, severity) and not _near_a_tested_level(t.hi, severity))

    at_lo = fit.predict(t.lo, level=level)
    at_hi = fit.predict(t.hi, level=level)

    assert float(at_lo.lo) == pytest.approx(target, abs=_TOLERANCE), (
        f"band at threshold lo {t.lo}: [{float(at_lo.lo)}, {float(at_lo.hi)}], target {target}"
    )
    assert float(at_hi.hi) == pytest.approx(target, abs=_TOLERANCE), (
        f"band at threshold hi {t.hi}: [{float(at_hi.lo)}, {float(at_hi.hi)}], target {target}"
    )


@pytest.mark.slow
def test_threshold_bound_next_to_a_tested_level_is_excluded_from_the_duality_property() -> None:
    """Falsifying example found by hypothesis: ``upper-and-lower``, probit, target 0.3, successes
    [44, 25, 6, 2, 2] of 60. The profile threshold's ``lo`` is 1.999999999913, a hair under the
    tested level 2.0, where the profile is discontinuous and the band edge is not ``p`` to 1e-5."""
    fit, t = _profile_threshold("estimate", "estimate", "probit", 0.3, [44, 25, 6, 2, 2], [60] * 5)

    assert fit.status is Status.OK and t.status is Status.OK
    assert t.lo is not None and t.hi is not None
    assert _near_a_tested_level(t.lo, _SEVERITIES[:5])
    assert not _near_a_tested_level(3.0, _SEVERITIES[:5])
