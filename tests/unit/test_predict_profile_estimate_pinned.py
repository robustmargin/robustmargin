"""``Fit.predict(...).estimate`` is unchanged on the profile path.

On an independent binomial fit with an estimated asymptote, ``predict`` replaced the delta band
by a profile-likelihood band. The ``estimate`` is the fitted curve and must not move: the
literals below were computed on the code before the profile band existed. Python's ``repr`` of a
float round-trips, so each literal is the exact double from the machine that recorded it. The
fit is an optimizer fit (BFGS then a Newton polish, gradient tolerance 1e-10), so values are
compared with ``rtol=1e-8`` rather than bit for bit, which would pin one platform's BLAS and
``exp``/``log1p`` rounding. Exact 0.0 estimates must stay exactly 0.0.

The severity lists include far-tail values where the curve is smaller than the smallest double
and the estimate is exactly ``0.0``; the band there is built around that rounded value, never by
changing it.
"""

from __future__ import annotations

import numpy as np
import pytest

from robustmargin import Axis, Fit, Observations, Status, fit_dose_response

_LOG = Axis(name="severity", unit="unit", scale="log")
_LINEAR = Axis(name="severity", unit="unit", scale="linear")


def _fit(
    axis: Axis,
    severity: list[float],
    successes: list[int],
    *,
    upper: float | str,
    direction: str = "decreasing",
) -> Fit:
    obs = Observations.from_counts(
        axis,
        severity=severity,
        successes=successes,
        trials=[80] * len(severity),
        outcome="success" if direction == "decreasing" else "events",
        direction=direction,
    )
    fit = fit_dose_response(
        obs,
        model="binomial",
        link="cloglog",
        upper=upper,
        lower=0.0,
    )
    assert fit.status is Status.OK
    return fit


def _steep_log() -> Fit:
    return _fit(_LOG, [1.0, 2.0, 4.0, 8.0, 16.0], [70, 66, 45, 15, 3], upper="estimate")


def _linear() -> Fit:
    return _fit(
        _LINEAR,
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        [70, 71, 69, 55, 30, 12, 4],
        upper="estimate",
    )


def _increasing_log() -> Fit:
    return _fit(
        _LOG,
        [1.0, 2.0, 4.0, 8.0, 16.0],
        [1, 6, 30, 60, 70],
        upper="estimate",
        direction="increasing",
    )


_CASES = {
    "steep_log_decreasing": (
        _steep_log,
        [0.5, 4.0, 100.0, 1e8],
        [0.9388183415860126, 0.557739914149615, 0.0, 0.0],
    ),
    "linear_decreasing": (
        _linear,
        [3.0, 7.0, 464.0],
        [0.8001790234038377, 0.027072135845490508, 0.0],
    ),
    "log_increasing": (
        _increasing_log,
        [0.0, 1e-300, 2.0, 64.0],
        [0.0, 0.0, 0.08733662611056969, 0.8667225691039744],
    ),
}


@pytest.mark.parametrize("name", sorted(_CASES))
def test_profile_path_estimate_matches_the_pre_profile_values_to_a_cross_platform_tolerance(
    name: str,
) -> None:
    build, severity, expected = _CASES[name]

    prediction = build().predict(severity, level=0.95)

    got = np.asarray(prediction.estimate, dtype=float)
    want = np.asarray(expected, dtype=float)
    assert np.array_equal(got == 0.0, want == 0.0)
    np.testing.assert_allclose(got, want, rtol=1e-8, atol=0.0)
