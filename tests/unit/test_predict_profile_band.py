"""``Fit.predict`` band on an independent binomial fit with an estimated asymptote.

At each severity ``x0`` the band is the profile-likelihood interval for ``P(x0)`` at ``level``:
``{p : 2 (llf_hat - llf_p) <= chi2_1(level)}``, ``llf_p`` the largest log-likelihood subject to
``P(x0) = p``. That is the constraint "the threshold for ``Definition.absolute(p)`` is ``x0``".
Where the deviance stays below the cut-off all the way to the edge of the attainable range (a
fixed asymptote, or 0 / 1 for an estimated one) the bound *is* that edge.

The previous delta band on logit P was ``nan`` where P rounds onto a fixed 0 or 1
asymptote, and finite but wrong in the cloglog tail (``hi`` = 0.29 where the truth is ~1e-10).
The reproductions below are those, so every one of them is ``nan`` or wrong on the delta band.

What is *unchanged* is pinned against values computed on the pre-fix code, to a tight relative
tolerance that holds across platforms: fixed-asymptote binomial bands, clustered bands (any
asymptote spec), Gaussian bands. The pinned numbers are literals, so a change to any of those
paths breaks a test.

Profile calls cost seconds, so the designs are small and the severity lists short.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from robustmargin import (
    Axis,
    ContinuousObservations,
    Fit,
    Observations,
    Prediction,
    Status,
    fit_dose_response,
)
from robustmargin import intervals as intervals_module

LOG = Axis(name="severity", unit="unit", scale="log")
LINEAR = Axis(name="severity", unit="unit", scale="linear")
_LEVEL = 0.95

_STEEP_SEVERITY = [1.0, 2.0, 4.0, 8.0, 16.0]
_STEEP_SUCCESSES = [70, 66, 45, 15, 3]
_STEEP_TRIALS = [80] * 5
_LINEAR_SEVERITY = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
_LINEAR_SUCCESSES = [70, 71, 69, 55, 30, 12, 4]
_LINEAR_TRIALS = [80] * 7
_INCREASING_SEVERITY = [1.9, 2.0, 4.32, 12.85, 13.57, 15.32]
_INCREASING_EVENTS = [12, 25, 38, 50, 63, 76]


def _fit(
    axis: Axis,
    severity: list[float],
    successes: list[int],
    trials: list[int],
    *,
    link: str,
    upper: Any,
    lower: Any,
    direction: str = "decreasing",
) -> Fit:
    obs = Observations.from_counts(
        axis,
        severity=severity,
        successes=successes,
        trials=trials,
        outcome="success" if direction == "decreasing" else "events",
        direction=direction,
    )
    return fit_dose_response(obs, model="binomial", link=link, upper=upper, lower=lower)


def _steep_fit(link: str) -> Fit:
    """The steep fit: log axis, upper estimated, lower fixed at 0."""
    fit = _fit(
        LOG,
        _STEEP_SEVERITY,
        _STEEP_SUCCESSES,
        _STEEP_TRIALS,
        link=link,
        upper="estimate",
        lower=0.0,
    )
    assert fit.status is Status.OK
    return fit


def _linear_fit() -> Fit:
    fit = _fit(
        LINEAR,
        _LINEAR_SEVERITY,
        _LINEAR_SUCCESSES,
        _LINEAR_TRIALS,
        link="cloglog",
        upper="estimate",
        lower=0.0,
    )
    assert fit.status is Status.OK
    return fit


def _increasing_fit() -> Fit:
    fit = _fit(
        LOG,
        _INCREASING_SEVERITY,
        _INCREASING_EVENTS,
        [80] * 6,
        link="cloglog",
        upper=1.0,
        lower="estimate",
        direction="increasing",
    )
    assert fit.status is Status.OK
    return fit


def _decreasing_complement() -> Fit:
    fit = _fit(
        LOG,
        _INCREASING_SEVERITY,
        [80 - k for k in _INCREASING_EVENTS],
        [80] * 6,
        link="cloglog",
        upper="estimate",
        lower=0.0,
    )
    assert fit.status is Status.OK
    return fit


def _assert_band_is_sane(fit: Fit, prediction: Prediction) -> None:
    """Finite, ordered, inside [0, 1] and inside the range the fixed asymptotes allow."""
    assert fit.params is not None
    lo, est, hi = prediction.lo, prediction.estimate, prediction.hi
    assert np.isfinite(lo).all(), f"lo = {lo}"
    assert np.isfinite(hi).all(), f"hi = {hi}"
    assert np.isfinite(est).all()
    assert (lo <= est).all(), f"lo {lo} above estimate {est}"
    assert (est <= hi).all(), f"estimate {est} above hi {hi}"
    assert (lo >= 0.0).all() and (hi <= 1.0).all()
    floor, ceiling = fit.params["lower"], fit.params["upper"]
    if floor.fixed:
        assert (lo >= floor.value).all(), f"lo {lo} below the fixed lower {floor.value}"
    if ceiling.fixed:
        assert (hi <= ceiling.value).all(), f"hi {hi} above the fixed upper {ceiling.value}"


# --- the extrapolated-tail reproductions are finite and ordered ---------------------

_STEEP_CASES = [
    pytest.param("cloglog", [1.0, 16.0, 100.0, 1e3, 1e8], id="cloglog-log-axis"),
    pytest.param("logit", [1.0, 16.0, 1e8], id="logit-log-axis"),
]


@pytest.mark.parametrize(("link", "severities"), _STEEP_CASES)
def test_steep_log_axis_band_is_finite_ordered_and_attainable(
    link: str, severities: list[float]
) -> None:
    fit = _steep_fit(link)

    _assert_band_is_sane(fit, fit.predict(severities, level=_LEVEL))


def test_steep_linear_axis_band_is_finite_ordered_and_attainable_far_beyond_the_data() -> None:
    fit = _linear_fit()

    _assert_band_is_sane(fit, fit.predict([7.0, 464.0, 924.0], level=_LEVEL))


def test_steep_increasing_example_band_is_finite_ordered_and_mirrored() -> None:
    increasing = _increasing_fit()
    decreasing = _decreasing_complement()
    x = [0.75 * _INCREASING_SEVERITY[0], *_INCREASING_SEVERITY, 1.5 * _INCREASING_SEVERITY[-1]]

    inc = increasing.predict(x, level=_LEVEL)
    dec = decreasing.predict(x, level=_LEVEL)

    _assert_band_is_sane(increasing, inc)
    _assert_band_is_sane(decreasing, dec)
    assert inc.lo == pytest.approx(1.0 - dec.hi, rel=1e-9, abs=1e-12)
    assert inc.hi == pytest.approx(1.0 - dec.lo, rel=1e-9, abs=1e-12)


def test_lower_bound_is_exactly_zero_where_the_estimate_underflows_and_lower_is_fixed_at_zero() -> (
    None
):
    """At 1e3 and 1e8 the cloglog estimate is exp(-exp(z)) with z of 7 and 24: below the smallest
    double, so the point estimate is 0.0, and ``lo <= estimate`` leaves 0.0 as the only bound."""
    fit = _steep_fit("cloglog")

    prediction = fit.predict([1e3, 1e8], level=_LEVEL)

    assert (prediction.estimate == 0.0).all()
    assert (prediction.lo == 0.0).all(), prediction.lo
    assert np.isfinite(prediction.hi).all()
    assert (prediction.hi > 0.0).all()


def test_far_tail_lower_bound_is_exactly_zero_on_the_linear_axis() -> None:
    prediction = _linear_fit().predict([464.0, 924.0], level=_LEVEL)

    assert (prediction.estimate == 0.0).all()
    assert (prediction.lo == 0.0).all(), prediction.lo
    assert np.isfinite(prediction.hi).all()
    assert (prediction.hi > 0.0).all()


@pytest.mark.parametrize(
    ("fit_factory", "x0"),
    [
        pytest.param(lambda: _steep_fit("cloglog"), 96.0, id="cloglog-6x-max"),
        pytest.param(_linear_fit, 12.0, id="linear-beyond"),
    ],
)
def test_point_estimate_rounded_onto_the_asymptote_is_unchanged_and_inside_the_band(
    fit_factory: Any, x0: float
) -> None:
    """The estimate stays the value the unchanged formula gives (the fixed asymptote, 0.0, though
    the true curve is positive); the band is widened to contain it, never the estimate refined."""
    prediction = fit_factory().predict(x0, level=_LEVEL)

    assert float(prediction.estimate) == 0.0
    assert float(prediction.lo) <= float(prediction.estimate) <= float(prediction.hi)


def test_cloglog_tail_upper_bound_is_far_below_the_delta_band_value() -> None:
    """at 6x the largest severity the delta band gave hi = 0.29 where the truth is of
    the order 1e-10 (the oracle test pins the value; this is the order of magnitude)."""
    fit = _steep_fit("cloglog")

    prediction = fit.predict(6.0 * _STEEP_SEVERITY[-1], level=_LEVEL)

    assert float(prediction.hi) < 1e-6


def test_wider_level_never_gives_a_narrower_band_through_the_far_tail() -> None:
    fit = _steep_fit("cloglog")
    x = [1.0, 8.0, 16.0, 100.0, 1e3]

    narrow = fit.predict(x, level=0.8)
    wide = fit.predict(x, level=0.95)

    assert np.isfinite(narrow.lo).all() and np.isfinite(wide.hi).all()
    assert (wide.lo <= narrow.lo).all()
    assert (wide.hi >= narrow.hi).all()


# --- the log-axis control --------------------------------------------------------------------


def test_control_band_agrees_with_a_severity_a_hair_above_zero_on_a_log_axis() -> None:
    """``predict(0)`` is the profile interval for ``upper``. ``predict(1e-12)`` goes through the
    ordinary profile path at a severity where the curve is ``upper`` to machine precision, so the
    two are the same interval computed by two different code paths. The tolerance is 1e-4
    absolute on a probability: both are roots of the same deviance cut-off, each located to far
    better than that, and the paths differ in their inner optimiser (a refit with ``upper``
    fixed against the profile chart), whose tolerance is the limit."""
    fit = _steep_fit("logit")
    assert fit.params is not None

    control = fit.predict(0.0, level=_LEVEL)
    near = fit.predict(1e-12, level=_LEVEL)

    assert float(control.estimate) == fit.params["upper"].value
    assert float(control.lo) < float(control.estimate) < float(control.hi)
    assert float(control.lo) == pytest.approx(float(near.lo), abs=1e-4)
    assert float(control.hi) == pytest.approx(float(near.hi), abs=1e-4)


def test_control_band_of_an_increasing_fit_is_the_mirrored_band_of_the_decreasing_fit() -> None:
    increasing = _increasing_fit()
    decreasing = _decreasing_complement()
    assert increasing.params is not None

    inc = increasing.predict(0.0, level=_LEVEL)
    dec = decreasing.predict(0.0, level=_LEVEL)

    assert float(inc.estimate) == increasing.params["lower"].value
    assert float(inc.lo) == pytest.approx(1.0 - float(dec.hi), rel=1e-9, abs=1e-12)
    assert float(inc.hi) == pytest.approx(1.0 - float(dec.lo), rel=1e-9, abs=1e-12)


# --- the band is built from the profile machinery ---------------------------------------------


class _CallCounter:
    def __init__(self, real: Any) -> None:
        self.calls = 0
        self._real = real

    def __call__(self, *args: Any, **kwargs: Any) -> float | None:
        self.calls += 1
        return self._real(*args, **kwargs)


def test_band_on_an_estimated_asymptote_fit_is_computed_by_the_profile_likelihood(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counter = _CallCounter(intervals_module._estimated_profile_llf)
    monkeypatch.setattr(intervals_module, "_estimated_profile_llf", counter)

    _steep_fit("logit").predict(8.0, level=_LEVEL)

    assert counter.calls > 0


def test_repeated_severities_are_evaluated_once(monkeypatch: pytest.MonkeyPatch) -> None:
    fit = _steep_fit("logit")
    original = intervals_module._estimated_profile_llf
    single = _CallCounter(original)
    monkeypatch.setattr(intervals_module, "_estimated_profile_llf", single)
    one = fit.predict([8.0], level=_LEVEL)
    repeated = _CallCounter(original)
    monkeypatch.setattr(intervals_module, "_estimated_profile_llf", repeated)

    three = fit.predict([8.0, 8.0, 8.0], level=_LEVEL)

    assert single.calls > 0
    assert repeated.calls == single.calls
    assert three.lo.shape == (3,)
    assert np.array_equal(three.lo, np.repeat(one.lo, 3))
    assert np.array_equal(three.hi, np.repeat(one.hi, 3))


def test_unsorted_input_keeps_its_order_and_a_scalar_stays_zero_dimensional() -> None:
    fit = _steep_fit("logit")

    unsorted = fit.predict([16.0, 2.0, 8.0], level=_LEVEL)
    ordered = fit.predict([2.0, 8.0, 16.0], level=_LEVEL)
    scalar = fit.predict(8.0, level=_LEVEL)

    assert np.array_equal(unsorted.lo, ordered.lo[[2, 0, 1]])
    assert np.array_equal(unsorted.hi, ordered.hi[[2, 0, 1]])
    assert scalar.lo.shape == () and scalar.hi.shape == ()
    assert float(scalar.lo) == ordered.lo[1]


def test_profile_that_cannot_be_computed_at_a_severity_raises_naming_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit = _steep_fit("logit")
    monkeypatch.setattr(intervals_module, "_estimated_profile_llf", lambda *a, **k: None)

    with pytest.raises(ValueError, match=r"6\.25"):
        fit.predict([6.25], level=_LEVEL)


def test_one_failed_severity_fails_the_whole_call_and_returns_no_partial_band(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit = _steep_fit("logit")
    real = intervals_module._estimated_profile_llf
    failing_theta = float(np.log(11.5))

    def fails_at_one_severity(theta: float, *args: Any, **kwargs: Any) -> float | None:
        if theta == pytest.approx(failing_theta):
            return None
        return real(theta, *args, **kwargs)

    monkeypatch.setattr(intervals_module, "_estimated_profile_llf", fails_at_one_severity)

    with pytest.raises(ValueError, match=r"11\.5"):
        fit.predict([2.0, 11.5, 16.0], level=_LEVEL)


# --- a bound on the wrong side of the estimate --------------------------------------------------
#
# `_profile_band_at` is replaced by a wrapper that returns the real band with one bound moved, so
# the check in `_profile_band_estimated` is exercised through `Fit.predict` itself.


def _patch_band_bound(monkeypatch: pytest.MonkeyPatch, *, lo: Any = None, hi: Any = None) -> None:
    """Replace the band's bounds with ``lo(est, real_lo)`` / ``hi(est, real_hi)`` where given."""
    real = intervals_module._profile_band_at

    def patched(
        fit: Fit, value: float, *, counters: dict[str, set[float]], **kwargs: Any
    ) -> tuple[float, float, float, float]:
        band_lo, band_hi, lo_gap, hi_gap = real(fit, value, counters=counters, **kwargs)
        return (
            band_lo if lo is None else lo(band_lo),
            band_hi if hi is None else hi(band_hi),
            lo_gap,
            hi_gap,
        )

    monkeypatch.setattr(intervals_module, "_profile_band_at", patched)


def test_lower_bound_above_the_estimate_raises_naming_the_severity_and_the_side(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit = _steep_fit("logit")
    estimate = float(fit.predict(8.0, level=_LEVEL).estimate)
    _patch_band_bound(monkeypatch, lo=lambda _: estimate * 1.5)

    with pytest.raises(ValueError, match=r"severity 8\.0.*lower bound"):
        fit.predict(8.0, level=_LEVEL)


def test_upper_bound_below_the_estimate_raises_naming_the_severity_and_the_side(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit = _steep_fit("logit")
    estimate = float(fit.predict(8.0, level=_LEVEL).estimate)
    _patch_band_bound(monkeypatch, hi=lambda _: estimate * 0.5)

    with pytest.raises(ValueError, match=r"severity 8\.0.*upper bound"):
        fit.predict(8.0, level=_LEVEL)


def test_bound_just_over_eight_ulp_on_the_wrong_side_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit = _steep_fit("logit")
    estimate = float(fit.predict(8.0, level=_LEVEL).estimate)
    _patch_band_bound(monkeypatch, lo=lambda _: estimate + 9.0 * float(np.spacing(estimate)))

    with pytest.raises(ValueError, match="lower bound"):
        fit.predict(8.0, level=_LEVEL)


def test_bound_within_eight_ulp_of_the_estimate_is_clamped_onto_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit = _steep_fit("logit")
    estimate = float(fit.predict(8.0, level=_LEVEL).estimate)
    step = 8.0 * float(np.spacing(estimate))
    _patch_band_bound(monkeypatch, lo=lambda _: estimate + step, hi=lambda _: estimate - step)

    prediction = fit.predict(8.0, level=_LEVEL)

    assert float(prediction.lo) == estimate
    assert float(prediction.hi) == estimate


def test_bound_on_the_wrong_side_is_clamped_where_the_estimate_is_exactly_the_fixed_asymptote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At 1e3 the cloglog estimate underflows onto the fixed lower asymptote 0.0; a lower bound
    far above it is then absorbed by the clamp rather than raising."""
    fit = _steep_fit("cloglog")
    _patch_band_bound(monkeypatch, lo=lambda _: 1e-5)

    prediction = fit.predict(1e3, level=_LEVEL)

    assert float(prediction.estimate) == 0.0
    assert float(prediction.lo) == 0.0


def test_bound_far_on_the_wrong_side_raises_for_an_estimate_that_is_not_on_an_asymptote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The clamp exemption is for an estimate exactly on a fixed asymptote only."""
    fit = _steep_fit("cloglog")
    estimate = float(fit.predict(8.0, level=_LEVEL).estimate)
    assert 0.0 < estimate < 1.0
    _patch_band_bound(monkeypatch, lo=lambda _: 1e-5 + estimate)

    with pytest.raises(ValueError, match="lower bound"):
        fit.predict(8.0, level=_LEVEL)


# --- `warnings` --------------------------------------------------------------------------------


def test_a_clean_profile_band_has_no_warnings() -> None:
    prediction = _steep_fit("logit").predict([2.0, 8.0], level=_LEVEL)

    assert prediction.warnings == ()
    assert isinstance(prediction.warnings, tuple)


def test_predict_path_warnings_start_with_fit_predict_and_name_the_severities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The profile machinery records the severities where an alternative start was skipped or
    the wall refit failed; the aggregation reports each in a ``Fit.predict:`` note."""
    fit = _steep_fit("logit")
    real = intervals_module._profile_band_at

    def noting(
        fit: Fit, value: float, *, counters: dict[str, set[float]], **kwargs: Any
    ) -> tuple[float, float, float, float]:
        counters["failed"].add(value)
        counters["wall"].add(value)
        return real(fit, value, counters=counters, **kwargs)

    monkeypatch.setattr(intervals_module, "_profile_band_at", noting)

    prediction = fit.predict([2.0, 6.25], level=_LEVEL)

    assert len(prediction.warnings) == 2
    for note in prediction.warnings:
        assert note.startswith("Fit.predict:")
        assert "2.0" in note and "6.25" in note


def test_increasing_fit_prediction_carries_the_predict_path_warnings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit = _increasing_fit()
    real = intervals_module._profile_band_at

    def noting(
        fit: Fit, value: float, *, counters: dict[str, set[float]], **kwargs: Any
    ) -> tuple[float, float, float, float]:
        counters["wall"].add(value)
        return real(fit, value, counters=counters, **kwargs)

    monkeypatch.setattr(intervals_module, "_profile_band_at", noting)

    prediction = fit.predict([8.0], level=_LEVEL)

    assert len(prediction.warnings) == 1
    assert prediction.warnings[0].startswith("Fit.predict:")
    assert "8.0" in prediction.warnings[0]


def test_fixed_asymptote_and_gaussian_predictions_have_no_warnings() -> None:
    fixed = _fit(
        LOG, _STEEP_SEVERITY, _STEEP_SUCCESSES, _STEEP_TRIALS, link="probit", upper=1.0, lower=0.0
    )

    assert fixed.predict([2.0, 8.0], level=_LEVEL).warnings == ()
    assert _gaussian().predict([2.0, 8.0], level=_LEVEL).warnings == ()


# --- unchanged paths, equal to the pre-fix code to a cross-platform tolerance ---------------
#
# Each ``_PINNED`` entry was computed on the code before the profile band existed. Python's
# ``repr`` of a float round-trips, so the literals are the exact doubles from the machine that
# recorded them. Last-bit differences in BLAS, ``exp`` and ``log1p`` between platforms move the
# fitted parameters by a few ulp, so values are compared with a relative tolerance rather than
# bit for bit: ``nan`` positions must match, and the exact 0.0 / 1.0 edges must stay exact.
# Fits that go through an optimizer (estimated asymptote, Gaussian) stop at a gradient
# tolerance of 1e-10 and can land a little differently across platforms, so they get 1e-8.


def _fixed_log_probit() -> Fit:
    return _fit(
        LOG,
        [0.5, 1.0, 2.0, 4.0, 8.0],
        [78, 70, 40, 12, 2],
        [80] * 5,
        link="probit",
        upper=1.0,
        lower=0.0,
    )


def _fixed_linear_logit_inner() -> Fit:
    return _fit(
        LINEAR,
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [76, 74, 60, 35, 12, 5],
        [80] * 6,
        link="logit",
        upper=0.95,
        lower=0.05,
    )


def _fixed_increasing_cloglog() -> Fit:
    return _fit(
        LOG,
        [1.0, 2.0, 4.0, 8.0, 16.0],
        [3, 12, 38, 66, 78],
        [80] * 5,
        link="cloglog",
        upper=0.97,
        lower=0.0,
        direction="increasing",
    )


_CLUSTER_LEVELS = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0]
_CLUSTER_BASE = [18, 17, 14, 8, 3, 1]
_CLUSTER_OFFSETS = [-1, 0, 1, 0, -1, 1, 0, 1]


def _clustered(link: str, upper: Any, lower: Any) -> Fit:
    """Eight clusters of 20 trials at every level, rates falling from 0.9 to 0.05, with a small
    deterministic cluster-by-level offset (so the cluster scores are not collinear)."""
    severity: list[float] = []
    successes: list[int] = []
    cluster: list[str] = []
    for c in range(8):
        for i, (x, k) in enumerate(zip(_CLUSTER_LEVELS, _CLUSTER_BASE, strict=True)):
            offset = _CLUSTER_OFFSETS[(c + 3 * i) % len(_CLUSTER_OFFSETS)]
            severity.append(x)
            successes.append(min(19, max(1, k + offset)))
            cluster.append(f"c{c}")
    obs = Observations.from_counts(
        LOG,
        severity=severity,
        successes=successes,
        trials=[20] * len(severity),
        outcome="success",
        direction="decreasing",
        cluster=cluster,
    )
    return fit_dose_response(
        obs, model="binomial", link=link, upper=upper, lower=lower, dependence="clustered"
    )


def _gaussian() -> Fit:
    levels = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0]
    mean = [9.8, 9.1, 7.2, 4.1, 1.9, 1.1]
    wiggle = [-0.3, 0.1, 0.2]
    severity = [x for x in levels for _ in wiggle]
    value = [m + w for m in mean for w in wiggle]
    obs = ContinuousObservations.from_observations(
        LOG, severity=severity, value=value, outcome="response", direction="decreasing"
    )
    return fit_dose_response(
        obs, model="gaussian", link="logit", upper="estimate", lower="estimate"
    )


_PINNED_SEVERITY: dict[str, list[float]] = {
    "fixed_log_probit": [0.0, 0.25, 1.0, 3.0, 8.0, 50.0, 1e6],
    "fixed_linear_logit_inner": [0.0, 0.5, 3.3, 6.0, 12.0, 100.0],
    "fixed_increasing_cloglog": [0.0, 0.5, 4.0, 16.0, 40.0, 1e3],
    "clustered_probit_upper": [0.0, 0.5, 1.0, 3.0, 16.0, 100.0, 1e4],
    "clustered_cloglog_both": [0.0, 0.5, 3.0, 16.0, 60.0],
    "clustered_logit_fixed": [0.0, 0.5, 3.0, 16.0, 1e5],
    "gaussian": [0.0, 0.5, 3.0, 16.0, 100.0],
}

_BUILDERS: dict[str, Any] = {
    "fixed_log_probit": _fixed_log_probit,
    "fixed_linear_logit_inner": _fixed_linear_logit_inner,
    "fixed_increasing_cloglog": _fixed_increasing_cloglog,
    "clustered_probit_upper": lambda: _clustered("probit", "estimate", 0.0),
    "clustered_cloglog_both": lambda: _clustered("cloglog", "estimate", "estimate"),
    "clustered_logit_fixed": lambda: _clustered("logit", 0.92, 0.02),
    "gaussian": _gaussian,
}

# name -> (estimate, lo, hi) at _PINNED_SEVERITY[name], level 0.95.
_PINNED: dict[str, tuple[list[float], list[float], list[float]]] = {
    "fixed_log_probit": (
        [
            1.0,
            0.999081436109602,
            0.8545343502027176,
            0.2823517912120098,
            0.021033502688533212,
            9.91779529613268e-07,
            0.0,
        ],
        [
            1.0,
            0.9953016239662247,
            0.7940922279511347,
            0.22188275094842225,
            0.0083288471005446,
            1.6680157366444348e-08,
            0.0,
        ],
        [
            1.0,
            0.9998601841710362,
            0.901727675528373,
            0.3497896826571919,
            0.04730792270194284,
            3.340556848474563e-05,
            0.0,
        ],
    ),
    "fixed_linear_logit_inner": (
        [
            0.9487982954871751,
            0.9471365219030232,
            0.685085024361898,
            0.0692278013381592,
            0.05000057346872999,
            0.050000000000000044,
        ],
        [
            0.9439729432184563,
            0.9383245929114141,
            0.6038896331549912,
            0.05730543864989346,
            0.0500000185177506,
            0.050000000000000044,
        ],
        [
            0.9497614291556562,
            0.9493029301175651,
            0.7539737013120517,
            0.09952777121038991,
            0.050017759193122124,
            0.050000000000000044,
        ],
    ),
    "fixed_increasing_cloglog": (
        [0.0, 0.014695846147468772, 0.435973454402371, 0.9689979256649823, 0.969999999999999, 0.97],
        [
            0.0,
            0.006596417453008319,
            0.37076638806541307,
            0.9569204935933813,
            0.9699999001983075,
            0.97,
        ],
        [0.0, 0.032570641753933094, 0.5070203432740619, 0.9699834185790703, 0.97, 0.97],
    ),
    "clustered_probit_upper": (
        [
            0.9125497302143203,
            0.9006541636476271,
            0.8464045690218285,
            0.5431348138425804,
            0.048713312886655036,
            0.000123256137495531,
            0.0,
        ],
        [
            0.8784737762466772,
            0.8725635943442624,
            0.8224766161623186,
            0.5218880239472182,
            0.03475459399484238,
            2.8738089006534102e-05,
            float("nan"),
        ],
        [
            0.937747884187441,
            0.9230984954093732,
            0.8676264090958438,
            0.5642258090614323,
            0.06788408099414252,
            0.0005284747387607906,
            float("nan"),
        ],
    ),
    "clustered_cloglog_both": (
        [
            0.9138299358245041,
            0.8871601596343368,
            0.5631462151898593,
            0.07366166701456822,
            0.07320189433507396,
        ],
        [
            0.8768576269569793,
            0.8639873552350288,
            0.5379893468973462,
            0.05274125552260892,
            0.05186384532333243,
        ],
        [
            0.9404554697937623,
            0.9068107870171633,
            0.5879823380910232,
            0.10198695353902756,
            0.10237106107105472,
        ],
    ),
    "clustered_logit_fixed": (
        [0.92, 0.9028548058167098, 0.541040260780306, 0.06006002001963562, 0.020000000885090463],
        [0.92, 0.8918644428483525, 0.5208147470562066, 0.0474598464907563, 0.020000000064584356],
        [0.92, 0.9096032866313896, 0.5609756433782624, 0.07805718256313354, 0.020000012129651745],
    ),
    "gaussian": (
        [
            9.822966902398754,
            9.634058295862962,
            5.427862942545951,
            1.1129231821069467,
            0.857756304709979,
        ],
        [
            9.541244320811323,
            9.40653533376323,
            5.182568737633225,
            0.8387704578812509,
            0.4732027618216431,
        ],
        [
            10.104689483986185,
            9.861581257962694,
            5.673157147458677,
            1.3870759063326425,
            1.2423098475983148,
        ],
    ),
}


_OPTIMIZER_FITS = {"clustered_probit_upper", "clustered_cloglog_both", "gaussian"}


def _assert_close_across_platforms(actual: Any, expected: list[float], rtol: float) -> None:
    got = np.asarray(actual, dtype=float)
    want = np.asarray(expected, dtype=float)
    assert got.shape == want.shape
    assert np.array_equal(np.isnan(got), np.isnan(want))
    edge = (want == 0.0) | (want == 1.0)
    assert np.array_equal(got[edge], want[edge])
    keep = ~np.isnan(want) & ~edge
    np.testing.assert_allclose(got[keep], want[keep], rtol=rtol, atol=0.0)


@pytest.mark.parametrize("name", sorted(_BUILDERS))
def test_unchanged_path_band_matches_the_pre_fix_values_to_a_cross_platform_tolerance(
    name: str,
) -> None:
    fit = _BUILDERS[name]()
    assert fit.status is Status.OK

    prediction = fit.predict(_PINNED_SEVERITY[name], level=_LEVEL)

    rtol = 1e-8 if name in _OPTIMIZER_FITS else 1e-12
    estimate, lo, hi = _PINNED[name]
    _assert_close_across_platforms(prediction.estimate, estimate, rtol)
    _assert_close_across_platforms(prediction.lo, lo, rtol)
    _assert_close_across_platforms(prediction.hi, hi, rtol)


@pytest.mark.parametrize("name", ["clustered_probit_upper", "clustered_cloglog_both"])
def test_clustered_estimated_asymptote_band_never_calls_the_profile(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    fit = _BUILDERS[name]()
    monkeypatch.setattr(intervals_module, "_estimated_profile_llf", lambda *a, **k: None)

    prediction = fit.predict([0.5, 3.0], level=_LEVEL)

    assert prediction.warnings == ()
    assert np.isfinite(prediction.lo).all() and np.isfinite(prediction.hi).all()


def test_fixed_asymptote_band_never_calls_the_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    fit = _fixed_log_probit()
    monkeypatch.setattr(intervals_module, "_estimated_profile_llf", lambda *a, **k: None)

    prediction = fit.predict([0.5, 3.0, 50.0], level=_LEVEL)

    assert np.isfinite(prediction.lo).all() and np.isfinite(prediction.hi).all()
