"""A crossing too large or too small to be a severity is ``UNREACHABLE``, never an error.

On a log axis the closed-form crossing ``theta_hat = mu + s * z*`` is a log-severity, and the
natural-scale value is ``exp(theta_hat)``. A converged fit can place ``theta_hat`` beyond
``log(sys.float_info.max)`` (about 709.78), for example a nearly flat curve whose slope and
location are both in the thousands. No finite severity corresponds to such a crossing, so
``threshold()`` follows the same route as a crossing at or below severity 0: it returns a
``Threshold`` with ``status=UNREACHABLE``, ``value``, ``lo`` and ``hi`` of ``None``,
``censoring=NONE``, ``interval_method="exact_bound"`` and a warning that starts with
``"threshold: "``, says the crossing is beyond the largest representable severity, and names the
solved transformed-axis value.

What is pinned here:

* **The falsifying fit.** A four-level aggregated design with fixed asymptotes (upper 1, lower 0)
  fits OK with ``mu`` near 1608 and ``s`` near 4639; its midpoint threshold used to raise
  ``OverflowError: math range error``.
* **Every interval method.** Profile, delta and cell bootstrap (fixed seed) all return the same
  ``UNREACHABLE`` result instead of raising.
* **The boundary.** With ``mu`` just above the limit the result is ``UNREACHABLE``; with ``mu`` just
  below it the value is finite and the result is an ordinary ``OK`` threshold, whatever the
  interval method.
* **It travels.** The result survives ``to_dict`` / ``from_dict`` with its status and warning.
* **The other end.** On a log axis a ``theta_hat`` below about -745 has ``exp(theta_hat)``
  underflow silently to 0.0. That is also ``UNREACHABLE``, but the crossing sits at a positive
  severity too small to represent, so the warning says it is below the *smallest* representable
  severity, names the solved value, and must not claim the curve is already below the target at
  severity 0 or that the crossing is at the axis origin: on a log axis the control does not enter
  as a coordinate. The overflow warning says *largest* and the underflow warning *smallest*.
  Just above the underflow limit the value is a tiny positive number and an ordinary result.
* **The linear axis keeps its own wording.** A linear-axis crossing at or below 0 is still
  reported with the "at or below the axis origin" warning.

The synthetic fits are ``fake_fit`` OK fits (probit, ``s = 0.3``, asymptotes 1 and 0,
``Var(mu) = 0.01``, ``Var(s) = 0.02``) with ``mu`` replaced, so ``theta_hat = mu`` for a target
of 0.5.
"""

from __future__ import annotations

import dataclasses
import math

import pytest

from robustmargin import (
    Axis,
    Cell,
    Censoring,
    Definition,
    Fit,
    Observations,
    Parameter,
    Status,
    Threshold,
    fit_dose_response,
    threshold,
)
from robustmargin.report import from_dict, to_dict
from robustmargin.testing import fake_fit

_LEVEL = 0.95
_LOG = Axis(name="severity", unit="unit", scale="log")
_METHODS = ("profile", "delta", "cell_bootstrap")
_LOG_MAX = math.log(1.7976931348623157e308)

_SEVERITY = [0.5, 13.5, 6.5, 20.0]
_SUCCESSES = [15, 30, 6, 10]
_TRIALS = [24, 39, 11, 22]


def _falsifying_fit() -> Fit:
    obs = Observations.from_counts(
        _LOG,
        severity=_SEVERITY,
        successes=_SUCCESSES,
        trials=_TRIALS,
        outcome="success",
        direction="decreasing",
    )
    return fit_dose_response(obs, model="binomial", link="probit", upper=1.0, lower=0.0)


def _fit_with_mu(mu: float) -> Fit:
    cells = tuple(
        Cell(severity=s, successes=k, trials=n)
        for s, (k, n) in zip((0.0, 2.0, 5.0), ((100, 100), (60, 100), (55, 100)), strict=True)
    )
    base = fake_fit(diagnostics=None, monotonicity=None)
    assert base.params is not None
    return dataclasses.replace(
        base, axis=_LOG, cells=cells, params={**base.params, "mu": Parameter(value=mu, fixed=False)}
    )


def _solve(fit: Fit, method: str) -> Threshold:
    return threshold(
        fit,
        definition=Definition.absolute(0.5),
        interval_method=method,
        level=_LEVEL,
        n_resamples=50 if method.endswith("bootstrap") else None,
        seed=1 if method.endswith("bootstrap") else None,
    )


def _assert_unreachable_overflow(t: Threshold) -> None:
    assert t.status is Status.UNREACHABLE
    assert t.value is None and t.lo is None and t.hi is None
    assert t.censoring is Censoring.NONE
    assert t.interval_method == "exact_bound"
    assert len(t.warnings) >= 1
    assert any(w.startswith("threshold: ") and "representable" in w for w in t.warnings)


class TestTheFalsifyingFit:
    def test_the_fit_converges_with_a_crossing_beyond_the_float_range(self) -> None:
        fit = _falsifying_fit()

        assert fit.status is Status.OK
        assert fit.params is not None
        assert fit.params["mu"].value > _LOG_MAX  # z* = 0 for a target of 0.5, so theta_hat = mu

    @pytest.mark.parametrize("method", _METHODS)
    def test_the_midpoint_threshold_is_unreachable_and_does_not_raise(self, method: str) -> None:
        _assert_unreachable_overflow(_solve(_falsifying_fit(), method))

    def test_the_warning_names_the_solved_transformed_axis_value(self) -> None:
        fit = _falsifying_fit()
        assert fit.params is not None
        t = _solve(fit, "profile")

        warning = next(w for w in t.warnings if "representable" in w)
        assert f"{fit.params['mu'].value:.6g}"[:4] in warning


class TestJustAboveTheLimit:
    @pytest.mark.parametrize("method", _METHODS)
    def test_a_crossing_just_above_the_limit_is_unreachable(self, method: str) -> None:
        _assert_unreachable_overflow(_solve(_fit_with_mu(710.0), method))

    def test_the_warning_names_the_solved_value(self) -> None:
        t = _solve(_fit_with_mu(710.0), "delta")

        warning = next(w for w in t.warnings if "representable" in w)
        assert "710" in warning

    def test_the_unreachable_result_round_trips_through_json(self) -> None:
        t = _solve(_fit_with_mu(710.0), "delta")

        back = from_dict(to_dict(t))

        assert isinstance(back, Threshold)
        assert back.status is Status.UNREACHABLE
        assert back.value is None
        assert back.warnings == t.warnings


class TestJustBelowTheLimit:
    @pytest.mark.parametrize("method", ["profile", "delta"])
    def test_a_crossing_just_below_the_limit_is_a_finite_ok_value(self, method: str) -> None:
        t = _solve(_fit_with_mu(709.0), method)

        assert t.status is Status.OK
        assert t.value is not None and math.isfinite(t.value)
        assert t.value == pytest.approx(math.exp(709.0))
        assert any(w.startswith("EXTRAPOLATED: ") for w in t.warnings)

    def test_the_delta_interval_endpoints_stay_finite_below_the_limit(self) -> None:
        t = _solve(_fit_with_mu(709.0), "delta")

        assert t.lo is not None and math.isfinite(t.lo)
        assert t.hi is not None and math.isfinite(t.hi)

    @pytest.mark.parametrize("mu", [709.5, 709.7, 709.78])
    @pytest.mark.parametrize("method", ["profile", "delta"])
    def test_an_endpoint_beyond_the_float_range_is_left_open_not_raised(
        self, method: str, mu: float
    ) -> None:
        """The value is representable but an interval endpoint need not be: it is reported as
        ``None`` (open), and the call does not raise."""
        t = _solve(_fit_with_mu(mu), method)

        assert t.status is Status.OK
        assert t.value is not None and math.isfinite(t.value)
        for bound in (t.lo, t.hi):
            assert bound is None or math.isfinite(bound)

    def test_a_bootstrap_just_below_the_limit_does_not_raise(self) -> None:
        """Resampled refits are ordinary fits, so a share of them fail on these cells and the
        result is ``NOT_CONVERGED``; the point pinned is that nothing overflows."""
        t = _solve(_fit_with_mu(709.0), "cell_bootstrap")

        assert t.status is not Status.UNREACHABLE
        assert t.value is None or math.isfinite(t.value)


_LINEAR = Axis(name="severity", unit="unit", scale="linear")


def _linear_fit_with_mu(mu: float) -> Fit:
    return dataclasses.replace(_fit_with_mu(mu), axis=_LINEAR)


class TestUnderflowOnALogAxis:
    @pytest.mark.parametrize("method", _METHODS)
    def test_a_crossing_below_the_float_range_is_unreachable_with_the_underflow_warning(
        self, method: str
    ) -> None:
        t = _solve(_fit_with_mu(-800.0), method)

        assert t.status is Status.UNREACHABLE
        assert t.value is None and t.lo is None and t.hi is None
        assert t.censoring is Censoring.NONE
        assert t.interval_method == "exact_bound"
        threshold_warnings = [w for w in t.warnings if w.startswith("threshold: ")]
        assert len(threshold_warnings) == 1
        assert "representable" in threshold_warnings[0]
        assert "-800" in threshold_warnings[0]

    @pytest.mark.parametrize("method", _METHODS)
    def test_the_underflow_warning_does_not_claim_a_crossing_at_the_axis_origin(
        self, method: str
    ) -> None:
        t = _solve(_fit_with_mu(-800.0), method)

        assert not any("axis origin" in w or "at severity 0" in w for w in t.warnings)

    def test_the_underflow_warning_says_smallest_and_the_overflow_warning_says_largest(
        self,
    ) -> None:
        under = next(w for w in _solve(_fit_with_mu(-800.0), "delta").warnings if "represent" in w)
        over = next(w for w in _solve(_fit_with_mu(800.0), "delta").warnings if "represent" in w)

        assert "smallest" in under and "largest" not in under
        assert "largest" in over and "smallest" not in over

    def test_the_underflow_unreachable_result_round_trips_through_json(self) -> None:
        t = _solve(_fit_with_mu(-800.0), "delta")

        back = from_dict(to_dict(t))

        assert isinstance(back, Threshold)
        assert back.status is Status.UNREACHABLE
        assert back.value is None
        assert back.warnings == t.warnings

    def test_a_crossing_just_above_the_underflow_limit_is_not_reported_at_the_origin(
        self,
    ) -> None:
        t = _solve(_fit_with_mu(-740.0), "delta")

        assert not any("axis origin" in w or "at severity 0" in w for w in t.warnings)
        assert t.status is Status.OK
        assert t.value is not None and 0.0 < t.value == pytest.approx(math.exp(-740.0))
        assert any(w.startswith("EXTRAPOLATED: ") for w in t.warnings)


class TestLinearAxisOriginWarning:
    @pytest.mark.parametrize("method", ["profile", "delta"])
    def test_a_linear_crossing_at_or_below_zero_keeps_the_axis_origin_warning(
        self, method: str
    ) -> None:
        t = _solve(_linear_fit_with_mu(-1.0), method)

        assert t.status is Status.UNREACHABLE
        assert t.value is None
        assert any(w.startswith("threshold: ") and "axis origin" in w for w in t.warnings)
