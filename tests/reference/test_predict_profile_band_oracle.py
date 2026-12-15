"""An independent oracle for ``Fit.predict``'s profile-likelihood band.

The band at ``x0`` is ``{p : 2 (llf_hat - llf_p) <= chi2_1(level)}``, ``llf_p`` the largest
log-likelihood subject to ``P(x0) = p``. The oracle computes ``llf_p`` without any of the
package's profile machinery. For a decreasing curve ``P(x) = u (1 - F((t - mu) / s))`` with the
lower asymptote fixed at 0 and ``u`` estimated, the constraint is solved exactly rather than
penalised: ``F(z0) = 1 - p / u`` gives ``z0``, ``mu = t0 - s z0``, and the free parameters are
``(log s, u)``, searched globally with ``scipy.optimize.differential_evolution``. The deviance
crossing is then located by ``scipy.optimize.brentq`` on ``logit(p)``. The log-likelihood is
written in log space (``log(1 - F)`` and ``log((1 - u) + u F)``), so a tail probability of 1e-19
costs no precision.

The control (``x0 = 0`` on a log axis) is ``P(0) = u``: the constraint is ``u = p``, the free
parameters are ``(mu, log s)``.

**Tolerance.** A bound matches when ``|logit(band) - logit(oracle)| <= 1e-3``, i.e. 0.1% in
``p`` for a small bound and 0.1% in ``1 - p`` for a bound near 1. The oracle's own error is far
below that: the objective is smooth in two parameters, the search is global and polished, and
at the crossing the deviance moves by more than 0.05 nat per unit of ``logit p`` on every design
below, so a 1e-7-nat error in ``llf_p`` is under 1e-5 in ``logit p``. The package's side is the
profile's inner fit and its root finder. A wrong method (the delta band on logit P) is off by
order 1 on this scale in every case here, so 1e-3 cannot hide it.

A bound reported at the edge of the attainable range is checked against the oracle too: the
deviance at the edge (``p = 1e-300`` below, ``1 - 1e-9`` above) must still be inside the cut-off.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from scipy.optimize import brentq, differential_evolution
from scipy.special import expit, log_expit, log_ndtr, logit, xlog1py, xlogy
from scipy.stats import chi2, norm

from robustmargin import Axis, Observations, Status, fit_dose_response

_LOG = Axis(name="severity", unit="unit", scale="log")
_LINEAR = Axis(name="severity", unit="unit", scale="linear")
_SEED = 20261213
_LOGIT_TOLERANCE = 1e-3
_P_MIN = 1e-300
_P_MAX = 1.0 - 1e-9


def _cdf(z: float | np.ndarray, link: str) -> Any:
    if link == "logit":
        return expit(z)
    if link == "probit":
        return norm.cdf(z)
    return -np.expm1(-np.exp(z))


def _log_survival(z: float | np.ndarray, link: str) -> Any:
    """``log(1 - F(z))``."""
    if link == "logit":
        return log_expit(-np.asarray(z))
    if link == "probit":
        return log_ndtr(-np.asarray(z))
    return -np.exp(z)


def _z_at_survival(r: float, link: str) -> float:
    """``z`` with ``1 - F(z) = r``, for ``0 < r < 1``."""
    if link == "logit":
        return math.log((1.0 - r) / r)
    if link == "probit":
        return float(norm.isf(r))
    return math.log(-math.log(r))


@dataclass(frozen=True)
class _Design:
    axis: Axis
    link: str
    severity: tuple[float, ...]
    successes: tuple[int, ...]
    trials: tuple[int, ...]

    @property
    def t(self) -> np.ndarray:
        x = np.array(self.severity)
        return np.log(x) if self.axis.scale == "log" else x

    def transform(self, x0: float) -> float:
        return math.log(x0) if self.axis.scale == "log" else x0

    def llf(self, *, u: float, mu: float, s: float) -> float:
        """Binomial log-likelihood of ``P = u (1 - F(z))`` (no binomial coefficient)."""
        z = (self.t - mu) / s
        k, n = np.array(self.successes), np.array(self.trials)
        log_p = math.log(u) + _log_survival(z, self.link)
        with np.errstate(divide="ignore"):
            log_q = np.log((1.0 - u) + u * _cdf(z, self.link))
        value = float(np.sum(k * log_p + (n - k) * log_q))
        return value if math.isfinite(value) else -1e300


def _fit(design: _Design) -> Any:
    obs = Observations.from_counts(
        design.axis,
        severity=list(design.severity),
        successes=list(design.successes),
        trials=list(design.trials),
        outcome="success",
        direction="decreasing",
    )
    fit = fit_dose_response(obs, model="binomial", link=design.link, upper="estimate", lower=0.0)
    assert fit.status is Status.OK
    return fit


def _clip_inside(value: float, bounds: tuple[float, float]) -> float:
    lo, hi = bounds
    margin = 1e-12 * (hi - lo)
    return min(max(value, lo + margin), hi - margin)


def _constrained_llf_at_severity(
    design: _Design, x0: float, p: float, hint: tuple[float, float]
) -> float:
    """``max llf`` over ``(s, u)`` subject to ``P(x0) = p`` (``lower`` fixed at 0)."""
    t0 = design.transform(x0)
    log_s_hat, u_hat = hint

    def negative(theta: np.ndarray) -> float:
        s, u = math.exp(theta[0]), float(theta[1])
        mu = t0 - s * _z_at_survival(p / u, design.link)
        return -design.llf(u=u, mu=mu, s=s)

    u_min = p * (1.0 + 1e-9)
    if u_min >= 1.0:
        # P(x0) = p needs u >= p; with p this close to 1 no feasible asymptote exists in the box.
        return -math.inf
    log_s_bounds = (-7.0, 6.0)
    u_bounds = (u_min, 1.0)
    # SciPy rescales the start to the unit box and rejects any entry that rounds just outside it,
    # so a start on a bound is pulled a relative 1e-12 inside. The search box itself is unchanged.
    start = np.array(
        [
            _clip_inside(log_s_hat, log_s_bounds),
            _clip_inside(u_hat, u_bounds),
        ]
    )
    result = differential_evolution(
        negative,
        bounds=[log_s_bounds, u_bounds],
        x0=start,
        seed=_SEED,
        popsize=30,
        tol=1e-13,
        atol=0.0,
        maxiter=3000,
        polish=True,
        init="sobol",
    )
    return -float(result.fun)


def _constrained_llf_at_control(design: _Design, p: float, hint: tuple[float, float]) -> float:
    """``max llf`` over ``(mu, s)`` subject to ``u = p`` (the log-axis control)."""
    mu_hat, log_s_hat = hint

    def negative(theta: np.ndarray) -> float:
        return -design.llf(u=p, mu=float(theta[0]), s=math.exp(theta[1]))

    result = differential_evolution(
        negative,
        bounds=[(mu_hat - 6.0, mu_hat + 6.0), (-7.0, 6.0)],
        x0=np.array([mu_hat, log_s_hat]),
        seed=_SEED,
        popsize=30,
        tol=1e-13,
        atol=0.0,
        maxiter=3000,
        polish=True,
        init="sobol",
    )
    return -float(result.fun)


def _oracle_band(
    design: _Design, x0: float, *, level: float
) -> tuple[float | None, float | None, float]:
    """``(lo, hi, p_hat)`` of the profile band; ``None`` for a side that reaches its edge."""
    fit = _fit(design)
    mu_hat = fit.params["mu"].value
    s_hat = fit.params["s"].value
    u_hat = fit.params["upper"].value
    cutoff = float(chi2.ppf(level, 1))
    llf_hat = design.llf(u=u_hat, mu=mu_hat, s=s_hat)

    control = x0 == 0.0
    if control:
        p_hat = u_hat

        def llf_p(p: float) -> float:
            return _constrained_llf_at_control(design, p, (mu_hat, math.log(s_hat)))

        edge_low, edge_high = _P_MIN, _P_MAX
    else:
        t0 = design.transform(x0)
        log_p_hat = math.log(u_hat) + float(_log_survival((t0 - mu_hat) / s_hat, design.link))
        p_hat = math.exp(log_p_hat)

        def llf_p(p: float) -> float:
            return _constrained_llf_at_severity(design, x0, p, (math.log(s_hat), u_hat))

        edge_low, edge_high = _P_MIN, _P_MAX

    def g(y: float) -> float:
        return 2.0 * (llf_hat - llf_p(float(expit(y)))) - cutoff

    y_hat = float(logit(p_hat)) if control else log_p_hat - math.log1p(-p_hat)
    assert g(y_hat) < 0.0, "the oracle's own deviance at the estimate must be inside the cut-off"

    def side(y_edge: float) -> float | None:
        if g(y_edge) < 0.0:
            return None
        return float(expit(brentq(g, y_edge, y_hat, xtol=1e-9, rtol=1e-12, maxiter=200)))

    return side(float(logit(edge_low))), side(float(logit(edge_high))), p_hat


def _assert_matches(band_value: float, oracle_value: float | None, *, edge: float) -> None:
    if oracle_value is None:
        assert band_value == edge, f"oracle: the bound is the edge {edge}, band gave {band_value!r}"
        return
    assert band_value not in (0.0, 1.0)
    assert abs(float(logit(band_value)) - float(logit(oracle_value))) <= _LOGIT_TOLERANCE, (
        f"band {band_value!r} against oracle {oracle_value!r}"
    )


def _assert_band_matches(band: Any, oracle_lo: float | None, oracle_hi: float | None) -> None:
    """Oracle match, except that where the point estimate has rounded onto the fixed lower
    asymptote (0.0) the band is clamped to contain it: ``lo`` is that asymptote exactly."""
    if float(band.estimate) == 0.0:
        assert float(band.lo) == 0.0
    else:
        _assert_matches(float(band.lo), oracle_lo, edge=0.0)
    _assert_matches(float(band.hi), oracle_hi, edge=1.0)


_STEEP_SEVERITY = (1.0, 2.0, 4.0, 8.0, 16.0)
_STEEP_SUCCESSES = (70, 66, 45, 15, 3)


def _steep(link: str) -> _Design:
    return _Design(_LOG, link, _STEEP_SEVERITY, _STEEP_SUCCESSES, (80,) * 5)


_LINEAR_DESIGN = _Design(
    _LINEAR,
    "cloglog",
    (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0),
    (70, 71, 69, 55, 30, 12, 4),
    (80,) * 7,
)


def test_oracle_reproduces_the_fitted_log_likelihood_at_the_estimate() -> None:
    """The oracle's likelihood is the package's: at the package's estimate the two agree up to
    the binomial coefficient, which both leave out of the comparison of differences."""
    design = _steep("logit")
    fit = _fit(design)
    u = fit.params["upper"].value
    mu, s = fit.params["mu"].value, fit.params["s"].value

    at_fit = design.llf(u=u, mu=mu, s=s)
    refit = _constrained_llf_at_severity(
        design, 8.0, u * float(_cdf(-(math.log(8.0) - mu) / s, "logit")), (math.log(s), u)
    )

    assert refit == pytest.approx(at_fit, abs=1e-6)


@pytest.mark.slow
def test_cloglog_tail_band_matches_the_oracle_where_the_delta_band_gave_hi_0_29() -> None:
    """at 6x the largest severity the delta band was nan, or [~0, 0.29], where the truth
    is a profile interval of roughly [5e-52, 2e-9]. The oracle's lower bound is an interior root,
    but the point estimate (3e-19) rounds to 0.0, so the band's ``lo`` is clamped to that 0.0."""
    design = _steep("cloglog")
    fit = _fit(design)
    x0 = 6.0 * _STEEP_SEVERITY[-1]

    band = fit.predict(x0, level=0.95)
    oracle_lo, oracle_hi, _ = _oracle_band(design, x0, level=0.95)

    assert oracle_lo is not None and oracle_hi is not None and oracle_hi < 1e-6
    _assert_band_matches(band, oracle_lo, oracle_hi)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("design", "x0", "level"),
    [
        pytest.param(_steep("logit"), 32.0, 0.95, id="logit-2x-max"),
        pytest.param(_steep("probit"), 8.0, 0.90, id="probit-inside"),
        pytest.param(_LINEAR_DESIGN, 12.0, 0.95, id="linear-beyond"),
    ],
)
def test_band_matches_the_oracle(design: _Design, x0: float, level: float) -> None:
    fit = _fit(design)

    band = fit.predict(x0, level=level)
    oracle_lo, oracle_hi, _ = _oracle_band(design, x0, level=level)

    _assert_band_matches(band, oracle_lo, oracle_hi)


@pytest.mark.slow
def test_control_band_is_the_oracle_profile_interval_for_upper() -> None:
    design = _steep("logit")
    fit = _fit(design)

    band = fit.predict(0.0, level=0.95)
    oracle_lo, oracle_hi, p_hat = _oracle_band(design, 0.0, level=0.95)

    assert float(band.estimate) == fit.params["upper"].value == pytest.approx(p_hat)
    _assert_matches(float(band.lo), oracle_lo, edge=0.0)
    _assert_matches(float(band.hi), oracle_hi, edge=1.0)


# ------------------------------------------------------------------------------------------
# The general oracle: any fixed or estimated asymptote, either direction, any depth of tail
# the search box reaches (``log g`` / ``log h`` down to log(1e-300)), including far extrapolation
# where a wall witness drives an estimated asymptote onto ``p``.
# ------------------------------------------------------------------------------------------
#
# The band is located by its *distance* to each edge of the attainable range, never by ``p``
# itself, so a bound 1e-18 away from a fixed asymptote of 1 keeps full relative resolution. For a
# decreasing curve ``P(x) = l + (u - l) (1 - F(z))`` constrained to ``P(x0) = p``, write
#
#     a = p - l_edge       (distance above the lower edge: the fixed ``l``, else 0)
#     e = u_edge - p       (distance below the upper edge: the fixed ``u``, else 1)
#     g = u - p            (the upper asymptote's distance above ``p``; ``e`` when ``u`` is fixed)
#     h = p - l            (the lower asymptote's distance below ``p``; ``a`` when ``l`` is fixed)
#
# so ``F(z0) = g / (g + h)`` and ``1 - F(z0) = h / (g + h)``. That gives ``z0`` without ever
# forming ``1 - small``, and ``mu = t0 - s z0`` solves the constraint exactly. The free
# parameters are ``log s`` and ``log g`` / ``log h`` for each estimated asymptote, searched
# globally. The log-likelihood is assembled in log space (``log(l + (u - l) S)`` and
# ``log((1 - u) + (u - l) F)``). An increasing fit is the decreasing fit of the complementary
# outcome (``u' = 1 - l``, ``l' = 1 - u``), whose band is mirrored back.
#
# The coordinate that is root-searched is ``y = log(a / e)``, with ``a = w expit(y)``,
# ``e = w expit(-y)``, ``w = u_edge - l_edge``: both distances resolve to 1e-300.

_Y_EDGE = 690.0  # a, e down to ~1e-300 of the range
# Relative tolerance on a bound's distance to an edge. The package's inner fit stops within about
# 1e-3 nats: at a bound whose deviance slope is 1.4 per unit of log-distance (the logit design
# below at severity 1e-3), a 1e-3-nat stop is a 1.4e-3 relative error in the distance, which the
# oracle (deviance 2.5e-5 from the cut-off at its own bound) resolves. A wrong method is off by
# order 1, a distance that is only linearly resolved by orders of magnitude, so 3e-3 hides neither.
_DISTANCE_TOLERANCE = 3e-3
_EPS = float(np.finfo(float).eps)


def _z_from_distances(lg: float, lh: float, link: str) -> float:
    """``z`` with ``F(z) = g / (g + h)``, from ``log g`` and ``log h``."""
    if link == "logit":
        return lg - lh
    if link == "probit":
        q = float(expit(lg - lh))
        return float(norm.ppf(q)) if q <= 0.5 else float(norm.isf(float(expit(lh - lg))))
    return math.log(float(np.logaddexp(0.0, lg - lh)))  # cloglog: exp(z) = log1p(g / h)


def _log_cdf(z: np.ndarray, link: str) -> Any:
    if link == "logit":
        return log_expit(z)
    if link == "probit":
        return log_ndtr(z)
    return np.log(-np.expm1(-np.exp(z)))


@dataclass(frozen=True)
class _SpecDesign:
    """A design as fitted. ``lower`` / ``upper`` are fixed values, or ``None`` for estimated."""

    axis: Axis
    link: str
    severity: tuple[float, ...]
    successes: tuple[int, ...]
    trials: tuple[int, ...]
    lower: float | None
    upper: float | None
    direction: str = "decreasing"

    def fit(self) -> Any:
        obs = Observations.from_counts(
            self.axis,
            severity=list(self.severity),
            successes=list(self.successes),
            trials=list(self.trials),
            outcome="success" if self.direction == "decreasing" else "events",
            direction=self.direction,
        )
        fit = fit_dose_response(
            obs,
            model="binomial",
            link=self.link,
            upper="estimate" if self.upper is None else self.upper,
            lower="estimate" if self.lower is None else self.lower,
        )
        assert fit.status is Status.OK
        return fit

    def as_decreasing(self) -> _SpecDesign:
        if self.direction == "decreasing":
            return self
        return _SpecDesign(
            self.axis,
            self.link,
            self.severity,
            tuple(n - k for k, n in zip(self.successes, self.trials, strict=True)),
            self.trials,
            lower=None if self.upper is None else 1.0 - self.upper,
            upper=None if self.lower is None else 1.0 - self.lower,
        )

    @property
    def lower_edge(self) -> float:
        return 0.0 if self.lower is None else self.lower

    @property
    def upper_edge(self) -> float:
        return 1.0 if self.upper is None else self.upper

    def transform(self, x0: float) -> float:
        return math.log(x0) if self.axis.scale == "log" else x0


# Note: `_llf_logspace` (like `_Design.llf`) omits the binomial coefficient, a constant in the
# parameters. Only deviances (differences of log-likelihoods) are comparable with the package's
# `llf_hat`; the absolute values are not.
def _llf_logspace(
    design: _SpecDesign, *, mu: float, s: float, log_l: float, log_ul: float, log_1mu: float
) -> float:
    t = np.array(design.severity)
    t = np.log(t) if design.axis.scale == "log" else t
    z = (t - mu) / s
    k, n = np.array(design.successes), np.array(design.trials)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.logaddexp(log_l, log_ul + _log_survival(z, design.link))
        log_q = np.logaddexp(log_1mu, log_ul + _log_cdf(z, design.link))
        value = float(np.sum(k * log_p + (n - k) * log_q))
    return value if math.isfinite(value) else -1e300


def _llf_at_fit(design: _SpecDesign, fit: Any) -> float:
    mu, s = fit.params["mu"].value, fit.params["s"].value
    u, low = fit.params["upper"].value, fit.params["lower"].value
    with np.errstate(divide="ignore"):
        return _llf_logspace(
            design,
            mu=mu,
            s=s,
            log_l=math.log(low) if low > 0.0 else -math.inf,
            log_ul=math.log(u - low),
            log_1mu=math.log(1.0 - u) if u < 1.0 else -math.inf,
        )


def _inside(value: float, bounds: tuple[float, float]) -> float:
    """``value`` clipped strictly inside ``bounds`` (the search rejects a start on the edge)."""
    margin = 1e-3 * (bounds[1] - bounds[0])
    return min(max(value, bounds[0] + margin), bounds[1] - margin)


_NARROW_NATS = 60.0  # the interior box: log g / log h within this many nats below log e / log a
_WIDE_FLOOR = math.log(1e-300)  # the wide box: down to the double-precision range


def _constrained_llf(design: _SpecDesign, x0: float, a: float, e: float, hint: np.ndarray) -> float:
    """``max llf`` subject to ``P(x0) = l_edge + a = u_edge - e``. ``hint`` is the fitted
    ``(log s, log g, log h)`` (the last two used only where that asymptote is estimated).

    Differential evolution runs on two boxes for ``log g`` / ``log h`` and the larger result is
    returned. Every value found is the log-likelihood of a feasible curve, so each box gives a lower
    bound on the constrained supremum and the higher is the closer. The narrow box (60 nats below
    ``log e`` / ``log a``) resolves the interior, where a very wide box loses resolution. The wide
    box (down to ``log(1e-300)``) reaches the far-tail wall witness, where the estimated asymptote
    is pushed onto ``p`` (``h -> 0``) far more than 60 nats below ``a``."""
    return max(
        _constrained_llf_in_box(design, x0, a, e, hint, narrow=True),
        _constrained_llf_in_box(design, x0, a, e, hint, narrow=False),
    )


def _constrained_llf_in_box(
    design: _SpecDesign, x0: float, a: float, e: float, hint: np.ndarray, *, narrow: bool
) -> float:
    def floor(distance: float) -> float:
        return (
            math.log(distance) - _NARROW_NATS
            if narrow
            else min(_WIDE_FLOOR, math.log(distance) - _NARROW_NATS)
        )

    t0 = design.transform(x0)
    lower_free, upper_free = design.lower is None, design.upper is None
    bounds = [(-7.0, 6.0)]
    start = [float(hint[0])]
    if upper_free:
        bounds.append((floor(e), math.log(e)))
        start.append(_inside(float(hint[1]), bounds[-1]))
    if lower_free:
        bounds.append((floor(a), math.log(a)))
        start.append(_inside(float(hint[2]), bounds[-1]))

    def negative(theta: np.ndarray) -> float:
        s = math.exp(theta[0])
        index = 1
        if upper_free:
            lg, g = float(theta[index]), math.exp(theta[index])
            index += 1
        else:
            lg, g = math.log(e), e
        if lower_free:
            lh, h = float(theta[index]), math.exp(theta[index])
        else:
            lh, h = math.log(a), a
        mu = t0 - s * _z_from_distances(lg, lh, design.link)
        # l = p - h, 1 - u = (1 - u_edge) + (e - g), both clipped at 0 against rounding.
        low = max(design.lower_edge + a - h, 0.0) if lower_free else design.lower_edge
        one_minus_u = max(e - g, 0.0) if upper_free else 1.0 - design.upper_edge
        with np.errstate(divide="ignore"):
            log_l = math.log(low) if low > 0.0 else -math.inf
            log_1mu = math.log(one_minus_u) if one_minus_u > 0.0 else -math.inf
        return -_llf_logspace(
            design, mu=mu, s=s, log_l=log_l, log_ul=float(np.logaddexp(lg, lh)), log_1mu=log_1mu
        )

    result = differential_evolution(
        negative,
        bounds=bounds,
        x0=np.array(start),
        seed=_SEED,
        popsize=30,
        tol=1e-13,
        atol=0.0,
        maxiter=3000,
        polish=True,
        init="sobol",
    )
    return -float(result.fun)


# A bound is carried as its distances ``(a, e)`` to the lower and the upper edge of the decreasing
# orientation, each computed from the root-searched coordinate ``y`` so that the nearer one has
# full relative resolution (``p`` itself, stored as a float, does not).
_Bound = tuple[float, float]


@dataclass(frozen=True)
class _OracleBand:
    """The band's two bounds as ``(a, e)`` distances in the decreasing orientation, ``None``
    where the deviance stays inside the cut-off all the way to the edge (the bound is the edge)."""

    lo: _Bound | None
    hi: _Bound | None


@functools.cache
def _oracle_general(design: _SpecDesign, x0: float, level: float) -> _OracleBand:
    dec = design.as_decreasing()
    fit = dec.fit()
    mu, s = fit.params["mu"].value, fit.params["s"].value
    u, low = fit.params["upper"].value, fit.params["lower"].value
    llf_hat = _llf_at_fit(dec, fit)
    cutoff = float(chi2.ppf(level, 1))
    t0 = dec.transform(x0)
    width = dec.upper_edge - dec.lower_edge

    z0 = (t0 - mu) / s
    log_survival = float(_log_survival(z0, dec.link))
    log_cdf = float(_log_cdf(np.array(z0), dec.link))
    with np.errstate(divide="ignore"):
        log_a = float(
            np.logaddexp(
                math.log(low - dec.lower_edge) if low > dec.lower_edge else -math.inf,
                math.log(u - low) + log_survival,
            )
        )
        log_e = float(
            np.logaddexp(
                math.log(dec.upper_edge - u) if dec.upper_edge > u else -math.inf,
                math.log(u - low) + log_cdf,
            )
        )
    p_hat = dec.lower_edge + math.exp(log_a)
    # ``log s``, ``log g`` and ``log h`` at the fit: g = u - p, h = p - l.
    hint = np.array(
        [math.log(s), math.log(max(u - p_hat, 1e-300)), math.log(max(p_hat - low, 1e-300))]
    )

    def distances(y: float) -> _Bound:
        return width * float(expit(y)), width * float(expit(-y))

    def g_of_y(y: float) -> float:
        a, e = distances(y)
        return 2.0 * (llf_hat - _constrained_llf(dec, x0, a, e, hint)) - cutoff

    y_hat = log_a - log_e
    assert g_of_y(y_hat) < 0.0, "the oracle's deviance at the estimate must be inside the cut-off"

    def side(y_edge: float) -> _Bound | None:
        if g_of_y(y_edge) < 0.0:
            return None
        return distances(brentq(g_of_y, y_edge, y_hat, xtol=1e-9, rtol=1e-12, maxiter=200))

    return _OracleBand(lo=side(-_Y_EDGE), hi=side(_Y_EDGE))


def _assert_distance(
    band_distance: float, oracle_distance: float, *, scale: float, label: str
) -> None:
    """A bound's distance to an edge matches the oracle's in relative terms, down to the
    resolution of the float it is stored in (``eps * scale``, ``scale`` the larger of the bound
    and the edge)."""
    floor = 4.0 * _EPS * scale
    assert abs(band_distance - oracle_distance) <= max(
        _DISTANCE_TOLERANCE * oracle_distance, floor
    ), f"{label}: band distance {band_distance!r} against oracle {oracle_distance!r}"


def _assert_bound(
    value: float,
    oracle: _Bound | None,
    *,
    design: _SpecDesign,
    clamped: bool,
    edge: float,
    label: str,
) -> None:
    """``value`` against the oracle's bound, with ``oracle`` already as ``(to_lower, to_upper)``
    for the fit's own orientation. ``None`` (or ``clamped``, the estimate having rounded onto
    this edge, so the band is widened to contain it) means the bound is the edge itself."""
    if oracle is None or clamped:
        assert value == edge, f"{label}: expected the edge {edge}, got {value!r}"
        return
    to_lower, to_upper = oracle
    scale = max(abs(value), abs(edge), 1e-300)
    _assert_distance(value - design.lower_edge, to_lower, scale=scale, label=f"{label} to lower")
    _assert_distance(design.upper_edge - value, to_upper, scale=scale, label=f"{label} to upper")


def _assert_band_matches_general(design: _SpecDesign, band: Any, oracle: _OracleBand) -> None:
    """Compare the band the package returned, in the design's own orientation, to the oracle."""
    estimate = float(band.estimate)
    if design.direction == "decreasing":
        lo_oracle, hi_oracle = oracle.lo, oracle.hi
    else:
        # The complement's lower bound is this fit's upper bound, and its edges swap.
        lo_oracle = None if oracle.hi is None else (oracle.hi[1], oracle.hi[0])
        hi_oracle = None if oracle.lo is None else (oracle.lo[1], oracle.lo[0])
    _assert_bound(
        float(band.lo),
        lo_oracle,
        design=design,
        clamped=estimate == design.lower_edge,
        edge=design.lower_edge,
        label="lo",
    )
    _assert_bound(
        float(band.hi),
        hi_oracle,
        design=design,
        clamped=estimate == design.upper_edge,
        edge=design.upper_edge,
        label="hi",
    )


_N5 = (80,) * 5
_SEV5 = (1.0, 2.0, 4.0, 8.0, 16.0)
_INC_EVENTS = (1, 6, 30, 60, 70)

# The baseline-side tail of an increasing fit with the lower asymptote fixed at 0, and the same
# data as a decreasing fit of the complement with the upper asymptote fixed at 1.
_INC_LOWER0 = _SpecDesign(_LOG, "logit", _SEV5, _INC_EVENTS, _N5, 0.0, None, "increasing")
_DEC_UPPER1 = _SpecDesign(
    _LOG, "logit", _SEV5, tuple(80 - k for k in _INC_EVENTS), _N5, None, 1.0, "decreasing"
)
# A fixed asymptote that is neither 0 nor 1: lower fixed at 0.05 with the upper estimated, and the
# complement (upper fixed at 0.95, lower estimated) as an increasing fit.
_DEC_LOWER05 = _SpecDesign(_LOG, "logit", _SEV5, (77, 70, 40, 14, 6), _N5, 0.05, None, "decreasing")
_INC_UPPER95 = _SpecDesign(_LOG, "logit", _SEV5, (3, 10, 40, 66, 74), _N5, None, 0.95, "increasing")
_DEC_UPPER95 = _SpecDesign(_LOG, "logit", _SEV5, (76, 70, 44, 14, 5), _N5, None, 0.95, "decreasing")


@pytest.mark.slow
@pytest.mark.parametrize(
    ("design", "x0"),
    [
        pytest.param(_INC_LOWER0, 1e-3, id="increasing-lower0-1e-3"),
        pytest.param(_INC_LOWER0, 1e-4, id="increasing-lower0-1e-4"),
        pytest.param(_INC_LOWER0, 1e-6, id="increasing-lower0-1e-6"),
        pytest.param(_INC_LOWER0, 1e-9, id="increasing-lower0-1e-9"),
        pytest.param(_INC_LOWER0, 3.0, id="increasing-lower0-inside"),
        pytest.param(_INC_LOWER0, 64.0, id="increasing-lower0-beyond"),
        pytest.param(_DEC_UPPER1, 1e-3, id="decreasing-upper1-lower-estimated-1e-3"),
        pytest.param(_DEC_UPPER1, 1e-4, id="decreasing-upper1-lower-estimated-1e-4"),
        pytest.param(_DEC_UPPER1, 1e-6, id="decreasing-upper1-lower-estimated-1e-6"),
        pytest.param(_DEC_UPPER1, 1e-9, id="decreasing-upper1-lower-estimated-1e-9"),
        pytest.param(_DEC_UPPER1, 64.0, id="decreasing-upper1-lower-estimated-beyond"),
        pytest.param(_DEC_LOWER05, 64.0, id="decreasing-lower0.05-beyond"),
        pytest.param(_DEC_LOWER05, 0.25, id="decreasing-lower0.05-baseline"),
        pytest.param(_INC_UPPER95, 64.0, id="increasing-upper0.95-beyond"),
        pytest.param(_INC_UPPER95, 0.25, id="increasing-upper0.95-baseline"),
        pytest.param(_DEC_UPPER95, 0.25, id="decreasing-upper0.95-lower-estimated-baseline"),
        pytest.param(_DEC_UPPER95, 64.0, id="decreasing-upper0.95-lower-estimated-beyond"),
    ],
)
def test_band_distances_to_each_edge_match_the_oracle(design: _SpecDesign, x0: float) -> None:
    """Every bound's distance to the fixed (or attainable) edge matches the oracle in relative
    terms, not merely to a linear resolution of the edge."""
    band = design.fit().predict(x0, level=0.95)

    _assert_band_matches_general(design, band, _oracle_general(design, x0, 0.95))


# --- the window where ``1 - r`` cancels ------------------------------------------------------
#
# The constraint of the profile's inner fit is ``F(z*) = 1 - r`` with ``r = (p - l) / (u - l)``.
# For ``r`` between about 1e-16 and 1e-12 the subtraction ``1 - r`` keeps too few digits: at
# ``r = 3e-16`` the probit ``z*`` comes out 8.126 against a true 8.089, which moves the bound.
# The steep probit design below has an upper bound that crosses the whole window as the severity
# grows. The estimate underflows to 0.0 there, so only the upper bound is an interior root, and
# its distance to the fixed lower asymptote (0) is resolved exactly.

_PROBIT_STEEP = _SpecDesign(_LOG, "probit", _SEV5, (70, 66, 45, 15, 3), _N5, 0.0, None)
_WINDOW_SEVERITIES = (3000.0, 3500.0, 4000.0)  # upper bound r of about 8e-15, 2e-15, 5e-16


@pytest.mark.slow
@pytest.mark.parametrize("x0", _WINDOW_SEVERITIES)
def test_upper_bound_with_survival_fraction_in_the_cancellation_window_matches_the_oracle(
    x0: float,
) -> None:
    fit = _PROBIT_STEEP.fit()
    band = fit.predict(x0, level=0.95)
    oracle = _oracle_general(_PROBIT_STEEP, x0, 0.95)

    assert oracle.hi is not None
    u = fit.params["upper"].value
    r_oracle = oracle.hi[0] / u
    assert 1e-16 < r_oracle < 1e-12, "the design no longer puts the bound in the window"
    assert float(band.hi) / u == pytest.approx(r_oracle, rel=_DISTANCE_TOLERANCE, abs=0.0)


@pytest.mark.slow
def test_upper_bound_is_monotone_in_level_through_the_cancellation_window() -> None:
    """At severity 3500 the upper bound's ``r`` runs from 4e-21 at level 0.5 to 1e-10 at level
    0.999, through the whole window; a wider level never gives a smaller bound."""
    fit = _PROBIT_STEEP.fit()
    u = fit.params["upper"].value
    levels = [0.50, 0.70, 0.80, 0.90, 0.95, 0.975, 0.99, 0.995, 0.999]

    bounds = [float(fit.predict(3500.0, level=level).hi) for level in levels]

    assert any(1e-16 < b / u < 1e-12 for b in bounds), "the sweep no longer crosses the window"
    assert all(later > earlier for earlier, later in zip(bounds, bounds[1:], strict=False)), bounds


# --- cloglog, upper fixed at 1, lower estimated: a bound closer than 1e-16 to 1 -----------------
#
# `1 - q` formed in floating point loses a gap below 1e-16, which the cloglog quantile
# `log(-log(1 - q))` then turns into `log(0)`. The package forms it as `log(-log1p(-q))`. Here
# the decreasing curve's upper bound sits about 1e-17 below 1 at severity 1e-6, so the bound
# itself rounds to 1.0 and only the increasing fit (the complement, whose lower bound is that
# gap above 0) carries the gap at full resolution.

_DEC_UPPER1_CLOGLOG = _SpecDesign(
    _LOG, "cloglog", _SEV5, tuple(80 - k for k in _INC_EVENTS), _N5, None, 1.0, "decreasing"
)
_INC_LOWER0_CLOGLOG = _SpecDesign(_LOG, "cloglog", _SEV5, _INC_EVENTS, _N5, 0.0, None, "increasing")
_SUB_EPS_SEVERITIES = (1e-6, 1e-7)


@pytest.mark.parametrize("design", [_DEC_UPPER1_CLOGLOG, _INC_LOWER0_CLOGLOG], ids=["dec", "inc"])
@pytest.mark.parametrize("x0", _SUB_EPS_SEVERITIES)
def test_cloglog_band_with_gap_below_machine_epsilon_is_finite_and_ordered(
    design: _SpecDesign, x0: float
) -> None:
    band = design.fit().predict(x0, level=0.95)

    lo, est, hi = float(band.lo), float(band.estimate), float(band.hi)
    assert math.isfinite(lo) and math.isfinite(est) and math.isfinite(hi)
    assert lo <= est <= hi
    assert design.lower_edge <= lo and hi <= design.upper_edge


def test_increasing_cloglog_lower_bound_resolves_a_gap_below_machine_epsilon() -> None:
    """At 1e-7 the estimate itself rounds to 0.0 and the band is clamped to it; at 1e-6 the
    estimate is still a positive double and the lower bound is the gap, not 0."""
    band = _INC_LOWER0_CLOGLOG.fit().predict(1e-6, level=0.95)

    assert 0.0 < float(band.lo) < 1e-16


@pytest.mark.slow
@pytest.mark.parametrize("x0", _SUB_EPS_SEVERITIES)
@pytest.mark.parametrize("design", [_DEC_UPPER1_CLOGLOG, _INC_LOWER0_CLOGLOG], ids=["dec", "inc"])
def test_cloglog_band_with_gap_below_machine_epsilon_matches_the_oracle(
    design: _SpecDesign, x0: float
) -> None:
    band = design.fit().predict(x0, level=0.95)
    oracle = _oracle_general(design, x0, 0.95)

    _assert_band_matches_general(design, band, oracle)


# --- the control band where the s -> 0 step supremum dominates the refit -----------------------
#
# On a log axis the control severity 0 is the limit ``P(0) = u``, and its band is the profile of
# ``u``: the largest log-likelihood with ``u = p``, over ``(mu, s, l)`` for an estimated lower
# asymptote. For some ``p`` no finite scale reaches the supremum: the step curve (``s -> 0``,
# ``u`` below ``mu`` and ``l`` above it) is better, and the profile likelihood *is* that
# supremum. The oracle therefore takes the larger of a global search over finite ``s`` and the
# exact step supremum, computed by enumerating the split of the severity levels.

_CONTROL_LOGIT = _SpecDesign(
    _LOG,
    "logit",
    (0.0, 0.616, 5.561, 34.698, 83.204, 142.033, 155.751),
    (87, 86, 81, 15, 10, 12, 12),
    (100,) * 7,
    None,
    None,
)


def _step_supremum_llf(design: _SpecDesign, p: float) -> float:
    """Exact supremum of the log-likelihood over step curves with ``u = p`` and ``l <= p``.

    Levels at or below the step (the control included) have probability ``p``; those above it
    share the lower asymptote, which at its maximum is their pooled rate clipped at ``p``.
    """
    order = np.argsort(np.array(design.severity))
    k = np.array(design.successes, dtype=float)[order]
    n = np.array(design.trials, dtype=float)[order]
    best = -math.inf
    for split in range(1, len(k) + 1):  # the control level (index 0) is always on the p side
        left_k, left_n = k[:split].sum(), n[:split].sum()
        right_k, right_n = k[split:].sum(), n[split:].sum()
        value = xlogy(left_k, p) + xlog1py(left_n - left_k, -p)
        if right_n > 0.0:
            low = min(right_k / right_n, p)
            value += xlogy(right_k, low) + xlog1py(right_n - right_k, -low)
        best = max(best, float(value))
    return best


def _control_profile_llf_with_step(
    design: _SpecDesign, p: float, hint: tuple[float, float]
) -> float:
    """``max llf`` subject to ``u = p``, lower asymptote estimated: finite scales and the step."""
    mu_hat, log_s_hat = hint
    log_p, log_1mu = math.log(p), math.log1p(-p)

    def negative(theta: np.ndarray) -> float:
        mu, s, w = float(theta[0]), math.exp(theta[1]), float(theta[2])
        with np.errstate(divide="ignore", invalid="ignore"):
            return -_llf_logspace(
                design,
                mu=mu,
                s=s,
                log_l=log_p + float(log_expit(w)),
                log_ul=log_p + float(log_expit(-w)),
                log_1mu=log_1mu,
            )

    result = differential_evolution(
        negative,
        bounds=[(mu_hat - 8.0, mu_hat + 8.0), (-7.0, 6.0), (-30.0, 30.0)],
        x0=np.array([mu_hat, log_s_hat, -2.0]),
        seed=_SEED,
        popsize=30,
        tol=1e-13,
        atol=0.0,
        maxiter=2000,
        polish=True,
        init="sobol",
    )
    return max(-float(result.fun), _step_supremum_llf(design, p))


def _control_oracle_band(design: _SpecDesign, level: float) -> tuple[float | None, float | None]:
    fit = design.fit()
    mu_hat, s_hat = fit.params["mu"].value, fit.params["s"].value
    u_hat = fit.params["upper"].value
    llf_hat = _llf_at_fit(design, fit)
    cutoff = float(chi2.ppf(level, 1))

    def g(y: float) -> float:
        profile = _control_profile_llf_with_step(design, float(expit(y)), (mu_hat, math.log(s_hat)))
        return 2.0 * (llf_hat - profile) - cutoff

    y_hat = float(logit(u_hat))
    assert g(y_hat) < 0.0

    def side(y_edge: float) -> float | None:
        if g(y_edge) < 0.0:
            return None
        return float(expit(brentq(g, y_edge, y_hat, xtol=1e-9, rtol=1e-12, maxiter=200)))

    return side(float(logit(_P_MIN))), side(float(logit(_P_MAX)))


@pytest.mark.slow
def test_control_band_with_a_dominant_step_curve_matches_the_oracle_profile_interval() -> None:
    """Refits with ``upper`` fixed at 0.80 to 0.8158 do not converge here because the step curve
    beats every finite scale; the profile there is the step supremum, and the band's lower bound
    (about 0.8127) lies in that region. Without the step in the oracle the lower bound is off."""
    fit = _CONTROL_LOGIT.fit()
    oracle_lo, oracle_hi = _control_oracle_band(_CONTROL_LOGIT, 0.95)

    band = fit.predict(0.0, level=0.95)

    assert oracle_lo is not None and oracle_hi is not None and oracle_lo < 0.8158
    assert float(band.estimate) == pytest.approx(fit.params["upper"].value)
    _assert_matches(float(band.lo), oracle_lo, edge=0.0)
    _assert_matches(float(band.hi), oracle_hi, edge=1.0)
