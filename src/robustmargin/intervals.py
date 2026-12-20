"""Confidence intervals for a solved threshold: profile likelihood (the primary method) and the
delta method (the cross-check).

Both operate on the transformed axis ``theta`` -- ``log(severity)`` on a log axis, raw severity
on a linear axis -- and map back to the natural severity scale before returning, per
:func:`robustmargin.threshold.threshold`'s contract. :func:`solve_value` is the shared closed-form
step: ``theta_hat = mu + s * z*``, where ``z* = F^-1((upper - target) / (upper - lower))``.

**Profile likelihood.** With both asymptotes fixed, the offset trick applies
exactly: a no-intercept ``GLM`` on the failure rate, covariate ``t - theta``, offset ``z*``
(constant, since fixed asymptotes make ``z*`` fixed too). With an estimated asymptote the offset
trick does not apply, because ``z* = F^-1((u - P*) / (u - l))`` moves with the candidate ``(u,
l)`` the constrained optimiser is trying at each step (and ``P*`` itself moves with ``u`` for
``baseline_fraction``): the substitution ``mu = theta - s * z*(u, l)`` is folded directly into
the log-likelihood instead, handed to ``statsmodels.base.model.GenericLikelihoodModel`` with the
same ``bfgs`` -> ``newton`` sequence the estimated-asymptote fit itself uses
(a likelihood for a statsmodels optimiser, never a hand-rolled one). The first run starts from the
fit's own parameters. Because the constrained surface can have several basins, and because the
constrained maximum can sit at the reachability wall (an estimated asymptote tending to the target,
where the logit parametrisation cannot represent it and the score diverges), the inner fit is also
restarted from alternative points chosen by a deterministic scan of log-likelihood values (no
optimiser): over ``log(s)`` from eight orders of magnitude below the span of the tested levels to
three above, over ``z*`` and, when both asymptotes are estimated, over one more free coordinate,
in a second chart whose coordinates are ``(log s, z*)`` and that coordinate. In that chart the
derived asymptote is the solution of the constraint ``F(z*) (u - l) = u - P*``, which is linear in
``(u, l)`` given ``z*``, with ``F`` and its complement computed separately, so an asymptote can
reach the target to within floating point. Up to four scan points are taken, and where an
estimated asymptote's feasible interval has a finite end, up to four more starts lie on that box
face. Where no such chart applies, the first chart is scanned over ``log(s)`` crossed with each
estimated asymptote. Alternatives are skipped when the first run's deviance is
already below the chi-square target, since its sign is then settled, except at the estimate,
where the value itself is used. The best alternative replaces the
first run only if its log-likelihood is larger by more than the Newton tolerance; it is then
polished, so the profile log-likelihood at each ``theta`` can only be raised by the alternatives.
That does not make a bound monotone in the number of starts: a different value at one ``theta``
can move where the search first sees a crossing, so a bound can move in either direction. Once a
stride brackets a crossing, the deviance is evaluated at interior points of the bracket and the
root is solved for in the first sub-interval, counted from the estimate, that changes sign.
A candidate ``(u, l)`` that makes ``P*`` unreachable, or an inner fit that fails
outright, opens that side of the search rather than returning a number (a failed fit never carries
a number).

Both ``ell_hat`` and ``ell_p(theta)`` are computed with
``robustmargin.models._full_binomial_log_likelihood`` at natural-scale parameters -- the inner GLM
or ``GenericLikelihoodModel`` fit is used only as an optimiser for the *other* parameters at a
fixed ``theta``, never trusted for the log-likelihood value itself, so the two numbers a root is
found between are always computed the same way (GLM deviance, ``Fit.log_likelihood`` and the
log-axis control row otherwise do not agree term for term).

**Gaussian fits.** A Gaussian (continuous-response) fit uses the same ``theta = mu + s * z*`` and
the same delta-method gradient, with the Student-t quantile on the residual degrees of freedom in
place of the normal one; the interval is on the log scale on either axis. Its profile
is an F profile: the constrained residual sum of squares at ``theta`` replaces the constrained
log-likelihood, and a bound sits where ``(RSS(theta) - RSS) / (RSS / df)`` reaches the
``F(1, df)`` quantile (Bates and Watts, 1988, *Nonlinear Regression Analysis and Its
Applications*, Wiley). The constrained fit is found in the chart ``(log s, z*)``, where
``z* = F^-1((u - P*) / (u - l))`` and ``mu = theta - s * z*``: given those two numbers the free
asymptotes are the solution of a linear least-squares problem under the linear constraint
``P*(u, l) = u - (u - l) * F(z*)``, in closed form. ``relative(p)`` and two fixed asymptotes pin
``z*``, leaving a search over ``log s``; otherwise the search is over both. Each search is a
deterministic grid, with the reachability wall (``|z*|`` large) as an edge, followed by a bounded
``scipy.optimize.least_squares`` polish.

**Bootstrap.** :func:`_bootstrap_interval` resamples the data at the observed design, refits,
solves each replicate for its own ``theta`` and reports percentiles of those ``theta`` values.
Everything is drawn from the decreasing view of the fit, so an increasing fit and its complement
use identical draws under one seed. ``parametric_bootstrap`` simulates from the fitted model
(binomial ``k* ~ Binomial(n_i, P_hat(x_i))``; Gaussian cell means ``N(f_hat(x_i), sigma2 / n_i)``
and within-cell sums of squares ``sigma2 * chi2(n_i - 1)``, which are the sufficient statistics of
the least-squares fit, so the simulation is exact). ``cell_bootstrap`` resamples each severity
level from its own data: ``k* ~ Binomial(n_i, (k_i + 0.5) / (n_i + 1))`` for counts (the Jeffreys
posterior mean, which keeps a level observed at 0 or ``n_i`` from being resampled as certain; a
log-axis control that the fit pins to exactly 1 keeps that rate), and
for continuous cells, which keep only ``n``, ``mean`` and ``sd``, a cell mean drawn from
``N(mean_i, sd_i^2 (n_i - 1) / n_i^2)``, the variance of a mean of ``n_i`` responses resampled
with replacement (normal approximation). A replicate is refitted
with the same model, link and fixed or estimated asymptotes (an isotonic replicate by
pool-adjacent-violators). Where an asymptote is estimated the refit starts from the points found
once for the fitted data, not from a scan of each replicate's likelihood; the pilot start, the
fixed alternative starts and every check on the fitted result still run. A replicate whose refit
does not reach ``OK`` (or whose baseline is undefined) is counted as failed: it enters the
percentiles as ``-inf`` when the lower end is computed and as ``+inf`` when the upper end is, so a
failure can only widen an interval. A replicate whose target the refitted curve never
reaches (or reaches only at or below zero severity on a linear axis) is kept as ``-inf`` or
``+inf`` by the side it implies. The interval is the ``alpha / 2`` and ``1 - alpha / 2`` quantiles
(Weibull plotting position, ``(n + 1) p``, the ``"weibull"`` method of :func:`numpy.quantile`) of
the replicate ``theta`` values; a side is open when more than ``alpha / 2`` of all replicates are
unreachable on it or failed, or its quantile is not finite. An interval of zero width is reported
with no bounds. Efron and Tibshirani (1993, *An Introduction to the
Bootstrap*, Chapman & Hall) describe the percentile interval and the parametric bootstrap.

**Delta method.** ``theta = mu + s * z*``, so ``d(theta)/d(mu) = 1``, ``d(theta)/d(s) = z*``,
and -- when an asymptote is estimated -- ``d(theta)/d(u) = s * (1 / f(z*)) * d(q)/d(u)``
(mirrored for ``l``), where ``q = (u - P*) / (u - l)`` and ``f`` is the link's density. The
variance of ``theta`` is computed on the transformed axis directly with ``fit.covariance``
(observed information), then converted to a *log-scale* standard error even
on a linear axis (``sigma_log = sigma_theta / value``) before exponentiating around ``value`` --
this is what keeps the interval positive and equivariant under ``x -> c * x`` regardless of
axis.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq, isotonic_regression, least_squares
from scipy.special import expit, log_ndtr, ndtr
from scipy.special import logit as _logit
from scipy.stats import chi2, norm
from scipy.stats import f as f_distribution
from scipy.stats import t as student_t
from statsmodels.base.model import GenericLikelihoodModel
from statsmodels.genmod import families
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

from robustmargin.models import (
    _GAUSSIAN_LOG_S_ABOVE,
    _GAUSSIAN_LOG_S_BELOW,
    _NEWTON_DECREMENT_TOLERANCE,
    _STATSMODELS_LINKS,
    _STEP_PLATEAU_WARNING,
    Fit,
    _cells_to_arrays,
    _cluster_scores,
    _ClusterCovarianceFailed,
    _count_cells,
    _curve_success_probability,
    _f_cdf,
    _f_log_cdf,
    _f_log_survival,
    _f_survival,
    _fit_counts,
    _fit_gaussian_cells,
    _flat_supremum_log_likelihood,
    _full_binomial_log_likelihood,
    _gaussian_problem,
    _gaussian_projected_asymptotes,
    _newton_decrement_half,
    _parent_starts,
    _scan_log_s_grid,
    _share_logits,
    _step_supremum_log_likelihood,
    _transform,
    _wrong_sign_or_flat_warning,
    fit_dose_response,
)
from robustmargin.models import _top_local_maxima as _top_maxima
from robustmargin.types import (
    BootstrapSummary,
    Censoring,
    ContinuousCell,
    ContinuousObservations,
    Definition,
    Observations,
    Status,
    _check_finite_number,
)

__all__ = ["IntervalResult", "delta_interval", "profile_interval", "solve_value"]

# The profile search brackets outward from theta_hat to this limit before
# giving up and reporting that side open. Log axis: additive in log(x); linear axis:
# multiplicative in x (an additive log(100) on a linear axis would be unit-dependent).
_SEARCH_MULTIPLE = 100.0

# `exp` of anything beyond this overflows a float64 (`math.exp(709.8)` is the last finite
# value). A delta half-width at or near it means the interval is unbounded in practice, so
# it is reported as no bounds rather than as a number that happens to fit in a float.
_MAX_LOG_HALF_WIDTH = 700.0
_MAX_BRACKET_STEPS = 200
# Bisections of a stride whose end point the inner fit fails at, so the search can still bracket a
# root lying before the failure.
_MAX_BACKOFF_HALVINGS = 30
_UNREACHABLE_LOGLIKELIHOOD = -1.0e12
# The scan that seeds the estimated-asymptote profile's alternative starts. ``log(s)`` runs from
# ``log(span) - _SCAN_LOG_S_BELOW`` to ``log(span) + _SCAN_LOG_S_ABOVE`` in steps of
# ``_SCAN_LOG_S_STEP``, with ``span`` the range of the finite tested levels: a transition squeezed
# between ``theta`` and a tested level has ``s`` orders of magnitude below the span, a flat curve a
# few above. The step is fine because a basin of the likelihood in ``log(s)`` can be narrower than
# one half. ``z*`` takes the grid values where they are feasible: steps of ``_SCAN_Z_STAR_STEP``
# over ``[-_SCAN_Z_STAR_RANGE, _SCAN_Z_STAR_RANGE]`` and the far values ``_SCAN_Z_STAR_FAR``,
# because a basin can be narrower than a unit step in ``z*``. The finite ends of the feasible
# ``z*`` interval are boundaries of the asymptote box (a derived lower asymptote at 0 or upper
# asymptote at 1), where the likelihood is evaluated on the edge of its domain, so a scan point
# for each is entered ``_SCAN_END_INSET`` inside it. The reachability walls, where an asymptote
# reaches the target, are at ``z* = +-inf`` and are never entered. A free extra coordinate takes
# the shares ``_SCAN_SHARES`` of its range and the fit's own value, kept ``_FIT_SHARE_EDGE`` from
# the ends of the range. Where ``z*`` does not vary with the asymptotes, each estimated asymptote
# coordinate takes the shares ``_SCAN_ASYMPTOTE_SHARES``, which include values within
# ``_FIT_SHARE_EDGE`` of both ends. The scan is reduced to its profile in ``log(s)`` (the best
# value over the other coordinates at each ``log(s)``), and the optimiser starts from the scan
# points that attain the ``_MAX_ALTERNATIVE_STARTS`` highest local maxima of that profile.
# Where ``z*`` varies with the asymptotes a second, separate scan covers the step configurations
# at ``theta``: the cells on the upper side of ``theta`` pooled at the upper asymptote, those on
# the lower side at the lower one, with the cell nearest ``theta`` on either side optionally left
# out. The constrained maximum for a ``theta`` between two tested levels can be a near-step
# transition in a basin narrower than the grid of shares, and it lies near those pooled rates. That
# scan runs over ``log(s)`` at each such configuration, on the same grid, and its starts are added
# after the scanned ones without entering their ranking, so the starts of the ordinary scan are
# the same with or without it.
_SCAN_Z_STAR_STEP = 0.2
_SCAN_Z_STAR_RANGE = 8.0
_SCAN_Z_STAR_FAR = (10.0, 20.0, 40.0)
_SCAN_END_INSET = 0.05
_SCAN_ASYMPTOTE_SHARES = (
    1.0e-6,
    0.01,
    0.1,
    0.25,
    0.4,
    0.5,
    0.6,
    0.75,
    0.9,
    0.99,
    1.0 - 1.0e-6,
)
_MAX_ALTERNATIVE_STARTS = 4
# Interior points at which ``g`` is evaluated once a stride has bracketed a sign change on the
# estimated-asymptote path, so the root solved for is the first crossing seen from the estimate.
_ESTIMATED_BRACKET_SUBDIVISIONS = 8


@dataclass(frozen=True, kw_only=True)
class IntervalResult:
    """The result of :func:`profile_interval` or :func:`delta_interval`: severity-scale
    endpoints, already mapped back from the transformed axis.

    Attributes
    ----------
    lo, hi
        The interval's endpoints on the natural severity scale. ``None`` exactly on the side
        that ``censoring`` reports open.
    censoring
        :data:`~robustmargin.Censoring.NONE`, :data:`~robustmargin.Censoring.OPEN_UPPER` or
        :data:`~robustmargin.Censoring.OPEN_LOWER`.
    warnings
        Free-text notes (for example, an inner fit that failed while stepping outward).
    """

    lo: float | None
    hi: float | None
    censoring: Censoring
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "warnings", tuple(self.warnings))


# ------------------------------------------------------------------------------------------
# Shared: the link's inverse CDF and density, z*, and the closed-form solve.
# ------------------------------------------------------------------------------------------


def _link_inverse_cdf(q: float, link: str) -> float:
    if link == "probit":
        return float(norm.ppf(q))
    if link == "logit":
        return float(_logit(q))
    return float(math.log(-math.log1p(-q)))  # cloglog: F(z) = 1 - exp(-exp(z))


def _link_inverse_survival(r: float, link: str) -> float:
    """``z`` with ``1 - F(z) = r`` for ``0 < r < 1``, without forming ``1 - r``, so that a ``r``
    far below one keeps its resolution."""
    if link == "probit":
        return float(norm.isf(r))
    if link == "logit":
        return -float(_logit(r))
    return float(math.log(-math.log(r)))  # cloglog: 1 - F(z) = exp(-exp(z))


def _link_density(z: float, link: str) -> float:
    if link == "probit":
        return float(norm.pdf(z))
    if link == "logit":
        p = float(expit(z))
        return p * (1.0 - p)
    return float(math.exp(z - math.exp(z)))  # cloglog: F'(z) = exp(z - exp(z))


def _z_star(link: str, *, upper: float, lower: float, target: float) -> float | None:
    """``z* = F^-1((upper - target) / (upper - lower))``, or ``None`` when ``target`` is not
    strictly inside ``(lower, upper)`` (unreachable given these asymptotes)."""
    if not (lower < target < upper):
        return None
    q = (upper - target) / (upper - lower)
    return _link_inverse_cdf(q, link)


@dataclass(frozen=True, kw_only=True)
class _GapDefinition(Definition):
    """``absolute(value)`` for a fit whose upper asymptote is fixed, carrying the distance
    ``gap = upper - value`` as its own number. Near the fixed upper asymptote ``value`` has lost
    the digits that ``gap`` keeps, so every quantity that is a difference of the two is formed
    from ``gap``."""

    gap: float


def _gap_below_upper(definition: Definition) -> float | None:
    """The carried distance of ``definition`` to the fixed upper asymptote, or ``None``."""
    return definition.gap if isinstance(definition, _GapDefinition) else None


def _require_fixed_upper_for_gap(definition: Definition, *, estimate_upper: bool) -> None:
    """Raise ``RuntimeError`` if ``definition`` carries a distance to the upper asymptote while
    that asymptote is estimated: the distance is measured from a fixed value, and against a moving
    upper asymptote it would silently describe a different target. Reaching it is a bug."""
    if estimate_upper and isinstance(definition, _GapDefinition):
        raise RuntimeError(
            "internal error: a distance to the upper asymptote was supplied for a fit whose "
            "upper asymptote is estimated"
        )


def _z_star_from_nearer_tail(
    target: float, *, upper: float, lower: float, link: str, gap: float | None = None
) -> float | None:
    """``z*`` for a target strictly inside ``(lower, upper)``, from whichever of
    ``q = (upper - target) / (upper - lower)`` and ``r = (target - lower) / (upper - lower)`` is
    smaller, so that the quantity subtracted from one is never the one that loses digits: the
    inverse CDF of ``q``, or the inverse survival function of ``r``. ``gap``, where given, is
    ``upper - target`` itself. ``None`` where the result is not finite, and where ``q`` or ``r``
    falls outside ``(0, 1)``. Never raises."""
    spread = upper - lower
    q = (upper - target if gap is None else gap) / spread
    r = (target - lower) / spread if gap is None else (spread - gap) / spread
    try:
        if r < q:
            z_star = _link_inverse_survival(r, link)
        else:
            z_star = _link_inverse_cdf(q, link)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    return z_star if math.isfinite(z_star) else None


def _target_for(definition: Definition, *, upper: float, lower: float) -> float:
    """The target performance, as a function of a *candidate* ``(upper, lower)`` -- used by
    the estimated-asymptote profile path, where the candidate asymptotes move at every inner
    evaluation. ``absolute`` does not depend on them at all.

    ``baseline_multiple(k)`` belongs to an increasing outcome, which is solved on its mirror image
    (performance ``1 - P``, asymptotes ``1 - lower`` and ``1 - upper``). ``upper`` and ``lower``
    here are those mirrored asymptotes, so the baseline ``P(0) = lower`` of the outcome as
    reported is ``1 - upper`` and the mirrored target is ``1 - k * (1 - upper)``.
    """
    if definition.kind == "absolute":
        return definition.value
    if definition.kind == "baseline_fraction":
        return definition.value * upper
    if definition.kind == "baseline_multiple":
        return 1.0 - definition.value * (1.0 - upper)
    return upper - definition.value * (upper - lower)  # relative


def _dq_du_dl(
    definition: Definition, *, upper: float, lower: float, gaussian: bool = False
) -> tuple[float, float]:
    """``d(q)/d(upper)`` and ``d(q)/d(lower)`` for ``q = (upper - P*) / (upper - lower)``, per
    definition kind (this module's docstring). For ``baseline_multiple(k)`` the asymptotes are the
    mirrored ones (:func:`_target_for`), where ``upper - P* = (k - 1) * (1 - upper)``.

    For a Gaussian fit the target is ``P* = c0 + cu u + cl l`` on the decreasing view
    (:func:`_gaussian_target_coefficients`), so ``q = ((1 - cu) u - cl l - c0) / (u - l)`` and
    ``dq/du = (c0 + (cl - 1 + cu) l) / (u - l)^2``, ``dq/dl = ((1 - cu - cl) u - c0) / (u -
    l)^2``."""
    spread = upper - lower
    if gaussian:
        c0, cu, cl = _gaussian_target_coefficients(definition)
        return (
            (c0 + (cl - (1.0 - cu)) * lower) / spread**2,
            ((1.0 - cu - cl) * upper - c0) / spread**2,
        )
    if definition.kind == "absolute":
        a = definition.value
        return (a - lower) / spread**2, (upper - a) / spread**2
    if definition.kind == "baseline_fraction":
        p = definition.value
        return -(1.0 - p) * lower / spread**2, (1.0 - p) * upper / spread**2
    if definition.kind == "baseline_multiple":
        k = definition.value
        return -(k - 1.0) * (1.0 - lower) / spread**2, (k - 1.0) * (1.0 - upper) / spread**2
    return 0.0, 0.0  # relative: q = p, independent of (upper, lower)


def _to_natural(theta: float, *, scale: str) -> float:
    return math.exp(theta) if scale == "log" else theta


def solve_value(fit: Fit, *, target: float) -> tuple[float, float]:
    """The closed-form threshold, from the fit's own point estimates.

    Parameters
    ----------
    fit
        A ``status is Status.OK`` fit.
    target
        The already-resolved target performance ``P*``. Must satisfy
        ``fit.params["lower"].value < target < fit.params["upper"].value`` -- callers check
        reachability first (:func:`robustmargin.censoring.classify`'s ``UNREACHABLE`` step).

    Returns
    -------
    tuple[float, float]
        ``(theta_hat, value)``: ``theta_hat`` on the transformed axis, ``value`` on the natural
        severity scale. On a log axis only, ``value`` is ``math.inf`` when ``theta_hat`` exceeds
        the logarithm of the largest float, and ``0.0`` when it is below the logarithm of the
        smallest positive float (``math.exp`` underflows); neither is a usable severity.
    """
    assert fit.params is not None
    mu = fit.params["mu"].value
    s = fit.params["s"].value
    upper = fit.params["upper"].value
    lower = fit.params["lower"].value
    z_star = _z_star(fit.link, upper=upper, lower=lower, target=target)
    assert z_star is not None, "solve_value: target must be reachable; the caller must check first"
    theta_hat = mu + s * z_star
    try:
        # Only a log axis can overflow: the linear natural scale is the identity.
        return theta_hat, _to_natural(theta_hat, scale=fit.axis.scale)
    except OverflowError:
        return theta_hat, math.inf


def _theta_gradient(
    fit: Fit, *, definition: Definition, target: float, names: tuple[str, ...]
) -> NDArray[np.float64]:
    """The gradient of ``theta`` (the *transformed* axis) with respect to the natural parameters
    ``names`` of ``fit``, in that order: ``d theta / d mu = 1``, ``d theta / d s = z*`` and, for an
    estimated asymptote, ``s * dq / d(asymptote) / f(z*)`` (the delta method this module's
    docstring describes)."""
    assert fit.params is not None
    upper = fit.params["upper"].value
    lower = fit.params["lower"].value
    z_star = _z_star(fit.link, upper=upper, lower=lower, target=target)
    assert z_star is not None, "the caller must have already checked reachability"

    gradient_by_name = {"mu": 1.0, "s": z_star}
    if "upper" in names or "lower" in names:
        density = _link_density(z_star, fit.link)
        dq_du, dq_dl = _dq_du_dl(
            definition, upper=upper, lower=lower, gaussian=fit.model == "gaussian"
        )
        s = fit.params["s"].value
        if "upper" in names:
            gradient_by_name["upper"] = s * dq_du / density
        if "lower" in names:
            gradient_by_name["lower"] = s * dq_dl / density
    return np.array([gradient_by_name[name] for name in names], dtype=np.float64)


def _theta_variance(fit: Fit, *, definition: Definition, target: float) -> float:
    """``Var(theta)`` on the *transformed* axis (``log(severity)`` on a log axis, raw severity on
    a linear one) -- the delta-method gradient assembly this module's docstring describes,
    factored out of :func:`delta_interval` so :mod:`robustmargin.ratio` can reuse the exact same
    computation for its Fieller and log-delta variance inputs instead of reconstructing the
    gradient a second time, which would risk the two drifting apart. Not converted to a
    natural-scale or log-scale standard error here -- callers each do that conversion themselves,
    since Fieller and a single threshold's own delta interval need it on different scales
    (:mod:`robustmargin.ratio`'s module docstring).

    Private: not part of the public API. Callable across modules (``robustmargin.ratio`` imports it
    directly) without being exported from either module's ``__all__``.

    Parameters
    ----------
    fit
        A ``status is Status.OK`` fit.
    definition
        The :class:`~robustmargin.Definition` the threshold solves for (needed for ``d(q)/d(u)``
        and ``d(q)/d(l)`` when an asymptote is estimated).
    target
        The already-resolved target performance.

    Returns
    -------
    float
        ``gradient @ covariance @ gradient``, not yet clamped to ``>= 0`` -- callers do that
        (mirrors this module's own ``max(var_theta, 0.0)`` usage below).
    """
    assert fit.covariance is not None
    gradient = _theta_gradient(
        fit, definition=definition, target=target, names=fit.covariance.names
    )
    matrix = np.array([[float(v) for v in row] for row in fit.covariance.matrix], dtype=np.float64)
    return float(gradient @ matrix @ gradient)


def _llf_hat(fit: Fit) -> float:
    assert fit.params is not None
    severity, successes, trials = _cells_to_arrays(_count_cells(fit))
    return _full_binomial_log_likelihood(
        severity,
        successes,
        trials,
        mu=fit.params["mu"].value,
        s=fit.params["s"].value,
        upper=fit.params["upper"].value,
        lower=fit.params["lower"].value,
        scale=fit.axis.scale,
        link=fit.link,
    )


def _search_limits(fit: Fit) -> tuple[float, float]:
    """``(lower_limit, upper_limit)`` on theta's own scale: additive ``log(_SEARCH_MULTIPLE)``
    beyond the tested (nonzero, on a log axis) range for a log axis; multiplicative by
    ``_SEARCH_MULTIPLE`` for a linear one."""
    severities = [c.severity for c in fit.cells]
    if fit.axis.scale == "log":
        nonzero = [s for s in severities if s > 0.0]
        transformed = [math.log(s) for s in nonzero]
        return min(transformed) - math.log(_SEARCH_MULTIPLE), max(transformed) + math.log(
            _SEARCH_MULTIPLE
        )
    positive = [s for s in severities if s > 0.0]
    x_min_pos = min(positive) if positive else 1.0e-6
    return x_min_pos / _SEARCH_MULTIPLE, max(severities) * _SEARCH_MULTIPLE


# ------------------------------------------------------------------------------------------
# Profile likelihood: root bracketing, shared by the fixed and estimated-asymptote paths.
# ------------------------------------------------------------------------------------------


class _InnerFitFailed(Exception):
    """The inner constrained fit failed at ``theta`` inside a root solve."""

    def __init__(self, theta: float) -> None:
        super().__init__(theta)
        self.theta = theta


def _bracket_root(
    g: Callable[[float], float | None], theta_hat: float, limit: float, direction: float
) -> tuple[str, float] | tuple[str, float, float]:
    """Step outward from ``theta_hat`` toward ``limit`` (``direction`` is ``+1.0`` or ``-1.0``)
    looking for ``g``'s sign change (``g(theta_hat) < 0``, by the caller's own precondition).

    Returns ``("bracket", a, b)`` with ``g(a) < 0 <= g(b)``, ``("open_failed", last_theta)`` if
    the inner fit failed and no sign change was found before it, or ``("open_limit", limit)`` if
    the search limit was reached with no sign change.

    When the inner fit fails at the end of a stride, the stride is shortened: its interval
    between the last good ``theta`` and the failed one is bisected, at most
    ``_MAX_BACKOFF_HALVINGS`` times. A midpoint where the fit fails becomes the new failed end, a
    midpoint with a sign change closes the bracket, and any other midpoint becomes the new good
    end. If the halvings run out, ``last_theta`` is the last good ``theta``.

    The search never evaluates past an observed failure, and the endpoint is the first crossing
    it observes walking out from ``theta_hat``. A failure region that is never observed, or two
    crossings inside one stride, can still be stepped over, as with the plain stride rule.
    """
    g0 = g(theta_hat)
    if g0 is None:
        return ("open_failed", theta_hat)
    span = abs(limit - theta_hat)
    if span <= 0.0:
        return ("open_limit", limit)
    step = max(span * 1.0e-4, 1.0e-8)
    prev_theta, prev_g = theta_hat, g0
    theta = theta_hat
    for _ in range(_MAX_BRACKET_STEPS):
        step *= 1.7
        theta = theta_hat + direction * step
        reached_limit = (direction > 0.0 and theta >= limit) or (direction < 0.0 and theta <= limit)
        if reached_limit:
            theta = limit
        g_theta = g(theta)
        if g_theta is None:
            good, failed = prev_theta, theta
            for _ in range(_MAX_BACKOFF_HALVINGS):
                mid = 0.5 * (good + failed)
                g_mid = g(mid)
                if g_mid is None:
                    failed = mid
                elif prev_g < 0.0 <= g_mid:
                    return ("bracket", good, mid)
                else:
                    good, prev_g = mid, g_mid
            return ("open_failed", good)
        if prev_g < 0.0 <= g_theta:
            return ("bracket", prev_theta, theta)
        if reached_limit:
            return ("open_limit", theta)
        prev_theta, prev_g = theta, g_theta
    return ("open_limit", theta)


def _first_sign_change(
    g: Callable[[float], float], a: float, b: float, subdivisions: int
) -> tuple[float, float]:
    """The first sub-interval of ``[a, b]`` (counted from ``a``) whose end-points change sign, for
    ``g(a) < 0 <= g(b)`` and ``subdivisions`` equally spaced interior points. The interior points
    are evaluated in order from ``a`` and the search stops at the first sign change, so a point
    beyond it is never evaluated. ``g`` raises where the inner fit fails, and that propagates only
    if the failing point is reached before a sign change. The whole bracket is returned when no
    sub-interval changes sign, which cannot happen for exact values of ``g``."""
    previous = a
    for k in range(1, subdivisions + 1):
        theta = a + (b - a) * k / (subdivisions + 1)
        if g(theta) >= 0.0:
            return previous, theta
        previous = theta
    return previous, b


def _solve_profile_bracket(
    g: Callable[[float], float | None],
    *,
    theta_hat: float,
    lower_limit: float,
    upper_limit: float,
    scale: str,
    subdivisions: int = 0,
) -> IntervalResult:
    """Search each side of ``theta_hat`` for the sign change of ``g`` and map the roots back.

    The upper side steps from ``theta_hat`` up to ``upper_limit`` and the lower side steps down to
    ``lower_limit``. The limits are fixed multiples of the *tested* range, so a fit whose crossing
    lies far outside that range has ``theta_hat`` at or beyond one of them. A side whose limit is
    at or on the wrong side of ``theta_hat`` has nothing to search: stepping "outward" toward it
    would walk back across ``theta_hat`` and find the *other* side's root, reported as this side's
    bound. That side is open instead, ``g`` is not evaluated for it, and the warning names both
    ``theta_hat`` and the limit. Every ``theta`` that is evaluated therefore lies between
    ``theta_hat`` and its own side's limit, and every root found lies on its own side of
    ``theta_hat``.

    With ``subdivisions > 0``, ``g`` is evaluated at up to that many equally spaced interior points
    of the bracket once a stride has closed it, in order from ``theta_hat`` and stopping at the
    first sign change, and the root is solved for in the first sub-interval, counted from
    ``theta_hat``, whose end-points change sign. A failed inner fit at a point after that sign
    change is never reached. A root solver on the whole bracket
    returns some root of it, not necessarily the one nearest the estimate, which matters when the
    profile deviance is not monotone. The default of ``0`` solves on the stride's bracket.
    """
    collected_warnings: list[str] = []

    def _side(direction: float, limit: float, label: str) -> float | None:
        beyond_limit = limit <= theta_hat if direction > 0.0 else limit >= theta_hat
        if beyond_limit:
            collected_warnings.append(
                f"intervals.profile_interval: the estimate (theta_hat={theta_hat!r}) is at or "
                f"beyond the {label} search limit ({limit!r}), so there is nothing to search "
                f"on the {label} side; {label} side left open"
            )
            return None
        outcome = _bracket_root(g, theta_hat, limit, direction)
        if outcome[0] == "open_failed":
            collected_warnings.append(
                "intervals.profile_interval: the inner fit failed while stepping toward the "
                f"{label} search limit (theta={outcome[1]!r}); {label} side left open"
            )
            return None
        if outcome[0] == "open_limit":
            collected_warnings.append(
                "intervals.profile_interval: the profile deviance did not cross the chi-square "
                f"target before the {label} search limit (theta={outcome[1]!r}); {label} side "
                "left open"
            )
            return None
        if len(outcome) != 3:  # pragma: no cover - narrowed by the checks above
            raise AssertionError(f"unexpected bracket outcome {outcome!r}")
        _, a, b = outcome

        def _g_or_raise(theta: float) -> float:
            value = g(theta)
            if value is None:
                raise _InnerFitFailed(theta)
            return value

        try:
            if subdivisions > 0:
                a, b = _first_sign_change(_g_or_raise, a, b, subdivisions)
            root = brentq(_g_or_raise, a, b, xtol=1.0e-10, rtol=1.0e-12, maxiter=200)
        except _InnerFitFailed as failure:
            collected_warnings.append(
                f"intervals.profile_interval: the inner fit failed inside the {label} bracket "
                f"[{a!r}, {b!r}] while solving for the root (theta={failure.theta!r}); "
                f"{label} side left open"
            )
            return None
        return _to_natural(root, scale=scale)

    hi = _side(1.0, upper_limit, "upper")
    lo = _side(-1.0, lower_limit, "lower")

    if hi is None and lo is None:
        # Neither side crossed the chi-square target: the design does not constrain the
        # threshold. v1 has no `Censoring` member for "open on both sides", so the estimate is
        # reported with no bounds and `censoring=NONE`, with the reason already collected in
        # `warnings`. Reporting a bound at the search limit would be inventing one.
        return IntervalResult(
            lo=None, hi=None, censoring=Censoring.NONE, warnings=tuple(collected_warnings)
        )
    if hi is None:
        return IntervalResult(
            lo=lo, hi=None, censoring=Censoring.OPEN_UPPER, warnings=tuple(collected_warnings)
        )
    if lo is None:
        return IntervalResult(
            lo=None, hi=hi, censoring=Censoring.OPEN_LOWER, warnings=tuple(collected_warnings)
        )
    return IntervalResult(
        lo=lo, hi=hi, censoring=Censoring.NONE, warnings=tuple(collected_warnings)
    )


# ------------------------------------------------------------------------------------------
# Profile likelihood: fixed-asymptote path (the no-intercept offset-trick GLM).
# ------------------------------------------------------------------------------------------


def _fixed_profile_llf(
    theta: float,
    *,
    nonzero_severity: NDArray[np.float64],
    nonzero_successes: NDArray[np.float64],
    nonzero_trials: NDArray[np.float64],
    all_severity: NDArray[np.float64],
    all_successes: NDArray[np.float64],
    all_trials: NDArray[np.float64],
    upper: float,
    lower: float,
    link: str,
    scale: str,
    z_star: float,
    direct: Callable[[], float | None],
) -> float | None:
    """``ell_p(theta)`` for the fixed-asymptote path: fit the no-intercept offset GLM at this
    ``theta`` (an *optimiser*, per this module's docstring), then evaluate the full likelihood
    at the resulting ``(mu, s)``. Returns ``None`` (an inner-fit failure) when its fitted slope
    is non-positive -- a wrong-sign slope means the profile value is the flat-curve boundary, so
    that side never closes there.

    The GLM's clipped iteratively reweighted least squares can stop short of the maximum, or
    report non-convergence where a maximum exists. When it does not converge, or its slope
    fails the Newton-decrement check on the stable log-likelihood (``lambda^2 / 2`` above the
    shared tolerance), ``direct`` recomputes ``ell_p(theta)`` by direct constrained maximisation
    of the same model.
    """
    covariate = (_transform(nonzero_severity, scale=scale) - theta).reshape(-1, 1)
    failures = nonzero_trials - nonzero_successes
    endog = failures / nonzero_trials
    offset = np.full(nonzero_severity.shape, z_star)

    try:
        with warnings.catch_warnings():
            # On grouped binomial data statsmodels' PerfectSeparationWarning fires on any
            # exact fit, so it carries no information here and maps to no status.
            # Separation is decided by the pre-fit overlap check, before this function runs.
            warnings.filterwarnings("ignore", category=PerfectSeparationWarning)
            model = GLM(
                endog,
                covariate,
                offset=offset,
                family=families.Binomial(link=_STATSMODELS_LINKS[link]),
                var_weights=nonzero_trials,
            )
            result = model.fit()
    except (np.linalg.LinAlgError, ValueError):
        return None
    if not bool(result.converged):
        return direct()
    beta = float(result.params[0])
    if not beta > 0.0:
        return None

    # The decrement is parametrisation-invariant; `log(beta)` keeps its finite-difference step
    # relative, whatever the units of the severity axis make `beta` (the inverse slope scale).
    def _log_beta_loglike(x: NDArray[np.float64]) -> float:
        slope_scale = math.exp(-float(x[0]))
        return _full_binomial_log_likelihood(
            all_severity,
            all_successes,
            all_trials,
            mu=theta - slope_scale * z_star,
            s=slope_scale,
            upper=upper,
            lower=lower,
            scale=scale,
            link=link,
        )

    s = 1.0 / beta
    mu = theta - s * z_star
    glm_llf = _full_binomial_log_likelihood(
        all_severity,
        all_successes,
        all_trials,
        mu=mu,
        s=s,
        upper=upper,
        lower=lower,
        scale=scale,
        link=link,
    )
    if _newton_decrement_half(_log_beta_loglike, np.array([math.log(beta)])) <= (
        _NEWTON_DECREMENT_TOLERANCE
    ):
        return glm_llf
    # The direct value is a maximum over the same set, so the larger of the two is the better
    # estimate of the profile; a failed direct maximisation leaves the converged GLM value.
    direct_llf = direct()
    if direct_llf is None or not math.isfinite(glm_llf):
        return direct_llf if direct_llf is not None else glm_llf
    return max(glm_llf, direct_llf)


def _profile_interval_fixed(
    fit: Fit, *, definition: Definition, target: float, level: float, theta_hat: float
) -> IntervalResult:
    assert fit.params is not None
    upper = fit.params["upper"].value
    lower = fit.params["lower"].value
    z_star = _z_star(fit.link, upper=upper, lower=lower, target=target)
    assert z_star is not None, "the caller must have already checked reachability"

    all_severity, all_successes, all_trials = _cells_to_arrays(_count_cells(fit))
    nonzero_cells = tuple(
        c for c in _count_cells(fit) if not (fit.axis.scale == "log" and c.severity == 0.0)
    )
    nz_severity, nz_successes, nz_trials = _cells_to_arrays(nonzero_cells)

    llf_hat = _llf_hat(fit)
    chi2_target = float(chi2.ppf(level, 1))

    replaced = False

    def g(theta: float) -> float | None:
        def direct() -> float | None:
            nonlocal replaced
            replaced = True
            return _estimated_profile_llf(theta, fit=fit, definition=definition)

        llf_p = _fixed_profile_llf(
            theta,
            nonzero_severity=nz_severity,
            nonzero_successes=nz_successes,
            nonzero_trials=nz_trials,
            all_severity=all_severity,
            all_successes=all_successes,
            all_trials=all_trials,
            upper=upper,
            lower=lower,
            link=fit.link,
            scale=fit.axis.scale,
            z_star=z_star,
            direct=direct,
        )
        if llf_p is None:
            return None
        return 2.0 * (llf_hat - llf_p) - chi2_target

    g0 = g(theta_hat)
    if g0 is None or not g0 < 0.0:
        raise ValueError(
            "intervals.profile_interval: the profile deviance at theta_hat did not come out "
            f"below the chi-square target (g(theta_hat)={g0!r}); the inner optimiser may have "
            "beaten the reported MLE"
        )
    if not (upper == 1.0 and lower == 0.0) and (g0 + chi2_target) / 2.0 < (
        -_NEWTON_DECREMENT_TOLERANCE
    ):
        raise ValueError(
            "intervals.profile_interval: the constrained fit at theta_hat reached a log-likelihood "
            f"{-(g0 + chi2_target) / 2.0!r} above the reported maximum, so the fit is not at its "
            "MLE; refit before computing an interval"
        )

    lower_limit, upper_limit = _search_limits(fit)
    result = _solve_profile_bracket(
        g,
        theta_hat=theta_hat,
        lower_limit=lower_limit,
        upper_limit=upper_limit,
        scale=fit.axis.scale,
    )
    if not replaced:
        return result
    note = (
        "intervals.profile_interval: the profile inner fit was replaced by direct "
        "constrained maximisation of the same model at some theta, because the GLM did not "
        "reach the maximum there"
    )
    return replace(result, warnings=(*result.warnings, note))


# ------------------------------------------------------------------------------------------
# Profile likelihood: estimated-asymptote path (mu-substituted GenericLikelihoodModel).
# ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _MuSubstitutedLogLikelihood:
    """``GenericLikelihoodModel``'s ``loglike=`` callable for a fixed candidate ``theta``: the
    free parameters are ``log(s)`` plus whichever asymptote logits the original fit estimated
    (same parametrisation as ``models._unpack_optimizer_params``, with ``mu`` removed -- it is
    substituted at every evaluation from the *candidate* asymptotes, since ``z*`` moves with
    them here (this module's docstring)). Returns a very negative constant, never raises, when a
    candidate makes the target unreachable or yields a non-finite ``mu``, so the optimiser is
    steered away from that region rather than failing outright (mirrors
    ``models._GenericLogLikelihood``'s own robustness).
    """

    theta: float
    definition: Definition
    severity: NDArray[np.float64]
    successes: NDArray[np.float64]
    trials: NDArray[np.float64]
    scale: str
    link: str
    estimate_lower: bool
    estimate_upper: bool
    lower_value: float
    upper_value: float

    def __post_init__(self) -> None:
        _require_fixed_upper_for_gap(self.definition, estimate_upper=self.estimate_upper)

    def asymptotes(self, coordinates: NDArray[np.float64]) -> tuple[float, float]:
        """The ``(lower, upper)`` asymptotes at the asymptote coordinates (``params[1:]``): the
        fixed values, and for each estimated one its logit-parametrised value. May be non-finite
        or not ordered."""
        idx = 0
        if self.estimate_lower:
            a = float(coordinates[idx])
            idx += 1
            lower = float(expit(a)) if self.estimate_upper else float(self.upper_value * expit(a))
        else:
            lower = self.lower_value
        if self.estimate_upper:
            b = float(coordinates[idx])
            upper = float(lower + (1.0 - lower) * expit(b))
        else:
            upper = self.upper_value
        return lower, upper

    def __call__(self, params: NDArray[np.float64]) -> float:
        with np.errstate(over="ignore"):
            s = float(np.exp(params[0]))
        if not (math.isfinite(s) and s > 0.0):
            return _UNREACHABLE_LOGLIKELIHOOD
        lower, upper = self.asymptotes(params[1:])

        if not math.isfinite(lower) or not math.isfinite(upper) or not lower < upper:
            return _UNREACHABLE_LOGLIKELIHOOD
        target = _target_for(self.definition, upper=upper, lower=lower)
        if not lower < target < upper:
            return _UNREACHABLE_LOGLIKELIHOOD
        z_star = _z_star_from_nearer_tail(
            target,
            upper=upper,
            lower=lower,
            link=self.link,
            gap=_gap_below_upper(self.definition),
        )
        if z_star is None:
            return _UNREACHABLE_LOGLIKELIHOOD
        mu = self.theta - s * z_star
        if not math.isfinite(mu):
            return _UNREACHABLE_LOGLIKELIHOOD
        return _full_binomial_log_likelihood(
            self.severity,
            self.successes,
            self.trials,
            mu=mu,
            s=s,
            upper=upper,
            lower=lower,
            scale=self.scale,
            link=self.link,
        )


def _optimizer_start_from_fit(fit: Fit) -> NDArray[np.float64]:
    """A starting point for the constrained (mu-substituted) optimiser, from the *fit's own*
    converged natural-scale parameters -- a good start, since the profile is centred on it, but
    only a start (as for the outer fit, a starting point is never itself reported)."""
    assert fit.params is not None
    s = fit.params["s"].value
    lower_param = fit.params["lower"]
    upper_param = fit.params["upper"]
    eps = 1.0e-6
    start = [math.log(s)]
    if not lower_param.fixed:
        if not upper_param.fixed:
            a0 = float(_logit(np.clip(lower_param.value, eps, 1.0 - eps)))
        else:
            a0 = float(_logit(np.clip(lower_param.value / upper_param.value, eps, 1.0 - eps)))
        start.append(a0)
    if not upper_param.fixed:
        denominator = max(1.0 - lower_param.value, 1.0e-6)
        fraction = float(
            np.clip((upper_param.value - lower_param.value) / denominator, eps, 1.0 - eps)
        )
        start.append(float(_logit(fraction)))
    return np.array(start, dtype=np.float64)


def _cdf_and_survival(z: float, link: str) -> tuple[float, float]:
    """``(F(z), 1 - F(z))`` for one finite ``z``, each from its own formula so neither is a
    difference from one (``scipy.special.ndtr`` for probit, the logistic function and its
    reflection for logit, ``-expm1(-exp(z))`` and ``exp(-exp(z))`` for cloglog), without the
    per-call overhead of the ``scipy.stats`` distribution objects. The values are those of
    ``robustmargin.models._f_cdf`` and ``_f_survival``."""
    if link == "probit":
        return float(ndtr(z)), float(ndtr(-z))
    if link == "logit":
        return float(expit(z)), float(expit(-z))
    with np.errstate(over="ignore", under="ignore"):
        inner = float(np.exp(z))
        return float(-np.expm1(-inner)), float(np.exp(-inner))


def _log_cdf_and_survival(
    z: NDArray[np.float64], link: str
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``(log F(z), log(1 - F(z)))`` elementwise, as ``robustmargin.models._f_log_cdf`` and
    ``_f_log_survival`` give them, with ``scipy.special.log_ndtr`` for probit in place of the
    ``scipy.stats`` distribution methods (same function, less per-call overhead)."""
    if link == "probit":
        return np.asarray(log_ndtr(z), dtype=np.float64), np.asarray(log_ndtr(-z), dtype=np.float64)
    return _f_log_cdf(z, link), _f_log_survival(z, link)


def _ratio_or_inf(numerator: float, denominator: float) -> float:
    """``numerator / denominator`` for a bound on a positive length: ``+inf`` for a positive
    numerator over an exact zero, and ``0.0`` (no room) for a non-positive numerator."""
    if numerator <= 0.0:
        return 0.0
    return math.inf if denominator == 0.0 else numerator / denominator


def _zstar_chart_applies(
    definition: Definition,
    *,
    estimate_lower: bool,
    estimate_upper: bool,
    lower_value: float,
    upper_value: float,
) -> bool:
    """Whether ``z*`` varies with the free asymptotes, so a chart in ``z*`` is a different chart.

    It does not for ``relative`` (``F(z*) = 1 - p``), with both asymptotes fixed, or for
    ``baseline_fraction`` with the lower asymptote fixed at zero (``F(z*) = 1 - p``).
    """
    if definition.kind == "relative" or not (estimate_lower or estimate_upper):
        return False
    return not (
        definition.kind == "baseline_fraction" and not estimate_lower and lower_value == 0.0
    )


def _zstar_chart_asymptotes(
    z_star: float,
    extra: NDArray[np.float64],
    *,
    definition: Definition,
    link: str,
    estimate_lower: bool,
    estimate_upper: bool,
    lower_value: float,
    upper_value: float,
) -> tuple[float, float] | None:
    """The ``(lower, upper)`` asymptotes that put the curve through the target at ``z*``, or
    ``None`` when none is feasible (``0 <= lower < upper <= 1`` fails). Raises only
    ``RuntimeError``, for a distance to the upper asymptote given with an estimated upper one.

    With ``F = F(z*)`` and ``S = 1 - F`` each computed from its own formula, the curve
    ``u - (u - l) F`` equals the target exactly when, per definition (``a`` the level, ``f`` the
    fraction, ``k`` the multiple; ``baseline_multiple`` is in the mirrored frame):

    - ``absolute(a)``: ``S u + F l = a``. One estimated: ``l = (a - S u) / F`` or
      ``u = (a - F l) / S``. Both: ``u = a + t F``, ``l = a - t S`` with
      ``t = t_max expit(c)``, ``t_max = min((1 - a) / F, a / S)`` (a division by exact zero is
      ``+inf``) and ``extra = [c]``.
    - ``baseline_fraction(f)``: ``F l = (f - S) u``. ``l = u (f - S) / F``, or
      ``u = F l / (f - S)`` with only ``u`` estimated; with both, ``u = expit(extra[0])``.
    - ``baseline_multiple(k)``: ``F l = (k - S) u - (k - 1)``. ``l = ((k - S) u - (k - 1)) / F``,
      or ``u = (F l + (k - 1)) / ((k - 1) + F)`` with only ``u`` estimated; with both,
      ``l = expit(extra[0])`` and ``u`` is derived, which keeps the whole range of ``z*`` feasible.

    A derived ``u`` is clipped at 1: where ``F`` is of the order of ``1e-17`` the quotient can
    round to one ulp above it.
    """
    _require_fixed_upper_for_gap(definition, estimate_upper=estimate_upper)
    if not math.isfinite(z_star):
        return None
    f, s = _cdf_and_survival(z_star, link)
    if not (math.isfinite(f) and math.isfinite(s)):
        return None
    lower = lower_value
    upper = upper_value
    v = definition.value
    if definition.kind == "absolute":
        if estimate_lower and estimate_upper:
            t_max = min(_ratio_or_inf(1.0 - v, f), _ratio_or_inf(v, s))
            t = t_max * float(expit(extra[0]))
            if not (0.0 < t < math.inf):
                return None
            # The construction keeps both inside [0, 1]; rounding can overshoot by an ulp.
            upper = min(v + t * f, 1.0)
            lower = max(v - t * s, 0.0)
        elif estimate_lower:
            if f <= 0.0:
                return None
            gap = _gap_below_upper(definition)
            lower = (v - s * upper) / f if gap is None else upper - gap / f
        else:
            if s <= 0.0:
                return None
            upper = (v - f * lower) / s
    elif definition.kind == "baseline_fraction":
        if estimate_upper and estimate_lower:
            upper = float(expit(extra[0]))
        if estimate_lower:
            if f <= 0.0:
                return None
            lower = upper * (v - s) / f
        else:
            if not v - s > 0.0:
                return None
            upper = f * lower / (v - s)
    elif definition.kind == "baseline_multiple":
        if estimate_upper and estimate_lower:
            lower = float(expit(extra[0]))
            upper = min((f * lower + (v - 1.0)) / ((v - 1.0) + f), 1.0)
        elif estimate_lower:
            if f <= 0.0:
                return None
            lower = ((v - s) * upper - (v - 1.0)) / f
        else:
            upper = min((f * lower + (v - 1.0)) / ((v - 1.0) + f), 1.0)
    else:
        return None
    if not (math.isfinite(lower) and math.isfinite(upper) and 0.0 <= lower < upper <= 1.0):
        return None
    return lower, upper


def _zstar_feasible_interval(
    definition: Definition,
    *,
    link: str,
    estimate_lower: bool,
    estimate_upper: bool,
    lower_value: float,
    upper_value: float,
) -> tuple[float, float] | None:
    """The ``z*`` values at which :func:`_zstar_chart_asymptotes` is feasible, as ``(lo, hi)``
    (infinite where unbounded), or ``None`` when there are none. Closed form in ``F(z*)``:

    - ``absolute(a)``: lower only, ``F >= 1 - a / u`` (needs ``a < u``); upper only,
      ``F <= (1 - a) / (1 - l)`` (needs ``l < a < 1``); both, every ``z*`` (needs ``0 < a < 1``).
    - ``baseline_fraction(f)``: lower estimated, ``F >= 1 - f``; upper only,
      ``F >= (1 - f) / (1 - l)``.
    - ``baseline_multiple(k)``: lower only, ``F >= (k - 1)(1 - u) / u`` with ``u`` the fixed upper
      asymptote; upper only, and both, every ``z*``.

    The bound on ``F`` becomes a bound on ``z*`` through the link's inverse CDF.
    """
    v = definition.value
    q_lo, q_hi = 0.0, 1.0
    if definition.kind == "absolute":
        if estimate_lower and estimate_upper:
            if not 0.0 < v < 1.0:
                return None
        elif estimate_lower:
            if not 0.0 < v < upper_value:
                return None
            gap = _gap_below_upper(definition)
            q_lo = 1.0 - v / upper_value if gap is None else gap / upper_value
        else:
            if not lower_value < v < 1.0:
                return None
            q_hi = (1.0 - v) / (1.0 - lower_value)
    elif definition.kind == "baseline_fraction":
        if estimate_lower:
            q_lo = 1.0 - v
        else:
            if not lower_value < 1.0:
                return None
            q_lo = (1.0 - v) / (1.0 - lower_value)
    elif definition.kind == "baseline_multiple":
        if estimate_lower and not estimate_upper:
            u = upper_value
            if not 0.0 < u < 1.0:
                return None
            q_lo = (v - 1.0) * (1.0 - u) / u
    else:
        return None
    if not q_lo < q_hi:
        return None

    def to_z(q: float) -> float:
        if q <= 0.0:
            return -math.inf
        if q >= 1.0:
            return math.inf
        return _link_inverse_cdf(q, link)

    return to_z(q_lo), to_z(q_hi)


@dataclass(frozen=True)
class _PreparedCells:
    """Cell arrays for :meth:`_ZStarLogLikelihood.batch_log_likelihood`: the transformed levels
    and counts of the cells that carry a covariate, and the totals of the log-axis zero-severity
    control (whose curve value is the upper asymptote)."""

    levels: NDArray[np.float64]
    successes: NDArray[np.float64]
    failures: NDArray[np.float64]
    control_successes: float
    control_failures: float


@dataclass(frozen=True)
class _ZStarLogLikelihood:
    """``_MuSubstitutedLogLikelihood`` in the chart ``(log s, z*, *extra)``: the asymptotes are
    derived from ``z*`` by :func:`_zstar_chart_asymptotes` and ``mu = theta - s z*``. Unlike the
    logit chart it can represent an estimated asymptote that has reached the target. Its value is
    ``_full_binomial_log_likelihood`` at the natural-scale parameters, the same function as the
    other chart. Returns the unreachable constant, never raises, where no feasible asymptote
    exists at ``z*``."""

    theta: float
    definition: Definition
    severity: NDArray[np.float64]
    successes: NDArray[np.float64]
    trials: NDArray[np.float64]
    scale: str
    link: str
    estimate_lower: bool
    estimate_upper: bool
    lower_value: float
    upper_value: float

    @cached_property
    def _cells(self) -> _PreparedCells:
        """The cell arrays the batch evaluation uses, built once per chart."""
        if self.scale == "log":
            control = self.severity == 0.0
        else:
            control = np.zeros(self.severity.shape, dtype=bool)
        free = ~control
        failures = self.trials - self.successes
        return _PreparedCells(
            levels=_transform(self.severity[free], scale=self.scale),
            successes=self.successes[free],
            failures=failures[free],
            control_successes=float(self.successes[control].sum()),
            control_failures=float(failures[control].sum()),
        )

    def batch_log_likelihood(
        self,
        mu: NDArray[np.float64],
        s: NDArray[np.float64],
        upper: NDArray[np.float64],
        lower: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """The log-likelihood at many ``(mu, s, upper, lower)`` points at once, without the
        constant ``lchoose`` term. It is used only to rank the scan that seeds the optimiser's
        starts, never as a value that is reported or compared with a fit: that is
        :meth:`__call__`, which is ``robustmargin.models._full_binomial_log_likelihood`` itself.
        The curve and its log-space combination follow it, with the log-axis zero control entered
        at ``p = u``. Values may be ``-inf`` or NaN, as there."""
        cells = self._cells
        with np.errstate(all="ignore"):
            z = (cells.levels[None, :] - mu[:, None]) / s[:, None]
            log_f, log_s = _log_cdf_and_survival(z, self.link)
            log_range = np.log(upper - lower)[:, None]
            log_p = np.logaddexp(np.log(lower)[:, None], log_range + log_s)
            log_q = np.logaddexp(np.log(1.0 - upper)[:, None], log_range + log_f)
            total = np.where(cells.successes > 0.0, cells.successes * log_p, 0.0).sum(axis=1)
            total += np.where(cells.failures > 0.0, cells.failures * log_q, 0.0).sum(axis=1)
            if cells.control_successes > 0.0:
                total += cells.control_successes * np.log(upper)
            if cells.control_failures > 0.0:
                total += cells.control_failures * np.log(1.0 - upper)
        return np.asarray(total, dtype=np.float64)

    def __call__(self, params: NDArray[np.float64]) -> float:
        with np.errstate(over="ignore"):
            s = float(np.exp(params[0]))
        z_star = float(params[1])
        if not (math.isfinite(s) and s > 0.0):
            return _UNREACHABLE_LOGLIKELIHOOD
        asymptotes = _zstar_chart_asymptotes(
            z_star,
            params[2:],
            definition=self.definition,
            link=self.link,
            estimate_lower=self.estimate_lower,
            estimate_upper=self.estimate_upper,
            lower_value=self.lower_value,
            upper_value=self.upper_value,
        )
        if asymptotes is None:
            return _UNREACHABLE_LOGLIKELIHOOD
        lower, upper = asymptotes
        mu = self.theta - s * z_star
        if not math.isfinite(mu):
            return _UNREACHABLE_LOGLIKELIHOOD
        return _full_binomial_log_likelihood(
            self.severity,
            self.successes,
            self.trials,
            mu=mu,
            s=s,
            upper=upper,
            lower=lower,
            scale=self.scale,
            link=self.link,
        )


@dataclass(frozen=True)
class _FaceLogLikelihood:
    """The profile's inner problem on a box face of the asymptotes, in the chart
    ``(log s, *extra)``.

    At a finite end of the feasible ``z*`` interval the derived asymptote reaches its box face
    (a lower asymptote at 0 or an upper asymptote at 1), and beyond it no asymptote is feasible,
    so the likelihood has a cliff there that an optimiser started inside cannot cross. This chart
    pins that asymptote instead. The curve ``u - (u - l) F(z)`` passes through the target
    ``T(u, l)`` exactly when ``F (u - l) = u - T``, and with ``l = 0`` or ``u = 1`` this fixes
    ``F`` and so ``z*``, per definition (``a`` the level, ``f`` the fraction, ``k`` the multiple,
    the last in its mirrored frame where ``u - T = (k - 1)(1 - u)``):

    - ``absolute(a)``, lower only estimated: ``l = 0``, ``F = 1 - a / u``, ``u`` fixed.
    - ``absolute(a)``, upper only estimated: ``u = 1``, ``F = (1 - a) / (1 - l)``, ``l`` fixed.
    - ``baseline_fraction(f)``, lower estimated: ``l = 0``, ``F = 1 - f``, for any ``u``: ``u`` is
      fixed or, with both estimated, the free coordinate ``logit(u)``.
    - ``baseline_fraction(f)``, upper only estimated: ``u = 1``, ``F = (1 - f) / (1 - l)``.
    - ``baseline_multiple(k)``, lower only estimated: ``l = 0``, ``F = (k - 1)(1 - u) / u``.

    These are the finite ends of :func:`_zstar_feasible_interval`, which gives ``z*`` as the
    link's inverse CDF of ``F`` there; ``mu = theta - s z*``. Its value is
    ``_full_binomial_log_likelihood`` at that point, a feasible one, so it is attained by a model
    with an asymptote on the box face. Returns the unreachable constant, never raises, where the
    asymptotes are not ordered."""

    theta: float
    severity: NDArray[np.float64]
    successes: NDArray[np.float64]
    trials: NDArray[np.float64]
    scale: str
    link: str
    z_star: float
    lower_value: float
    upper_value: float
    free_upper: bool

    def asymptotes(self, coordinates: NDArray[np.float64]) -> tuple[float, float]:
        """The ``(lower, upper)`` asymptotes: the pinned face, the fixed value and, when
        ``free_upper``, ``upper = expit(coordinates[0])``."""
        upper = float(expit(coordinates[0])) if self.free_upper else self.upper_value
        return self.lower_value, upper

    def __call__(self, params: NDArray[np.float64]) -> float:
        with np.errstate(over="ignore"):
            s = float(np.exp(params[0]))
        if not (math.isfinite(s) and s > 0.0):
            return _UNREACHABLE_LOGLIKELIHOOD
        lower, upper = self.asymptotes(params[1:])
        if not (math.isfinite(upper) and 0.0 <= lower < upper <= 1.0):
            return _UNREACHABLE_LOGLIKELIHOOD
        mu = self.theta - s * self.z_star
        if not math.isfinite(mu):
            return _UNREACHABLE_LOGLIKELIHOOD
        return _full_binomial_log_likelihood(
            self.severity,
            self.successes,
            self.trials,
            mu=mu,
            s=s,
            upper=upper,
            lower=lower,
            scale=self.scale,
            link=self.link,
        )


def _tested_span(fit: Fit) -> float:
    """The range of the finite tested levels on the axis scale (a log-axis zero control has no
    finite level), or ``1.0`` when there are fewer than two distinct ones."""
    severity, _, _ = _cells_to_arrays(_count_cells(fit))
    levels = severity[severity > 0.0] if fit.axis.scale == "log" else severity
    transformed = _transform(levels, scale=fit.axis.scale)
    if transformed.size < 2:
        return 1.0
    span = float(np.max(transformed) - np.min(transformed))
    return span if span > 0.0 else 1.0


def _theta_step_seeds(
    first_chart: _MuSubstitutedLogLikelihood,
) -> list[tuple[float, tuple[float, ...]]]:
    """Seeds ``(z*, extra)`` of the ``z*`` chart at the step configurations of the cells at
    ``theta``, in the chart's own (decreasing) frame. Never raises; ``[]`` where the ``z*`` chart
    does not apply or no configuration is feasible.

    A curve through the target at ``theta`` that is a step between two tested levels has its
    plateaus at the pooled rates of the cells on either side. Cells with axis below ``theta``
    (a log-axis zero control always) are pooled at the upper asymptote and cells above it at the
    lower asymptote; a cell exactly at ``theta`` is in neither pool. Three configurations are
    formed: every such cell pooled, the nearest cell above ``theta`` left out of the pools, and
    the nearest cell below ``theta`` left out. A fixed asymptote keeps its value; only an
    estimated one is pooled. A configuration is kept only if ``0 <= l < T < u <= 1`` with ``T``
    the target at ``(u, l)``, and its ``z*`` is the inverse CDF of ``(u - T) / (u - l)``.

    ``extra`` is the free coordinate of the ``z*`` chart at that ``z*``: the logit of the share
    ``t / t_max`` (``absolute``), of the upper asymptote (``baseline_fraction``) or of the lower
    asymptote (``baseline_multiple``, mirrored frame), clipped as :func:`_share_logits` clips a
    share; empty where only one asymptote is estimated. Duplicates are removed.
    """
    estimate_lower = first_chart.estimate_lower
    estimate_upper = first_chart.estimate_upper
    definition = first_chart.definition
    if not _zstar_chart_applies(
        definition,
        estimate_lower=estimate_lower,
        estimate_upper=estimate_upper,
        lower_value=first_chart.lower_value,
        upper_value=first_chart.upper_value,
    ):
        return []
    severity = first_chart.severity
    axis = np.full(severity.shape, -np.inf, dtype=np.float64)
    if first_chart.scale == "log":
        positive = severity > 0.0
        axis[positive] = np.log(severity[positive])
    else:
        axis = severity.astype(np.float64)
    theta = first_chart.theta
    left = np.flatnonzero(axis < theta)
    right = np.flatnonzero(axis > theta)
    omit_options: list[frozenset[int]] = [frozenset()]
    if right.size:
        omit_options.append(frozenset({int(right[np.argmin(axis[right])])}))
    if left.size:
        omit_options.append(frozenset({int(left[np.argmax(axis[left])])}))

    def pooled(indices: NDArray[np.intp], omit: frozenset[int]) -> float | None:
        kept = [int(i) for i in indices if int(i) not in omit]
        if not kept:
            return None
        trials = float(first_chart.trials[kept].sum())
        if trials <= 0.0:
            return None
        return float(first_chart.successes[kept].sum() / trials)

    seeds: dict[tuple[float, tuple[float, ...]], None] = {}
    for omit in omit_options:
        upper = pooled(left, omit) if estimate_upper else first_chart.upper_value
        lower = pooled(right, omit) if estimate_lower else first_chart.lower_value
        if upper is None or lower is None:
            continue
        target = _target_for(definition, upper=upper, lower=lower)
        if not (0.0 <= lower < target < upper <= 1.0):
            continue
        gap = _gap_below_upper(definition)
        q = ((upper - target) if gap is None else gap) / (upper - lower)
        if not 0.0 < q < 1.0:
            continue
        z_star = _link_inverse_cdf(q, first_chart.link)
        if not math.isfinite(z_star):
            continue
        extra: tuple[float, ...] = ()
        if estimate_lower and estimate_upper:
            if definition.kind == "absolute":
                f, s = _cdf_and_survival(z_star, first_chart.link)
                a = definition.value
                t_max = min(_ratio_or_inf(1.0 - a, f), _ratio_or_inf(a, s))
                if not 0.0 < t_max < math.inf:
                    continue
                share = (upper - lower) / t_max
            elif definition.kind == "baseline_fraction":
                share = upper
            else:
                share = lower
            if not math.isfinite(share):
                continue
            extra = (_share_logits(share)[0],)
        seeds[(z_star, extra)] = None
    return list(seeds)


def _scan_extra_values(
    fit: Fit, chart: _ZStarLogLikelihood, z_star: float, link: str
) -> list[tuple[float, ...]]:
    """The values of the free coordinate of the ``z*`` chart scanned at ``z_star``: none when no
    coordinate is free (one empty tuple), else the logits of :func:`_share_logits`. The coordinate
    is, per definition, the logit of the share ``t / t_max`` (``absolute``), of the upper
    asymptote (``baseline_fraction``) or of the lower asymptote (``baseline_multiple``)."""
    if not (chart.estimate_lower and chart.estimate_upper):
        return [()]
    assert fit.params is not None
    u_hat = fit.params["upper"].value
    l_hat = fit.params["lower"].value
    if chart.definition.kind == "absolute":
        f, s = _cdf_and_survival(z_star, link)
        a = chart.definition.value
        t_max = min(_ratio_or_inf(1.0 - a, f), _ratio_or_inf(a, s))
        if not 0.0 < t_max < math.inf:
            return []
        hat = (u_hat - l_hat) / t_max
    elif chart.definition.kind == "baseline_fraction":
        hat = u_hat
    else:
        hat = l_hat
    return [(logit,) for logit in _share_logits(hat)]


def _top_local_maxima(profile: NDArray[np.float64]) -> list[int]:
    """Indices into ``profile`` of its highest local maxima, best first, at most
    :data:`_MAX_ALTERNATIVE_STARTS` (the rule is :func:`robustmargin.models._top_local_maxima`)."""
    return _top_maxima(profile, _MAX_ALTERNATIVE_STARTS)


def _scan_picks(
    z_chart: _ZStarLogLikelihood,
    theta: float,
    log_s: NDArray[np.float64],
    z_values: list[float],
    lower_values: list[float],
    upper_values: list[float],
) -> tuple[list[int], NDArray[np.intp]]:
    """Scan ``log s`` against the combinations ``(z*, lower, upper)`` given as parallel lists,
    ranking by :meth:`_ZStarLogLikelihood.batch_log_likelihood`. Returns the indices into ``log_s``
    of the highest local maxima of the profile in ``log s`` (:func:`_top_local_maxima`) and, for
    every ``log s``, the index of the best combination."""
    z_arr = np.array(z_values)
    lower_arr = np.array(lower_values)
    upper_arr = np.array(upper_values)
    count = z_arr.size
    grid_s = np.repeat(log_s, count)
    grid_index = np.tile(np.arange(count), log_s.size)
    s_arr = np.exp(grid_s)
    mu_arr = theta - s_arr * z_arr[grid_index]
    values = z_chart.batch_log_likelihood(
        mu_arr, s_arr, upper_arr[grid_index], lower_arr[grid_index]
    )
    surface = np.where(np.isfinite(values), values, -np.inf).reshape(log_s.size, count)
    best_combo = np.argmax(surface, axis=1)
    return (
        _top_local_maxima(surface[np.arange(log_s.size), best_combo]),
        best_combo,
    )


def _face_charts(
    first_chart: _MuSubstitutedLogLikelihood, interval: tuple[float, float]
) -> list[_FaceLogLikelihood]:
    """The box-face problems of a chart case, one for each finite end of the feasible ``z*``
    interval (:class:`_FaceLogLikelihood`). An estimated lower asymptote is the one that reaches
    its face at 0; with only the upper estimated, the upper reaches 1."""
    charts: list[_FaceLogLikelihood] = []
    for z_end in interval:
        if not math.isfinite(z_end):
            continue
        if first_chart.estimate_lower:
            lower, upper = 0.0, first_chart.upper_value
            free_upper = first_chart.estimate_upper
        else:
            lower, upper = first_chart.lower_value, 1.0
            free_upper = False
        if not free_upper and not 0.0 <= lower < upper <= 1.0:
            continue
        charts.append(
            _FaceLogLikelihood(
                theta=first_chart.theta,
                severity=first_chart.severity,
                successes=first_chart.successes,
                trials=first_chart.trials,
                scale=first_chart.scale,
                link=first_chart.link,
                z_star=z_end,
                lower_value=lower,
                upper_value=upper,
                free_upper=free_upper,
            )
        )
    return charts


_Start = tuple[
    _MuSubstitutedLogLikelihood | _ZStarLogLikelihood | _FaceLogLikelihood, NDArray[np.float64]
]


@dataclass(frozen=True)
class _WallCurve:
    """The curve that the profile's constrained maximum approaches at far extrapolation, fitted
    lazily and at most once.

    With the lower asymptote estimated, the target is reached ever further out as the fitted lower
    asymptote tends to the target level while the transition stays inside the data. This is the
    same data, link and fixed asymptotes as ``fit``, refitted by
    :func:`robustmargin.fit_dose_response` with the lower asymptote fixed at the target level
    evaluated at the fit's estimated upper asymptote (for ``absolute(a)`` that is ``a``). The
    level is held fixed in the refit and does not move with the refit's own upper asymptote. The
    profile works on the decreasing curve ``u - (u - l) F(z)``, so it is the lower asymptote that
    the curve approaches beyond the data. Its parameters seed one optimiser start per ``theta``
    (:func:`_wall_start`) and give one attained log-likelihood per ``theta``
    (:func:`_wall_witness_llf`), a lower bound on the profile there.

    :attr:`params` is ``None`` where the definition is ``relative``, where the lower asymptote
    is fixed, or where the refit raises (a numerical or validation error) or ends with a status
    other than ``Status.OK``. The profile value then comes from the other starts alone.
    :attr:`raised` tells the two failures apart: only a refit that raised is reported to the
    caller, because a refit whose status is not ``OK`` means there is no wall curve to use.
    """

    fit: Fit
    definition: Definition

    @cached_property
    def _outcome(self) -> tuple[tuple[float, float, float] | None, bool]:
        """``(params, raised)``: the refit's ``(mu, s, upper)`` or ``None``, and whether the refit
        raised an error, a numerical or a validation one."""
        fit = self.fit
        if self.definition.kind == "relative" or fit.params is None or fit.params["lower"].fixed:
            return None, False
        upper_param = fit.params["upper"]
        wall_lower = _target_for(
            self.definition,
            upper=upper_param.value,
            lower=math.nan,
        )
        cells = _count_cells(fit)
        try:
            obs = Observations.from_counts(
                fit.axis,
                severity=[c.severity for c in cells],
                successes=[c.successes for c in cells],
                trials=[c.trials for c in cells],
                outcome=fit.outcome,
                direction="decreasing",
            )
            wall = fit_dose_response(
                obs,
                model="binomial",
                link=cast(Literal["probit", "logit", "cloglog"], fit.link),
                upper=upper_param.value if upper_param.fixed else "estimate",
                lower=wall_lower,
            )
        except (np.linalg.LinAlgError, ValueError):
            return None, True
        if wall.status is not Status.OK or wall.params is None:
            return None, False
        return (
            wall.params["mu"].value,
            wall.params["s"].value,
            wall.params["upper"].value,
        ), False

    @property
    def params(self) -> tuple[float, float, float] | None:
        """``(mu, s, upper)`` of the wall refit, or ``None`` when there is no wall start."""
        return self._outcome[0]

    @property
    def raised(self) -> bool:
        """Whether the refit ran and raised (so there is no wall start). Reading it does not
        start the refit: it is ``False`` while the refit has not been needed."""
        return "_outcome" in self.__dict__ and self._outcome[1]


def _wall_start(
    wall: _WallCurve, z_chart: _ZStarLogLikelihood, interval: tuple[float, float]
) -> _Start | None:
    """One optimiser start in the ``z*`` chart that reproduces the wall refit's curve at the
    candidate ``theta`` of ``z_chart``, or ``None``.

    The wall refit has ``(mu_w, s_w, u_w)``. The curve through the
    target at ``theta`` with the same ``s_w`` and the same upper asymptote has
    ``z* = (theta - mu_w) / s_w``. With both asymptotes estimated the free coordinate is the logit
    of the share ``t / t_max`` where ``t = (u_w - a) / F(z*)`` and ``a`` is the absolute target
    (the chart's own construction), and with only the lower one estimated there is none. The
    start is an optimiser start only: the value it reaches is the attained log-likelihood of a
    feasible curve, used under the same rule as every other alternative. ``None`` when there is
    no wall refit, when ``z*`` is outside ``interval`` (the chart's feasible ``z*`` values), when
    both asymptotes are estimated and the definition is not ``absolute`` (the share formula is
    specific to it), or when the share is not defined or is at least one: the refit's upper
    asymptote is then not reachable at that ``z*`` with a non-negative lower asymptote, and a
    clipped share would start from a different curve.
    """
    params = wall.params
    if params is None:
        return None
    mu_w, s_w, upper_w = params
    z_star = (z_chart.theta - mu_w) / s_w
    lo, hi = interval
    if not (math.isfinite(z_star) and lo < z_star < hi):
        return None
    extra: list[float] = []
    if z_chart.estimate_lower and z_chart.estimate_upper:
        if z_chart.definition.kind != "absolute":
            return None
        f, s = _cdf_and_survival(z_star, z_chart.link)
        a = z_chart.definition.value
        t_max = min(_ratio_or_inf(1.0 - a, f), _ratio_or_inf(a, s))
        if not (0.0 < t_max < math.inf and f > 0.0):
            return None
        share = ((upper_w - a) / f) / t_max
        if not share < 1.0:
            return None
        extra = [_share_logits(share)[0]]
    return z_chart, np.array([math.log(s_w), z_star, *extra], dtype=np.float64)


def _wall_witness_llf(
    theta: float, wall: _WallCurve, fit: Fit, definition: Definition
) -> float | None:
    """The log-likelihood of a feasible curve through the target at ``theta`` built from the wall
    refit, or ``None``.

    With the wall refit's ``(mu_w, s_w, u_w)`` and ``z = (theta - mu_w) / s_w``, the lower
    asymptote that puts the curve ``u_w - (u_w - l) F(z)`` through the target at ``theta`` is
    derived from the definition. If it is feasible (``0 <= l < u_w``; it is never clipped), the
    curve is an admissible alternative at ``theta``, so its full binomial log-likelihood is
    attained there and is a lower bound on the profile log-likelihood. As ``theta`` grows it tends
    to the log-likelihood at ``(mu_w, s_w, u_w)`` with the lower asymptote at the target level for
    ``u_w``. ``None`` when there is no wall refit, when no
    such lower asymptote is feasible, or when the value is not finite.
    """
    params = wall.params
    if params is None:
        return None
    mu_w, s_w, upper_w = params
    asymptotes = _zstar_chart_asymptotes(
        (theta - mu_w) / s_w,
        np.empty(0, dtype=np.float64),
        definition=definition,
        link=fit.link,
        estimate_lower=True,
        estimate_upper=False,
        lower_value=math.nan,
        upper_value=upper_w,
    )
    if asymptotes is None:
        return None
    lower, upper = asymptotes
    severity, successes, trials = _cells_to_arrays(_count_cells(fit))
    value = _full_binomial_log_likelihood(
        severity,
        successes,
        trials,
        mu=mu_w,
        s=s_w,
        upper=upper,
        lower=lower,
        scale=fit.axis.scale,
        link=fit.link,
    )
    return value if math.isfinite(value) else None


def _alternative_starts(
    fit: Fit,
    first_chart: _MuSubstitutedLogLikelihood,
    first_start: NDArray[np.float64],
    wall: _WallCurve | None = None,
) -> tuple[list[_Start], list[_Start], _Start | None]:
    """The starts for the optimiser's alternative runs, chosen by deterministic scans of
    log-likelihood values (no optimiser). Each scan is over ``log s`` (steps of
    :data:`_SCAN_LOG_S_STEP`, from eight orders of magnitude below the tested range's span to
    three above) and one more set of coordinates, and is reduced to its profile in ``log s``, the
    best finite value at each ``log s``. The starts are the scan points attaining the highest local
    maxima of that profile (:func:`_top_local_maxima`): fewer maxima give fewer starts.

    Where :func:`_zstar_chart_applies`, the ``z*`` chart is scanned over ``z*`` (steps of
    :data:`_SCAN_Z_STAR_STEP` over ``+-``:data:`_SCAN_Z_STAR_RANGE` and the values of
    :data:`_SCAN_Z_STAR_FAR`, inside the feasible interval, and each finite end of that interval
    moved :data:`_SCAN_END_INSET` inside it) and the free coordinate (:func:`_share_logits`). Each
    finite end of the interval is also a box face, scanned in the :class:`_FaceLogLikelihood`
    chart over ``log s`` and its free coordinate. Otherwise, where ``z*`` does not move with the
    asymptotes, the first chart is scanned over ``log s`` crossed with every estimated asymptote
    coordinate at the logits of :data:`_SCAN_ASYMPTOTE_SHARES`.

    The step configurations of the cells at ``theta`` (:func:`_theta_step_seeds`) whose ``z*`` is
    inside the feasible interval are scanned separately: ``log s`` at each configuration's own
    ``z*`` and free coordinate, reduced to its profile in ``log s``, with the starts at the highest
    local maxima of that profile. They are the ``seed_starts``, kept apart from the scanned
    ``starts`` and after them, so the ``starts`` do not depend on the seeds.

    Returns ``(starts, seed_starts, wall_start)``. With ``wall`` given, ``wall_start`` is the one
    further start, kept apart from the scanned ``starts``, that reproduces the wall refit's curve
    at this ``theta`` in the ``z*`` chart (:func:`_wall_start`); the scan over ``z*`` cannot reach
    it where the constrained maximum lies far beyond the tested range. It is ``None`` without a
    wall refit.
    """
    theta = first_chart.theta
    log_s = _scan_log_s_grid(_tested_span(fit))
    z_chart = _ZStarLogLikelihood(
        theta=theta,
        definition=first_chart.definition,
        severity=first_chart.severity,
        successes=first_chart.successes,
        trials=first_chart.trials,
        scale=first_chart.scale,
        link=first_chart.link,
        estimate_lower=first_chart.estimate_lower,
        estimate_upper=first_chart.estimate_upper,
        lower_value=first_chart.lower_value,
        upper_value=first_chart.upper_value,
    )
    if not _zstar_chart_applies(
        first_chart.definition,
        estimate_lower=first_chart.estimate_lower,
        estimate_upper=first_chart.estimate_upper,
        lower_value=first_chart.lower_value,
        upper_value=first_chart.upper_value,
    ):
        return _asymptote_scan_starts(first_chart, z_chart, log_s), [], None

    interval = _zstar_feasible_interval(
        first_chart.definition,
        link=first_chart.link,
        estimate_lower=first_chart.estimate_lower,
        estimate_upper=first_chart.estimate_upper,
        lower_value=first_chart.lower_value,
        upper_value=first_chart.upper_value,
    )
    if interval is None:
        return [], [], None
    starts: list[_Start] = []
    lo, hi = interval
    steps = round(_SCAN_Z_STAR_RANGE / _SCAN_Z_STAR_STEP)
    grid = [round(k * _SCAN_Z_STAR_STEP, 10) for k in range(-steps, steps + 1)]
    grid += [sign * z for z in _SCAN_Z_STAR_FAR for sign in (1.0, -1.0)]
    z_values = {z for z in grid if lo < z < hi}
    inset = _SCAN_END_INSET
    if math.isfinite(lo) and math.isfinite(hi):
        inset = min(inset, (hi - lo) / 4.0)
    if math.isfinite(lo):
        z_values.add(lo + inset)
    if math.isfinite(hi):
        z_values.add(hi - inset)
    combos: list[tuple[float, tuple[float, ...], float, float]] = []
    for z_star in sorted(z_values):
        for extra in _scan_extra_values(fit, z_chart, z_star, first_chart.link):
            asymptotes = _zstar_chart_asymptotes(
                z_star,
                np.array(extra, dtype=np.float64),
                definition=first_chart.definition,
                link=first_chart.link,
                estimate_lower=first_chart.estimate_lower,
                estimate_upper=first_chart.estimate_upper,
                lower_value=first_chart.lower_value,
                upper_value=first_chart.upper_value,
            )
            if asymptotes is not None:
                combos.append((z_star, extra, asymptotes[0], asymptotes[1]))
    if combos:
        picks, best_combo = _scan_picks(
            z_chart,
            theta,
            log_s,
            [c[0] for c in combos],
            [c[2] for c in combos],
            [c[3] for c in combos],
        )
        starts += [
            (z_chart, np.array([log_s[i], combos[best_combo[i]][0], *combos[best_combo[i]][1]]))
            for i in picks
        ]
    seed_combos: list[tuple[float, tuple[float, ...], float, float]] = []
    for z_star, extra in _theta_step_seeds(first_chart):
        if not lo < z_star < hi:
            continue
        asymptotes = _zstar_chart_asymptotes(
            z_star,
            np.array(extra, dtype=np.float64),
            definition=first_chart.definition,
            link=first_chart.link,
            estimate_lower=first_chart.estimate_lower,
            estimate_upper=first_chart.estimate_upper,
            lower_value=first_chart.lower_value,
            upper_value=first_chart.upper_value,
        )
        if asymptotes is not None:
            seed_combos.append((z_star, extra, asymptotes[0], asymptotes[1]))
    seed_starts: list[_Start] = []
    if seed_combos:
        seed_picks, seed_best = _scan_picks(
            z_chart,
            theta,
            log_s,
            [c[0] for c in seed_combos],
            [c[2] for c in seed_combos],
            [c[3] for c in seed_combos],
        )
        seed_starts = [
            (
                z_chart,
                np.array([log_s[i], seed_combos[seed_best[i]][0], *seed_combos[seed_best[i]][1]]),
            )
            for i in seed_picks
        ]
    wall_start = _wall_start(wall, z_chart, interval) if wall is not None else None

    for face in _face_charts(first_chart, interval):
        assert fit.params is not None
        extras: list[tuple[float, ...]]
        if face.free_upper:
            extras = [(logit,) for logit in _share_logits(fit.params["upper"].value)]
        else:
            extras = [()]
        face_picks, face_best = _scan_picks(
            z_chart,
            theta,
            log_s,
            [face.z_star] * len(extras),
            [face.lower_value] * len(extras),
            [float(expit(e[0])) if face.free_upper else face.upper_value for e in extras],
        )
        starts += [(face, np.array([log_s[i], *extras[face_best[i]]])) for i in face_picks]
    return starts, seed_starts, wall_start


def _asymptote_scan_starts(
    first_chart: _MuSubstitutedLogLikelihood,
    z_chart: _ZStarLogLikelihood,
    log_s: NDArray[np.float64],
) -> list[_Start]:
    """The scan where ``z*`` does not move with the asymptotes, in the first chart: ``log s``
    crossed with the logits of :data:`_SCAN_ASYMPTOTE_SHARES` for each estimated asymptote
    coordinate (one empty combination when none is estimated). Each start carries the asymptote
    coordinates of the best combination at its ``log s``."""
    n_free = int(first_chart.estimate_lower) + int(first_chart.estimate_upper)
    logits = [float(_logit(share)) for share in _SCAN_ASYMPTOTE_SHARES]
    coordinates = [np.array(c, dtype=np.float64) for c in itertools.product(logits, repeat=n_free)]
    kept: list[NDArray[np.float64]] = []
    z_values: list[float] = []
    lower_values: list[float] = []
    upper_values: list[float] = []
    for coords in coordinates:
        lower, upper = first_chart.asymptotes(coords)
        if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
            continue
        target = _target_for(first_chart.definition, upper=upper, lower=lower)
        if not lower < target < upper:
            continue
        z_star = _z_star_from_nearer_tail(
            target,
            upper=upper,
            lower=lower,
            link=first_chart.link,
            gap=_gap_below_upper(first_chart.definition),
        )
        if z_star is None:
            continue
        kept.append(coords)
        z_values.append(z_star)
        lower_values.append(lower)
        upper_values.append(upper)
    if not kept:
        return []
    picks, best_combo = _scan_picks(
        z_chart, first_chart.theta, log_s, z_values, lower_values, upper_values
    )
    return [(first_chart, np.concatenate(([log_s[i]], kept[best_combo[i]]))) for i in picks]


def _bfgs_fit(model: GenericLikelihoodModel, start: NDArray[np.float64]) -> Any:
    """The BFGS run of the inner fit. Raises ``LinAlgError``/``ValueError`` as statsmodels does."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(start_params=start, method="bfgs", disp=False, maxiter=500, gtol=1e-8)


def _newton_polished_llf(
    model: GenericLikelihoodModel, params: NDArray[np.float64]
) -> float | None:
    """The Newton polish of a BFGS result, or ``None`` when it raises. It is an improvement, not a
    requirement: its own failure modes -- a singular Hessian at an outlying theta, or a downhill
    step -- must not discard the usable BFGS profile value underneath it. ``ell_p`` too low
    inflates ``2 * (llf_hat - ell_p)``, which moves ``g``'s crossing closer to ``theta_hat`` and
    ships a silently *too narrow* interval. Taking the maximum is the conservative direction, and
    mirrors the guard ``models.py`` already applies to the outer fit."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            polished = model.fit(
                start_params=params,
                method="newton",
                disp=False,
                maxiter=100,
                tol=1e-8,
            )
    except (np.linalg.LinAlgError, ValueError):
        return None
    return float(polished.llf)


def _failed_alternatives_warning(count: int) -> str:
    return (
        f"intervals.profile_interval: {count} alternative start(s) of the profile inner fit "
        "raised in the optimiser and were skipped; the profile value at that theta is the best "
        "of the first run and the alternatives that completed"
    )


def _wall_refit_warning() -> str:
    return (
        "intervals.profile_interval: the refit of the curve with the approaching asymptote "
        "fixed at the target raised an error (numerical or validation), so the profile inner fit "
        "had no start from it; the profile values are those of the other starts"
    )


def _alternative_fits(
    fit: Fit,
    first_chart: _MuSubstitutedLogLikelihood,
    first_start: NDArray[np.float64],
    on_failed_alternative: Callable[[], None] | None = None,
    wall: _WallCurve | None = None,
) -> list[tuple[float, GenericLikelihoodModel, NDArray[np.float64], str]]:
    """BFGS from each of :func:`_alternative_starts` (the scanned starts, then the step-seed
    starts, then the wall start), in the ``z*`` chart, the box-face chart or the first chart as
    each start says. Returns ``(llf, model, params, kind)`` of every start that completed, in
    that order, ``kind`` being ``"scanned"``, ``"seed"`` (a step-seed start) or ``"wall"``; the
    seed and wall starts are kept apart from the scanned ones. ``on_failed_alternative`` is called
    once for each start whose run raises or finishes with a non-finite log-likelihood."""
    scanned, seed_starts, wall_start = _alternative_starts(fit, first_chart, first_start, wall)
    runs = [(chart, alt_start, "scanned") for chart, alt_start in scanned]
    runs += [(chart, alt_start, "seed") for chart, alt_start in seed_starts]
    if wall_start is not None:
        runs.append((wall_start[0], wall_start[1], "wall"))
    completed: list[tuple[float, GenericLikelihoodModel, NDArray[np.float64], str]] = []
    for chart, alt_start, kind in runs:
        model = GenericLikelihoodModel(
            first_chart.successes,
            np.ones((first_chart.severity.size, alt_start.size)),
            loglike=chart,
        )
        try:
            result = _bfgs_fit(model, alt_start)
        except (np.linalg.LinAlgError, ValueError):
            if on_failed_alternative is not None:
                on_failed_alternative()
            continue
        alt_llf = float(result.llf)
        if not math.isfinite(alt_llf):
            if on_failed_alternative is not None:
                on_failed_alternative()
            continue
        completed.append((alt_llf, model, np.asarray(result.params, dtype=np.float64), kind))
    return completed


def _estimated_profile_llf(
    theta: float,
    *,
    fit: Fit,
    definition: Definition,
    on_failed_alternative: Callable[[], None] | None = None,
    llf_hat: float | None = None,
    chi2_target: float | None = None,
    wall: _WallCurve | None = None,
) -> float | None:
    """``ell_p(theta)`` for a profile in which an asymptote is estimated (this module's
    docstring): the first run from the fit's own parameters, then -- unless both asymptotes are
    fixed at ``(1, 0)``, where the problem is concave along the constraint -- alternative starts
    chosen by scans of log-likelihood values, run in the ``z*`` chart where it applies (and, at a
    finite end of its feasible interval, on that box face) and otherwise in the first chart. The
    best of the scanned alternatives, the best of the scanned alternatives and the wall start, and
    the best alternative overall (a step-seed start or the wall start can be that) are each
    Newton-polished, a run once, if they beat the first run by more than the Newton tolerance.
    ``ell_p`` is the largest of the first run's value, the BFGS and polished values of those, and
    the wall witness below, so it is never below the value obtained without them. An alternative
    that raises is skipped and reported through ``on_failed_alternative``, once per start; the
    first run's own failure returns ``None``.

    For every definition except ``relative`` with an estimated lower asymptote there is a
    wall refit (:class:`_WallCurve`): the refit with the lower asymptote fixed at the target level.
    It supplies a wall start, placed in the ``z*`` chart at this ``theta``, and a wall witness
    (:func:`_wall_witness_llf`): the log-likelihood of the feasible curve with the refit's
    transition and upper asymptote whose lower asymptote puts it through the target at ``theta``.
    Each is an attained value of a feasible curve at ``theta``, so neither can overstate the
    constrained maximum, and the constrained maximum that lies at the reachability wall far beyond
    the tested range is bounded below by the witness even where no optimiser start reaches it.
    ``wall`` shares the refit between calls (one per interval); left unset, a call makes its own,
    and only if the alternatives run.

    When ``llf_hat`` and ``chi2_target`` are both given and the first run's value already has
    ``2 * (llf_hat - ell) - chi2_target < 0``, the alternatives are not run and the first run's
    value is returned: the constrained maximum is at least that value, so the sign of the deviance
    minus the target is already settled. The returned value is then a lower bound on the
    constrained maximum and is the constrained maximum only where it matters for that sign. Leave
    both unset where the value itself is used, as at the estimate.
    """
    assert fit.params is not None
    severity, successes, trials = _cells_to_arrays(_count_cells(fit))
    lower_param = fit.params["lower"]
    upper_param = fit.params["upper"]
    loglike_fn = _MuSubstitutedLogLikelihood(
        theta=theta,
        definition=definition,
        severity=severity,
        successes=successes,
        trials=trials,
        scale=fit.axis.scale,
        link=fit.link,
        estimate_lower=not lower_param.fixed,
        estimate_upper=not upper_param.fixed,
        lower_value=lower_param.value if lower_param.fixed else math.nan,
        upper_value=upper_param.value if upper_param.fixed else math.nan,
    )
    start = _optimizer_start_from_fit(fit)
    exog = np.ones((severity.size, start.size))
    model = GenericLikelihoodModel(successes, exog, loglike=loglike_fn)
    try:
        bfgs_result = _bfgs_fit(model, start)
    except (np.linalg.LinAlgError, ValueError):
        return None
    llf = float(bfgs_result.llf)
    polished_llf = _newton_polished_llf(model, np.asarray(bfgs_result.params, dtype=np.float64))
    if polished_llf is not None and math.isfinite(polished_llf):
        llf = max(llf, polished_llf)

    fixed_unit_range = (
        lower_param.fixed
        and upper_param.fixed
        and lower_param.value == 0.0
        and upper_param.value == 1.0
    )
    pilot_best = llf if math.isfinite(llf) else -math.inf
    sign_settled = (
        llf_hat is not None
        and chi2_target is not None
        and 2.0 * (llf_hat - pilot_best) - chi2_target < 0.0
    )
    if not fixed_unit_range and not sign_settled:
        wall_curve = wall if wall is not None else _WallCurve(fit, definition)
        completed = _alternative_fits(fit, loglike_fn, start, on_failed_alternative, wall_curve)
        best_scanned: tuple[float, GenericLikelihoodModel, NDArray[np.float64]] | None = None
        best_main: tuple[float, GenericLikelihoodModel, NDArray[np.float64]] | None = None
        best_overall: tuple[float, GenericLikelihoodModel, NDArray[np.float64]] | None = None
        for alt_llf, alt_model, alt_params, kind in completed:
            run = (alt_llf, alt_model, alt_params)
            if kind == "scanned" and (best_scanned is None or alt_llf > best_scanned[0]):
                best_scanned = run
            if kind != "seed" and (best_main is None or alt_llf > best_main[0]):
                best_main = run
            if best_overall is None or alt_llf > best_overall[0]:
                best_overall = run
        best = pilot_best
        polished_models: set[int] = set()
        for chosen in (best_scanned, best_main, best_overall):
            if (
                chosen is None
                or id(chosen[1]) in polished_models
                or not chosen[0] > pilot_best + _NEWTON_DECREMENT_TOLERANCE
            ):
                continue
            polished_models.add(id(chosen[1]))
            candidate = chosen[0]
            polished = _newton_polished_llf(chosen[1], chosen[2])
            if polished is not None and math.isfinite(polished):
                candidate = max(candidate, polished)
            best = max(best, candidate)
        if best > pilot_best:
            llf = best
        wall_llf = (
            None if lower_param.fixed else _wall_witness_llf(theta, wall_curve, fit, definition)
        )
        if wall_llf is not None and wall_llf > llf:
            llf = wall_llf
    if not math.isfinite(llf) or llf <= _UNREACHABLE_LOGLIKELIHOOD / 2.0:
        return None
    return llf


def _profile_interval_estimated(
    fit: Fit, *, definition: Definition, level: float, theta_hat: float
) -> IntervalResult:
    llf_hat = _llf_hat(fit)
    chi2_target = float(chi2.ppf(level, 1))

    failed_alternatives = 0
    wall = _WallCurve(fit, definition)

    def count_failed_alternative() -> None:
        nonlocal failed_alternatives
        failed_alternatives += 1

    def g(theta: float) -> float | None:
        """The deviance minus the target. Away from the estimate its sign is exact and, where it is
        negative, its value is an upper bound; at the estimate and where it is not negative it is
        exact."""
        sign_only = theta != theta_hat
        llf_p = _estimated_profile_llf(
            theta,
            fit=fit,
            definition=definition,
            on_failed_alternative=count_failed_alternative,
            llf_hat=llf_hat if sign_only else None,
            chi2_target=chi2_target if sign_only else None,
            wall=wall,
        )
        if llf_p is None:
            return None
        return 2.0 * (llf_hat - llf_p) - chi2_target

    g0 = g(theta_hat)
    if g0 is None or not g0 < 0.0:
        raise ValueError(
            "intervals.profile_interval: the estimated-asymptote profile deviance at theta_hat "
            f"did not come out below the chi-square target (g(theta_hat)={g0!r}); the inner "
            "optimiser may have beaten the reported MLE"
        )
    if (g0 + chi2_target) / 2.0 < -_NEWTON_DECREMENT_TOLERANCE:
        raise ValueError(
            "intervals.profile_interval: the constrained fit at theta_hat reached a log-likelihood "
            f"{-(g0 + chi2_target) / 2.0!r} above the reported maximum, so the fit is not at its "
            "MLE; refit before computing an interval"
        )

    lower_limit, upper_limit = _search_limits(fit)
    result = _solve_profile_bracket(
        g,
        theta_hat=theta_hat,
        lower_limit=lower_limit,
        upper_limit=upper_limit,
        scale=fit.axis.scale,
        subdivisions=_ESTIMATED_BRACKET_SUBDIVISIONS,
    )
    notes: list[str] = []
    if failed_alternatives:
        notes.append(_failed_alternatives_warning(failed_alternatives))
    if wall.raised:
        notes.append(_wall_refit_warning())
    if not notes:
        return result
    return replace(result, warnings=(*result.warnings, *notes))


# ------------------------------------------------------------------------------------------
# The profile-likelihood band for the fitted curve (``Fit.predict``).
# ------------------------------------------------------------------------------------------
#
# At a severity ``x0`` the band is ``{p : 2 (llf_hat - llf_p) <= chi2_1(level)}``, ``llf_p`` the
# largest log-likelihood over the curves with ``P(x0) = p``. That constraint is the one a
# threshold for ``Definition.absolute(p)`` at ``x0`` imposes, so ``llf_p`` is the profile
# log-likelihood the threshold intervals use, evaluated at ``theta(x0)`` for the level ``p``.
# Each side is a root in ``p``, searched on the log scale of its distance to the nearer attainable
# edge: ``d = p - lower_edge`` for the lower bound, ``e = upper_edge - p`` for the upper bound
# (the edges are the fixed asymptotes, or 0 and 1 for an estimated one). A side whose deviance
# stays inside the cut-off all the way to its floor is that edge. The floors are where ``p`` stops
# being resolvable as a float: ``d`` is searched down to ``1e-300`` when the lower edge is 0, and
# otherwise to ``1e-9`` of the lower edge (``p >= l (1 + 1e-9)`` for a fixed ``l > 0``); ``e`` is
# searched down to four units of the last place of the upper edge when that edge is the estimated
# asymptote's 1, and down to ``1e-300`` when the upper asymptote is fixed.

_BAND_LOWER_OFFSET_FLOOR = 1.0e-300
_BAND_RELATIVE_OFFSET_FLOOR = 1.0e-9
_BAND_EDGE_ULPS = 4.0
# Rounding in the root search and in the point estimate, in units of the last place, that the
# reported band is allowed to absorb when it is widened to contain the estimate.
_BAND_ESTIMATE_ULPS = 8.0


_LOWER_BOUNDARY_PREFIX = (
    "fit_dose_response: the estimated lower asymptote reached the parameter boundary"
)


def _control_profile_llf(fit: Fit, *, upper: float) -> float | None:
    """The largest log-likelihood with the zero-severity control's value (the upper asymptote)
    held at ``upper``: the largest of the refit of the same data with that asymptote fixed (the
    lower asymptote as in ``fit``), when it ends ``OK``, the ``s -> 0`` step supremum and the
    ``s -> infinity`` flat supremum, each with the control level held at ``upper``. Where a step
    between adjacent tested levels beats every fitted curve, or the best fitted curve is flat, the
    refit does not end ``OK`` and the step and flat suprema are the profile value. Where the
    refit's estimated lower asymptote ran to the 0 boundary, the data are also refit with the
    lower asymptote fixed at 0. ``None`` where the refit fails for any other reason, decided on
    its first reason."""
    assert fit.params is not None
    lower_param = fit.params["lower"]
    cells = _count_cells(fit)
    severity, successes, trials = _cells_to_arrays(cells)
    obs_args: dict[str, Any] = {
        "severity": [c.severity for c in cells],
        "successes": [c.successes for c in cells],
        "trials": [c.trials for c in cells],
    }
    link = cast(Literal["probit", "logit", "cloglog"], fit.link)

    def refit_with(lower: float | Literal["estimate"]) -> Fit:
        obs = Observations.from_counts(
            fit.axis, outcome=fit.outcome, direction="decreasing", **obs_args
        )
        return fit_dose_response(obs, model="binomial", link=link, upper=upper, lower=lower)

    try:
        refit = refit_with(lower_param.value if lower_param.fixed else "estimate")
    except (np.linalg.LinAlgError, ValueError):
        return None
    suprema_args: dict[str, Any] = {
        "estimate_lower": not lower_param.fixed,
        "estimate_upper": False,
        "lower_value": lower_param.value,
        "upper_value": upper,
        "scale": fit.axis.scale,
    }
    step = _step_supremum_log_likelihood(severity, successes, trials, **suprema_args).value
    flat = _flat_supremum_log_likelihood(severity, successes, trials, **suprema_args)
    candidates = [step, flat]
    if refit.status is Status.OK and refit.params is not None:
        candidates.append(_llf_hat(refit))
    else:
        reason = refit.warnings[0] if refit.warnings else ""
        if reason == _STEP_PLATEAU_WARNING or reason == _wrong_sign_or_flat_warning(mirrored=False):
            pass
        elif not lower_param.fixed and reason.startswith(_LOWER_BOUNDARY_PREFIX):
            try:
                at_zero = refit_with(0.0)
            except (np.linalg.LinAlgError, ValueError):
                return None
            if at_zero.status is Status.OK and at_zero.params is not None:
                candidates.append(_llf_hat(at_zero))
        else:
            return None
    finite = [c for c in candidates if math.isfinite(c)]
    return max(finite) if finite else None


def _profile_band_at(
    fit: Fit,
    value: float,
    *,
    llf_hat: float,
    chi2_target: float,
    counters: dict[str, set[float]],
) -> tuple[float, float, float, float]:
    """``(lo, hi, lo_gap, hi_gap)`` at the severity ``value`` of a decreasing, independent
    binomial fit with an estimated asymptote: the profile band, and each bound's distance to the
    upper edge, computed without the rounding that the bound itself carries near that edge. Each
    bound is searched as a distance to its attainable edge, down to the floors stated above.
    Where the true bound lies below a floor the reported one is the edge or the floor, whichever
    makes the band wider, and ``counters["floor_lower"]`` / ``counters["floor_upper"]`` record
    ``value`` for a bound so reported. Raises ``ValueError`` naming ``value`` where the profile
    cannot be computed."""
    assert fit.params is not None
    mu, s = fit.params["mu"].value, fit.params["s"].value
    lower_param, upper_param = fit.params["lower"], fit.params["upper"]
    upper, lower = upper_param.value, lower_param.value
    scale = fit.axis.scale
    control = scale == "log" and value == 0.0
    lower_edge = lower if lower_param.fixed else 0.0
    upper_edge = upper if upper_param.fixed else 1.0
    theta = 0.0 if control else float(_transform(np.array([value]), scale=scale)[0])

    if control and upper_param.fixed:
        return upper, upper, 0.0, 0.0
    if control:
        # P(0) is the upper asymptote, so the band is the profile interval for it.
        d_hat = upper - lower_edge
        e_hat = upper_edge - upper
    else:
        f_hat, survival_hat = _cdf_and_survival((theta - mu) / s, fit.link)
        d_hat = (lower - lower_edge) + (upper - lower) * survival_hat
        e_hat = (upper_edge - upper) + (upper - lower) * f_hat
    d_floor = max(_BAND_LOWER_OFFSET_FLOOR, _BAND_RELATIVE_OFFSET_FLOOR * lower_edge)
    # A fixed upper edge is searched through its distance `gap`, which stays exact however small,
    # so its floor is the smallest offset; an estimated one only through `p`, which stops
    # resolving a few units of the last place below the edge.
    e_floor = (
        _BAND_LOWER_OFFSET_FLOOR
        if upper_param.fixed
        else _BAND_EDGE_ULPS * float(np.spacing(upper_edge))
    )

    def failure(reason: str) -> ValueError:
        return ValueError(f"Fit.predict: the profile band at severity {value!r} {reason}")

    if not d_floor + e_floor < upper_edge - lower_edge:
        raise failure("cannot be computed: the fixed asymptotes leave too narrow a range to search")

    width = upper_edge - lower_edge

    def point(y: float) -> tuple[float, float]:
        """``(p, gap)`` for the coordinate ``y``, whose distances to the edges are
        ``width * expit(y)`` and ``width * expit(-y)``: ``p`` is formed from the nearer edge and
        ``gap = upper_edge - p`` is the distance to the upper edge itself, which ``p`` would
        have lost near it."""
        if y < 0.0:
            p = lower_edge + width * float(expit(y))
            return p, upper_edge - p
        gap = width * float(expit(-y))
        return upper_edge - gap, gap

    def llf_at(y: float, *, exact: bool) -> float | None:
        p, gap = point(y)
        if control:
            return _control_profile_llf(fit, upper=p)
        definition: Definition = Definition.absolute(p)
        if upper_param.fixed:
            # `p` itself may have rounded onto the upper asymptote; it is held strictly below it.
            below = min(p, float(np.nextafter(upper_edge, -np.inf)))
            definition = _GapDefinition(kind="absolute", value=below, gap=gap)
        wall = _WallCurve(fit, definition)

        def count_failed_alternative() -> None:
            counters["failed"].add(value)

        llf_p = _estimated_profile_llf(
            theta,
            fit=fit,
            definition=definition,
            on_failed_alternative=count_failed_alternative,
            llf_hat=None if exact else llf_hat,
            chi2_target=None if exact else chi2_target,
            wall=wall,
        )
        if wall.raised:
            counters["wall"].add(value)
        return llf_p

    def deviance_at(y: float, *, exact: bool = False) -> float | None:
        llf_p = llf_at(y, exact=exact)
        if llf_p is None:
            return None
        return 2.0 * (llf_hat - llf_p) - chi2_target

    d_start = max(d_hat, d_floor)
    e_start = max(e_hat, e_floor)
    # The anchor is the fitted value, taken from the nearer edge so that it keeps its resolution.
    if d_start <= e_start:
        y_anchor = math.log(d_start) - math.log(width - d_start)
    else:
        y_anchor = math.log(width - e_start) - math.log(e_start)
    p_anchor = point(y_anchor)[0]
    g0 = deviance_at(y_anchor, exact=True)
    if g0 is not None and g0 >= 0.0 and d_hat <= d_floor:
        # The curve's value is below the smallest offset this search resolves, and already
        # rejected there: the upper bound lies below that offset, which is reported instead (a
        # wider band than the exact one), and the lower bound is the edge.
        counters["floor_upper"].add(value)
        return lower_edge, p_anchor, width, point(y_anchor)[1]
    if g0 is not None and g0 >= 0.0 and e_hat <= e_floor:
        # The mirror image at the upper edge: the lower bound lies above the largest value this
        # search resolves, which is reported instead, and the upper bound is the edge.
        counters["floor_lower"].add(value)
        return p_anchor, upper_edge, point(y_anchor)[1], 0.0
    if g0 is None or not g0 < 0.0:
        raise failure(
            "cannot be computed: the profile deviance at the fitted value did not come out below "
            f"the chi-square target (g={g0!r}); the inner optimiser may have beaten the reported "
            "MLE"
        )
    if (g0 + chi2_target) / 2.0 < -_NEWTON_DECREMENT_TOLERANCE:
        raise failure(
            "cannot be computed: the constrained fit at the fitted value reached a "
            f"log-likelihood {-(g0 + chi2_target) / 2.0!r} above the reported maximum, so the fit "
            "is not at its MLE; refit before computing a band"
        )

    def solve(y_hat: float, y_limit: float, direction: float, edge: float) -> tuple[float, float]:
        """The bound searched from ``y_hat`` toward ``y_limit`` (``direction`` is ``-1.0`` toward
        the lower edge and ``+1.0`` toward the upper one); the edge where the deviance stays
        inside the cut-off all the way to the limit."""

        def g(y: float) -> float | None:
            return deviance_at(y)

        outcome = _bracket_root(g, y_hat, y_limit, direction)
        if outcome[0] == "open_limit":
            counters["floor_lower" if direction < 0.0 else "floor_upper"].add(value)
            return edge, upper_edge - edge
        if outcome[0] == "open_failed" or len(outcome) != 3:
            raise failure(
                "cannot be computed: the inner fit failed while searching for the bound "
                f"(at p={point(float(outcome[1]))[0]!r})"
            )
        _, a, b = outcome

        def g_or_raise(y: float) -> float:
            deviance = g(y)
            if deviance is None:
                raise _InnerFitFailed(y)
            return deviance

        try:
            a, b = _first_sign_change(g_or_raise, a, b, _ESTIMATED_BRACKET_SUBDIVISIONS)
            root = brentq(g_or_raise, a, b, xtol=1.0e-10, rtol=1.0e-12, maxiter=200)
        except _InnerFitFailed as failed:
            raise failure(
                "cannot be computed: the inner fit failed while solving for the bound "
                f"(at p={point(failed.theta)[0]!r})"
            ) from failed
        return point(root)

    lo, lo_gap = lower_edge, width
    if d_hat > d_floor:
        lo, lo_gap = solve(
            y_anchor, math.log(d_floor) - math.log(width - d_floor), -1.0, lower_edge
        )
    hi, hi_gap = upper_edge, 0.0
    if e_hat > e_floor:
        hi, hi_gap = solve(y_anchor, math.log(width - e_floor) - math.log(e_floor), 1.0, upper_edge)
    return lo, hi, lo_gap, hi_gap


def _profile_band_estimated(
    fit: Fit, x: NDArray[np.float64], *, level: float, mirrored: bool = False
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    tuple[str, ...],
]:
    """``(estimate, lo, hi, lo_gap, hi_gap, warnings)`` of the profile-likelihood band of a
    decreasing, independent binomial fit with at least one estimated asymptote, at the severities
    ``x`` (any shape; the results have its shape).

    Each distinct severity is evaluated once. ``estimate`` is the fitted curve as computed by the
    point estimate. Where it has rounded onto a fixed asymptote, ``lo`` and ``hi`` are widened to
    contain it, so ``lo <= estimate <= hi``; elsewhere a bound that misses the estimate by more
    than a few units of the last place is a failure of the root search and raises. ``lo_gap`` and
    ``hi_gap`` are the distances from ``lo`` and ``hi`` to the upper edge of the attainable range
    (the fixed upper asymptote, or 1), kept apart from the bounds so that a caller taking the
    complement keeps the digits that a bound loses near that edge. A severity whose
    profile cannot be computed raises ``ValueError`` naming it. ``warnings`` carries the profile
    machinery's notes (skipped alternative starts, a failed wall refit, a bound reported at a search
    floor), each naming the severities. ``mirrored`` says the fit is the complement of the outcome
    the caller reports, so that a note about the lower bound here names the upper side there.
    """
    assert fit.params is not None
    llf_hat = _llf_hat(fit)
    chi2_target = float(chi2.ppf(level, 1))
    counters: dict[str, set[float]] = {
        "failed": set(),
        "wall": set(),
        "floor_lower": set(),
        "floor_upper": set(),
    }
    shape = np.shape(x)
    flat = np.asarray(x, dtype=np.float64).reshape(-1)
    distinct, inverse = np.unique(flat, return_inverse=True)
    inverse = inverse.reshape(-1)
    upper_param, lower_param = fit.params["upper"], fit.params["lower"]
    estimate = _curve_success_probability(
        distinct,
        mu=fit.params["mu"].value,
        s=fit.params["s"].value,
        upper=upper_param.value,
        lower=lower_param.value,
        scale=fit.axis.scale,
        link=fit.link,
    )
    lo = np.empty_like(distinct)
    hi = np.empty_like(distinct)
    lo_gap = np.empty_like(distinct)
    hi_gap = np.empty_like(distinct)
    upper_edge = upper_param.value if upper_param.fixed else 1.0
    for i, value in enumerate(distinct.tolist()):
        band_lo, band_hi, band_lo_gap, band_hi_gap = _profile_band_at(
            fit, value, llf_hat=llf_hat, chi2_target=chi2_target, counters=counters
        )
        point = float(estimate[i])
        if band_lo > point:
            on_lower = lower_param.fixed and point == lower_param.value
            if not (on_lower or _within_ulps(band_lo, point)):
                raise _band_misses_estimate(value, "lower", band_lo, point)
        if band_hi < point:
            on_upper = upper_param.fixed and point == upper_param.value
            if not (on_upper or _within_ulps(band_hi, point)):
                raise _band_misses_estimate(value, "upper", band_hi, point)
        lo[i] = min(band_lo, point)
        hi[i] = max(band_hi, point)
        # The same widening as `lo`, `hi` above, on the distances to the upper edge.
        lo_gap[i] = max(band_lo_gap, upper_edge - point)
        hi_gap[i] = min(band_hi_gap, upper_edge - point)
    notes: list[str] = []
    if counters["failed"]:
        notes.append(_predict_failed_alternatives_warning(sorted(counters["failed"])))
    if counters["wall"]:
        notes.append(_predict_wall_refit_warning(sorted(counters["wall"])))
    for key, side in (("floor_lower", "lower"), ("floor_upper", "upper")):
        if counters[key]:
            reported_side = ("upper" if side == "lower" else "lower") if mirrored else side
            notes.append(_predict_floor_warning(sorted(counters[key]), reported_side))
    return (
        np.array(estimate[inverse].reshape(shape)),
        np.array(lo[inverse].reshape(shape)),
        np.array(hi[inverse].reshape(shape)),
        np.array(lo_gap[inverse].reshape(shape)),
        np.array(hi_gap[inverse].reshape(shape)),
        tuple(notes),
    )


def _within_ulps(a: float, b: float) -> bool:
    """Whether ``a`` and ``b`` differ by a few units of the last place of the larger at most."""
    return abs(a - b) <= _BAND_ESTIMATE_ULPS * float(np.spacing(max(abs(a), abs(b))))


def _band_misses_estimate(value: float, side: str, bound: float, estimate: float) -> ValueError:
    return ValueError(
        f"Fit.predict: the profile band at severity {value!r} has its {side} bound {bound!r} on "
        f"the wrong side of the fitted value {estimate!r}; the root search did not converge to "
        "the band, so no band is reported"
    )


def _contain_estimate(
    x: NDArray[np.float64],
    estimate: NDArray[np.float64],
    lo: NDArray[np.float64],
    hi: NDArray[np.float64],
    *,
    fixed_lower: float | None,
    fixed_upper: float | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``lo`` and ``hi`` widened to contain ``estimate``, element by element, for a band formed
    as the complement of another band, where the estimate is ``1 - (1 - a)`` and carries the
    rounding of that. A bound on the wrong side is clamped to the estimate where the estimate
    lies on a fixed asymptote up to that rounding (``fixed_lower`` / ``fixed_upper``), or where it
    misses by at most the spacing of 1.0, the absolute precision of the complemented estimate, or
    a few units of the last place; any other miss raises ``ValueError`` naming the severity ``x``
    and the side."""
    rounding = float(np.spacing(1.0))
    new_lo = np.array(lo, dtype=np.float64)
    new_hi = np.array(hi, dtype=np.float64)
    for index in np.ndindex(new_lo.shape):
        point = float(estimate[index])
        low, high = float(new_lo[index]), float(new_hi[index])
        if low > point:
            on_lower = fixed_lower is not None and abs(point - fixed_lower) <= rounding
            if not (on_lower or low - point <= rounding or _within_ulps(low, point)):
                raise _band_misses_estimate(float(x[index]), "lower", low, point)
            new_lo[index] = point
        if high < point:
            on_upper = fixed_upper is not None and abs(point - fixed_upper) <= rounding
            if not (on_upper or point - high <= rounding or _within_ulps(high, point)):
                raise _band_misses_estimate(float(x[index]), "upper", high, point)
            new_hi[index] = point
    return new_lo, new_hi


def _severities_text(severities: list[float]) -> str:
    return ", ".join(repr(v) for v in severities)


def _predict_failed_alternatives_warning(severities: list[float]) -> str:
    return (
        "Fit.predict: alternative start(s) of the profile inner fit raised in the optimiser and "
        f"were skipped at severity(ies) {_severities_text(severities)}; the profile value there "
        "is the best of the first run and the alternatives that completed"
    )


def _predict_floor_warning(severities: list[float], side: str) -> str:
    return (
        f"Fit.predict: the {side} bound of the band is reported at a search floor, not at a "
        f"computed root, at severity(ies) {_severities_text(severities)}: the deviance stays "
        "inside the cut-off up to the edge or the floor, and the true bound lies beyond it. The "
        f"band's {side} side there is wider than the profile interval, and its distance from "
        "the estimate is a limit of the search, not a measure of uncertainty"
    )


def _predict_wall_refit_warning(severities: list[float]) -> str:
    return (
        "Fit.predict: the refit of the curve with the approaching asymptote fixed at the target "
        "raised an error (numerical or validation) at severity(ies) "
        f"{_severities_text(severities)}, so the profile inner fit had no start from it; the "
        "profile values there are those of the other starts"
    )


# ------------------------------------------------------------------------------------------
# Profile likelihood: the Gaussian model (an F profile on the residual sum of squares).
# ------------------------------------------------------------------------------------------
#
# For `theta` (the transformed severity of the crossing) the constrained fit minimises the residual
# sum of squares over every curve with `f(theta) = target`, where the target may depend on the
# asymptotes. The constraint is parametrised by `(log s, z*)`, `z* = F^-1(q)` with
# `q = (u - P*) / (u - l)`, so that `mu = theta - s z*`; given `(s, z*)` the free asymptotes enter
# the mean linearly and
# the constraint `P*(u, l) = u - q (u - l)` is linear in them too, so they are the solution of a
# small equality-constrained linear least-squares problem, in closed form. `relative(p)` pins
# `q = p`, and so do two fixed asymptotes, which leaves a search over `log s` alone. The search is a
# deterministic grid, with the reachability wall (`|z*|` large, where an asymptote reaches the
# target) as its edge, followed by a bounded `scipy.optimize.least_squares` polish.
#
# Where the free asymptotes would make `u <= l` the constrained infimum lies on the constant curve,
# which satisfies the constraint trivially; that closure is used rather than a number invented for
# an infeasible point.

_GAUSSIAN_PROFILE_LOG_S_STEP_1D = 0.1
_GAUSSIAN_PROFILE_LOG_S_STEP_2D = 0.4
_GAUSSIAN_PROFILE_Z_STAR_FINE = 8.0
_GAUSSIAN_PROFILE_Z_STAR_STEP = 0.5
_GAUSSIAN_PROFILE_Z_STAR_FAR = (10.0, 12.0, 16.0, 20.0, 25.0, 30.0, 35.0)
# The cloglog survival function underflows beyond this `z*`.
_GAUSSIAN_PROFILE_CLOGLOG_Z_STAR_MAX = 6.0
# A free upper asymptote with the lower one fixed is `(K - q l) / (1 - q - cu)` for a target
# `P* = cu u + ...`: it runs to infinity at `q = 1 - cu`, a point inside `(0, 1)` for
# `baseline_fraction`, and the cost changes fastest right next to it. The scan adds these offsets
# in `z*` around that point.
_GAUSSIAN_PROFILE_SINGULAR_OFFSETS = (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
_GAUSSIAN_PROFILE_BASINS = 2
# A constrained fit at the estimate that beats the reported fit by more than this fraction of its
# residual sum of squares means the fit is not at its minimum.
_GAUSSIAN_PROFILE_POINT_TOLERANCE = 1.0e-6
_GAUSSIAN_PROFILE_POLISH_TOLERANCE = 1.0e-12
_GAUSSIAN_PROFILE_HUGE_RESIDUAL = 1.0e100


def _gaussian_target_coefficients(definition: Definition) -> tuple[float, float, float]:
    """``(c0, cu, cl)`` with ``P* = c0 + cu u + cl l`` for a definition on the decreasing view of
    a Gaussian fit. ``baseline_multiple(k)`` is carried on the view of an increasing fit, where
    its target ``-k * l`` is ``k u'``."""
    if definition.kind == "absolute":
        return definition.value, 0.0, 0.0
    if definition.kind in ("baseline_fraction", "baseline_multiple"):
        return 0.0, definition.value, 0.0
    return 0.0, 1.0 - definition.value, definition.value  # relative


def _gaussian_z_star_grid(link: str) -> NDArray[np.float64]:
    """The ``z*`` values the two-coordinate search is scanned over, to the reachability wall."""
    fine = np.arange(
        -_GAUSSIAN_PROFILE_Z_STAR_FINE,
        _GAUSSIAN_PROFILE_Z_STAR_FINE + 0.5 * _GAUSSIAN_PROFILE_Z_STAR_STEP,
        _GAUSSIAN_PROFILE_Z_STAR_STEP,
    )
    far = np.array(_GAUSSIAN_PROFILE_Z_STAR_FAR)
    grid = np.unique(np.concatenate([-far, fine, far]))
    if link == "cloglog":
        grid = grid[grid <= _GAUSSIAN_PROFILE_CLOGLOG_Z_STAR_MAX]
        return np.unique(np.append(grid, _GAUSSIAN_PROFILE_CLOGLOG_Z_STAR_MAX))
    return grid


class _GaussianProfile:
    """The constrained residual sum of squares of a Gaussian fit at a given ``theta``."""

    def __init__(self, fit: Fit, definition: Definition) -> None:
        assert fit.params is not None
        cells = tuple(c for c in fit.cells if isinstance(c, ContinuousCell))
        self.problem = _gaussian_problem(cells, axis=fit.axis, link=fit.link)
        self.link = fit.link
        upper, lower = fit.params["upper"], fit.params["lower"]
        self.fixed_upper = upper.value if upper.fixed else None
        self.fixed_lower = lower.value if lower.fixed else None
        self.c0, self.cu, self.cl = _gaussian_target_coefficients(definition)
        both_fixed = self.fixed_upper is not None and self.fixed_lower is not None
        self.fixed_q: float | None = None
        if both_fixed:
            assert self.fixed_upper is not None and self.fixed_lower is not None
            target = self.c0 + self.cu * self.fixed_upper + self.cl * self.fixed_lower
            self.fixed_q = (self.fixed_upper - target) / (self.fixed_upper - self.fixed_lower)
        elif definition.kind == "relative":
            self.fixed_q = definition.value
        self.z_star_pinned = (
            _link_inverse_cdf(self.fixed_q, self.link) if self.fixed_q is not None else None
        )
        levels = self.problem.levels
        low = math.log(float(levels[-1] - levels[0]) if levels[-1] > levels[0] else 1.0)
        self.log_s_grid_1d = self._log_s_grid(low, _GAUSSIAN_PROFILE_LOG_S_STEP_1D)
        self.log_s_grid_2d = self._log_s_grid(low, _GAUSSIAN_PROFILE_LOG_S_STEP_2D)
        self.z_star_grid = _gaussian_z_star_grid(self.link)
        if self.fixed_lower is not None and self.fixed_upper is None and 0.0 < 1.0 - self.cu < 1.0:
            singular = _link_inverse_cdf(1.0 - self.cu, self.link)
            offsets = np.array(_GAUSSIAN_PROFILE_SINGULAR_OFFSETS)
            extra = singular + np.concatenate([-offsets, offsets])
            low, high = self.z_star_grid[0], self.z_star_grid[-1]
            self.z_star_grid = np.unique(
                np.concatenate([self.z_star_grid, extra[(extra > low) & (extra < high)]])
            )

    @staticmethod
    def _log_s_grid(log_span: float, step: float) -> NDArray[np.float64]:
        low = log_span - _GAUSSIAN_LOG_S_BELOW
        high = log_span + _GAUSSIAN_LOG_S_ABOVE
        return low + step * np.arange(math.floor((high - low) / step) + 1, dtype=np.float64)

    # -- the constrained least-squares solution at (log s, z*) -------------------------------

    def _solve(
        self, theta: float, log_s: NDArray[np.float64], z_star: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """``(cost, u, l)`` for each ``(log s, z*)`` (same shape): the cell-level sum of squares of
        the best asymptotes on the constraint, ``inf`` where none is admissible."""
        problem = self.problem
        w, y = problem.weights, problem.means
        s = np.exp(log_s)
        with np.errstate(all="ignore"):
            z = (problem.t - theta) / s[..., None] + z_star[..., None]
            c = np.where(problem.control, 0.0, _f_cdf(z, self.link))
            cb = np.where(problem.control, 1.0, _f_survival(z, self.link))
            q = _f_cdf(z_star, self.link)
            qb = _f_survival(z_star, self.link)
        fixed_u, fixed_l = self.fixed_upper, self.fixed_lower

        def total(level: float | NDArray[np.float64]) -> NDArray[np.float64]:
            return np.asarray(np.einsum("k,...k->...", w, (y - np.asarray(level)[..., None]) ** 2))

        if fixed_u is not None and fixed_l is not None:
            fitted = fixed_u * cb + fixed_l * c
            cost = np.einsum("k,...k->...", w, (y - fitted) ** 2)
            return cost, np.full(log_s.shape, fixed_u), np.full(log_s.shape, fixed_l)

        if self.fixed_q is not None:  # q is pinned: `relative`
            upper, lower, cost = _gaussian_projected_asymptotes(
                problem, c, cb, fixed_upper=fixed_u, fixed_lower=fixed_l
            )
            feasible = np.isfinite(cost)
            closure = float(np.sum(w * y) / np.sum(w))
            if fixed_u is not None:
                closure = fixed_u
            elif fixed_l is not None:
                closure = fixed_l
            flat = total(np.full(log_s.shape, closure))
            return (
                np.where(feasible, cost, flat),
                np.where(feasible, upper, closure),
                np.where(feasible, lower, closure),
            )

        alpha = qb - self.cu  # alpha u + beta l = c0 is the constraint P*(u, l) = u - q (u - l)
        beta = q - self.cl
        with np.errstate(all="ignore"):
            if fixed_u is not None:
                lower = (self.c0 - alpha * fixed_u) / beta
                upper = np.full(log_s.shape, fixed_u)
                admissible = np.isfinite(lower) & (lower < fixed_u)
            elif fixed_l is not None:
                upper = (self.c0 - beta * fixed_l) / alpha
                lower = np.full(log_s.shape, fixed_l)
                admissible = np.isfinite(upper) & (upper > fixed_l)
            else:
                norm2 = alpha * alpha + beta * beta
                base_u, base_l = self.c0 * alpha / norm2, self.c0 * beta / norm2
                dir_u, dir_l = beta / np.sqrt(norm2), -alpha / np.sqrt(norm2)
                y0 = base_u[..., None] * cb + base_l[..., None] * c
                g = dir_u[..., None] * cb + dir_l[..., None] * c
                gg = np.einsum("k,...k->...", w, g * g)
                tau = np.einsum("k,...k->...", w, g * (y - y0)) / gg
                upper = base_u + tau * dir_u
                lower = base_l + tau * dir_l
                admissible = (gg > 0.0) & np.isfinite(upper) & np.isfinite(lower) & (upper > lower)
            fitted = upper[..., None] * cb + lower[..., None] * c
            cost = np.einsum("k,...k->...", w, (y - fitted) ** 2)
            admissible = admissible & np.isfinite(cost)
            if fixed_u is None and fixed_l is None:
                scale = 1.0 - self.cu - self.cl
                level = self.c0 / scale
                flat = total(np.full(log_s.shape, level))
                return (
                    np.where(admissible, cost, flat),
                    np.where(admissible, upper, level),
                    np.where(admissible, lower, level),
                )
        return np.where(admissible, cost, np.inf), upper, lower

    # -- the search --------------------------------------------------------------------------

    def _polish(self, theta: float, start: NDArray[np.float64]) -> float:
        """The cell-level sum of squares after a least-squares polish from ``start``. The polish is
        unbounded: any point it reaches is an admissible constrained fit, so it can only lower the
        grid's value, and the unbounded solver's linear algebra is reproducible to the last bit
        where the bounded solver's is not."""
        problem = self.problem
        root_w = np.sqrt(problem.weights)
        pinned = self.z_star_pinned is not None

        def residuals(x: NDArray[np.float64]) -> NDArray[np.float64]:
            log_s = x[:1]
            z_star = np.full(1, self.z_star_pinned) if pinned else x[1:2]
            cost, upper, lower = self._solve(theta, log_s, z_star)
            if not np.isfinite(cost[0]):
                return np.full(root_w.size, _GAUSSIAN_PROFILE_HUGE_RESIDUAL)
            s = math.exp(float(log_s[0]))
            with np.errstate(all="ignore"):
                z = (problem.t - theta) / s + float(z_star[0])
                c = np.where(problem.control, 0.0, _f_cdf(z, self.link))
                cb = np.where(problem.control, 1.0, _f_survival(z, self.link))
            return np.asarray(
                root_w * (problem.means - upper[0] * cb - lower[0] * c), dtype=np.float64
            )

        try:
            run = least_squares(
                residuals,
                start,
                method="trf",
                xtol=_GAUSSIAN_PROFILE_POLISH_TOLERANCE,
                ftol=_GAUSSIAN_PROFILE_POLISH_TOLERANCE,
                gtol=_GAUSSIAN_PROFILE_POLISH_TOLERANCE,
                max_nfev=200,
            )
        except (ValueError, np.linalg.LinAlgError):
            return math.inf
        cost, _, _ = self._solve(
            theta,
            run.x[:1],
            np.full(1, self.z_star_pinned) if pinned else run.x[1:2],
        )
        return float(cost[0])

    def minimum(self, theta: float) -> float | None:
        """The constrained residual sum of squares at ``theta`` (primed units), or ``None`` when
        no admissible curve satisfies the constraint there."""
        ssw = self.problem.ssw
        if self.z_star_pinned is not None:
            grid = self.log_s_grid_1d
            cost, _, _ = self._solve(theta, grid, np.full(grid.shape, self.z_star_pinned))
            best = float(np.min(cost))
            if not math.isfinite(best):
                return None
            for index in _top_maxima(
                np.where(np.isfinite(cost), -cost, -np.inf), _GAUSSIAN_PROFILE_BASINS
            ):
                best = min(best, self._polish(theta, np.array([grid[index]])))
            return ssw + best

        log_s, z_star = self.log_s_grid_2d, self.z_star_grid
        mesh_s, mesh_z = np.meshgrid(log_s, z_star, indexing="ij")
        cost, _, _ = self._solve(theta, mesh_s, mesh_z)
        best = float(np.min(cost))
        if not math.isfinite(best):
            return None
        by_s = np.argmin(cost, axis=1)
        profile = cost[np.arange(log_s.size), by_s]
        for index in _top_maxima(
            np.where(np.isfinite(profile), -profile, -np.inf), _GAUSSIAN_PROFILE_BASINS
        ):
            j = int(by_s[index])
            best = min(best, self._polish(theta, np.array([log_s[index], z_star[j]])))
        return ssw + best


def _profile_interval_gaussian(
    fit: Fit, *, definition: Definition, level: float, theta_hat: float
) -> IntervalResult:
    """The F profile interval of a Gaussian fit (see the block comment above)."""
    assert fit.residual is not None
    profile = _GaussianProfile(fit, definition)
    problem = profile.problem
    rss, df = fit.residual.rss, fit.residual.df
    cutoff = float(f_distribution.ppf(level, 1, df))

    def statistic(theta: float) -> float | None:
        constrained = profile.minimum((theta - problem.centre) / problem.spread)
        if constrained is None:
            return None
        return (constrained - rss) / (rss / df)

    def g(theta: float) -> float | None:
        value = statistic(theta)
        return None if value is None else value - cutoff

    at_estimate = statistic(theta_hat)
    if at_estimate is None or not at_estimate - cutoff < 0.0:
        raise ValueError(
            "intervals.profile_interval: the Gaussian profile statistic at theta_hat did not "
            f"come out below the F cut-off (statistic={at_estimate!r}, cut-off={cutoff!r}); the "
            "inner optimiser may have beaten the reported fit"
        )
    if at_estimate * rss / df < -_GAUSSIAN_PROFILE_POINT_TOLERANCE * rss:
        raise ValueError(
            "intervals.profile_interval: the constrained fit at theta_hat reached a residual sum "
            f"of squares {rss * (1.0 + at_estimate / df)!r} below the reported {rss!r}, so the fit "
            "is not at its minimum; refit before computing an interval"
        )

    lower_limit, upper_limit = _search_limits(fit)
    return _solve_profile_bracket(
        g,
        theta_hat=theta_hat,
        lower_limit=lower_limit,
        upper_limit=upper_limit,
        scale=fit.axis.scale,
    )


def profile_interval(
    fit: Fit, *, definition: Definition, target: float, level: float, theta_hat: float
) -> IntervalResult:
    """The profile-likelihood interval for a solved threshold (the primary method).

    Parameters
    ----------
    fit
        A ``status is Status.OK`` fit.
    definition
        The :class:`~robustmargin.Definition` the threshold solves for -- only used by the
        estimated-asymptote path, where the candidate asymptotes at each inner evaluation move
        both ``z*`` and (for ``baseline_fraction``) the target itself.
    target
        The already-resolved target performance at the fit's own point estimates.
    level
        The confidence level, strictly between 0 and 1.
    theta_hat
        The point estimate on the transformed axis (:func:`solve_value`'s first return value).

    Returns
    -------
    IntervalResult
    """
    _check_finite_number(level, label="profile_interval level")
    assert fit.params is not None
    if fit.model == "gaussian":
        return _profile_interval_gaussian(
            fit, definition=definition, level=level, theta_hat=theta_hat
        )
    # Dispatch on the asymptote *values*, not on their `fixed` flags. The offset trick models
    # the raw failure rate, `P(failure) = F(z)`, which is an identity only at `u = 1, l = 0`.
    # For any other fixed pair the modelled quantity is `(u - P) / (u - l)`, so the inner GLM
    # maximises the wrong objective: `ell_p` is then evaluated with the right likelihood at the
    # wrong parameters, understating it and shipping a too-narrow interval.
    # This mirrors `models.py`'s own GLM special case, which already tests the values.
    if (
        fit.params["upper"].fixed
        and fit.params["lower"].fixed
        and fit.params["upper"].value == 1.0
        and fit.params["lower"].value == 0.0
    ):
        return _profile_interval_fixed(
            fit, definition=definition, target=target, level=level, theta_hat=theta_hat
        )
    return _profile_interval_estimated(fit, definition=definition, level=level, theta_hat=theta_hat)


# ------------------------------------------------------------------------------------------
# Delta method (cross-check).
# ------------------------------------------------------------------------------------------


def delta_interval(
    fit: Fit, *, definition: Definition, target: float, level: float, theta_hat: float, value: float
) -> IntervalResult:
    """The delta-method interval for a solved threshold (the cross-check).

    Computed on the log scale and exponentiated -- even on a linear axis, where
    ``sigma_log = sigma_theta / value`` -- which is what keeps the interval positive and
    equivariant under ``x -> c * x`` regardless of axis (this module's docstring). A binomial fit
    uses the normal quantile; a Gaussian fit uses the Student-t quantile on its residual degrees
    of freedom (R ``drc``'s ``ED(interval = "delta")`` calibration); a clustered binomial fit uses
    its cluster-robust covariance with the Student-t quantile on ``G - 1`` degrees of freedom,
    ``G`` the number of clusters, because a cluster-robust variance with a normal quantile
    under-covers when ``G`` is small (Cameron and Miller, 2015, *Journal of Human Resources*
    50:317-372).

    Parameters
    ----------
    fit
        A ``status is Status.OK`` fit.
    definition
        The :class:`~robustmargin.Definition` the threshold solves for (needed for ``d(q)/d(u)``
        and ``d(q)/d(l)`` when an asymptote is estimated).
    target
        The already-resolved target performance.
    level
        The confidence level, strictly between 0 and 1.
    theta_hat, value
        :func:`solve_value`'s two return values.

    Returns
    -------
    IntervalResult
        ``censoring`` is always :data:`~robustmargin.Censoring.NONE`: the delta method has no
        open-sided outcome.
    """
    var_theta = _theta_variance(fit, definition=definition, target=target)
    sigma_theta = math.sqrt(max(var_theta, 0.0))

    sigma_log = sigma_theta if fit.axis.scale == "log" else sigma_theta / value
    if fit.model == "gaussian":
        assert fit.residual is not None
        z_score = float(student_t.ppf(0.5 + level / 2.0, fit.residual.df))
    elif fit.dependence == "clustered":
        assert fit.cluster_ids is not None
        z_score = float(student_t.ppf(0.5 + level / 2.0, len(fit.cluster_ids) - 1))
    else:
        z_score = float(norm.ppf(0.5 + level / 2.0))
    # `math.exp` raises OverflowError rather than returning inf, and a flat curve on a coarse
    # grid makes `sigma_log` large enough to reach it. An interval whose upper end overflows is
    # not a bounded interval, so it takes the same route as an unbounded profile: the estimate
    # with no bounds, and the reason in `warnings`.
    half_width = z_score * sigma_log
    if not math.isfinite(half_width) or half_width > _MAX_LOG_HALF_WIDTH:
        return IntervalResult(
            lo=None,
            hi=None,
            censoring=Censoring.NONE,
            warnings=(
                "intervals.delta_interval: the delta standard error on the log scale "
                f"({sigma_log!r}) is too large for a finite interval; the design does not "
                "constrain the threshold, so no bounds are reported",
            ),
        )
    lo = value * math.exp(-half_width)
    hi = value * math.exp(half_width)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return IntervalResult(
            lo=None,
            hi=None,
            censoring=Censoring.NONE,
            warnings=(
                "intervals.delta_interval: the interval endpoints are not finite; the design "
                "does not constrain the threshold, so no bounds are reported",
            ),
        )
    return IntervalResult(lo=lo, hi=hi, censoring=Censoring.NONE, warnings=())


# ------------------------------------------------------------------------------------------
# Bootstrap (parametric and within-cell) and the isotonic crossing.
# ------------------------------------------------------------------------------------------

# Above this fraction of failed refits the bootstrap interval carries a warning; above the second
# it gives up and reports no interval.
_BOOTSTRAP_WARN_FRACTION = 0.01
_BOOTSTRAP_GIVE_UP_FRACTION = 0.10


def _isotonic_crossing(
    severity: NDArray[np.float64], estimates: NDArray[np.float64], *, target: float, scale: str
) -> float:
    """Where the piecewise-linear interpolant of an isotonic fit's cell ``estimates`` first
    reaches ``target``, on the transformed axis (``log x`` on a log axis, ``x`` on a linear one).

    ``estimates`` is non-increasing in ``severity``, which is ascending. On a log axis the
    zero-severity control has no coordinate and is not a node; on a linear axis it is one. The
    result is the smallest ``x`` with ``P(x) <= target`` (the generalised inverse, so a flat
    block that equals the target gives the block's first node). Nothing is extrapolated: ``-inf``
    means the curve is already at or below ``target`` at the first node (so a flat block equal to
    the target that starts at the first node gives ``-inf``), and ``+inf`` that it never falls to
    ``target`` within the nodes.
    """
    nodes = severity > 0.0 if scale == "log" else np.ones(severity.shape, dtype=bool)
    x = _transform(severity[nodes], scale=scale)
    p = estimates[nodes]
    reached = np.flatnonzero(p <= target)
    if reached.size == 0:
        return math.inf
    j = int(reached[0])
    if j == 0:
        return -math.inf
    if p[j] == target:
        return float(x[j])
    fraction = (p[j - 1] - target) / (p[j - 1] - p[j])
    return float(x[j - 1] + fraction * (x[j] - x[j - 1]))


def _weibull_quantile(sorted_values: NDArray[np.float64], q: float) -> float:
    """The ``q`` quantile of ``sorted_values`` by the Weibull plotting position ``(n + 1) q``
    (``numpy.quantile(..., method="weibull")``), with infinite values allowed: interpolating
    between a finite value and an infinity gives that infinity, never ``nan``."""
    n = sorted_values.size
    position = q * (n + 1)
    if position <= 1.0:
        return float(sorted_values[0])
    if position >= n:
        return float(sorted_values[-1])
    below = int(position)
    fraction = position - below
    a, b = float(sorted_values[below - 1]), float(sorted_values[below])
    if fraction == 0.0 or a == b:
        return a
    if math.isinf(a) or math.isinf(b):
        return a if math.isinf(a) else b
    return a + fraction * (b - a)


@dataclass(frozen=True)
class _BootstrapOutcome:
    """What :func:`_bootstrap_interval` found: the summary of its replicates and, unless it gave
    up, the interval (natural severity scale; ``None`` on an open side)."""

    summary: BootstrapSummary
    lo: float | None
    hi: float | None
    censoring: Censoring
    warnings: tuple[str, ...]
    gave_up: bool


class _BootstrapDesign:
    """The data, the simulation and the refit of one bootstrap, on the decreasing view of a fit.

    ``view`` is an ``OK`` decreasing fit (an increasing fit enters as its complementary view) and
    ``definition`` the definition as stated for that view. Replicates are drawn all at once from
    one generator (:meth:`draw`), refitted one by one (:meth:`theta`).

    The ``"cluster_bootstrap"`` kind resamples the view's clusters, not its trials: a replicate is
    a multiplicity for every cluster, and its pooled cells are the multiplicity-weighted sums of
    the view's ``cluster_cells``. Its trials per level therefore differ between replicates (there
    is no fixed ``n``), and a level that no drawn cluster observed is absent from that replicate.
    """

    def __init__(self, view: Fit, *, definition: Definition, method: str) -> None:
        self.view = view
        self.definition = definition
        self.method = method
        self.scale = view.axis.scale
        cells = view.cells
        self.severity = np.array([c.severity for c in cells], dtype=np.float64)
        self.continuous = isinstance(cells[0], ContinuousCell)
        self.isotonic = view.model == "isotonic"
        control = [i for i, c in enumerate(cells) if c.severity == 0.0]
        self.control = control[0] if control else None
        self.no_informative_level = 0
        if method == "cluster_bootstrap":
            assert view.cluster_cells is not None and view.cluster_ids is not None
            level_of = {float(x): i for i, x in enumerate(self.severity)}
            cluster_of = {cluster_id: j for j, cluster_id in enumerate(view.cluster_ids)}
            shape = (self.severity.size, len(view.cluster_ids))
            self.cluster_successes = np.zeros(shape, dtype=np.int64)
            self.cluster_trials = np.zeros(shape, dtype=np.int64)
            for cell in view.cluster_cells:
                position = (level_of[cell.severity], cluster_of[cell.cluster])
                self.cluster_successes[position] = cell.successes
                self.cluster_trials[position] = cell.trials
        elif self.continuous:
            continuous_cells = [c for c in cells if isinstance(c, ContinuousCell)]
            self.n = np.array([c.n for c in continuous_cells], dtype=np.int64)
            self.mean = np.array([c.mean for c in continuous_cells], dtype=np.float64)
            self.sd = np.array([c.sd for c in continuous_cells], dtype=np.float64)
            self.within_ss = (self.n - 1) * self.sd**2
            if self.isotonic and bool(np.any(self.n == 1)):
                raise ValueError(
                    "threshold: cell_bootstrap resamples each severity level from its own "
                    "spread, and a level with a single observation (n_i == 1) has none; it needs "
                    "at least two observations at every severity level"
                )
        else:
            count_cells = _count_cells(view)
            self.n = np.array([c.trials for c in count_cells], dtype=np.int64)
            self.successes = np.array([c.successes for c in count_cells], dtype=np.int64)
        self.undefined_baseline = 0
        self.starts: list[NDArray[np.float64]] | None = None
        if not self.isotonic and not self.continuous:
            self.starts = _parent_starts(view)

    # -- simulation -------------------------------------------------------------------------

    def draw(
        self, rng: np.random.Generator, count: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
        """``count`` replicates of the data: the successes (counts) or the cell means
        (continuous), and for a parametric Gaussian replicate also the within-cell sums of
        squares (otherwise ``None``, and a continuous replicate keeps the fitted cells'). A
        cluster replicate is the number of times each of the view's clusters was drawn, one row
        per replicate (the clusters' own order), from ``G`` draws with replacement."""
        if self.method == "cluster_bootstrap":
            clusters = self.cluster_trials.shape[1]
            drawn = rng.integers(0, clusters, size=(count, clusters))
            multiplicity = np.stack([np.bincount(row, minlength=clusters) for row in drawn])
            return multiplicity.astype(np.float64), None
        size = (count, self.n.size)
        if not self.continuous:
            if self.method == "cell_bootstrap":
                p = (self.successes + 0.5) / (self.n + 1.0)
                params = self.view.params
                if (
                    params is not None
                    and self.scale == "log"
                    and self.control is not None
                    and params["upper"].fixed
                    and params["upper"].value == 1.0
                ):
                    # The curve is pinned to exactly 1 at a log-axis control, and a control with a
                    # failure under that fit has zero likelihood: every refit would fail. The
                    # smoothed rate would make that happen, so the control keeps its pinned rate.
                    p[self.control] = 1.0
            else:
                assert self.view.params is not None
                p = np.clip(self._curve(), 0.0, 1.0)
            return rng.binomial(self.n, p, size=size).astype(np.float64), None
        if self.method == "cell_bootstrap":
            spread = self.sd * np.sqrt(self.n - 1.0) / self.n
            means = self.mean + spread * rng.standard_normal(size)
            return means, None
        assert self.view.residual is not None
        variance = self.view.residual.sigma**2
        means = self._curve() + np.sqrt(variance / self.n) * rng.standard_normal(size)
        spread = variance * rng.chisquare(np.maximum(self.n - 1, 1), size=size)
        return means, np.where(self.n > 1, spread, 0.0)

    def _curve(self) -> NDArray[np.float64]:
        """The fitted curve at the observed severities."""
        params = self.view.params
        assert params is not None
        return _curve_success_probability(
            self.severity,
            mu=params["mu"].value,
            s=params["s"].value,
            upper=params["upper"].value,
            lower=params["lower"].value,
            scale=self.scale,
            link=self.view.link,
        )

    def observations(
        self, first: NDArray[np.float64], second: NDArray[np.float64] | None, index: int
    ) -> Observations | ContinuousObservations:
        """Replicate ``index`` as observations on the view's own (decreasing) direction."""
        view = self.view
        if self.method == "cluster_bootstrap":
            multiplicity = np.rint(first[index]).astype(np.int64)
            trials = self.cluster_trials @ multiplicity
            successes = self.cluster_successes @ multiplicity
            kept = np.flatnonzero(trials > 0)
            return Observations(
                axis=view.axis,
                outcome=view.outcome,
                direction=view.direction,
                severity=tuple(float(self.severity[i]) for i in kept),
                successes=tuple(int(successes[i]) for i in kept),
                trials=tuple(int(trials[i]) for i in kept),
            )
        severity = tuple(float(x) for x in self.severity)
        if not self.continuous:
            return Observations(
                axis=view.axis,
                outcome=view.outcome,
                direction=view.direction,
                severity=severity,
                successes=tuple(int(k) for k in first[index]),
                trials=tuple(int(n) for n in self.n),
            )
        within = self.within_ss if second is None else second[index]
        return ContinuousObservations(
            axis=view.axis,
            outcome=view.outcome,
            direction=view.direction,
            severity=severity,
            n=tuple(int(n) for n in self.n),
            mean=tuple(float(m) for m in first[index]),
            within_ss=tuple(float(w) for w in within),
        )

    # -- refit and solve --------------------------------------------------------------------

    def _isotonic_target(self, estimates: NDArray[np.float64]) -> float:
        definition = self.definition
        if definition.kind == "absolute":
            return definition.value
        assert self.control is not None  # established when the point estimate was resolved
        baseline = float(estimates[self.control])
        if definition.kind == "baseline_fraction":
            return definition.value * baseline
        if self.continuous:
            return definition.value * baseline
        return 1.0 - definition.value * (1.0 - baseline)

    def _baseline_is_undefined(self, view_zero_level: float) -> bool:
        """Whether a baseline definition has no target because the replicate's performance at zero
        severity is at or below zero (a fraction or multiple of such a level is not a threshold).
        ``view_zero_level`` is that level on the decreasing view; the outcome as counted has
        ``1 - level`` (counts) or ``-level`` (continuous) for a ``baseline_multiple``, which
        belongs to an increasing outcome."""
        if self.definition.kind == "baseline_fraction":
            return not view_zero_level > 0.0
        if self.definition.kind == "baseline_multiple":
            return not (-view_zero_level if self.continuous else 1.0 - view_zero_level) > 0.0
        return False

    def theta(
        self, first: NDArray[np.float64], second: NDArray[np.float64] | None, index: int
    ) -> float:
        """Replicate ``index``'s threshold on the transformed axis: ``-inf`` or ``+inf`` when its
        target is unreachable on that side, ``nan`` when its refit did not reach ``OK``."""
        if self.isotonic:
            rate = first[index] if self.continuous else first[index] / self.n
            weights = self.n.astype(np.float64)
            fitted = np.asarray(
                isotonic_regression(rate, weights=weights, increasing=False).x, dtype=np.float64
            )
            if self.control is not None and self._baseline_is_undefined(
                float(fitted[self.control])
            ):
                self.undefined_baseline += 1
                return math.nan
            return _isotonic_crossing(
                self.severity, fitted, target=self._isotonic_target(fitted), scale=self.scale
            )
        observations = self.observations(first, second, index)
        if (
            self.method == "cluster_bootstrap"
            and self.scale == "log"
            and all(x == 0.0 for x in observations.severity)
        ):
            # No drawn cluster observed a severity level besides the zero-severity control, so
            # the replicate has no curve to fit: a failed replicate, counted as such. This is the
            # one design failure of the cluster draw; nothing else is intercepted.
            self.no_informative_level += 1
            return math.nan
        params = self.view.params
        assert params is not None
        upper_estimated, lower_estimated = not params["upper"].fixed, not params["lower"].fixed
        if isinstance(observations, ContinuousObservations):
            refit = _fit_gaussian_cells(
                observations.cells(),
                axis=self.view.axis,
                outcome=self.view.outcome,
                direction=self.view.direction,
                cluster_ids=None,
                link=self.view.link,
                upper_is_estimate=upper_estimated,
                upper_value=params["upper"].value,
                lower_is_estimate=lower_estimated,
                lower_value=params["lower"].value,
            )
        else:
            refit = _fit_counts(
                observations,
                link=self.view.link,
                upper_is_estimate=upper_estimated,
                upper_value=params["upper"].value,
                lower_is_estimate=lower_estimated,
                lower_value=params["lower"].value,
                mirrored=False,
                reuse_starts=self.starts,
            )
        if refit.status is not Status.OK or refit.params is None:
            return math.nan
        return self._parametric_theta(refit)

    def _parametric_theta(self, refit: Fit) -> float:
        assert refit.params is not None
        upper, lower = refit.params["upper"].value, refit.params["lower"].value
        if self._baseline_is_undefined(upper):
            self.undefined_baseline += 1
            return math.nan
        if self.continuous:
            c0, cu, cl = _gaussian_target_coefficients(self.definition)
            target = c0 + cu * upper + cl * lower
        else:
            target = _target_for(self.definition, upper=upper, lower=lower)
        if target >= upper:
            return -math.inf
        if target <= lower:
            return math.inf
        z_star = _z_star(refit.link, upper=upper, lower=lower, target=target)
        assert z_star is not None
        theta = refit.params["mu"].value + refit.params["s"].value * z_star
        if self.scale == "linear" and theta <= 0.0:
            return -math.inf
        return theta


def _replicate_pairs(
    view: Fit, *, definition: Definition, method: str, n_resamples: int, seed: int
) -> list[tuple[Observations | ContinuousObservations, float]]:
    """Every replicate of a bootstrap as ``(data, theta)``: the simulated observations on the
    decreasing view and the replicate's threshold on the transformed axis (``-inf``/``+inf`` for
    an unreachable target by side, ``nan`` for a failed refit)."""
    design = _BootstrapDesign(view, definition=definition, method=method)
    first, second = design.draw(np.random.default_rng(seed), n_resamples)
    return [
        (design.observations(first, second, i), design.theta(first, second, i))
        for i in range(n_resamples)
    ]


def _failure_causes_text(causes: tuple[tuple[int, str], ...]) -> str:
    """The clause of the failure warning that names why replicates failed, from the
    ``(count, reason)`` pairs with a nonzero count; empty when there are none."""
    named = [f"{count} of them because {reason}" for count, reason in causes if count]
    return "; " + "; ".join(named) if named else ""


# The cluster-robust cross-check compares the cluster bootstrap with the sandwich standard error
# on the scale of theta: the bootstrap spread (the interquartile range of the finite replicates
# over 1.349, the ratio of the two for a normal distribution) against the standard error scaled
# by sqrt(G / (G - 1)), and the bootstrap median against the estimate in standard errors. The
# scaling is there because the bootstrap spread centres near sqrt((G - 1) / G) times the
# small-sample-corrected standard error. A result is flagged when the scaled spread ratio leaves
# [1 / _CROSS_CHECK_SPREAD_RATIO, _CROSS_CHECK_SPREAD_RATIO] or the shift exceeds
# _CROSS_CHECK_SHIFT. Both limits are the simulated 97.5th percentiles of max(r, 1 / r) and of the
# shift when the data are well behaved with 40 clusters, so about one well-behaved fit in forty
# is flagged by each check.
_CROSS_CHECK_SPREAD_RATIO = 1.16
_CROSS_CHECK_SHIFT = 0.184
_NORMAL_IQR = 1.349
# Above this share of censored replicates a paired ratio bootstrap is flagged as unstable.
_RATIO_CENSORED_WARN_FRACTION = 0.05


def _cross_check_warning(
    thetas: NDArray[np.float64], *, theta_hat: float, standard_error: float, clusters: int
) -> str | None:
    """The ``"CLUSTER_CROSS_CHECK: "`` note when the finite bootstrap replicates
    ``thetas`` and the cluster-robust ``standard_error`` of the estimate ``theta_hat`` (all on one
    scale) disagree, with the spread ratio scaled by ``sqrt(G / (G - 1))`` for ``clusters`` = ``G``,
    or ``None`` when they agree or the comparison cannot be made (fewer than two finite replicates
    or a standard error that is not finite)."""
    finite = thetas[np.isfinite(thetas)]
    if finite.size < 2 or not math.isfinite(standard_error):
        return None
    q25, q75 = np.percentile(finite, [25.0, 75.0])
    spread = float(q75 - q25) / _NORMAL_IQR
    shift = abs(float(np.median(finite)) - theta_hat)
    if standard_error > 0.0:
        ratio = spread / standard_error * math.sqrt(clusters / (clusters - 1))
        distance = shift / standard_error
    else:
        ratio = math.inf if spread > 0.0 else 1.0
        distance = math.inf if shift > 0.0 else 0.0
    spread_ok = 1.0 / _CROSS_CHECK_SPREAD_RATIO <= ratio <= _CROSS_CHECK_SPREAD_RATIO
    shift_ok = distance <= _CROSS_CHECK_SHIFT
    if spread_ok and shift_ok:
        return None
    return (
        "CLUSTER_CROSS_CHECK: the cluster bootstrap and the cluster-robust standard error "
        f"disagree. The bootstrap spread, scaled by sqrt(G / (G - 1)) for G = {clusters} clusters, "
        f"is {ratio:.3g} times the standard error "
        f"(agreement is {1.0 / _CROSS_CHECK_SPREAD_RATIO:.3g} to {_CROSS_CHECK_SPREAD_RATIO:.3g}) "
        f"and the bootstrap median is {distance:.3g} standard errors from the estimate "
        f"(agreement is up to {_CROSS_CHECK_SHIFT:.3g}). The interval is reported as computed"
    )


def _bootstrap_interval(
    view: Fit,
    *,
    definition: Definition,
    method: str,
    level: float,
    n_resamples: int,
    seed: int,
    theta_hat: float,
    standard_error: float | None = None,
) -> _BootstrapOutcome:
    """A percentile bootstrap interval for a solved threshold (this module's docstring).

    ``view`` is the decreasing view of an ``OK`` fit, ``definition`` the definition as stated for
    it, ``method`` ``"parametric_bootstrap"``, ``"cell_bootstrap"`` or ``"cluster_bootstrap"`` and
    ``theta_hat`` the point estimate on the transformed axis. The result is ``gave_up`` when the
    failed replicates exceed ``min(0.10, alpha / 2)`` of all of them (a failure counts toward both
    ends, so more than ``alpha / 2`` of them leaves no closed interval to report): it then
    carries the summary and a warning and no interval. ``standard_error`` is the cluster-robust
    standard error of ``theta_hat`` for a cluster bootstrap, which a closed interval is checked
    against (:func:`_cross_check_warning`).
    """
    design = _BootstrapDesign(view, definition=definition, method=method)
    first, second = design.draw(np.random.default_rng(seed), n_resamples)
    thetas = np.array([design.theta(first, second, i) for i in range(n_resamples)])
    return _percentile_outcome(
        thetas,
        scale=design.scale,
        level=level,
        n_resamples=n_resamples,
        seed=seed,
        theta_hat=theta_hat,
        causes=(
            (
                design.undefined_baseline,
                "the replicate's baseline was undefined (at or below zero)",
            ),
            (
                design.no_informative_level,
                "the drawn clusters observed no severity level besides the control",
            ),
        ),
        standard_error=standard_error,
        clusters=len(view.cluster_ids or ()),
    )


def _percentile_outcome(
    thetas: NDArray[np.float64],
    *,
    scale: str,
    level: float,
    n_resamples: int,
    seed: int,
    theta_hat: float,
    causes: tuple[tuple[int, str], ...],
    standard_error: float | None,
    clusters: int,
) -> _BootstrapOutcome:
    """The percentile interval of replicate values ``thetas`` (``-inf``/``+inf`` for an
    unreachable side, ``nan`` for a failed replicate) and everything reported about it.

    ``scale`` says how a value maps to the natural scale (``"log"`` exponentiates), ``theta_hat``
    is the estimate on the same scale and ``causes`` the ``(count, reason)`` pairs that explain
    the failed replicates. The counting, warnings and give-up rule are those of
    :func:`_bootstrap_interval`.
    """
    failed_mask = np.isnan(thetas)
    failed = int(failed_mask.sum())
    low = int(np.sum(thetas == -math.inf))
    high = int(np.sum(thetas == math.inf))
    summary = BootstrapSummary(
        n_resamples=n_resamples,
        failed=failed,
        unreachable_low=low,
        unreachable_high=high,
        seed=seed,
    )
    alpha = 1.0 - level
    tail = alpha / 2.0
    warnings: list[str] = []
    if n_resamples < 2.0 / alpha - 1.0:
        warnings.append(
            f"BOOTSTRAP_FEW_RESAMPLES: {n_resamples} resamples is fewer than 2 / alpha - 1 = "
            f"{2.0 / alpha - 1.0:.0f} for level {level!r}, so the extreme percentiles are the "
            "smallest and largest replicate and the interval's coverage is not meaningful"
        )
    if failed / n_resamples > _BOOTSTRAP_WARN_FRACTION:
        warnings.append(
            f"BOOTSTRAP_FAILURES: {failed}/{n_resamples} bootstrap replicates failed"
            f"{_failure_causes_text(causes)}. "
            "They are counted as -inf in the lower percentile and +inf in the upper one, so "
            "they can only widen the interval"
        )
    give_up_fraction = min(_BOOTSTRAP_GIVE_UP_FRACTION, tail)
    if failed / n_resamples > give_up_fraction:
        warnings.append(
            f"intervals.bootstrap: more than {give_up_fraction:.2%} of the bootstrap replicates "
            "failed, so no interval is reported"
        )
        return _BootstrapOutcome(summary, None, None, Censoring.NONE, tuple(warnings), True)

    lower_values = np.sort(np.where(failed_mask, -math.inf, thetas))
    upper_values = np.sort(np.where(failed_mask, math.inf, thetas))
    lo_theta = _weibull_quantile(lower_values, tail)
    hi_theta = _weibull_quantile(upper_values, 1.0 - tail)
    lower_open = low + failed > tail * n_resamples or not math.isfinite(lo_theta)
    upper_open = high + failed > tail * n_resamples or not math.isfinite(hi_theta)

    def natural(theta: float) -> float | None:
        try:
            value = math.exp(theta) if scale == "log" else theta
        except OverflowError:
            return None
        return value if math.isfinite(value) else None

    lo = None if lower_open else natural(lo_theta)
    hi = None if upper_open else natural(hi_theta)
    lower_open, upper_open = lo is None, hi is None
    if lower_open and upper_open:
        warnings.append(
            "intervals.bootstrap: neither end of the percentile interval is bounded (lower "
            f"percentile {lo_theta!r}, upper percentile {hi_theta!r} of the replicate "
            f"thresholds; {low} replicates unreachable low, {high} unreachable high and "
            f"{failed} failed, of {n_resamples}); the estimate is reported with no bounds"
        )
        return _BootstrapOutcome(summary, None, None, Censoring.NONE, tuple(warnings), False)
    if lo is not None and hi is not None and lo == hi:
        warnings.append(
            f"BOOTSTRAP_ZERO_WIDTH: every percentile of the replicate thresholds is {lo!r}, so "
            "the interval has zero width and says nothing about uncertainty; no bounds are "
            "reported"
        )
        return _BootstrapOutcome(summary, None, None, Censoring.NONE, tuple(warnings), False)
    value = natural(theta_hat)
    if value is not None and ((lo is not None and lo > value) or (hi is not None and hi < value)):
        valid = thetas[~failed_mask]
        share = float(np.sum(valid < theta_hat) + 0.5 * np.sum(valid == theta_hat)) / valid.size
        z0 = float(norm.ppf(share))
        if share >= 1.0 or share <= 0.0:
            where = "below" if share >= 1.0 else "above"
            z0_text = f"every valid replicate lies {where} the point estimate (z0 is not finite)"
        else:
            z0_text = (
                f"z0 = Phi^-1((#{{theta* < theta_hat}} + #{{theta* = theta_hat}}/2)/B) = {z0!r}"
            )
        warnings.append(
            f"BOOTSTRAP_EXCLUDES_ESTIMATE: the percentile interval [{lo!r}, {hi!r}] excludes "
            f"the point estimate {value!r}; {z0_text}, over "
            f"the {valid.size} valid replicates, so the resampled thresholds are centred away "
            "from the estimate, which points to bias in the estimator; the interval is "
            "reported as computed"
        )
    if standard_error is not None and not (lower_open or upper_open):
        note = _cross_check_warning(
            thetas, theta_hat=theta_hat, standard_error=standard_error, clusters=clusters
        )
        if note is not None:
            warnings.append(note)
    censoring = Censoring.NONE
    if upper_open:
        censoring = Censoring.OPEN_UPPER
    elif lower_open:
        censoring = Censoring.OPEN_LOWER
    return _BootstrapOutcome(summary, lo, hi, censoring, tuple(warnings), False)


# ------------------------------------------------------------------------------------------
# Paired thresholds on shared clusters: the covariance between two thresholds and the paired
# cluster bootstrap of their ratio.
# ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _PairedMoments:
    """``Var(theta_a)``, ``Var(theta_b)`` and ``Cov(theta_a, theta_b)`` on the transformed axis."""

    var_a: float
    var_b: float
    cov: float


def _relative_matrix_gap(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """The largest entry difference of ``a`` and ``b``, each scaled by the geometric mean of the
    two diagonal entries of ``b`` so that parameters in different units share one footing."""
    diagonal = np.sqrt(np.outer(np.abs(np.diag(b)), np.abs(np.diag(b))))
    return float(np.max(np.abs(a - b) / diagonal))


# How far a recomputed sandwich may lie from the covariance a fit stores before the two are
# treated as different results.
_STORED_COVARIANCE_TOLERANCE = 1e-4


def _paired_theta_moments(
    view_a: Fit,
    view_b: Fit,
    *,
    definition_a: Definition,
    definition_b: Definition,
    target_a: float,
    target_b: float,
) -> _PairedMoments:
    """The variances and covariance of two thresholds measured on the same clusters, from one
    stacked cluster-robust recomputation.

    ``view_a`` and ``view_b`` are decreasing, clustered, ``OK`` fits that carry the same set of
    cluster ids. Each fit's per-cluster scores and bread are recomputed at its stored estimate, the
    scores of the two fits are matched by cluster id, and with ``M_ab = G / (G - 1) * sum_c
    s_a,c s_b,c'`` the natural-scale covariance between the parameters is ``J_a B_a M_ab B_b'
    J_b'``. The variances are the same formula with a fit paired with itself, and are checked
    against the covariance each fit stores. Mapping through the gradient of each threshold gives
    the threshold moments.

    Raises
    ------
    ValueError
        If a sandwich cannot be formed, or a recomputed variance differs from the covariance the
        fit stores (the fit's covariance is then not the cluster-robust covariance of its own
        cluster counts).
    """
    try:
        pieces_a = _cluster_scores(view_a)
        pieces_b = _cluster_scores(view_b)
    except _ClusterCovarianceFailed as failure:
        raise ValueError(
            "paired clustered thresholds: the cluster-robust covariance cannot be recomputed "
            f"({failure})"
        ) from failure
    position_b = {cluster_id: i for i, cluster_id in enumerate(pieces_b.cluster_ids)}
    scores_a = pieces_a.scores
    scores_b = pieces_b.scores[[position_b[cluster_id] for cluster_id in pieces_a.cluster_ids]]
    clusters = len(pieces_a.cluster_ids)
    factor = clusters / (clusters - 1.0)

    def natural(
        p: Any, q: Any, left: NDArray[np.float64], right: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        chart = p.bread @ (factor * (left.T @ right)) @ q.bread.T
        return np.asarray(p.jacobian @ chart @ q.jacobian.T, dtype=np.float64)

    cov_aa = natural(pieces_a, pieces_a, scores_a, scores_a)
    cov_bb = natural(pieces_b, pieces_b, scores_b, scores_b)
    cov_ab = natural(pieces_a, pieces_b, scores_a, scores_b)

    for label, view, pieces, recomputed in (
        ("first", view_a, pieces_a, cov_aa),
        ("second", view_b, pieces_b, cov_bb),
    ):
        assert view.covariance is not None
        stored_names = view.covariance.names
        order = [stored_names.index(name) for name in pieces.names]
        stored = np.array(view.covariance.matrix, dtype=np.float64)[np.ix_(order, order)]
        if _relative_matrix_gap(recomputed, stored) > _STORED_COVARIANCE_TOLERANCE:
            raise ValueError(
                f"paired clustered thresholds: the {label} fit's stored covariance is not the "
                "cluster-robust covariance of its own cluster counts (a recomputation differs by "
                f"more than {_STORED_COVARIANCE_TOLERANCE:g} relative); the paired covariance "
                "cannot be built from it"
            )
    grad_a = _theta_gradient(view_a, definition=definition_a, target=target_a, names=pieces_a.names)
    grad_b = _theta_gradient(view_b, definition=definition_b, target=target_b, names=pieces_b.names)
    return _PairedMoments(
        var_a=float(grad_a @ cov_aa @ grad_a),
        var_b=float(grad_b @ cov_bb @ grad_b),
        cov=float(grad_a @ cov_ab @ grad_b),
    )


def _paired_bootstrap_interval(
    view_a: Fit,
    view_b: Fit,
    *,
    definition_a: Definition,
    definition_b: Definition,
    level: float,
    n_resamples: int,
    seed: int,
    ratio_hat: float,
    standard_error: float,
) -> _BootstrapOutcome:
    """A paired cluster-bootstrap percentile interval for the ratio of two thresholds measured
    on the same clusters.

    Each replicate draws ``G`` cluster ids with replacement, once, from the first fit's cluster
    list (so the pairing does not depend on how the second fit orders its clusters), applies the
    draw to both fits by id, refits both and reads both thresholds. On a log axis the replicate
    value is ``theta_a - theta_b`` and the interval is exponentiated; on a linear axis it is
    ``theta_a / theta_b`` itself. ``ratio_hat`` is the estimate on that scale (``log`` of the
    ratio on a log axis) and ``standard_error`` its cluster-robust standard error there.

    A threshold unreachable on one side puts the ratio on that side (``+inf`` or ``-inf``, which
    is a ratio of ``0``); one unreachable on each side in the same direction (``inf / inf`` or
    ``0 / 0``) is undefined and counted as failed, like a refit that did not converge. The returned
    outcome carries the ratio's own censored share in a ``"RATIO_BOOTSTRAP_CENSORED: "`` note
    when it exceeds :data:`_RATIO_CENSORED_WARN_FRACTION`.
    """
    design_a = _BootstrapDesign(view_a, definition=definition_a, method="cluster_bootstrap")
    design_b = _BootstrapDesign(view_b, definition=definition_b, method="cluster_bootstrap")
    assert view_a.cluster_ids is not None and view_b.cluster_ids is not None
    position_a = {cluster_id: i for i, cluster_id in enumerate(view_a.cluster_ids)}
    align_b = [position_a[cluster_id] for cluster_id in view_b.cluster_ids]

    first_a, _ = design_a.draw(np.random.default_rng(seed), n_resamples)
    first_b = first_a[:, align_b]
    log_axis = view_a.axis.scale == "log"

    values = np.empty(n_resamples, dtype=np.float64)
    same_side = 0
    # Failure causes are counted per replicate: one in which both fits fail for the same cause
    # counts once.
    undefined_baseline = 0
    no_informative_level = 0
    for i in range(n_resamples):
        baseline_before = (design_a.undefined_baseline, design_b.undefined_baseline)
        informative_before = (design_a.no_informative_level, design_b.no_informative_level)
        theta_a = design_a.theta(first_a, None, i)
        theta_b = design_b.theta(first_b, None, i)
        if (design_a.undefined_baseline, design_b.undefined_baseline) != baseline_before:
            undefined_baseline += 1
        if (design_a.no_informative_level, design_b.no_informative_level) != informative_before:
            no_informative_level += 1
        if math.isnan(theta_a) or math.isnan(theta_b):
            values[i] = math.nan
            continue
        side_a = 0 if math.isfinite(theta_a) else (1 if theta_a > 0.0 else -1)
        side_b = 0 if math.isfinite(theta_b) else (1 if theta_b > 0.0 else -1)
        if side_a == side_b != 0:
            same_side += 1
            values[i] = math.nan
        elif side_a != side_b:
            values[i] = math.inf if side_a > side_b else -math.inf
        else:
            values[i] = theta_a - theta_b if log_axis else theta_a / theta_b

    outcome = _percentile_outcome(
        values,
        scale="log" if log_axis else "linear",
        level=level,
        n_resamples=n_resamples,
        seed=seed,
        theta_hat=ratio_hat,
        causes=(
            (same_side, "both thresholds were unreachable on the same side (an undefined ratio)"),
            (undefined_baseline, "a replicate's baseline was undefined (at or below zero)"),
            (
                no_informative_level,
                "the drawn clusters observed no severity level besides the control",
            ),
        ),
        standard_error=standard_error,
        clusters=len(view_a.cluster_ids),
    )
    censored = outcome.summary.unreachable_low + outcome.summary.unreachable_high
    if censored / n_resamples <= _RATIO_CENSORED_WARN_FRACTION:
        return outcome
    note = (
        f"RATIO_BOOTSTRAP_CENSORED: {censored}/{n_resamples} cluster-bootstrap replicates "
        f"({censored / n_resamples:.1%}) had a threshold unreachable on one side, so the ratio "
        f"was 0 or infinite; {same_side} more were undefined (unreachable on the same side) and "
        "counted as failed. The ratio interval is unstable"
    )
    return replace(outcome, warnings=(*outcome.warnings, note))
