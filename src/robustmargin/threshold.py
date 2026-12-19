"""The threshold result and :func:`threshold`, which solves for one.

:func:`threshold` resolves the target performance for a :class:`~robustmargin.Definition`,
classifies the fit against it (:mod:`robustmargin.censoring`), and -- when the
classification says to -- solves the closed form and runs the requested interval method
(:mod:`robustmargin.intervals`). ``interval_method`` is a *request*: every censored or failed
result records ``"exact_bound"`` regardless of what was asked for, because that is the method
that actually produced its numbers.

Five interval methods exist. ``"profile"`` and ``"delta"`` need a fitted curve's covariance.
``"parametric_bootstrap"`` simulates from a fitted binomial or Gaussian curve and refits;
``"cell_bootstrap"`` resamples each severity level from its own data, and is the only method an
isotonic fit accepts. A clustered fit (``fit.dependence == "clustered"``) takes ``"delta"``, the
cluster-robust covariance with a Student-t quantile on ``G - 1`` degrees of freedom, which is the
recommended method, or ``"cluster_bootstrap"``, which resamples whole clusters. Every bootstrap
method takes a replicate count and a seed, and records what happened to the replicates in
:class:`~robustmargin.BootstrapSummary`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from robustmargin.censoring import _baseline_rate, _bootstrap_give_up, classify
from robustmargin.empirical import BaselineRate, GridBreakPoint
from robustmargin.intervals import (
    _bootstrap_interval,
    _isotonic_crossing,
    _replicate_pairs,
    _theta_variance,
    delta_interval,
    profile_interval,
    solve_value,
)
from robustmargin.models import (
    _FEW_CLUSTERS_BOOTSTRAP,
    _FEW_CLUSTERS_SANDWICH,
    Fit,
    _count_cells,
    _few_clusters_warning,
    _is_continuous_fit,
    _mirror_fit,
    _mirror_observations,
)
from robustmargin.types import (
    Axis,
    BootstrapSummary,
    Cell,
    Censoring,
    ContinuousObservations,
    Definition,
    JSONValue,
    Observations,
    Status,
    _check_finite_number,
)

__all__ = ["Threshold", "threshold"]

_BOOTSTRAP_METHODS = frozenset({"parametric_bootstrap", "cell_bootstrap", "cluster_bootstrap"})
_MODEL_INTERVALS = frozenset({"profile", "delta"})
# A clustered threshold makes no exact claim and its intervals must not assume independent
# trials: only the cluster bootstrap and the cluster-robust delta method qualify.
_CLUSTERED_INTERVAL_METHODS = frozenset({"cluster_bootstrap", "delta", "exact_bound"})
_CLUSTERED_THRESHOLD_STATUSES = frozenset(
    {
        Status.OK,
        Status.UNREACHABLE,
        Status.SEPARATION,
        Status.NOT_CONVERGED,
        Status.CONTROL_INCOMPATIBLE,
    }
)
_VALID_INTERVAL_METHODS = _MODEL_INTERVALS | _BOOTSTRAP_METHODS | {"exact_bound"}
_DEFAULT_RESAMPLES = 999
_GIVE_UP_FRACTION = 0.10
_TERMINAL_STATUSES = frozenset(
    {Status.UNREACHABLE, Status.CONTROL_INCOMPATIBLE, Status.FAILS_AT_BASELINE}
)
_NONCONVERGENT_STATUSES = frozenset({Status.SEPARATION, Status.NOT_CONVERGED})
_VALID_DIRECTIONS = frozenset({"decreasing", "increasing"})
# A threshold on a Gaussian fit makes no exact claim: it is solved, unreachable, or the fit failed.
_GAUSSIAN_THRESHOLD_STATUSES = frozenset({Status.OK, Status.UNREACHABLE, Status.NOT_CONVERGED})

# A threshold with a value, with status OK, or with an open-sided censoring needs the fit
# underneath it to have actually converged. UNREACHABLE does not: a target outside (0, 1) is
# unreachable whatever the fit did, so it may sit on a failed fit as well as on a converged one.
# It may not sit on a CONTROL_INCOMPATIBLE fit, which is reported as itself before any target is
# examined.
_REQUIRE_FIT_OK_STATUSES = frozenset({Status.OK})
_UNREACHABLE_FIT_STATUSES = frozenset({Status.OK, Status.SEPARATION, Status.NOT_CONVERGED})
_REQUIRE_FIT_OK_CENSORING = frozenset({Censoring.OPEN_UPPER, Censoring.OPEN_LOWER})
# SEPARATION, NOT_CONVERGED and CONTROL_INCOMPATIBLE are properties of the fit itself; a
# threshold reporting one of these must be built on a fit reporting the very same status.
_MIRROR_FIT_STATUS_STATUSES = frozenset(
    {Status.SEPARATION, Status.NOT_CONVERGED, Status.CONTROL_INCOMPATIBLE}
)
_VALID_DEPENDENCE = frozenset({"independent", "clustered"})


def _check_value(value: float | None, *, label: str, scale: str) -> None:
    if value is None:
        return
    _check_finite_number(value, label=f"Threshold.{label}")
    if scale == "log":
        if not value > 0.0:
            raise ValueError(f"Threshold.{label} must be > 0 on a log axis, got {value!r}")
    elif value < 0.0:
        raise ValueError(f"Threshold.{label} must be non-negative, got {value!r}")


@dataclass(frozen=True, kw_only=True)
class Threshold:
    """Where a fitted curve crosses a target performance, with a confidence interval, or an
    explicit record of why no value is reported.

    Every censoring rule below assumes the **true** performance curve is monotone in severity
    (the fitted curve, being drawn from a monotone parametric family, is monotone by
    construction regardless). A ``RIGHT`` bound reads "threshold > lo (one-sided, exact,
    monotonicity assumed)", never as a value on its own; the mirrored reading applies to
    ``LEFT``.

    **Outcomes that rise with severity.** For an increasing fit, "passing" a target means the
    rate is below it, so ``RIGHT`` reads "still passes at the highest level tested", ``LEFT`` and
    ``FAILS_AT_BASELINE`` read the same way round, and every statement below about a rate being
    at least the target is, for an increasing fit, a statement about it being at most the
    target. The threshold is solved on the complementary outcome with the target complemented;
    severities are never complemented, so ``value``, ``lo``, ``hi`` and ``grid`` are on the
    caller's severity axis, and warnings, the target and ``baseline`` are on the scale of the
    outcome as counted.

    **Exact results share one error budget.** The exact results are ``FAILS_AT_BASELINE``,
    ``RIGHT``, ``LEFT``, and the bracket or one-sided bound of a ``SEPARATION``/``NOT_CONVERGED``
    fit. All of them are read off one-sided exact (Clopper-Pearson) tests, and the error budget
    ``1 - level`` is split four ways, ``(1 - level) / 4`` each, so every test runs at confidence
    ``1 - (1 - level) / 4`` (0.9875 at ``level = 0.95``). The four parts are:

    - an ascending run over the nonzero severities from the lowest: each severity whose lower
      bound clears the target extends the run, and the run stops at the first that does not. Its
      end is the lower bound;
    - the highest nonzero severity alone: its lower bound clearing the target gives ``RIGHT``;
    - a descending run over the nonzero severities from the highest, on upper bounds below the
      target, stopping at the first that does not qualify. Its end is the upper bound;
    - the lowest nonzero severity alone: its upper bound falling below the target gives the upper
      bound at that severity, the upper half of ``LEFT`` (which also needs the control's lower
      bound to clear the target) and half of ``FAILS_AT_BASELINE`` (which also needs the control's
      upper bound to fall below it).

    Each run is a fixed-sequence procedure (Hsu & Berger, 1999, *Journal of the American
    Statistical Association* 94:468-482): under a monotone curve it can only err by wrongly
    passing, or wrongly failing, the first severity past the true crossing, whatever the number of
    tested severities. A bracket needs both sides. If only one side is determined it is reported
    alone, at that same confidence, with a warning naming it; nothing is rescanned at a looser
    one. No bound is ever at the control.

    **The joint guarantee.** Under the assumptions below, the probability that ``threshold()``
    returns an exact result of any kind that is wrong -- one whose claim about where the curve
    crosses the resolved target is false for the true curve -- is at most ``1 - level`` in total,
    whichever kind the data selects. This is a probability over repeated data, not the probability
    that a result, once seen, is wrong. The assumptions are:

    - the true curve is monotone in the stated direction over all tested severities, the control
      included;
    - trials are independent;
    - the target is fixed, as it is under ``absolute``.

    **No target from the control.** On any fit whose status is not ``OK``,
    ``baseline_fraction`` and ``baseline_multiple`` raise: the control's observed rate ``k0 / n0``
    is only an estimate of the zero-severity rate, and exact claims against a target built from it
    carry no coverage guarantee for the quantity the definition names. For a covered claim on a
    failed fit, use ``absolute(a)``.

    **A Gaussian (continuous-response) fit makes no exact claims.** A Clopper-Pearson rule has no
    continuous counterpart without a distributional assumption, so a threshold on a Gaussian fit
    is ``OK`` (``censoring`` ``NONE``, ``OPEN_UPPER`` or ``OPEN_LOWER``), ``UNREACHABLE`` (the
    target is not strictly inside the fitted range of the response) or ``NOT_CONVERGED`` (the fit
    failed: no value, no bound, no grid), and never ``FAILS_AT_BASELINE``, ``RIGHT``, ``LEFT`` or
    ``SEPARATION``. ``interval_method`` is ``"exact_bound"`` on the last two, as for any threshold
    that reports no model-based interval. Its intervals are calibrated on the residual degrees of
    freedom: Student-t for ``delta``, ``F(1, df)`` for ``profile``. Targets are in response units:
    ``absolute(a)`` takes any finite ``a``, ``baseline_fraction(p)`` requires a positive fitted
    ``upper`` and ``baseline_multiple(k)`` a positive fitted ``lower``, and ``relative(p)`` is a
    fraction of the fitted range. A value outside the nonzero tested range carries the
    ``EXTRAPOLATED: `` warning described below.

    **A crossing outside the representable severity range is unreachable.** After the closed-form
    solve, a crossing at or below zero on a linear axis, or beyond the float range on a log axis,
    is reported as ``UNREACHABLE`` with a warning naming the solved transformed-axis value.

    **An isotonic fit has no curve to solve.** Its threshold is where the piecewise-linear
    interpolant of ``fit.cell_estimates`` over the tested severities first reaches the target, on
    the axis scale (``log x`` on a log axis, where the zero-severity control has no coordinate and
    is not a node, and ``x`` on a linear one, where it is). That is the smallest severity with
    ``P(x) <= P*`` (a flat block of tied estimates that equals the target gives its first
    severity; on a log axis a block that starts at the lowest tested severity is already at the
    target there, so the result is ``UNREACHABLE``, "below the lowest tested severity").
    An isotonic fit does not extrapolate: if the interpolant does not reach the target inside its
    nodes the result is ``UNREACHABLE`` with no number, and a warning names the side ("above the
    highest tested severity" or "below the lowest tested severity"). For counts the exact
    one-sided tests above run first and are unchanged; a continuous isotonic fit makes no exact
    claim, like a Gaussian one. ``absolute`` is supported; ``baseline_fraction`` and
    ``baseline_multiple`` take the control's isotonic value as the baseline and need a control;
    ``relative`` has no asymptotes to work from and raises. The only interval is
    ``"cell_bootstrap"``.

    **A clustered fit makes no exact claim.** Every exact test above is a cell-level
    Clopper-Pearson test that treats trials as independent, and under clustering it is
    anti-conservative. A threshold with ``dependence="clustered"`` is therefore ``OK``,
    ``UNREACHABLE`` (the target is outside ``(0, 1)`` or outside the fitted asymptotes) or has the
    status of a failed fit (``SEPARATION``, ``NOT_CONVERGED`` or ``CONTROL_INCOMPATIBLE``, with
    ``interval_method="exact_bound"`` and no value, bound or grid), and is never
    ``FAILS_AT_BASELINE``, ``RIGHT`` or ``LEFT``. Its ``interval_method`` is ``"delta"`` (the
    recommended one), which uses the cluster-robust covariance with a Student-t quantile on
    ``G - 1`` degrees of freedom, or ``"cluster_bootstrap"``. A crossing beyond the tested range,
    which independence would report as an exact ``RIGHT``, is an ``EXTRAPOLATED`` value with an
    interval here. Clustered thresholds carry a ``"FEW_CLUSTERS: "`` warning below 20 clusters, and
    a ``"cluster_bootstrap"`` threshold below 40, where the percentile cluster bootstrap
    under-covers.

    **Bootstrap intervals** (``"parametric_bootstrap"``, ``"cell_bootstrap"``,
    ``"cluster_bootstrap"``) are percentile
    intervals of the thresholds of resampled-and-refitted data (:mod:`robustmargin.intervals`).
    ``bootstrap`` records the replicate count, how many refits failed, how many replicates were
    unreachable on each side, and the seed. A failed replicate counts as ``-inf`` in the lower
    percentile and ``+inf`` in the upper one, so failures can only widen the interval. A side of the
    interval is open (``OPEN_UPPER``, ``OPEN_LOWER``) when more than ``alpha / 2`` of all replicates
    are unreachable or failed on it, and when both are the result is ``NONE`` with no bounds and a
    warning. More than 1% of failed replicates adds a ``BOOTSTRAP_FAILURES: `` warning, and more
    than ``min(10%, alpha / 2)`` makes the result ``NOT_CONVERGED`` with the exact-bound fallback
    (no numbers for a continuous response) and ``interval_method="exact_bound"``. Fewer than
    ``2 / alpha - 1`` resamples adds a ``BOOTSTRAP_FEW_RESAMPLES: `` warning, and an interval of
    zero width is reported with no bounds and a ``BOOTSTRAP_ZERO_WIDTH: `` warning. A percentile
    interval can exclude the estimate it was resampled around; it is then reported as computed,
    and a ``BOOTSTRAP_EXCLUDES_ESTIMATE: `` warning (stating the bias correction ``z0``) is
    required by the invariants, because clamping the interval to contain the estimate would
    invent an endpoint.

    **Exact ties.** A claim is read non-strictly at the tested severities: a lower bound means the
    true rate there is at least the target, an upper bound that it is at most the target. If a
    tested severity's true rate equals the target exactly, the strict reading of a claim is not
    covered by the bound above; the proven bound for that reading is ``1.5 * (1 - level)``, and
    the worst case simulated (every tested severity exactly at the target, ``level = 0.95``) was
    below 4%.

    **Scope.** The guarantee is for the exact results only. A model-based ``value`` with its
    profile or delta interval keeps its own model-based coverage, and the guarantee is not proved
    for a converged fit whose asymptotes are estimated under ``baseline_fraction``,
    ``baseline_multiple`` (with an estimated ``lower``) or ``relative``, where the target depends
    on the fit.

    Invariants enforced in ``__post_init__`` (the censoring table, plus the fit-status and
    ordering rules):

    - ``status`` in ``{UNREACHABLE, CONTROL_INCOMPATIBLE, FAILS_AT_BASELINE}``: ``value``,
      ``lo`` and ``hi`` are all ``None``; ``censoring`` is ``NONE``; ``interval_method`` is
      ``"exact_bound"``. There is no threshold at all in these cases -- either it cannot be
      reached (the target lies outside ``(0, 1)``, which no binomial curve crosses, or outside
      what the fitted asymptotes allow), or the question of a crossing does not arise because
      the control already fails.
    - ``status`` in ``{SEPARATION, NOT_CONVERGED}``: ``value`` is ``None``; ``censoring`` is one
      of ``{NONE, RIGHT, LEFT}``; ``interval_method`` is ``"exact_bound"``; ``lo`` and ``hi``
      may be set, as the exact-bound fallback. Both statuses are properties of the fit, so
      ``fit.status`` must be the same, with one exception: a bootstrap that gave up is
      ``NOT_CONVERGED`` on an ``OK`` fit, and is accepted exactly when ``bootstrap`` is set.
    - ``censoring == RIGHT``: ``value`` is ``None``, ``lo`` is set, ``hi`` is ``None``,
      ``interval_method == "exact_bound"``.
    - ``censoring == LEFT``: ``value`` is ``None``, ``hi`` is set, ``lo`` is ``None``,
      ``interval_method == "exact_bound"``.
    - ``censoring == OPEN_UPPER``: ``status == OK``, ``value`` and ``lo`` are set, ``hi`` is
      ``None``, ``lo <= value``, ``interval_method`` is ``"profile"`` or a bootstrap method.
      ``OPEN_LOWER`` mirrors it, with ``hi`` set, ``lo`` ``None`` and ``value <= hi``. A
      bootstrap interval is not held to ``lo <= value`` (or ``value <= hi``).
    - ``censoring == NONE`` with ``status == OK``: ``value`` is set and ``lo`` and ``hi`` are
      either both set or both ``None``. When set, ``lo <= value <= hi`` for ``"profile"`` and
      ``"delta"``, and ``lo <= hi`` for a bootstrap method. ``interval_method`` is ``"profile"``,
      ``"delta"``, ``"parametric_bootstrap"``, ``"cell_bootstrap"`` or ``"cluster_bootstrap"``.
    - ``bootstrap`` is set only with a bootstrap ``interval_method``, or with ``"exact_bound"``
      and ``status == NOT_CONVERGED`` (a bootstrap that gave up); it is always set with
      ``"cluster_bootstrap"``.
    - ``dependence == "clustered"`` exactly when ``fit.dependence == "clustered"``. A clustered
      threshold's ``interval_method`` is ``"cluster_bootstrap"``, ``"delta"`` or
      ``"exact_bound"``, its ``status`` is not ``FAILS_AT_BASELINE``, its ``censoring`` is not
      ``RIGHT`` or ``LEFT``, and it has no ``baseline`` or ``grid`` and no bound on a failed fit.
      ``"cluster_bootstrap"`` is only ever a clustered threshold's method.
    - When both ``lo`` and ``hi`` are set: ``lo < hi`` strictly for a ``SEPARATION`` /
      ``NOT_CONVERGED`` bracket, ``lo <= hi`` otherwise.
    - On a log axis, ``value``, ``lo`` and ``hi`` must each be ``> 0`` when present (a linear
      axis keeps ``>= 0``).
    - ``fit.status`` must equal ``OK`` whenever ``value`` is set, ``status`` is ``OK``, or
      ``censoring`` is ``OPEN_UPPER``/``OPEN_LOWER``. ``fit.status`` must equal ``status`` itself
      when ``status`` is ``SEPARATION``, ``NOT_CONVERGED`` or ``CONTROL_INCOMPATIBLE``.
      ``UNREACHABLE`` and ``FAILS_AT_BASELINE`` place no constraint on ``fit.status``: a target
      outside ``(0, 1)`` is unreachable whatever the fit did, and the control's exact test does
      not depend on the rest of the curve having converged.

    Attributes
    ----------
    axis
        The :class:`~robustmargin.Axis` this threshold was solved on. Must equal ``fit.axis``.
    definition
        Which target performance this threshold solves for.
    direction
        ``"decreasing"`` or ``"increasing"``. Carried over from ``fit``.
    value
        The estimated crossing severity, or ``None`` per the rules above.
    lo
        The interval's lower side, or a one-sided bound, or ``None``.
    hi
        The interval's upper side, or a one-sided bound, or ``None``.
    level
        The confidence level, strictly between 0 and 1.
    interval_method
        ``"profile"``, ``"delta"``, ``"parametric_bootstrap"``, ``"cell_bootstrap"``,
        ``"cluster_bootstrap"`` or ``"exact_bound"``.
    censoring
        The :class:`~robustmargin.Censoring` classification.
    status
        The :class:`~robustmargin.Status` of this threshold.
    dependence
        ``"independent"`` or ``"clustered"``, and equal to ``fit.dependence``. Required, with no
        default: a threshold built from clustered data must say so explicitly rather than silently
        assuming independence.
    fit
        The :class:`~robustmargin.Fit` this threshold was solved from. Per-level trial counts
        live on ``fit.cells``, not on a separate field.
    warnings
        Free-text notes surfaced alongside the threshold. Empty by default. Carries a
        ``"NON_MONOTONE_DATA: "``-prefixed entry whenever ``fit.monotonicity.any_flagged``,
        whatever ``status``/``censoring`` turn out to be -- distinct from
        :mod:`robustmargin.censoring`'s own ``"NON_MONOTONE: "`` token, which compares exact
        one-sided bounds against the *fitted* curve rather than testing raw adjacent levels; the two
        may disagree and both are reported when they fire. Carries an ``"EXTRAPOLATED: "``-prefixed
        entry, appended after the interval method's own warnings, whenever a model-based ``value``
        is positive and lies strictly below the lowest or strictly above the highest nonzero tested
        severity. It is report-only: it describes ``value`` alone, whatever the interval method or
        outcome, and changes no number, status or censoring.
    schema_version
        The serialised-result schema version this object belongs to. Defaults to ``"3"``, the
        version ``to_dict`` writes; ``from_dict`` also reads ``"1"`` and ``"2"``.
    provenance
        An opaque mapping the caller may attach to record where the inputs came from.
        robustmargin stores it and never interprets it. Empty by default.
    baseline
        The zero-severity control's exact rate, set exactly when ``status`` is
        ``FAILS_AT_BASELINE``; ``None`` otherwise. For an increasing fit, ``successes`` and
        ``rate`` are the control's events and event rate.
    grid
        The grid break-point value computed as part of the ``SEPARATION``/``NOT_CONVERGED``
        exact-bound fallback, set exactly on that path; ``None`` otherwise.
    bootstrap
        The :class:`~robustmargin.BootstrapSummary` of a bootstrap interval, set exactly when a
        bootstrap ran: ``None`` for ``profile``, ``delta`` and every result decided before any
        resampling (censored, failed or unreachable). The last field.

    Raises
    ------
    ValueError
        If the invariants above do not hold, among them (not an exhaustive list): ``direction``,
        ``interval_method`` or ``dependence`` is not one of its allowed values; ``level`` is not
        strictly between 0 and 1; ``dependence`` disagrees with ``fit.dependence``; ``axis`` or
        ``direction`` differs from the fit's; ``status``, ``censoring``, ``value``, ``lo`` and
        ``hi`` are inconsistent with one another or with ``interval_method``; ``lo`` exceeds
        ``hi`` or a value is not positive on a log axis; ``fit.status`` contradicts a set
        ``value`` or the threshold's own failed status; ``baseline``, ``grid`` or ``bootstrap``
        is set where it may not be, or missing where it is required; or ``schema_version`` is
        ``"1"`` or ``"2"`` on a result only version ``"3"`` can carry.
    """

    axis: Axis
    definition: Definition
    direction: str
    value: float | None
    lo: float | None
    hi: float | None
    level: float
    interval_method: str
    censoring: Censoring
    status: Status
    dependence: str
    fit: Fit
    warnings: tuple[str, ...] = ()
    schema_version: str = "3"
    provenance: Mapping[str, JSONValue] = field(default_factory=dict)
    baseline: BaselineRate | None = None
    grid: GridBreakPoint | None = None
    bootstrap: BootstrapSummary | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "warnings", tuple(self.warnings))

        if self.schema_version in ("1", "2") and (
            self.interval_method in _BOOTSTRAP_METHODS
            or self.bootstrap is not None
            or self.dependence == "clustered"
        ):
            raise ValueError(
                f"Threshold with schema_version {self.schema_version!r} cannot carry a bootstrap "
                "interval_method, a bootstrap summary or dependence='clustered': only "
                "schema_version '3' has them"
            )
        if self.direction not in _VALID_DIRECTIONS:
            raise ValueError(
                f"Threshold.direction must be one of {sorted(_VALID_DIRECTIONS)}, "
                f"got {self.direction!r}"
            )
        if self.definition.kind == "baseline_multiple" and self.direction != "increasing":
            raise ValueError(
                "Threshold: definition.kind='baseline_multiple' belongs to an increasing outcome, "
                f"got direction={self.direction!r}"
            )
        if self.definition.kind == "baseline_multiple" and self.axis.scale != "log":
            raise ValueError(
                "Threshold: definition.kind='baseline_multiple' is defined on a log axis only, "
                f"got axis.scale={self.axis.scale!r}"
            )
        if self.definition.kind == "baseline_fraction" and self.direction != "decreasing":
            raise ValueError(
                "Threshold: definition.kind='baseline_fraction' belongs to a decreasing outcome, "
                f"got direction={self.direction!r}"
            )
        if self.interval_method not in _VALID_INTERVAL_METHODS:
            raise ValueError(
                f"Threshold.interval_method must be one of {sorted(_VALID_INTERVAL_METHODS)}, "
                f"got {self.interval_method!r}"
            )
        if self.dependence not in _VALID_DEPENDENCE:
            raise ValueError(
                f"Threshold.dependence must be one of {sorted(_VALID_DEPENDENCE)}, "
                f"got {self.dependence!r}"
            )
        _check_finite_number(self.level, label="Threshold.level")
        if not (0.0 < self.level < 1.0):
            raise ValueError(f"Threshold.level must satisfy 0 < level < 1, got {self.level!r}")
        if (self.dependence == "clustered") != (self.fit.dependence == "clustered"):
            raise ValueError(
                f"Threshold.dependence ({self.dependence!r}) must be 'clustered' exactly when "
                f"Threshold.fit.dependence is ({self.fit.dependence!r}): a threshold on a "
                "cluster-robust fit must say so, and a cluster-robust threshold needs that fit"
            )
        if self.interval_method == "cluster_bootstrap" and self.dependence != "clustered":
            raise ValueError(
                "Threshold.interval_method 'cluster_bootstrap' needs dependence='clustered'"
            )
        if self.dependence == "clustered":
            self._check_clustered()
        if self.axis != self.fit.axis:
            raise ValueError("Threshold.axis must equal Threshold.fit.axis")
        if self.direction != self.fit.direction:
            raise ValueError("Threshold.direction must equal Threshold.fit.direction")

        if _is_continuous_fit(self.fit):
            kind = "Gaussian" if self.fit.model == "gaussian" else "continuous isotonic"
            if self.status not in _GAUSSIAN_THRESHOLD_STATUSES:
                raise ValueError(
                    f"Threshold.status for a {kind} fit must be one of "
                    f"{sorted(s.value for s in _GAUSSIAN_THRESHOLD_STATUSES)}, got "
                    f"{self.status!r}: a continuous response has no exact claims"
                )
            if self.censoring in (Censoring.RIGHT, Censoring.LEFT):
                raise ValueError(
                    f"Threshold.censoring for a {kind} fit must not be {self.censoring!r}: "
                    "a continuous response has no exact bound"
                )
            if self.baseline is not None or self.grid is not None:
                raise ValueError(f"Threshold.baseline and .grid must be None for a {kind} fit")
            if self.status is Status.NOT_CONVERGED and (self.lo is not None or self.hi is not None):
                raise ValueError(
                    f"Threshold.lo and .hi must be None for a {kind} fit that did not converge"
                )

        _check_value(self.value, label="value", scale=self.axis.scale)
        _check_value(self.lo, label="lo", scale=self.axis.scale)
        _check_value(self.hi, label="hi", scale=self.axis.scale)

        requires_fit_ok = (
            self.value is not None
            or self.status in _REQUIRE_FIT_OK_STATUSES
            or self.censoring in _REQUIRE_FIT_OK_CENSORING
        )
        if requires_fit_ok and self.fit.status is not Status.OK:
            raise ValueError(
                "Threshold.fit.status must be OK when value is set, status is OK, or "
                f"censoring is OPEN_UPPER/OPEN_LOWER; got fit.status={self.fit.status!r}"
            )
        if self.status is Status.UNREACHABLE and self.fit.status not in _UNREACHABLE_FIT_STATUSES:
            raise ValueError(
                "Threshold.fit.status must be OK, SEPARATION or NOT_CONVERGED when status is "
                f"UNREACHABLE; got fit.status={self.fit.status!r}"
            )
        gave_up = (
            self.status is Status.NOT_CONVERGED
            and self.fit.status is Status.OK
            and self.bootstrap is not None
        )
        if (
            self.status in _MIRROR_FIT_STATUS_STATUSES
            and self.fit.status is not self.status
            and not gave_up
        ):
            raise ValueError(
                f"Threshold.fit.status must equal Threshold.status ({self.status!r}) when "
                "status is SEPARATION, NOT_CONVERGED or CONTROL_INCOMPATIBLE; got "
                f"fit.status={self.fit.status!r} (only a bootstrap that gave up, with "
                "Threshold.bootstrap set, is NOT_CONVERGED on an OK fit)"
            )
        if gave_up:
            assert self.bootstrap is not None
            limit = min(_GIVE_UP_FRACTION, (1.0 - self.level) / 2.0)
            if not self.bootstrap.failed > limit * self.bootstrap.n_resamples:
                raise ValueError(
                    "Threshold.status NOT_CONVERGED on an OK fit means a bootstrap gave up, which "
                    "needs bootstrap.failed > min(0.10, (1 - level) / 2) * bootstrap.n_resamples "
                    f"= {limit * self.bootstrap.n_resamples!r}, got "
                    f"{self.bootstrap.failed!r} of {self.bootstrap.n_resamples!r}"
                )
        if self.interval_method in _BOOTSTRAP_METHODS and self.value is not None:
            excludes = (self.lo is not None and self.lo > self.value) or (
                self.hi is not None and self.hi < self.value
            )
            if excludes and not any(
                w.startswith("BOOTSTRAP_EXCLUDES_ESTIMATE:") for w in self.warnings
            ):
                raise ValueError(
                    "Threshold: a bootstrap interval that excludes value must carry a warning "
                    "starting 'BOOTSTRAP_EXCLUDES_ESTIMATE:', got "
                    f"lo={self.lo!r}, value={self.value!r}, hi={self.hi!r}"
                )
        if self.bootstrap is not None and not (
            self.interval_method in _BOOTSTRAP_METHODS
            or (self.interval_method == "exact_bound" and self.status is Status.NOT_CONVERGED)
        ):
            raise ValueError(
                "Threshold.bootstrap may only be set with a bootstrap interval_method, or with "
                "'exact_bound' and status NOT_CONVERGED (a bootstrap that gave up), got "
                f"interval_method={self.interval_method!r}, status={self.status!r}"
            )

        if self.lo is not None and self.hi is not None:
            if self.status in _NONCONVERGENT_STATUSES:
                if not self.lo < self.hi:
                    raise ValueError(
                        "Threshold.lo must be strictly less than .hi for a "
                        f"SEPARATION/NOT_CONVERGED bracket, got lo={self.lo!r}, hi={self.hi!r}"
                    )
            elif not self.lo <= self.hi:
                raise ValueError(
                    f"Threshold.lo must not exceed .hi, got lo={self.lo!r}, hi={self.hi!r}"
                )

        # baseline and grid are each legal only alongside the status they document, whatever the
        # status, terminal ones included; neither is required by that status (a threshold built
        # without them has both `None`).
        if self.baseline is not None and self.status is not Status.FAILS_AT_BASELINE:
            raise ValueError(
                "Threshold.baseline may only be set when status is FAILS_AT_BASELINE, got "
                f"status={self.status!r}"
            )
        if self.grid is not None and self.status not in _NONCONVERGENT_STATUSES:
            raise ValueError(
                "Threshold.grid may only be set when status is SEPARATION or NOT_CONVERGED, got "
                f"status={self.status!r}"
            )

        if self.status in _TERMINAL_STATUSES:
            if self.value is not None or self.lo is not None or self.hi is not None:
                raise ValueError(
                    f"Threshold.value, .lo and .hi must all be None when status={self.status!r}"
                )
            if self.censoring is not Censoring.NONE:
                raise ValueError(
                    f"Threshold.censoring must be NONE when status={self.status!r}, "
                    f"got {self.censoring!r}"
                )
            if self.interval_method != "exact_bound":
                raise ValueError(
                    "Threshold.interval_method must be 'exact_bound' when "
                    f"status={self.status!r}, got {self.interval_method!r}"
                )
            return

        if self.status in _NONCONVERGENT_STATUSES:
            if self.interval_method != "exact_bound":
                raise ValueError(
                    f"Threshold.interval_method must be 'exact_bound' when "
                    f"status={self.status!r}, got {self.interval_method!r}"
                )
            if self.value is not None:
                raise ValueError(f"Threshold.value must be None when status={self.status!r}")
            if self.censoring not in (Censoring.NONE, Censoring.RIGHT, Censoring.LEFT):
                raise ValueError(
                    f"Threshold.censoring must be one of NONE, RIGHT, LEFT when "
                    f"status={self.status!r}, got {self.censoring!r}"
                )

        if self.censoring is Censoring.RIGHT:
            if self.interval_method != "exact_bound":
                raise ValueError(
                    "Threshold.interval_method must be 'exact_bound' when censoring is RIGHT, "
                    f"got {self.interval_method!r}"
                )
            if self.value is not None:
                raise ValueError("Threshold.value must be None when censoring is RIGHT")
            if self.lo is None:
                raise ValueError("Threshold.lo must be set when censoring is RIGHT")
            if self.hi is not None:
                raise ValueError("Threshold.hi must be None when censoring is RIGHT")
        elif self.censoring is Censoring.LEFT:
            if self.interval_method != "exact_bound":
                raise ValueError(
                    "Threshold.interval_method must be 'exact_bound' when censoring is LEFT, "
                    f"got {self.interval_method!r}"
                )
            if self.value is not None:
                raise ValueError("Threshold.value must be None when censoring is LEFT")
            if self.hi is None:
                raise ValueError("Threshold.hi must be set when censoring is LEFT")
            if self.lo is not None:
                raise ValueError("Threshold.lo must be None when censoring is LEFT")
        elif self.censoring is Censoring.OPEN_UPPER:
            if self.status is not Status.OK:
                raise ValueError("Threshold.censoring OPEN_UPPER requires status OK")
            if self.interval_method != "profile" and self.interval_method not in _BOOTSTRAP_METHODS:
                raise ValueError(
                    "Threshold.interval_method must be 'profile' or a bootstrap method when "
                    f"censoring is OPEN_UPPER, got {self.interval_method!r}"
                )
            if self.value is None or self.lo is None:
                raise ValueError("Threshold.value and .lo must be set when censoring is OPEN_UPPER")
            if self.hi is not None:
                raise ValueError("Threshold.hi must be None when censoring is OPEN_UPPER")
            if self.interval_method not in _BOOTSTRAP_METHODS and not self.lo <= self.value:
                raise ValueError(
                    "Threshold requires lo <= value when censoring is OPEN_UPPER, got "
                    f"lo={self.lo!r}, value={self.value!r}"
                )
        elif self.censoring is Censoring.OPEN_LOWER:
            if self.status is not Status.OK:
                raise ValueError("Threshold.censoring OPEN_LOWER requires status OK")
            if self.interval_method != "profile" and self.interval_method not in _BOOTSTRAP_METHODS:
                raise ValueError(
                    "Threshold.interval_method must be 'profile' or a bootstrap method when "
                    f"censoring is OPEN_LOWER, got {self.interval_method!r}"
                )
            if self.value is None or self.hi is None:
                raise ValueError("Threshold.value and .hi must be set when censoring is OPEN_LOWER")
            if self.lo is not None:
                raise ValueError("Threshold.lo must be None when censoring is OPEN_LOWER")
            if self.interval_method not in _BOOTSTRAP_METHODS and not self.value <= self.hi:
                raise ValueError(
                    "Threshold requires value <= hi when censoring is OPEN_LOWER, got "
                    f"value={self.value!r}, hi={self.hi!r}"
                )
        elif self.censoring is Censoring.NONE and self.status is Status.OK:
            # `value` is still required. `lo`/`hi` are not: a converged fit on a design too
            # coarse to constrain the parameter can have a profile that crosses the chi-square
            # target on neither side, and v1 has no `Censoring` member for "open on both sides"
            # (`OPEN_UPPER`/`OPEN_LOWER` each require their closed side to exist). Reporting the
            # estimate with no bounds, and the reason in `warnings`, is the honest encoding;
            # inventing a bound at the search limit would not be. Loosening an invariant is a
            # safe (additive) change, but a card that relies on it needs a reader at least as
            # new as the writer.
            if self.value is None:
                raise ValueError(
                    "Threshold.value must be set when censoring is NONE and status is OK"
                )
            if (self.lo is None) != (self.hi is None):
                raise ValueError(
                    "Threshold.lo and .hi must either both be set or both be None when "
                    f"censoring is NONE and status is OK, got lo={self.lo!r}, hi={self.hi!r}"
                )
            if self.interval_method not in _MODEL_INTERVALS | _BOOTSTRAP_METHODS:
                raise ValueError(
                    "Threshold.interval_method must be 'profile', 'delta' or a bootstrap method "
                    f"when censoring is NONE and status is OK, got {self.interval_method!r}"
                )
            # A percentile bootstrap interval can exclude the estimate it was resampled around,
            # so it is held to `lo <= hi` (checked above) and no more.
            if (
                self.interval_method in _MODEL_INTERVALS
                and self.lo is not None
                and self.hi is not None
                and not (self.lo <= self.value <= self.hi)
            ):
                raise ValueError(
                    f"Threshold requires lo <= value <= hi, got lo={self.lo!r}, "
                    f"value={self.value!r}, hi={self.hi!r}"
                )

    def _check_clustered(self) -> None:
        """The invariants of a threshold on a cluster-robust fit: no exact claim of any kind, and
        only intervals that do not assume independent trials."""
        if self.interval_method not in _CLUSTERED_INTERVAL_METHODS:
            raise ValueError(
                "Threshold.interval_method for a clustered threshold must be one of "
                f"{sorted(_CLUSTERED_INTERVAL_METHODS)}, got {self.interval_method!r}: the other "
                "methods assume independent trials"
            )
        if self.interval_method == "cluster_bootstrap" and self.bootstrap is None:
            raise ValueError("Threshold.bootstrap must be set when interval_method is a bootstrap")
        if self.status not in _CLUSTERED_THRESHOLD_STATUSES:
            raise ValueError(
                "Threshold.status for a clustered threshold must be one of "
                f"{sorted(s.value for s in _CLUSTERED_THRESHOLD_STATUSES)}, got {self.status!r}: "
                "an exact claim assumes independent trials"
            )
        if self.censoring in (Censoring.RIGHT, Censoring.LEFT):
            raise ValueError(
                f"Threshold.censoring for a clustered threshold must not be {self.censoring!r}: "
                "an exact bound assumes independent trials"
            )
        if self.baseline is not None or self.grid is not None:
            raise ValueError("Threshold.baseline and .grid must be None for a clustered threshold")
        if self.status in _NONCONVERGENT_STATUSES and (self.lo is not None or self.hi is not None):
            raise ValueError(
                "Threshold.lo and .hi must be None for a clustered threshold that did not "
                "converge: there is no exact bound to fall back to"
            )


_VALID_INTERVAL_METHOD_REQUESTS = _MODEL_INTERVALS | _BOOTSTRAP_METHODS
# Which of the requests each kind of fit takes. An isotonic fit has no covariance to build a
# profile or delta interval from, and no parametric model to simulate from; a Gaussian fit has no
# per-cell counts to resample.
_METHODS_BY_MODEL: dict[str, frozenset[str]] = {
    "binomial": _MODEL_INTERVALS | _BOOTSTRAP_METHODS,
    "gaussian": _MODEL_INTERVALS | {"parametric_bootstrap"},
    "isotonic": frozenset({"cell_bootstrap"}),
}
_VALID_DEPENDENCE_INPUTS = frozenset({"independent", "clustered"})


def _control_cell_or_none(fit: Fit) -> Cell | None:
    for cell in _count_cells(fit):
        if cell.severity == 0.0:
            return cell
    return None


def _isotonic_baseline_target(definition: Definition, *, fit: Fit) -> float:
    """The target ``P*`` of a baseline or relative definition on an isotonic fit: the definition's
    multiple of the control cell's isotonic value, which is the baseline. ``relative(p)`` is a
    fraction of a fitted dynamic range, which an isotonic fit does not have. A control is needed,
    and a continuous baseline (or any baseline for ``baseline_multiple``) must be positive, as a
    fraction or multiple of a level at or below zero is not a threshold."""
    if definition.kind == "relative":
        raise ValueError(
            "threshold: definition.kind='relative' is a fraction of the fitted dynamic range "
            "(upper minus lower asymptote), and an isotonic fit estimates no asymptotes. Use "
            "absolute(a), baseline_fraction(p) or baseline_multiple(k)"
        )
    assert fit.cell_estimates is not None
    controls = [i for i, cell in enumerate(fit.cells) if cell.severity == 0.0]
    if not controls:
        raise ValueError(
            f"threshold: definition.kind={definition.kind!r} takes the isotonic value at the "
            "zero-severity control as its baseline, and this fit has no control cell. Use "
            "absolute(a)"
        )
    baseline = fit.cell_estimates[controls[0]]
    if (_is_continuous_fit(fit) or definition.kind == "baseline_multiple") and not baseline > 0.0:
        raise ValueError(
            f"threshold: definition.kind={definition.kind!r} needs a positive baseline, and the "
            f"isotonic value at the control is {baseline!r}; a fraction or multiple of a level at "
            "or below zero is not a threshold. Use absolute(a)"
        )
    return definition.value * baseline


def _resolve_target(definition: Definition, *, fit: Fit) -> float:
    """The already-resolved target performance ``P*``, on the scale of the outcome as counted.

    ``absolute(a)`` never needs an asymptote at all: ``P* = a``. The other definitions need the
    asymptotes, which exist only when ``fit.status is Status.OK``. ``baseline_fraction`` belongs
    to a decreasing fit and ``baseline_multiple`` to an increasing one; the other pairing raises.
    Both raise on any failed fit, where there is no fitted baseline and a target built from the
    control's observed rate would be uncovered. A baseline at or below zero has no multiple, so
    ``baseline_multiple`` raises for a ``lower`` fixed at zero. It also raises on a linear axis,
    where the lower asymptote is not the performance at zero severity.

    ``relative(p)`` is the fraction ``p`` of the dynamic range traversed from the zero-severity
    end: ``u - p * (u - l)`` for a decreasing fit and ``l + p * (u - l)`` for an increasing one.
    """
    increasing = fit.direction == "increasing"
    if definition.kind == "baseline_fraction" and increasing:
        raise ValueError(
            "threshold: definition.kind='baseline_fraction' falls to a fraction of the "
            "zero-severity performance, which only a decreasing outcome does; this fit is "
            "increasing. Use baseline_multiple(k) or absolute(a)"
        )
    if definition.kind == "baseline_multiple" and not increasing:
        raise ValueError(
            "threshold: definition.kind='baseline_multiple' rises to a multiple of the "
            "zero-severity performance, which only an increasing outcome does; this fit is "
            "decreasing. Use baseline_fraction(p) or absolute(a)"
        )

    if definition.kind == "baseline_multiple" and fit.axis.scale != "log":
        raise ValueError(
            "threshold: definition.kind='baseline_multiple' is defined on a log axis only. On a "
            "linear axis the lower asymptote is not the performance at zero severity, so a "
            "multiple of it is not 'k times the performance at severity 0'. Use absolute(a)"
        )

    if definition.kind == "absolute":
        return definition.value

    if fit.model == "isotonic":
        return _isotonic_baseline_target(definition, fit=fit)

    if fit.status is Status.OK:
        assert fit.params is not None
        upper = fit.params["upper"].value
        lower = fit.params["lower"].value
        if fit.model == "gaussian":
            if definition.kind == "baseline_fraction" and upper <= 0.0:
                raise ValueError(
                    "threshold: definition.kind='baseline_fraction' needs a positive fitted "
                    f"upper asymptote (the response at zero severity), got {upper!r}; a fraction "
                    "of a level at or below zero is not a threshold. Use absolute(a)"
                )
            if definition.kind == "baseline_multiple" and lower <= 0.0:
                raise ValueError(
                    "threshold: definition.kind='baseline_multiple' needs a positive fitted "
                    f"lower asymptote (the response at zero severity), got {lower!r}; a multiple "
                    "of a level at or below zero is not a threshold. Use absolute(a)"
                )
        elif definition.kind == "baseline_multiple" and fit.params["lower"].fixed and lower <= 0.0:
            raise ValueError(
                "threshold: definition.kind='baseline_multiple' needs a baseline above zero, and "
                f"this fit's lower asymptote (the rate at zero severity) is fixed at {lower!r}; a "
                'multiple of zero is not a threshold. Refit with lower="estimate" or a fixed '
                "lower above zero"
            )
    else:
        if fit.model == "gaussian":
            raise ValueError(
                f"threshold: definition.kind={definition.kind!r} is a multiple of the fitted "
                f"response at zero severity, and fit.status is {fit.status.value} (no fitted "
                "asymptotes). A Gaussian fit has no exact-bound fallback to take a baseline "
                "from. Use absolute(a), or refit so that the fit converges"
            )
        if definition.kind == "relative":
            # `relative(p)` needs BOTH asymptotes, and a failed fit has neither. Nothing in the
            # data speaks to the far asymptote, and substituting `0` for it would silently turn
            # `relative(p)` into `baseline_fraction(1 - p)` and aim at a target that is easier to
            # clear -- an optimistic threshold from an assumption nothing in the data supports.
            # Refuse instead.
            raise ValueError(
                f"threshold: definition.kind='relative' needs both asymptotes to resolve a "
                f"target, and fit.status is {fit.status!r} (no fitted asymptotes). There is no "
                "defensible fallback for the far asymptote -- nothing in the data speaks to "
                "it -- so no target is resolved. Use absolute(a), which needs no asymptote"
            )
        control = _control_cell_or_none(fit)
        anchor = "lower" if increasing else "upper"
        if control is None:
            raise ValueError(
                f"threshold: definition.kind={definition.kind!r} needs the {anchor} asymptote to "
                f"resolve a target, fit.status is {fit.status!r} (no fitted asymptotes), and "
                "there is no zero-severity control cell"
            )
        if fit.status is Status.CONTROL_INCOMPATIBLE:
            asymptote = "lower" if increasing else "upper"
            hint = (
                f'estimate the {asymptote} asymptote ({asymptote}="estimate"): the one fixed at '
                "the control end contradicts the control"
            )
        else:
            refit_hint = ", for example with lower fixed above zero" if increasing else ""
            hint = f"refit so that the fit converges{refit_hint}"
        raise ValueError(
            f"threshold: definition.kind={definition.kind!r} has no target on a failed fit "
            f"(fit.status is {fit.status.value}): the control's observed rate "
            f"{control.successes}/{control.trials} is only an estimate of the rate at zero "
            "severity, and exact claims about a target taken from an estimate carry no coverage "
            f"guarantee. Use absolute(a), or {hint}"
        )

    if definition.kind == "baseline_fraction":
        return definition.value * upper
    if definition.kind == "baseline_multiple":
        return definition.value * lower
    if increasing:
        return lower + definition.value * (upper - lower)  # relative
    return upper - definition.value * (upper - lower)  # relative


@dataclass(frozen=True)
class _SolveInputs:
    """What the censoring rules, the closed-form solve and the interval methods are run on: a
    decreasing fit, the definition and target to solve for on it, and -- only when that fit is the
    complementary view of an increasing one -- the target as the caller stated it."""

    fit: Fit
    definition: Definition
    target: float
    original_target: float | None


def _solve_inputs(definition: Definition, *, fit: Fit) -> _SolveInputs:
    """Resolve the target for ``fit`` and put the problem in the form every downstream rule is
    written for. A decreasing fit passes through untouched. An increasing fit is replaced by its
    complementary decreasing view (:func:`robustmargin.models._mirror_fit`): performance ``1 - P``,
    so ``absolute(a)`` becomes ``absolute(1 - a)``, ``relative(p)`` is unchanged, and
    ``baseline_multiple(k)`` is carried as it is -- its mirrored target ``1 - k * (1 - u')`` is
    computed from the candidate asymptotes by the interval code. Severity is never mirrored.

    """
    target = _resolve_target(definition, fit=fit)
    if fit.direction == "decreasing":
        return _SolveInputs(fit, definition, target, None)
    if _is_continuous_fit(fit):
        # The negated response: performance `-P`, so `absolute(a)` becomes `absolute(-a)`,
        # `relative(p)` is unchanged, and `baseline_multiple(k)` (target `k * l`) becomes the
        # target `k * u'` of the view, with `u' = -l`. Negation is exact.
        negated = (
            Definition.absolute(-definition.value) if definition.kind == "absolute" else definition
        )
        return _SolveInputs(_mirror_fit(fit), negated, -target, target)
    view_definition = (
        Definition.absolute(1.0 - definition.value) if definition.kind == "absolute" else definition
    )
    return _SolveInputs(_mirror_fit(fit), view_definition, 1.0 - target, target)


def _reported_baseline(
    baseline: BaselineRate | None, *, fit: Fit, level: float
) -> BaselineRate | None:
    """``baseline`` as the control's counts of the outcome as supplied. The classification reads
    the complementary view of an increasing fit, where the control's successes are its non-events;
    the rate and its exact interval are recomputed from the original counts, which is the same
    interval reflected about one half."""
    if baseline is None or fit.direction == "decreasing":
        return baseline
    control = _control_cell_or_none(fit)
    assert control is not None  # a baseline is only built from a control cell
    return _baseline_rate(control, level=level)


def _extrapolation_warning(fit: Fit, *, value: float) -> str | None:
    """The report-only ``"EXTRAPOLATED: "`` warning, or ``None`` when it does not apply.

    It applies to a solved ``value`` that is positive and lies strictly outside the range of the
    nonzero tested severities: strictly below the lowest, or strictly above the highest. The
    control is not the bottom of the range, since every value is above severity 0, and a value
    exactly at either end is inside it. It describes ``value`` only, never an interval endpoint,
    and it changes no number: it records that the fitted curve was read where no severity was
    tested.
    """
    nonzero = [cell.severity for cell in fit.cells if cell.severity > 0.0]
    if not nonzero or not value > 0.0:
        return None
    lowest, highest = min(nonzero), max(nonzero)
    if value < lowest:
        side, where, endpoint = "below", "lowest", lowest
    elif value > highest:
        side, where, endpoint = "above", "highest", highest
    else:
        return None
    return (
        f"EXTRAPOLATED: threshold: the reported value {value!r} lies {side} the {where} nonzero "
        f"tested severity {endpoint!r}; it is the fitted curve's crossing read outside the range "
        "the data covers, not a severity the tested levels bracket"
    )


def _gaussian_not_converged(fit: Fit, *, definition: Definition, level: float) -> Threshold:
    """The threshold of a Gaussian fit that did not converge: ``NOT_CONVERGED`` with no value, no
    bound and no grid, carrying the fit's own reason. A Gaussian fit has no exact-bound fallback.

    ``absolute(a)`` and ``relative(p)`` are accepted (neither needs an asymptote to be stated);
    ``baseline_fraction`` and ``baseline_multiple`` are multiples of a fitted asymptote and raise.
    """
    if definition.kind in ("baseline_fraction", "baseline_multiple"):
        _resolve_target(definition, fit=fit)  # raises, naming the direction rule or the failure
    reasons = list(fit.warnings)
    if fit.monotonicity is not None and fit.monotonicity.any_flagged:
        reasons.insert(0, _non_monotone_warning(fit))
    return Threshold(
        axis=fit.axis,
        definition=definition,
        direction=fit.direction,
        value=None,
        lo=None,
        hi=None,
        level=level,
        interval_method="exact_bound",
        censoring=Censoring.NONE,
        status=Status.NOT_CONVERGED,
        dependence=fit.dependence,
        fit=fit,
        warnings=(
            *reasons,
            "threshold: the Gaussian fit did not converge, so no value or bound is reported; "
            "there is no exact-bound fallback for a continuous response",
        ),
        baseline=None,
        grid=None,
    )


def _non_monotone_warning(fit: Fit) -> str:
    assert fit.monotonicity is not None
    flagged_pairs = ", ".join(
        f"({pair.severity_low!r}, {pair.severity_high!r})"
        for pair in fit.monotonicity.pairs
        if pair.flagged
    )
    return (
        "NON_MONOTONE_DATA: threshold: fit.monotonicity flags an adjacent-level reversal "
        f"at severity pair(s) {flagged_pairs}; every threshold rule and every fitted model "
        "here assume the true performance curve is monotone in severity"
    )


def _check_bootstrap_arguments(
    interval_method: str, n_resamples: int | None, seed: int | None
) -> tuple[int, int | None]:
    """Validate ``n_resamples`` and ``seed`` against the requested method and resolve the replicate
    count. Returns ``(n_resamples, seed)``; both are only meaningful for a bootstrap method."""
    if interval_method not in _BOOTSTRAP_METHODS:
        for name, value in (("n_resamples", n_resamples), ("seed", seed)):
            if value is not None:
                raise ValueError(
                    f"threshold: {name} applies only to a bootstrap interval_method "
                    f"({sorted(_BOOTSTRAP_METHODS)}), got interval_method={interval_method!r}"
                )
        return 0, None
    if n_resamples is None:
        resamples = _DEFAULT_RESAMPLES
    elif isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 1:
        raise ValueError(f"threshold: n_resamples must be an int >= 1, got {n_resamples!r}")
    else:
        resamples = n_resamples
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise ValueError(f"threshold: seed must be None or an int >= 0, got {seed!r}")
    return resamples, seed


def _fresh_seed() -> int:
    """A seed drawn from fresh operating-system entropy, as a non-negative ``int`` that
    ``numpy.random.default_rng`` accepts and the result records."""
    entropy = np.random.SeedSequence().entropy
    assert isinstance(entropy, int)
    return entropy


def _unreachable_threshold(
    fit: Fit, *, definition: Definition, level: float, warnings: list[str]
) -> Threshold:
    """A ``Threshold`` with status ``UNREACHABLE``: no value, no bound, no method but the exact
    bound that produced nothing."""
    return Threshold(
        axis=fit.axis,
        definition=definition,
        direction=fit.direction,
        value=None,
        lo=None,
        hi=None,
        level=level,
        interval_method="exact_bound",
        censoring=Censoring.NONE,
        status=Status.UNREACHABLE,
        dependence=fit.dependence,
        fit=fit,
        warnings=tuple(warnings),
        baseline=None,
        grid=None,
    )


def _isotonic_unreachable_warning(view: Fit, *, side: str, shown_target: float) -> str:
    """The warning of an isotonic threshold whose interpolant does not reach the target inside its
    nodes. ``side`` is ``"high"`` (never reaches it) or ``"low"`` (already at it at the first
    node)."""
    nodes = [c.severity for c in view.cells if c.severity > 0.0 or view.axis.scale == "linear"]
    if side == "high":
        return (
            f"threshold: the isotonic curve does not reach the target {shown_target!r} anywhere "
            f"up to the highest tested severity {nodes[-1]!r}, so a crossing would lie above the "
            "highest tested severity. An isotonic fit does not extrapolate, so no value is "
            "reported"
        )
    return (
        f"threshold: the isotonic curve has already reached the target {shown_target!r} at the "
        f"lowest tested severity {nodes[0]!r}, so a crossing would lie below the lowest tested "
        "severity"
        + (
            " (the zero-severity control has no coordinate on a log axis)"
            if view.axis.scale == "log"
            else ""
        )
        + ". An isotonic fit does not extrapolate, so no "
        "value is reported"
    )


def threshold(
    fit: Fit,
    *,
    definition: Definition,
    interval_method: str,
    level: float,
    dependence: str | None = None,
    n_resamples: int | None = None,
    seed: int | None = None,
) -> Threshold:
    """Solve for where ``fit``'s curve crosses ``definition``'s target performance, with a
    confidence interval, or report why no value exists.

    An increasing fit is solved on its complementary decreasing view: the same censoring rules,
    exact tests and interval methods run on performance ``1 - P`` with the target complemented,
    and the result is read back on the outcome as counted (see :class:`Threshold`).

    The result is an empirical analogue of the probabilistic robustness margin of randomized
    robust control (Barmish, Lagoa and Tempo, 1997). That margin averages success over every
    perturbation up to a radius, computed from a known model. This threshold is estimated from
    success counts at held severities of a system observed only through its outcomes.

    ``interval_method`` is a *request*, not a promise: every censored or failed result records
    ``"exact_bound"`` regardless of what was requested, because that is the method that actually
    produced its numbers. The order in which the outcomes below are checked is
    :mod:`robustmargin.censoring`'s module docstring, not this one's.

    Parameters
    ----------
    fit
        The fit to solve a threshold from.
    definition
        Which target performance to solve for.
    interval_method
        Required, with no default. Which a fit accepts depends on its model: a binomial fit takes
        ``"profile"`` (primary), ``"delta"`` (cross-check), ``"parametric_bootstrap"`` and
        ``"cell_bootstrap"``; a Gaussian fit takes ``"profile"``, ``"delta"`` and
        ``"parametric_bootstrap"`` (its cells keep no per-observation counts to resample); an
        isotonic fit takes only ``"cell_bootstrap"``. A clustered binomial fit takes only
        ``"delta"`` (recommended) and ``"cluster_bootstrap"``: ``"cluster_bootstrap"`` draws ``G``
        cluster ids with replacement, rebuilds the counts from ``fit.cluster_cells`` and refits
        with the same model, link and asymptotes, and ``"delta"`` uses the cluster-robust
        covariance with a Student-t quantile on ``G - 1`` degrees of freedom. The other methods
        assume independent trials and raise on a clustered fit, and ``"cluster_bootstrap"``
        raises on any other. Any other pairing raises. ``"parametric_bootstrap"`` draws new data
        from the fitted model at the observed design and refits it; ``"cell_bootstrap"``
        resamples each severity level from its own data (counts:
        ``Binomial(n_i, (k_i + 0.5) / (n_i + 1))``; continuous
        cells, which keep only ``n``, ``mean`` and ``sd``: a mean drawn from
        ``N(mean_i, sd_i^2 (n_i - 1) / n_i^2)``, the variance of a mean under resampling with
        replacement, which needs ``n_i >= 2`` at every level). Both
        are percentile intervals; see :mod:`robustmargin.intervals` for how unreachable and failed
        replicates are treated.
        For ``Definition.absolute(a)`` on a fit with estimated asymptotes, the delta standard
        error is the full delta method over every free parameter, the asymptotes included,
        because the target ``a`` is fixed on the outcome's own scale and the fitted asymptotes
        move the point it corresponds to. R ``drc``'s ``ED(type="absolute")`` instead converts
        ``a`` to a relative level at the fitted asymptotes and holds that level fixed, which
        leaves their uncertainty out; its standard error can differ noticeably (about 20% on
        the ryegrass data). The point estimates agree with ``drc``. This applies to Gaussian
        and binomial fits alike, whenever an asymptote is estimated; a fixed asymptote adds no
        term.
    level
        The confidence level, strictly between 0 and 1.
    dependence
        ``None`` (the default) resolves to ``"independent"`` unless ``fit.cluster_ids`` is set,
        in which case omitting it raises (a method assuming independence must refuse clustered
        input unless the caller explicitly opts in). ``"independent"`` may be passed explicitly
        for a fit that is not clustered, including a fit of clustered data made with
        ``dependence="independent"``. ``"clustered"`` is required for a fit made with
        ``dependence="clustered"`` and refused for any other. ``"paired"`` belongs to
        :func:`robustmargin.ratio_interval` and raises here. The resulting
        ``Threshold.dependence`` is the value passed, resolved as above.
    n_resamples
        The number of bootstrap replicates: ``None`` (the default) means 999 for a bootstrap
        method, otherwise an ``int`` (not a ``bool``) of at least 1. Must be ``None`` for
        ``"profile"`` and ``"delta"``. A refit of a fit with an estimated asymptote costs
        orders of magnitude more than one with fixed asymptotes, so such a bootstrap is slow.
    seed
        ``None`` or an ``int`` of at least 0 (not a ``bool``), seeding ``numpy.random.default_rng``.
        With ``None`` a seed is drawn from fresh entropy and recorded in
        ``Threshold.bootstrap.seed``, so every bootstrap result can be reproduced: the same fit,
        arguments and seed give a bit-identical ``Threshold``. Must be ``None`` for
        ``"profile"`` and ``"delta"``.

    Returns
    -------
    Threshold

    Raises
    ------
    ValueError
        If ``interval_method`` or ``level`` is invalid, or ``interval_method`` is not one the fit
        accepts (see above); if ``n_resamples`` or ``seed`` is not valid, or is given with
        ``"profile"`` or ``"delta"``; if ``dependence`` is omitted while
        ``fit.cluster_ids`` is set, or is any value other than ``None``, ``"independent"`` or
        ``"clustered"``; if ``dependence="clustered"`` is given for a fit that was not made with
        it, or a fit that was is given anything else; if
        ``definition.kind`` is ``"baseline_fraction"`` and the fit is increasing, or
        ``"baseline_multiple"`` and the fit is decreasing; if ``definition.kind`` is
        ``"baseline_multiple"`` and the fit is ``OK`` with ``lower`` fixed at or below zero (a
        multiple of zero is not a threshold), or the axis is linear; if ``definition.kind`` is
        ``"baseline_fraction"``, ``"baseline_multiple"`` or ``"relative"`` and ``fit.status`` is
        not ``OK`` (``baseline_fraction`` and ``baseline_multiple`` have no target built from the
        control's observed rate; with no zero-severity control cell the error says so); if the
        fit is isotonic and ``definition.kind`` is ``"relative"``, or is a baseline definition
        and the fit has no control cell or a baseline that is not positive where that is needed;
        if an isotonic fit of continuous responses is bootstrapped and a severity level has a
        single observation.
    """
    if interval_method not in _VALID_INTERVAL_METHOD_REQUESTS:
        raise ValueError(
            "threshold: interval_method must be one of "
            f"{sorted(_VALID_INTERVAL_METHOD_REQUESTS)}, got {interval_method!r}"
        )
    if interval_method not in _METHODS_BY_MODEL[fit.model]:
        raise ValueError(
            f"threshold: a {fit.model} fit does not take interval_method={interval_method!r}; it "
            f"takes {sorted(_METHODS_BY_MODEL[fit.model])}"
        )
    resamples, requested_seed = _check_bootstrap_arguments(interval_method, n_resamples, seed)
    _check_finite_number(level, label="threshold level")
    if not (0.0 < level < 1.0):
        raise ValueError(f"threshold: level must satisfy 0 < level < 1, got {level!r}")

    if dependence == "paired":
        raise ValueError(
            "threshold: dependence='paired' describes a ratio of two outcomes and belongs to "
            "ratio_interval; a threshold takes 'independent' or 'clustered'"
        )
    if dependence is not None and dependence not in _VALID_DEPENDENCE_INPUTS:
        raise ValueError(
            f"threshold: dependence must be None, 'independent' or 'clustered', got {dependence!r}"
        )
    clustered = fit.dependence == "clustered"
    if clustered and dependence != "clustered":
        raise ValueError(
            "threshold: fit was made with dependence='clustered' and carries a cluster-robust "
            "covariance; pass dependence='clustered' (a threshold that assumed independence "
            "would misstate the fit)"
        )
    if dependence == "clustered" and not clustered:
        raise ValueError(
            "threshold: dependence='clustered' needs a fit made with "
            "fit_dose_response(dependence='clustered')"
        )
    if not clustered and fit.cluster_ids is not None and dependence is None:
        raise ValueError(
            "threshold: fit carries cluster ids (fit.cluster_ids is set); a method that assumes "
            "independence must not run on clustered data unless the caller passes "
            "dependence='independent' explicitly"
        )
    if clustered and interval_method not in _CLUSTERED_INTERVAL_METHODS:
        raise ValueError(
            f"threshold: interval_method={interval_method!r} assumes independent trials and is "
            "not available for a clustered fit; use 'cluster_bootstrap' or 'delta'"
        )
    if interval_method == "cluster_bootstrap" and not clustered:
        raise ValueError(
            "threshold: interval_method='cluster_bootstrap' needs a fit made with "
            "fit_dose_response(dependence='clustered')"
        )

    collected_warnings: list[str] = []
    if clustered:
        assert fit.cluster_ids is not None
        if interval_method == "cluster_bootstrap":
            if len(fit.cluster_ids) < _FEW_CLUSTERS_BOOTSTRAP:
                collected_warnings.append(
                    _few_clusters_warning(len(fit.cluster_ids), bootstrap=True)
                )
        elif len(fit.cluster_ids) < _FEW_CLUSTERS_SANDWICH:
            collected_warnings.append(_few_clusters_warning(len(fit.cluster_ids)))
    if fit.model == "gaussian" and fit.status is not Status.OK:
        return _gaussian_not_converged(fit, definition=definition, level=level)
    inputs = _solve_inputs(definition, fit=fit)

    # Applies whatever the resulting censoring or status, because every threshold rule and every
    # fitted model assume the true performance curve is monotone in severity. Never changes
    # value/lo/hi/status/censoring -- only adds a warning.
    if fit.monotonicity is not None and fit.monotonicity.any_flagged:
        collected_warnings.append(_non_monotone_warning(fit))

    view = inputs.fit
    classification = classify(
        view, target=inputs.target, level=level, original_target=inputs.original_target
    )
    collected_warnings.extend(classification.warnings)

    if classification.solve:
        if fit.model == "isotonic":
            theta_hat = _isotonic_crossing(
                np.array([c.severity for c in view.cells]),
                np.asarray(view.cell_estimates, dtype=np.float64),
                target=inputs.target,
                scale=view.axis.scale,
            )
            if not math.isfinite(theta_hat):
                shown = inputs.target
                if inputs.original_target is not None:
                    shown = inputs.original_target
                collected_warnings.append(
                    _isotonic_unreachable_warning(
                        view, side="high" if theta_hat > 0.0 else "low", shown_target=shown
                    )
                )
                return _unreachable_threshold(
                    fit, definition=definition, level=level, warnings=collected_warnings
                )
            value = math.exp(theta_hat) if view.axis.scale == "log" else theta_hat
        else:
            theta_hat, value = solve_value(view, target=inputs.target)
        if value == math.inf and view.axis.scale == "log":
            # Only a log axis can overflow: `solve_value` maps `math.exp` overflow to infinity.
            collected_warnings.append(
                f"threshold: the solved crossing on the transformed axis, {theta_hat!r}, is not "
                "representable as a finite severity -- it lies beyond the largest representable "
                "severity on this log axis, far above the highest tested severity, so no value "
                "is reported. Reported as UNREACHABLE"
            )
            return _unreachable_threshold(
                fit, definition=definition, level=level, warnings=collected_warnings
            )
        if value == 0.0 and view.axis.scale == "log":
            collected_warnings.append(
                f"threshold: the solved crossing on the transformed axis, {theta_hat!r}, lies "
                "below the smallest representable positive severity on this log axis, far below "
                "the lowest tested severity, so no value is reported. Reported as UNREACHABLE"
            )
            return _unreachable_threshold(
                fit, definition=definition, level=level, warnings=collected_warnings
            )
        if value <= 0.0:
            # A linear axis can solve to a crossing at or below zero severity. Severity is
            # non-negative (`Threshold` enforces it), so such a crossing is not reachable on the
            # axis as tested. It is reported as UNREACHABLE with a warning that names the solved
            # value, so it is distinguishable from the asymptote-driven UNREACHABLE. Allowing
            # negative thresholds later is a loosening, and therefore safe.
            already = "above" if fit.direction == "increasing" else "below"
            collected_warnings.append(
                f"threshold: the fitted curve is already {already} the target at severity 0 -- it "
                f"crosses at {value!r}, at or below the axis origin, so on this axis the "
                "criterion fails before any severity is applied. Reported as UNREACHABLE "
                "because this release's severity axis is non-negative and there is no "
                "model-based equivalent of FAILS_AT_BASELINE for this case"
            )
            return _unreachable_threshold(
                fit, definition=definition, level=level, warnings=collected_warnings
            )
        summary: BootstrapSummary | None = None
        if interval_method == "profile":
            interval_result = profile_interval(
                view,
                definition=inputs.definition,
                target=inputs.target,
                level=level,
                theta_hat=theta_hat,
            )
            result_lo, result_hi = interval_result.lo, interval_result.hi
            result_censoring = interval_result.censoring
            collected_warnings.extend(interval_result.warnings)
        elif interval_method == "delta":
            interval_result = delta_interval(
                view,
                definition=inputs.definition,
                target=inputs.target,
                level=level,
                theta_hat=theta_hat,
                value=value,
            )
            result_lo, result_hi = interval_result.lo, interval_result.hi
            result_censoring = interval_result.censoring
            collected_warnings.extend(interval_result.warnings)
        else:
            drawn_seed = requested_seed if requested_seed is not None else _fresh_seed()
            standard_error = (
                math.sqrt(
                    max(
                        _theta_variance(view, definition=inputs.definition, target=inputs.target),
                        0.0,
                    )
                )
                if interval_method == "cluster_bootstrap"
                else None
            )
            outcome = _bootstrap_interval(
                view,
                definition=inputs.definition,
                method=interval_method,
                level=level,
                n_resamples=resamples,
                seed=drawn_seed,
                theta_hat=theta_hat,
                standard_error=standard_error,
            )
            summary = outcome.summary
            collected_warnings.extend(outcome.warnings)
            if outcome.gave_up:
                return _bootstrap_gave_up(
                    fit,
                    view=view,
                    inputs=inputs,
                    definition=definition,
                    level=level,
                    summary=summary,
                    warnings=collected_warnings,
                )
            result_lo, result_hi, result_censoring = outcome.lo, outcome.hi, outcome.censoring
        # Report-only and last: it describes `value` alone, whatever the interval method or its
        # outcome, and changes no number, status, censoring or method. An isotonic fit
        # interpolates between tested severities (the control included on a linear axis) and
        # never reads its fit outside them, so there is nothing to flag.
        extrapolation = (
            None if fit.model == "isotonic" else _extrapolation_warning(fit, value=value)
        )
        if extrapolation is not None:
            collected_warnings.append(extrapolation)
        return Threshold(
            axis=fit.axis,
            definition=definition,
            direction=fit.direction,
            value=value,
            lo=result_lo,
            hi=result_hi,
            level=level,
            interval_method=interval_method,
            censoring=result_censoring,
            status=Status.OK,
            dependence=fit.dependence,
            fit=fit,
            warnings=tuple(collected_warnings),
            baseline=None,
            grid=None,
            bootstrap=summary,
        )

    return Threshold(
        axis=fit.axis,
        definition=definition,
        direction=fit.direction,
        value=None,
        lo=classification.lo,
        hi=classification.hi,
        level=level,
        interval_method="exact_bound",
        censoring=classification.censoring,
        status=classification.status,
        dependence=fit.dependence,
        fit=fit,
        warnings=tuple(collected_warnings),
        baseline=_reported_baseline(classification.baseline, fit=fit, level=level),
        grid=classification.grid,
    )


def _bootstrap_gave_up(
    fit: Fit,
    *,
    view: Fit,
    inputs: _SolveInputs,
    definition: Definition,
    level: float,
    summary: BootstrapSummary,
    warnings: list[str],
) -> Threshold:
    """The result of a bootstrap that gave up because too many refits failed: ``NOT_CONVERGED``
    with ``interval_method="exact_bound"`` and no point estimate. For counts the exact-bound
    fallback of :mod:`robustmargin.censoring` supplies a bracket or one-sided bound and the grid
    break-point; a continuous response has no exact claim to fall back to, and neither does a
    clustered fit (its exact tests assume independent trials), so those carry no number. The
    summary stays, so the failure count survives serialisation."""
    lo: float | None = None
    hi: float | None = None
    grid: GridBreakPoint | None = None
    if not (_is_continuous_fit(fit) or fit.dependence == "clustered"):
        fallback = _bootstrap_give_up(
            view, target=inputs.target, level=level, original_target=inputs.original_target
        )
        lo, hi, grid = fallback.lo, fallback.hi, fallback.grid
        warnings.extend(fallback.warnings)
    return Threshold(
        axis=fit.axis,
        definition=definition,
        direction=fit.direction,
        value=None,
        lo=lo,
        hi=hi,
        level=level,
        interval_method="exact_bound",
        censoring=Censoring.NONE,
        status=Status.NOT_CONVERGED,
        dependence=fit.dependence,
        fit=fit,
        warnings=tuple(warnings),
        baseline=None,
        grid=grid,
        bootstrap=summary,
    )


def _bootstrap_replicates(
    fit: Fit, *, definition: Definition, method: str, n_resamples: int, seed: int
) -> list[tuple[Observations | ContinuousObservations, float]]:
    """Every replicate a bootstrap of ``fit`` draws, for checking the refit against another.

    Returns one ``(data, theta)`` pair per replicate. ``data`` is the simulated
    :class:`~robustmargin.Observations` or :class:`~robustmargin.ContinuousObservations` in the
    fit's own direction, ready for :func:`robustmargin.fit_dose_response`; ``theta`` is the
    replicate's threshold on the transformed axis (``log x`` on a log axis), ``-inf`` or ``+inf``
    when its target is unreachable on that side, and ``nan`` when its refit did not reach ``OK``.
    The draws are those :func:`threshold` makes under the same ``seed``. Private: the interface
    is not part of the package's API.
    """
    inputs = _solve_inputs(definition, fit=fit)
    pairs = _replicate_pairs(
        inputs.fit,
        definition=inputs.definition,
        method=method,
        n_resamples=n_resamples,
        seed=seed,
    )
    if fit.direction == "decreasing":
        return pairs
    return [
        (
            _mirror_observations(data)
            if isinstance(data, ContinuousObservations)
            else _mirror_observations(data),
            theta,
        )
        for data, theta in pairs
    ]
