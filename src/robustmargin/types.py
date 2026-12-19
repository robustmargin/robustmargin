"""robustmargin's shared vocabulary for severity and outcome data.

``Censoring`` is the model-based and grid-rule censoring classification (documented on the
class itself). Everything else here is new to robustmargin: ``Axis`` describes the
severity axis a series of observations was measured on; ``Observations`` holds the raw
aggregated-or-per-observation counts a binomial fit is built from, and ``ContinuousObservations``
the real-valued responses a Gaussian fit is built from; ``Definition`` names which
target-performance definition a threshold solves for; ``Cell`` is one pooled row of counts at
a single severity and ``ContinuousCell`` its real-valued counterpart; ``ClusterCell`` is one
row of counts at a single severity within a single cluster, and ``ClusterAdjacentPair`` is one
adjacent-level comparison of a cluster sign test; ``Residual`` is a Gaussian
fit's residual variance; ``BootstrapSummary`` counts what a bootstrap interval did with its
replicates; ``Status`` and ``IntervalShape`` are the enums results report through.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

__all__ = [
    "Axis",
    "BootstrapSummary",
    "Cell",
    "Censoring",
    "ClusterAdjacentPair",
    "ClusterCell",
    "ContinuousCell",
    "ContinuousObservations",
    "Definition",
    "IntervalShape",
    "JSONValue",
    "Observations",
    "Residual",
    "Status",
]

# A JSON value as this package writes and reads it: the recursive union `report.py` validates
# provenance mappings against and the schema-loading code returns. Not itself validated here --
# `report.to_dict` is what actually walks a provenance mapping and rejects anything outside
# this union (str keys only, no tuple, no set, no NaN).
JSONValue = None | bool | int | float | str | list["JSONValue"] | dict[str, "JSONValue"]


class Censoring(StrEnum):
    """How a result's tested range relates to a criterion.

    Every member is a ``str`` subclass whose value equals its member name (``Censoring.RIGHT
    == "RIGHT"``). That value is the literal string a serialised result writes for this field,
    not an incidental implementation detail.

    **Model-based thresholds** use the full classification. It assumes performance is
    monotone in severity, and a result that uses it says so. ``RIGHT`` and ``LEFT`` are decided
    by exact one-sided tests at the edge of the tested range, not by point estimates.

    **The grid rule** (:func:`robustmargin.grid_break_point`) uses only ``NONE`` and ``RIGHT``, and
    only as point-estimate labels, with no exact test and no monotonicity assumption. Their
    meaning for a grid result is documented on :class:`robustmargin.GridBreakPoint` and is weaker
    than the definitions below.

    Attributes
    ----------
    NONE
        Model-based threshold: none of the conditions below applies, so a value is reported
        with both interval sides closed. Grid result: at least one tested level failed. This
        does not imply the criterion was bracketed.
    RIGHT
        Model-based threshold: the exact one-sided bound at the highest tested level shows the
        criterion still holds there. No value is reported. The top of the tested range is
        reported as a one-sided lower bound ("held up to the highest level tested") and is
        never phrased as "does not fail" or "unbreakable". Grid result: no tested level's
        performance fell below the criterion.
    LEFT
        Model-based threshold: the exact one-sided bound at the lowest nonzero tested level
        shows it already fails, while the control passes. No value is reported. The lowest
        nonzero level is reported as a one-sided upper bound. Never produced by the grid rule.
    OPEN_UPPER
        Model-based threshold: the value lies inside the tested range, but the upper side of
        its profile interval does not close within the search limit. The value and the closed
        lower side are still reported. Never produced by the grid rule.
    OPEN_LOWER
        The mirror of ``OPEN_UPPER``: the lower side of the profile interval does not close
        within the search limit. The value and the closed upper side are still reported. Never
        produced by the grid rule.
    """

    NONE = "NONE"
    RIGHT = "RIGHT"
    LEFT = "LEFT"
    OPEN_UPPER = "OPEN_UPPER"
    OPEN_LOWER = "OPEN_LOWER"


class Status(StrEnum):
    """How a fit or a threshold derived from it stands, following ``Censoring``: each member's
    value equals its name.

    Attributes
    ----------
    OK
        The fit converged and the threshold, if any, was solved for.
    SEPARATION
        The data are completely or quasi-completely separated: some or all outcomes are
        perfectly predicted by severity, so the likelihood has no finite maximum on at least
        one parameter. No model-based interval is produced; a threshold built from this fit
        falls back to the exact censoring bound.
    NOT_CONVERGED
        The optimizer did not converge, or converged to a point where the Hessian is not
        positive-definite. Same fallback as ``SEPARATION``. A Gaussian (continuous-outcome) fit
        that cannot be identified is also ``NOT_CONVERGED``, with the reason in ``warnings``; it
        has no exact-bound fallback, so a threshold on it carries no number at all.
    UNREACHABLE
        No severity solves for the target performance implied by a threshold's
        ``Definition``. Either the target lies at or below 0 or at or above 1, which no
        binomial performance curve crosses, whatever the fit's status; or, on a converged fit,
        it lies outside the fitted curve's range (at or beyond one of the asymptotes); or, on a
        linear axis, the fitted curve crosses it only at or below zero severity; or, on a log
        axis, the solved crossing lies beyond the largest, or below the smallest positive,
        representable severity.
    FAILS_AT_BASELINE
        The zero-severity control, and the lowest nonzero severity when there is one, both
        confidently fail the criterion by exact one-sided tests, and no nonzero severity
        confidently passes it: the threshold does not exist because the system was never
        passing to begin with.
    CONTROL_INCOMPATIBLE
        The asymptote that the zero-severity control would have to equal is fixed at its
        extreme but the control disagrees, which drives the likelihood to zero. For a decreasing
        outcome that is the upper asymptote fixed at 1 with failures at the control: refit with
        ``upper="estimate"``. For an increasing outcome it is the lower asymptote fixed at 0 with
        events at the control: refit with ``lower="estimate"``.
    """

    OK = "OK"
    SEPARATION = "SEPARATION"
    NOT_CONVERGED = "NOT_CONVERGED"
    UNREACHABLE = "UNREACHABLE"
    FAILS_AT_BASELINE = "FAILS_AT_BASELINE"
    CONTROL_INCOMPATIBLE = "CONTROL_INCOMPATIBLE"


class IntervalShape(StrEnum):
    """The geometry of a ratio's confidence interval on the real line, following ``Censoring``:
    each member's value equals its name.

    A Fieller interval for the ratio of two normal-ish quantities is not always a bounded
    interval; which shape it takes depends on how much relative uncertainty the denominator
    threshold carries.

    Attributes
    ----------
    BOUNDED
        The usual case: ``[lo, hi]``, a single closed interval. Also covers a Fieller set bounded
        above but not below on its own: intersected with the positive parameter space that is
        ``[0, hi]``, and ``0`` is a true lower bound for a severity ratio, so ``BOUNDED`` --
        never ``HALF_OPEN`` -- is reported (the upper-only geometry stays ``BOUNDED``).
        ``HALF_OPEN`` is therefore always lower-bounded, never upper-bounded, and that asymmetry
        is deliberate.
    UNBOUNDED
        The confidence set, intersected with the positive parameter space, is the whole of
        ``(0, inf)``; ``lo`` and ``hi`` are both ``None``.
    EXCLUSIVE
        Two disjoint rays, ``(-inf, lo] union [hi, inf)``, with both ``lo`` and ``hi`` on the
        same side of zero (both negative is the ``UNBOUNDED`` case; a positive ``lo`` never
        arises under ``dependence="independent"``). Reachable only with ``dependence="paired"``:
        under ``dependence="independent"`` the covariance term is 0, which forces opposite-signed
        roots whenever this branch's other conditions hold, so the real result is always
        ``HALF_OPEN`` instead. A paired ratio's covariance term is not zero.
    HALF_OPEN
        One ray, ``[lo, inf)``: ``lo`` is set, ``hi`` is ``None``. This is what a two-ray
        Fieller set with ``K > 0`` is once intersected with the positive parameter space. It arises
        whenever the denominator threshold is poorly determined (``z^2*Vb > theta_b^2``) while
        the numerator is not -- an open region of the parameter space, not a measure-zero
        boundary.
    """

    BOUNDED = "BOUNDED"
    UNBOUNDED = "UNBOUNDED"
    EXCLUSIVE = "EXCLUSIVE"
    HALF_OPEN = "HALF_OPEN"


_VALID_SCALES = frozenset({"log", "linear"})
_VALID_DIRECTIONS = frozenset({"decreasing", "increasing"})
_VALID_DEFINITION_KINDS = frozenset(
    {"absolute", "baseline_fraction", "baseline_multiple", "relative"}
)


def _check_finite_number(value: float, *, label: str) -> None:
    """Reject a bool masquerading as a number, and reject a non-finite value (``nan``,
    ``inf`` or ``-inf``).

    Every numeric field across the package that must be a genuine finite number --
    ``Definition.value``, ``Cell.severity``, ``Observations.severity``, ``Fit.log_likelihood``,
    ``Threshold``'s ``value``/``lo``/``hi``/``level``, ``Ratio``'s ``estimate``/``lo``/``hi``/
    ``level``, and every ``Covariance.matrix`` entry -- routes its bool/finite check through
    this one function, so the rule cannot silently drift between them.
    """
    if isinstance(value, bool):
        raise ValueError(f"{label} must not be a bool, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite, got {value!r}")


def _as_whole_int(value: float, *, label: str) -> int:
    """Coerce a whole-number ``int`` or ``float`` (for example ``200`` or ``200.0``) to a
    genuine ``int``. A bool, a non-finite value, or a non-whole float (``2.5``) raises
    ``ValueError``.
    """
    _check_finite_number(value, label=label)
    as_int = int(value)
    if as_int != value:
        raise ValueError(f"{label} must be a whole number, got {value!r}")
    return as_int


@dataclass(frozen=True, kw_only=True)
class Axis:
    """The severity axis a series of observations was measured on.

    Attributes
    ----------
    name
        A short, non-empty, domain-neutral name for the axis (for example ``"noise"``).
    unit
        The unit severity is expressed in (for example ``"m"``). Non-empty. A ratio between two
        thresholds is allowed only when both axes match on ``name`` and ``unit``.
    scale
        Either ``"log"`` or ``"linear"``: which scale the dose-response model is fit on.
    citation
        An optional free-text citation for where the axis or its unit convention comes from (for
        example a datasheet reference). ``None`` by default; if given, must be non-empty.
    """

    name: str
    unit: str
    scale: str
    citation: str | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Axis.name must be non-empty (after stripping whitespace)")
        if not self.unit.strip():
            raise ValueError("Axis.unit must be non-empty (after stripping whitespace)")
        if self.scale not in _VALID_SCALES:
            raise ValueError(
                f"Axis.scale must be one of {sorted(_VALID_SCALES)}, got {self.scale!r}"
            )
        if self.citation is not None and not self.citation.strip():
            raise ValueError("Axis.citation, if given, must be non-empty")


@dataclass(frozen=True, kw_only=True)
class Definition:
    """Which target performance a threshold solves for.

    The definitions coincide only when the fitted curve's asymptotes are exactly 1 and 0:

    - ``absolute(a)``: performance crosses a fixed level ``a``, downward for a decreasing outcome
      and upward for an increasing one.
      Whether ``a`` is reachable given the fitted asymptotes is decided at threshold-solving
      time (:data:`Status.UNREACHABLE`), not at construction time, so any finite ``a`` --
      including one that looks out of range, such as 1.5 -- constructs successfully. An ``a``
      at or below 0 or at or above 1 is :data:`Status.UNREACHABLE` on every fit.
    - ``baseline_fraction(p)``: performance falls to ``p`` times the performance at zero
      severity. Requires ``0 < p < 1``. For a decreasing outcome only. On a linear axis,
      "performance at zero severity" is the fitted upper asymptote; it is not the fitted curve at
      severity 0. On any fit whose status is not ``OK`` there is no fitted
      asymptote and ``threshold`` raises, because a target built from the control's observed rate
      carries no coverage guarantee; use ``absolute(a)`` for a covered claim.
    - ``baseline_multiple(k)``: performance rises to ``k`` times the performance at zero
      severity. Requires ``k > 1``. For an increasing outcome on a log axis only, where the
      performance at zero severity is the lower asymptote; ``threshold`` raises on a linear axis.
      A baseline of zero has no multiple, so this needs a lower asymptote that is estimated or
      fixed above zero, and a converged fit: ``threshold`` raises on a failed fit.
    - ``relative(p)``: a fraction ``p`` of the fitted dynamic range (upper minus lower
      asymptote) is traversed from the zero-severity end (R ``drc``'s ``type = "relative"``).
      Requires ``0 < p < 1``. It means the same for both directions.

    Attributes
    ----------
    kind
        One of ``"absolute"``, ``"baseline_fraction"``, ``"baseline_multiple"``, ``"relative"``.
    value
        The threshold parameter: ``a`` for ``absolute``, ``k`` for ``baseline_multiple`` and ``p``
        for the other two. Must be finite.

    Raises
    ------
    ValueError
        If ``kind`` is unknown, ``value`` is not a finite number, a ``baseline_fraction`` or
        ``relative`` ``value`` is not strictly between 0 and 1, or a ``baseline_multiple``
        ``value`` is not greater than 1.
    """

    kind: str
    value: float

    def __post_init__(self) -> None:
        if self.kind not in _VALID_DEFINITION_KINDS:
            raise ValueError(
                f"Definition.kind must be one of {sorted(_VALID_DEFINITION_KINDS)}, "
                f"got {self.kind!r}"
            )
        _check_finite_number(self.value, label="Definition.value")
        if self.kind in ("baseline_fraction", "relative") and not (0.0 < self.value < 1.0):
            raise ValueError(
                f"Definition.value for kind={self.kind!r} must satisfy 0 < value < 1, "
                f"got {self.value!r}"
            )
        if self.kind == "baseline_multiple" and not self.value > 1.0:
            raise ValueError(
                f"Definition.value for kind='baseline_multiple' must be greater than 1, "
                f"got {self.value!r}"
            )

    @classmethod
    def absolute(cls, a: float, /) -> Definition:
        """Build an ``absolute(a)`` definition: performance crosses the fixed level ``a``."""
        return cls(kind="absolute", value=a)

    @classmethod
    def baseline_fraction(cls, p: float, /) -> Definition:
        """Build a ``baseline_fraction(p)`` definition: performance falls to ``p`` times the
        zero-severity performance. Requires ``0 < p < 1``.

        On any fit whose status is not ``OK`` there is no fitted upper asymptote
        and ``threshold`` raises: a target built from the control's observed rate carries no
        coverage guarantee for ``p`` times the true zero-severity rate. For a covered claim on a
        failed fit, use ``absolute(a)``.
        """
        return cls(kind="baseline_fraction", value=p)

    @classmethod
    def baseline_multiple(cls, k: float, /) -> Definition:
        """Build a ``baseline_multiple(k)`` definition: performance rises to ``k`` times the
        zero-severity performance. Requires ``k > 1``."""
        return cls(kind="baseline_multiple", value=k)

    @classmethod
    def relative(cls, p: float, /) -> Definition:
        """Build a ``relative(p)`` definition: a fraction ``p`` of the fitted dynamic range is
        lost. Requires ``0 < p < 1``."""
        return cls(kind="relative", value=p)


def _check_counts(
    *, severity: float, successes: float, trials: float, label: str
) -> tuple[int, int]:
    """Validate one ``(severity, successes, trials)`` row and return ``successes``/``trials``
    coerced to ``int``.

    ``successes`` and ``trials`` each accept a whole-number ``float`` (for example ``200.0``)
    as well as a genuine ``int``: a JSON-Schema "integer" cannot tell ``200.0`` from ``200``, so
    both direct construction and ``from_dict`` must accept it. A bool or a
    non-whole float (``2.5``) still raises. The coerced ``int`` values are what gets stored on
    the dataclass, never the original float, so ``type(cell.successes) is int`` always holds.
    """
    _check_finite_number(severity, label=f"{label}.severity")
    successes_int = _as_whole_int(successes, label=f"{label}.successes")
    trials_int = _as_whole_int(trials, label=f"{label}.trials")
    if severity < 0.0:
        raise ValueError(f"{label}.severity must be non-negative, got {severity!r}")
    if trials_int < 1:
        raise ValueError(f"{label}.trials must be >= 1, got {trials_int!r}")
    if successes_int < 0:
        raise ValueError(f"{label}.successes must be non-negative, got {successes_int!r}")
    if successes_int > trials_int:
        raise ValueError(
            f"{label}.successes ({successes_int!r}) must not exceed {label}.trials ({trials_int!r})"
        )
    return successes_int, trials_int


@dataclass(frozen=True, kw_only=True)
class Cell:
    """One pooled row of counts at a single severity: the unit :meth:`Observations.cells`
    returns and :class:`robustmargin.Fit` stores its per-level table as.

    Attributes
    ----------
    severity
        The (non-negative, finite) severity level this cell was pooled at. Must not be a
        ``bool``.
    successes
        The number of successes observed at this level. Accepts a whole-number ``float`` (for
        example ``200.0``) as well as an ``int``; either way, the stored value is a genuine
        ``int`` (``type(cell.successes) is int``). A ``bool`` or a non-whole float (``2.5``)
        raises.
    trials
        The number of trials observed at this level. Must be at least 1, and at least
        ``successes``. Accepts a whole-number ``float`` the same way ``successes`` does.
    """

    severity: float
    successes: int
    trials: int

    def __post_init__(self) -> None:
        successes, trials = _check_counts(
            severity=self.severity, successes=self.successes, trials=self.trials, label="Cell"
        )
        object.__setattr__(self, "successes", successes)
        object.__setattr__(self, "trials", trials)


def _check_cluster_id(cluster_id: object, *, label: str) -> None:
    """Reject a cluster id that is ``None``, a ``bool``, or neither a ``str`` nor an ``int``."""
    if cluster_id is None or isinstance(cluster_id, bool):
        raise ValueError(f"{label} must be a str or int, never None or bool, got {cluster_id!r}")
    if not isinstance(cluster_id, (str, int)):
        raise ValueError(f"{label} must be a str or int, got {cluster_id!r}")


@dataclass(frozen=True, kw_only=True)
class ClusterCell:
    """One row of counts at a single severity within a single cluster: the unit
    :meth:`Observations.cluster_cells` returns and a clustered :class:`robustmargin.Fit` stores
    its per-cluster data as.

    Attributes
    ----------
    severity
        The (non-negative, finite) severity level. Must not be a ``bool``.
    cluster
        The cluster id, a ``str`` or a non-bool ``int``.
    successes
        The number of successes the cluster observed at this level. Accepts a whole-number
        ``float`` as well as an ``int``; the stored value is a genuine ``int``.
    trials
        The number of trials the cluster observed at this level, at least 1 and at least
        ``successes``. Accepts a whole-number ``float`` the same way.

    Raises
    ------
    ValueError
        If the counts or the severity break the rules of :class:`Cell`, or ``cluster`` is
        ``None``, a ``bool``, or neither a ``str`` nor an ``int``.
    """

    severity: float
    cluster: str | int
    successes: int
    trials: int

    def __post_init__(self) -> None:
        _check_cluster_id(self.cluster, label="ClusterCell.cluster")
        successes, trials = _check_counts(
            severity=self.severity,
            successes=self.successes,
            trials=self.trials,
            label="ClusterCell",
        )
        object.__setattr__(self, "successes", successes)
        object.__setattr__(self, "trials", trials)


@dataclass(frozen=True, kw_only=True)
class ClusterAdjacentPair:
    """One adjacent-severity-level pair from a cluster sign test
    (:func:`~robustmargin.check_monotonicity` with ``dependence="clustered"``).

    A cluster contributes to a pair only when it was observed at both levels with the same number
    of trials at each (so that comparing its two rates is a comparison of counts). It is
    *reversed* when its rate moves against the outcome's direction (a higher rate at the higher
    severity for a decreasing outcome), *ordered* when it moves with it, and *tied* when the two
    rates are equal. Clusters observed at both levels with unequal trials are counted in
    ``clusters_unbalanced`` and left out of the test. The p-value is the exact one-sided sign
    test ``P(Binomial(reversed + ordered, 1/2) >= reversed)``, which is ``1.0`` when no cluster is
    reversed or ordered.

    Attributes
    ----------
    severity_low, severity_high
        The two adjacent severity levels, ``severity_low < severity_high``.
    clusters_reversed, clusters_ordered, clusters_tied
        The clusters of each kind, genuine non-negative ``int`` values.
    clusters_unbalanced
        The clusters observed at both levels with unequal trials, excluded from the test.
    p_value
        The raw one-sided exact sign-test p-value, in ``[0, 1]``.
    holm_adjusted_p
        ``p_value`` after a Holm step-down correction across every pair of the enclosing
        :class:`~robustmargin.MonotonicityCheck`, in ``[0, 1]``.
    flagged
        ``holm_adjusted_p < alpha``, ``alpha`` being the enclosing check's.

    Raises
    ------
    ValueError
        If the levels are not strictly ordered or not finite, a count is not a genuine
        non-negative ``int``, a p-value is not finite or outside ``[0, 1]``, or ``flagged`` is
        not a ``bool``.
    """

    severity_low: float
    severity_high: float
    clusters_reversed: int
    clusters_ordered: int
    clusters_tied: int
    clusters_unbalanced: int
    p_value: float
    holm_adjusted_p: float
    flagged: bool

    def __post_init__(self) -> None:
        _check_finite_number(self.severity_low, label="ClusterAdjacentPair.severity_low")
        _check_finite_number(self.severity_high, label="ClusterAdjacentPair.severity_high")
        if not self.severity_low < self.severity_high:
            raise ValueError(
                "ClusterAdjacentPair.severity_low must be strictly less than .severity_high, "
                f"got severity_low={self.severity_low!r}, severity_high={self.severity_high!r}"
            )
        for label, count in (
            ("clusters_reversed", self.clusters_reversed),
            ("clusters_ordered", self.clusters_ordered),
            ("clusters_tied", self.clusters_tied),
            ("clusters_unbalanced", self.clusters_unbalanced),
        ):
            _check_whole_count(count, label=f"ClusterAdjacentPair.{label}")
        for label, probability in (
            ("p_value", self.p_value),
            ("holm_adjusted_p", self.holm_adjusted_p),
        ):
            _check_finite_number(probability, label=f"ClusterAdjacentPair.{label}")
            if not (0.0 <= probability <= 1.0):
                raise ValueError(
                    f"ClusterAdjacentPair.{label} must lie in [0, 1], got {probability!r}"
                )
        if not isinstance(self.flagged, bool):
            raise ValueError(
                f"ClusterAdjacentPair.flagged must be a genuine bool, got {self.flagged!r}"
            )


@dataclass(frozen=True, kw_only=True)
class Observations:
    """Raw severity/outcome data for one series, either aggregated counts or per-observation
    rows -- both stored the same way, with each per-observation row as ``trials=1``.

    Severity is non-negative: a signed axis (for example a bidirectional mass offset) is split
    by the caller into two ``Observations``, one per side. On a log axis, a severity of
    exactly ``0.0`` is the zero-severity control; it is handled in the fitted likelihood,
    never by taking ``log(0)`` and never by an epsilon substitute.

    Attributes
    ----------
    axis
        The :class:`Axis` this series was measured on.
    outcome
        A short, non-empty, domain-neutral name for what "success" means (for example
        ``"success"`` or ``"consistent"``). Required, with no default: a wrong default would
        silently flip a threshold.
    direction
        Either ``"decreasing"`` (performance falls as severity rises) or ``"increasing"``
        (``successes`` counts an outcome that rises with severity, such as an event rate).
        Required, with no default, for the same reason as ``outcome``.
    severity
        One entry per row, non-negative and finite. Must not be a ``bool``.
    successes
        One entry per row, a non-negative whole number not exceeding the matching ``trials``
        entry. Accepts a whole-number ``float`` (for example ``200.0``) as well as an ``int``;
        either way the stored value is a genuine ``int``. A ``bool`` or a non-whole float
        (``2.5``) raises.
    trials
        One entry per row, a whole number of at least 1. Accepts a whole-number ``float`` the
        same way ``successes`` does.
    cluster
        Optional cluster ids, one per row, each a ``str`` or non-bool ``int`` (never ``None``
        or a ``bool``). Any method assuming independence must refuse clustered input unless the
        caller explicitly asks for it; ``Observations`` itself never drops or ignores these
        ids.
    """

    axis: Axis
    outcome: str
    direction: str
    severity: tuple[float, ...]
    successes: tuple[int, ...]
    trials: tuple[int, ...]
    cluster: tuple[str | int, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "severity", tuple(self.severity))
        object.__setattr__(self, "successes", tuple(self.successes))
        object.__setattr__(self, "trials", tuple(self.trials))
        if self.cluster is not None:
            object.__setattr__(self, "cluster", tuple(self.cluster))

        if not self.outcome:
            raise ValueError("Observations.outcome must be non-empty")
        if self.direction not in _VALID_DIRECTIONS:
            raise ValueError(
                f"Observations.direction must be one of {sorted(_VALID_DIRECTIONS)}, "
                f"got {self.direction!r}"
            )

        n = len(self.severity)
        if n == 0:
            raise ValueError("Observations must not be empty")
        if len(self.successes) != n or len(self.trials) != n:
            raise ValueError(
                "Observations.severity, .successes and .trials must have equal length: "
                f"got {n}, {len(self.successes)}, {len(self.trials)}"
            )

        # ``_check_counts`` rejects a bool or non-finite severity, and accepts a whole-number
        # float for successes/trials (for example ``200.0``) the same way direct ``Cell``
        # construction does, coercing both to ``int`` for storage.
        coerced_successes: list[int] = []
        coerced_trials: list[int] = []
        for severity, successes, trials in zip(
            self.severity, self.successes, self.trials, strict=True
        ):
            row_successes, row_trials = _check_counts(
                severity=severity, successes=successes, trials=trials, label="Observations"
            )
            coerced_successes.append(row_successes)
            coerced_trials.append(row_trials)
        object.__setattr__(self, "successes", tuple(coerced_successes))
        object.__setattr__(self, "trials", tuple(coerced_trials))

        if self.cluster is not None:
            if len(self.cluster) != n:
                raise ValueError(
                    f"Observations.cluster must have length {n} to match severity, "
                    f"got {len(self.cluster)}"
                )
            for cluster_id in self.cluster:
                if cluster_id is None or isinstance(cluster_id, bool):
                    raise ValueError(
                        "Observations.cluster ids must be a str or int, never None or bool, "
                        f"got {cluster_id!r}"
                    )
                if not isinstance(cluster_id, (str, int)):
                    raise ValueError(
                        f"Observations.cluster ids must be a str or int, got {cluster_id!r}"
                    )

    @classmethod
    def from_counts(
        cls,
        axis: Axis,
        *,
        severity: Sequence[float],
        successes: Sequence[float],
        trials: Sequence[float],
        outcome: str,
        direction: str,
        cluster: Sequence[str | int] | None = None,
    ) -> Observations:
        """Build ``Observations`` from already-aggregated ``(severity, successes, trials)``
        rows.

        ``successes`` and ``trials`` accept whole-number floats (for example ``200.0``) as well
        as ints; a non-whole value (``2.5``) raises.
        """
        return cls(
            axis=axis,
            outcome=outcome,
            direction=direction,
            severity=tuple(float(v) for v in severity),
            successes=tuple(_as_whole_int(v, label="successes") for v in successes),
            trials=tuple(_as_whole_int(v, label="trials") for v in trials),
            cluster=tuple(cluster) if cluster is not None else None,
        )

    @classmethod
    def from_observations(
        cls,
        axis: Axis,
        *,
        severity: Sequence[float],
        success: Sequence[float],
        outcome: str,
        direction: str,
        cluster: Sequence[str | int] | None = None,
    ) -> Observations:
        """Build ``Observations`` from one row per observation, each stored with ``trials=1``.

        ``success`` entries must be ``0``, ``1``, ``True`` or ``False``; anything else raises.
        """
        successes: list[int] = []
        for value in success:
            if isinstance(value, bool):
                successes.append(1 if value else 0)
            elif value in (0, 1):
                successes.append(int(value))
            else:
                raise ValueError(
                    f"Observations.from_observations: success entries must be 0, 1, True or "
                    f"False, got {value!r}"
                )
        return cls(
            axis=axis,
            outcome=outcome,
            direction=direction,
            severity=tuple(float(v) for v in severity),
            successes=tuple(successes),
            trials=tuple(1 for _ in successes),
            cluster=tuple(cluster) if cluster is not None else None,
        )

    def cells(self) -> tuple[Cell, ...]:
        """Pool rows with exactly equal severity by summing counts, sorted ascending.

        Returns
        -------
        tuple[Cell, ...]
            One :class:`Cell` per distinct severity value, ascending.
        """
        pooled: dict[float, tuple[int, int]] = {}
        for severity, successes, trials in zip(
            self.severity, self.successes, self.trials, strict=True
        ):
            existing_successes, existing_trials = pooled.get(severity, (0, 0))
            pooled[severity] = (existing_successes + successes, existing_trials + trials)
        return tuple(
            Cell(severity=severity, successes=successes, trials=trials)
            for severity, (successes, trials) in sorted(pooled.items())
        )

    def cluster_cells(self) -> tuple[ClusterCell, ...] | None:
        """Pool rows with exactly equal severity *and* cluster id by summing counts.

        Returns
        -------
        tuple[ClusterCell, ...] or None
            ``None`` when the observations carry no cluster ids. Otherwise one
            :class:`ClusterCell` per distinct (severity, cluster) pair, ordered by severity
            ascending and then by the cluster's first appearance in the rows (the order of
            :attr:`Fit.cluster_ids`). Summed over clusters, the counts at each severity equal
            :meth:`cells`.
        """
        if self.cluster is None:
            return None
        order = {cluster_id: rank for rank, cluster_id in enumerate(dict.fromkeys(self.cluster))}
        pooled: dict[tuple[float, str | int], tuple[int, int]] = {}
        for severity, cluster_id, successes, trials in zip(
            self.severity, self.cluster, self.successes, self.trials, strict=True
        ):
            existing_successes, existing_trials = pooled.get((severity, cluster_id), (0, 0))
            pooled[(severity, cluster_id)] = (
                existing_successes + successes,
                existing_trials + trials,
            )
        return tuple(
            ClusterCell(severity=severity, cluster=cluster_id, successes=successes, trials=trials)
            for (severity, cluster_id), (successes, trials) in sorted(
                pooled.items(), key=lambda item: (item[0][0], order[item[0][1]])
            )
        )

    @property
    def is_clustered(self) -> bool:
        """Whether this series carries cluster ids."""
        return self.cluster is not None


@dataclass(frozen=True, kw_only=True)
class ContinuousCell:
    """One pooled row of real-valued responses at a single severity: the unit
    :meth:`ContinuousObservations.cells` returns and a Gaussian :class:`robustmargin.Fit` stores
    its per-level table as.

    Attributes
    ----------
    severity
        The (non-negative, finite) severity level this cell was pooled at. Must not be a
        ``bool``.
    n
        The number of observations pooled at this level, a whole number of at least 1. Accepts a
        whole-number ``float`` (for example ``3.0``); the stored value is a genuine ``int``.
    mean
        The mean response at this level. Finite.
    sd
        The sample standard deviation (``ddof=1``) of the responses at this level. Finite and
        non-negative, and exactly ``0.0`` when ``n == 1``, where no spread can be measured.

    Raises
    ------
    ValueError
        If any field breaks the rules above.
    """

    severity: float
    n: int
    mean: float
    sd: float

    def __post_init__(self) -> None:
        _check_finite_number(self.severity, label="ContinuousCell.severity")
        if self.severity < 0.0:
            raise ValueError(f"ContinuousCell.severity must be non-negative, got {self.severity!r}")
        n = _as_whole_int(self.n, label="ContinuousCell.n")
        if n < 1:
            raise ValueError(f"ContinuousCell.n must be >= 1, got {n!r}")
        _check_finite_number(self.mean, label="ContinuousCell.mean")
        _check_finite_number(self.sd, label="ContinuousCell.sd")
        if self.sd < 0.0:
            raise ValueError(f"ContinuousCell.sd must be non-negative, got {self.sd!r}")
        if n == 1 and self.sd != 0.0:
            raise ValueError(
                f"ContinuousCell.sd must be exactly 0.0 for a single observation, got {self.sd!r}"
            )
        object.__setattr__(self, "n", n)


@dataclass(frozen=True, kw_only=True)
class Residual:
    """The residual variance of a Gaussian fit: what its t and F calibration is built from.

    Attributes
    ----------
    sigma
        The residual standard deviation, ``sqrt(rss / df)``. Finite and non-negative.
    df
        The residual degrees of freedom: the number of observations minus the number of
        estimated curve parameters. At least 1.
    rss
        The residual sum of squares over every observation, finite and non-negative. It includes
        the within-level (pure-error) part.

    Raises
    ------
    ValueError
        If a field is not finite, ``df`` is not a whole number of at least 1, ``rss`` is
        negative, or ``sigma`` is not ``sqrt(rss / df)`` to a relative ``1e-9``.
    """

    sigma: float
    df: int
    rss: float

    def __post_init__(self) -> None:
        _check_finite_number(self.sigma, label="Residual.sigma")
        _check_finite_number(self.rss, label="Residual.rss")
        df = _as_whole_int(self.df, label="Residual.df")
        if df < 1:
            raise ValueError(f"Residual.df must be >= 1, got {df!r}")
        if self.rss < 0.0 or self.sigma < 0.0:
            raise ValueError(
                f"Residual.rss and Residual.sigma must be non-negative, got rss={self.rss!r}, "
                f"sigma={self.sigma!r}"
            )
        if not math.isclose(self.sigma, math.sqrt(self.rss / df), rel_tol=1e-9, abs_tol=0.0):
            raise ValueError(
                f"Residual.sigma must equal sqrt(rss / df) = {math.sqrt(self.rss / df)!r}, "
                f"got {self.sigma!r}"
            )
        object.__setattr__(self, "df", df)


def _check_whole_count(value: object, *, label: str) -> int:
    """Return ``value`` if it is a genuine ``int`` (not a ``bool``) that is non-negative."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an int, got {value!r}")
    if value < 0:
        raise ValueError(f"{label} must be non-negative, got {value!r}")
    return value


@dataclass(frozen=True, kw_only=True)
class BootstrapSummary:
    """What a bootstrap interval did with its replicates, kept on ``Threshold.bootstrap`` and on
    ``Ratio.bootstrap`` so a result can be audited and reproduced.

    Every replicate is resampled data that is refitted and solved for its own threshold. A
    replicate whose refit fails is ``failed`` and is left out of the percentiles. A replicate whose
    target the refitted curve never reaches is not left out: it is counted by the side it implies
    and takes part in the percentiles as a threshold of zero (``unreachable_low``) or beyond the
    tested range (``unreachable_high``).

    Attributes
    ----------
    n_resamples
        The number of replicates drawn. At least 1.
    failed
        The replicates whose refit did not reach ``Status.OK``.
    unreachable_low
        The replicates whose curve is already at or below the target at the lowest severity the
        threshold can take (or, on a linear axis, whose crossing is at or below zero).
    unreachable_high
        The replicates whose curve never falls to the target (never rises to it, for an
        increasing outcome) within what can be solved.
    seed
        The non-negative integer the random generator was seeded with. The same fit, arguments
        and seed reproduce the result bit for bit.

    Notes
    -----
    On a ratio's summary (a bootstrap of a paired ratio), ``unreachable_low`` and
    ``unreachable_high`` count the replicates whose ratio is ``0`` and ``+inf`` respectively
    (a replicate whose numerator is unreachable on the low side and whose denominator is not, for
    example), and ``failed`` also counts a replicate whose ratio is undefined because both
    thresholds are unreachable on the same side.

    Raises
    ------
    ValueError
        If any field is not a genuine ``int`` (a ``bool`` is refused), a count is negative,
        ``n_resamples`` is less than 1, or ``failed + unreachable_low + unreachable_high`` exceeds
        ``n_resamples``.
    """

    n_resamples: int
    failed: int
    unreachable_low: int
    unreachable_high: int
    seed: int

    def __post_init__(self) -> None:
        n_resamples = _check_whole_count(self.n_resamples, label="BootstrapSummary.n_resamples")
        failed = _check_whole_count(self.failed, label="BootstrapSummary.failed")
        low = _check_whole_count(self.unreachable_low, label="BootstrapSummary.unreachable_low")
        high = _check_whole_count(self.unreachable_high, label="BootstrapSummary.unreachable_high")
        _check_whole_count(self.seed, label="BootstrapSummary.seed")
        if n_resamples < 1:
            raise ValueError(f"BootstrapSummary.n_resamples must be >= 1, got {n_resamples!r}")
        if failed + low + high > n_resamples:
            raise ValueError(
                "BootstrapSummary: failed + unreachable_low + unreachable_high "
                f"({failed + low + high}) must not exceed n_resamples ({n_resamples})"
            )


def _check_cluster_ids(cluster: tuple[str | int, ...], *, n: int, label: str) -> None:
    if len(cluster) != n:
        raise ValueError(
            f"{label}.cluster must have length {n} to match severity, got {len(cluster)}"
        )
    for cluster_id in cluster:
        if cluster_id is None or isinstance(cluster_id, bool):
            raise ValueError(
                f"{label}.cluster ids must be a str or int, never None or bool, got {cluster_id!r}"
            )
        if not isinstance(cluster_id, (str, int)):
            raise ValueError(f"{label}.cluster ids must be a str or int, got {cluster_id!r}")


@dataclass(frozen=True, kw_only=True)
class ContinuousObservations:
    """Raw severity and real-valued response data for one series, either one row per observation
    or aggregated cells of ``(mean, sd, n)``.

    Every row is stored as ``(n, mean, within-sum-of-squares)``: an observation is ``n = 1`` with
    no spread, an aggregated cell carries its own count, mean and ``sd ** 2 * (n - 1)``. Rows at
    one severity are pooled exactly, so a series given as observations and the same series given
    as per-level summaries describe the same data and give the same fit.

    Severity is non-negative. On a log axis a severity of exactly ``0.0`` is the zero-severity
    control, handled in the fitted curve and never through ``log(0)``. The response is any finite
    real number: negative values and zero are valid.

    Attributes
    ----------
    axis
        The :class:`Axis` this series was measured on.
    outcome
        A short, non-empty, domain-neutral name for the response (for example ``"score"``).
        Required, with no default.
    direction
        ``"decreasing"`` (the response falls as severity rises) or ``"increasing"``. Required,
        with no default: a wrong default would silently flip a threshold.
    severity
        One entry per row, non-negative and finite. Must not be a ``bool``.
    n
        One entry per row, the number of observations the row summarises (a whole number of at
        least 1; a whole-number ``float`` is accepted).
    mean
        One entry per row, the mean response of the row. Finite.
    within_ss
        One entry per row, the sum of squared deviations of the row's observations about the
        row's own mean. Finite and non-negative, and exactly ``0.0`` when ``n == 1``.
    cluster
        Optional cluster ids, one per row, each a ``str`` or non-bool ``int``. Any method that
        assumes independence refuses clustered input unless the caller passes
        ``dependence="independent"``.

    Raises
    ------
    ValueError
        If the series is empty, the per-row sequences differ in length, a value is not finite,
        a severity is negative, a count is not a whole number of at least 1, ``direction`` is
        not one of the two values, ``outcome`` is empty, or a cluster id is ``None`` or a
        ``bool``.
    """

    axis: Axis
    outcome: str
    direction: str
    severity: tuple[float, ...]
    n: tuple[int, ...]
    mean: tuple[float, ...]
    within_ss: tuple[float, ...]
    cluster: tuple[str | int, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "severity", tuple(self.severity))
        object.__setattr__(self, "n", tuple(self.n))
        object.__setattr__(self, "mean", tuple(self.mean))
        object.__setattr__(self, "within_ss", tuple(self.within_ss))
        if self.cluster is not None:
            object.__setattr__(self, "cluster", tuple(self.cluster))

        if not self.outcome:
            raise ValueError("ContinuousObservations.outcome must be non-empty")
        if self.direction not in _VALID_DIRECTIONS:
            raise ValueError(
                f"ContinuousObservations.direction must be one of {sorted(_VALID_DIRECTIONS)}, "
                f"got {self.direction!r}"
            )
        rows = len(self.severity)
        if rows == 0:
            raise ValueError("ContinuousObservations must not be empty")
        if not (len(self.n) == len(self.mean) == len(self.within_ss) == rows):
            raise ValueError(
                "ContinuousObservations severity, n, mean and within_ss must have equal length: "
                f"got {rows}, {len(self.n)}, {len(self.mean)}, {len(self.within_ss)}"
            )
        counts: list[int] = []
        for severity, n, mean, within_ss in zip(
            self.severity, self.n, self.mean, self.within_ss, strict=True
        ):
            _check_finite_number(severity, label="ContinuousObservations.severity")
            if severity < 0.0:
                raise ValueError(
                    f"ContinuousObservations.severity must be non-negative, got {severity!r}"
                )
            count = _as_whole_int(n, label="ContinuousObservations.n")
            if count < 1:
                raise ValueError(f"ContinuousObservations.n must be >= 1, got {count!r}")
            counts.append(count)
            _check_finite_number(mean, label="ContinuousObservations.mean")
            _check_finite_number(within_ss, label="ContinuousObservations.within_ss")
            if within_ss < 0.0:
                raise ValueError(
                    f"ContinuousObservations.within_ss must be non-negative, got {within_ss!r}"
                )
            if count == 1 and within_ss != 0.0:
                raise ValueError(
                    "ContinuousObservations: a single observation has no spread, so its "
                    f"within-sum-of-squares must be exactly 0.0, got {within_ss!r}"
                )
        object.__setattr__(self, "n", tuple(counts))
        if self.cluster is not None:
            _check_cluster_ids(self.cluster, n=rows, label="ContinuousObservations")

    @classmethod
    def from_observations(
        cls,
        axis: Axis,
        *,
        severity: Sequence[float],
        value: Sequence[float],
        outcome: str,
        direction: str,
        cluster: Sequence[str | int] | None = None,
    ) -> ContinuousObservations:
        """Build ``ContinuousObservations`` from one real-valued response per observation.

        Parameters
        ----------
        axis
            The severity axis.
        severity
            The severity of each observation: finite, non-negative, not a ``bool``.
        value
            The response of each observation: finite, not a ``bool``. Negative values are valid.
        outcome, direction
            As on :class:`ContinuousObservations`. Required.
        cluster
            Optional cluster ids, one per observation.

        Returns
        -------
        ContinuousObservations

        Raises
        ------
        ValueError
            If the two sequences differ in length or are empty, an entry is a ``bool`` or not
            finite, a severity is negative, or any other rule of :class:`ContinuousObservations`
            is broken.
        """
        if len(severity) != len(value):
            raise ValueError(
                "ContinuousObservations.from_observations: severity and value must have equal "
                f"length, got {len(severity)} and {len(value)}"
            )
        for entry in (*severity, *value):
            if isinstance(entry, bool):
                raise ValueError(
                    "ContinuousObservations.from_observations: entries must not be a bool, "
                    f"got {entry!r}"
                )
        return cls(
            axis=axis,
            outcome=outcome,
            direction=direction,
            severity=tuple(float(v) for v in severity),
            n=tuple(1 for _ in value),
            mean=tuple(float(v) for v in value),
            within_ss=tuple(0.0 for _ in value),
            cluster=tuple(cluster) if cluster is not None else None,
        )

    @classmethod
    def from_summaries(
        cls,
        axis: Axis,
        *,
        severity: Sequence[float],
        mean: Sequence[float],
        sd: Sequence[float],
        n: Sequence[float],
        outcome: str,
        direction: str,
    ) -> ContinuousObservations:
        """Build ``ContinuousObservations`` from aggregated cells of ``(mean, sd, n)``.

        Parameters
        ----------
        axis
            The severity axis.
        severity
            The severity of each cell: finite, non-negative.
        mean
            The mean response of each cell: finite.
        sd
            The sample standard deviation (``ddof=1``) of each cell: finite and non-negative, and
            exactly ``0.0`` for a cell of one observation.
        n
            The number of observations in each cell: a whole number of at least 1 (a
            whole-number ``float`` is accepted).
        outcome, direction
            As on :class:`ContinuousObservations`. Required.

        Returns
        -------
        ContinuousObservations
            Several cells at one severity are pooled by :meth:`cells`, as rows are.

        Raises
        ------
        ValueError
            If the sequences differ in length or are empty, an entry is a ``bool`` or not
            finite, ``sd`` is negative, ``n`` is not a whole number of at least 1, or a one
            observation cell has a non-zero ``sd``.
        """
        if not (len(severity) == len(mean) == len(sd) == len(n)):
            raise ValueError(
                "ContinuousObservations.from_summaries: severity, mean, sd and n must have equal "
                f"length, got {len(severity)}, {len(mean)}, {len(sd)}, {len(n)}"
            )
        counts = [_as_whole_int(v, label="n") for v in n]
        within: list[float] = []
        for spread, count in zip(sd, counts, strict=True):
            _check_finite_number(spread, label="sd")
            if spread < 0.0:
                raise ValueError(
                    "ContinuousObservations.from_summaries: sd must be non-negative, got "
                    f"{spread!r}"
                )
            if count == 1 and spread != 0.0:
                raise ValueError(
                    "ContinuousObservations.from_summaries: a cell of one observation has no "
                    f"spread, so its sd must be exactly 0.0, got {spread!r}"
                )
            within.append(float(spread) * float(spread) * (count - 1))
        for entry in (*severity, *mean):
            if isinstance(entry, bool):
                raise ValueError(
                    "ContinuousObservations.from_summaries: entries must not be a bool, got "
                    f"{entry!r}"
                )
        return cls(
            axis=axis,
            outcome=outcome,
            direction=direction,
            severity=tuple(float(v) for v in severity),
            n=tuple(counts),
            mean=tuple(float(v) for v in mean),
            within_ss=tuple(within),
        )

    def cells(self) -> tuple[ContinuousCell, ...]:
        """Pool rows with exactly equal severity, sorted ascending.

        Rows at one severity are combined from their counts, means and within-sums-of-squares:
        the pooled mean is the count-weighted mean, and the pooled sum of squares is the rows'
        own sums of squares plus the count-weighted squared deviations of their means about the
        pooled mean, corrected for the rounding error of that mean (the corrected two-pass
        update of Chan, Golub and LeVeque, 1983, "Algorithms for computing the sample variance",
        *The American Statistician* 37:242-247). It stays accurate where the textbook
        sum-of-squares formula loses every digit, for a mean far larger than the spread.

        Returns
        -------
        tuple[ContinuousCell, ...]
            One :class:`ContinuousCell` per distinct severity value, ascending.

        Raises
        ------
        None
            Construction already validated every row, so pooling cannot fail.
        """
        groups: dict[float, list[int]] = {}
        for index, severity in enumerate(self.severity):
            groups.setdefault(severity, []).append(index)
        pooled: list[ContinuousCell] = []
        for severity in sorted(groups):
            rows = groups[severity]
            total = sum(self.n[i] for i in rows)
            center = math.fsum(self.n[i] * self.mean[i] for i in rows) / total
            deviations = [self.mean[i] - center for i in rows]
            drift = math.fsum(self.n[i] * d for i, d in zip(rows, deviations, strict=True))
            spread = math.fsum(self.within_ss[i] for i in rows) + math.fsum(
                self.n[i] * d * d for i, d in zip(rows, deviations, strict=True)
            )
            spread -= drift * drift / total
            sd = math.sqrt(max(spread, 0.0) / (total - 1)) if total > 1 else 0.0
            pooled.append(ContinuousCell(severity=severity, n=total, mean=center, sd=sd))
        return tuple(pooled)

    @property
    def is_clustered(self) -> bool:
        """Whether this series carries cluster ids."""
        return self.cluster is not None
