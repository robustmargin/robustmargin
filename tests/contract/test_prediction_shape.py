"""Contract test: the shape of ``Prediction``, as a consumer reads it.

A consumer draws a curve and its band from ``Fit.predict`` through the five original fields
(``severity``, ``estimate``, ``lo``, ``hi``, ``level``) and may also read ``warnings``, the notes
the band's computation produced (empty on a clean fit). Only the public API is used here.

A failing test in this file means a breaking change to the public API that a consumer depends
on. **Do not edit this test to make it pass.** Stop and ask; that failure is the signal that a
breaking change needs an explicit decision.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from robustmargin import Axis, Observations, Prediction, fit_dose_response

_ORIGINAL_FIELDS = ["severity", "estimate", "lo", "hi", "level"]


def _fixed_fit_prediction() -> Prediction:
    obs = Observations.from_counts(
        Axis(name="axis_1", unit="m", scale="log"),
        severity=[0.5, 1.0, 2.0, 4.0, 8.0],
        successes=[78, 70, 40, 12, 2],
        trials=[80] * 5,
        outcome="success",
        direction="decreasing",
    )
    fit = fit_dose_response(obs, model="binomial", link="probit", upper=1.0, lower=0.0)
    return fit.predict([1.0, 4.0], level=0.9)


def test_prediction_keeps_its_original_fields_in_order_and_appends_warnings() -> None:
    names = [field.name for field in dataclasses.fields(Prediction)]

    assert names[: len(_ORIGINAL_FIELDS)] == _ORIGINAL_FIELDS
    assert names[len(_ORIGINAL_FIELDS) :] == ["warnings"]


def test_prediction_warnings_defaults_to_an_empty_tuple() -> None:
    field = next(f for f in dataclasses.fields(Prediction) if f.name == "warnings")

    assert field.default == ()
    assert field.kw_only


def test_prediction_built_without_warnings_still_works() -> None:
    values = np.array([0.5, 0.25])

    prediction = Prediction(severity=values, estimate=values, lo=values, hi=values, level=0.95)

    assert prediction.warnings == ()
    assert isinstance(prediction.warnings, tuple)


def test_prediction_from_a_clean_fit_has_no_warnings_and_keeps_its_arrays() -> None:
    prediction = _fixed_fit_prediction()

    assert prediction.warnings == ()
    assert prediction.level == 0.9
    assert prediction.severity.shape == prediction.lo.shape == prediction.hi.shape == (2,)
    assert (prediction.lo <= prediction.estimate).all()
    assert (prediction.estimate <= prediction.hi).all()


def test_prediction_warnings_on_the_profile_path_is_a_tuple_of_strings() -> None:
    obs = Observations.from_counts(
        Axis(name="axis_1", unit="m", scale="log"),
        severity=[1.0, 2.0, 4.0, 8.0, 16.0],
        successes=[70, 66, 45, 15, 3],
        trials=[80] * 5,
        outcome="success",
        direction="decreasing",
    )
    fit = fit_dose_response(obs, model="binomial", link="logit", upper="estimate", lower=0.0)

    prediction = fit.predict([2.0, 8.0], level=0.95)

    assert isinstance(prediction.warnings, tuple)
    assert all(isinstance(note, str) for note in prediction.warnings)
