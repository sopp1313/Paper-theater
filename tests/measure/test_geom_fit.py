from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("scipy")

from paper_theater.measure.geom_fit import (
    VERDICT_ADOPT,
    VERDICT_OFFSET,
    VERDICT_SCALE,
    fit_geom,
    geom_verdict,
)


def design(slope=1.0, intercept=0.0, noise=0.02, seed=0):
    rng = np.random.default_rng(seed)
    g = np.repeat([2, 4, 6, 8, 10, 12], 12).astype(float)
    th = np.tile(np.repeat([0, 10, 20, 30], 3), 6).astype(float)
    pred = g * np.tan(np.radians(th))
    meas = intercept + slope * pred + rng.normal(0, noise, pred.size)
    return pred, meas, th


def test_verdict_rules():
    assert geom_verdict((0.98, 1.02), (-0.05, 0.05)) == VERDICT_ADOPT
    assert geom_verdict((1.01, 1.05), (-0.05, 0.05)) == VERDICT_SCALE
    assert geom_verdict((1.01, 1.05), (0.1, 0.2)) == VERDICT_SCALE  # 기울기가 먼저
    assert geom_verdict((0.98, 1.02), (0.05, 0.15)) == VERDICT_OFFSET


@pytest.mark.parametrize(
    "slope,intercept,verdict",
    [(1.0, 0.0, VERDICT_ADOPT), (1.1, 0.0, VERDICT_SCALE), (1.0, 0.3, VERDICT_OFFSET)],
)
def test_fit_recovers_parameters(slope, intercept, verdict):
    pred, meas, th = design(slope, intercept)
    fit = fit_geom(pred, meas, th)
    assert fit.n == 72
    assert fit.slope == pytest.approx(slope, abs=0.01)
    assert fit.intercept == pytest.approx(intercept, abs=0.02)
    assert fit.verdict == verdict
    assert fit.offset0_mean_mm == pytest.approx(intercept, abs=0.02)
    assert set(fit.residual_by_theta) == {"0", "10", "20", "30"}


def test_fit_skips_nan_and_rejects_too_few():
    pred, meas, th = design()
    meas[:5] = np.nan
    assert fit_geom(pred, meas, th).n == 67
    with pytest.raises(ValueError):
        fit_geom([1.0, 1.0, 1.0], [1.0, 1.1, 0.9], [10, 10, 10])
    assert math.isnan(fit_geom(pred[th > 0], meas[th > 0], th[th > 0]).offset0_mean_mm)
