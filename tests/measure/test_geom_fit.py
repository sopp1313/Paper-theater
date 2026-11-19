from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("scipy")

from paper_theater.measure.geom_fit import (
    VERDICT_ADOPT,
    VERDICT_BOTH,
    VERDICT_IMPRECISE,
    VERDICT_OFFSET,
    VERDICT_SCALE,
    coef_status,
    fit_geom,
    geom_verdict,
)

EPS = {"slope_eps": 0.05, "intercept_eps": 0.1}


def design(slope=1.0, intercept=0.0, noise=0.02, angle_sd_deg=0.0, seed=0):
    """g 6 × θ 4 × 회차 3. 카메라 배치 = (θ, 회차) 12개, 배치마다 각도 오차 하나."""
    rng = np.random.default_rng(seed)
    g = np.repeat([2, 4, 6, 8, 10, 12], 12).astype(float)
    th = np.tile(np.repeat([0, 10, 20, 30], 3), 6).astype(float)
    rep = np.tile([1, 2, 3], 24)
    cluster = [f"{t:g}_{r}" for t, r in zip(th, rep)]
    err = {c: rng.normal(0, angle_sd_deg) for c in sorted(set(cluster))}
    th_true = th + np.array([err[c] for c in cluster])
    pred = g * np.tan(np.radians(th))
    meas = (
        intercept
        + slope * g * np.tan(np.radians(th_true))
        + rng.normal(0, noise, pred.size)
    )
    return pred, meas, th, cluster


def test_coef_status():
    assert coef_status((0.98, 1.02), 1.0, 0.05) == "equivalent"
    # 1 밖이어도 실용 범위 안
    assert coef_status((1.01, 1.03), 1.0, 0.05) == "equivalent"
    assert coef_status((1.03, 1.08), 1.0, 0.05) == "different"
    assert coef_status((0.9, 1.1), 1.0, 0.05) == "inconclusive"


def test_verdict_rules():
    assert geom_verdict("equivalent", "equivalent") == VERDICT_ADOPT
    assert geom_verdict("different", "equivalent") == VERDICT_SCALE
    assert geom_verdict("different", "different") == VERDICT_BOTH  # 절편도 반영
    assert geom_verdict("equivalent", "different") == VERDICT_OFFSET
    assert geom_verdict("inconclusive", "different") == VERDICT_OFFSET
    assert geom_verdict("inconclusive", "equivalent") == VERDICT_IMPRECISE
    assert geom_verdict("equivalent", "inconclusive") == VERDICT_IMPRECISE


@pytest.mark.parametrize(
    "slope,intercept,verdict",
    [
        (1.0, 0.0, VERDICT_ADOPT),
        (1.1, 0.0, VERDICT_SCALE),
        (1.0, 0.3, VERDICT_OFFSET),
        (1.1, 0.3, VERDICT_BOTH),
    ],
)
def test_fit_recovers_parameters(slope, intercept, verdict):
    pred, meas, th, cl = design(slope, intercept)
    fit = fit_geom(pred, meas, th, cluster=cl, **EPS)
    assert fit.n == 72 and fit.n_clusters == 12 and fit.ci_method == "cluster_cr1"
    assert fit.slope == pytest.approx(slope, abs=0.01)
    assert fit.intercept == pytest.approx(intercept, abs=0.02)
    assert fit.verdict == verdict
    assert fit.offset0_mean_mm == pytest.approx(intercept, abs=0.02)
    assert set(fit.residual_by_theta) == {"0", "10", "20", "30"}


def test_cluster_ci_wider_than_ols_with_placement_error():
    """배치마다 각도 오차가 있으면 점별 OLS 구간은 좁게 나오고 군집 구간이 그것을 반영한다."""
    widths = []
    for seed in range(20):
        pred, meas, th, cl = design(angle_sd_deg=0.5, seed=seed)
        fit = fit_geom(pred, meas, th, cluster=cl, **EPS)
        widths.append(
            (fit.slope_ci[1] - fit.slope_ci[0])
            / (fit.slope_ci_ols[1] - fit.slope_ci_ols[0])
        )
    assert np.median(widths) > 1.5


def test_fit_without_cluster_is_ols():
    pred, meas, th, _cl = design()
    fit = fit_geom(pred, meas, th, **EPS)
    assert fit.ci_method == "ols" and fit.slope_ci == fit.slope_ci_ols


def test_fit_skips_nan_and_rejects_too_few():
    pred, meas, th, cl = design()
    meas[:5] = np.nan
    assert fit_geom(pred, meas, th, cluster=cl, **EPS).n == 67
    with pytest.raises(ValueError):
        fit_geom([1.0, 1.0, 1.0], [1.0, 1.1, 0.9], [10, 10, 10], **EPS)
    with pytest.raises(ValueError):
        fit_geom(pred, meas, th, cluster=["a", "b"] * 36, **EPS)
    pos = th > 0
    assert math.isnan(fit_geom(pred[pos], meas[pos], th[pos], **EPS).offset0_mean_mm)
