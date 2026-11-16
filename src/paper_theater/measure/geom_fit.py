"""실측 대 예측 회귀와 E4 판정.

담당: 정아람 · 판정 규칙은 ``docs/preregistration.md`` E4 「5. 판정 규칙」 을 그대로 옮긴 것이다.
규칙을 바꾸려면 사전등록 변경 기록부터 남긴다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

__all__ = ["GeomFit", "fit_geom", "geom_verdict"]

VERDICT_ADOPT = "기하 모델 채택"
VERDICT_SCALE = "보정 계수 필요"
VERDICT_OFFSET = "상수 오프셋 있음"


@dataclass(frozen=True)
class GeomFit:
    n: int
    slope: float
    slope_ci: tuple[float, float]
    intercept: float
    """[mm]"""
    intercept_ci: tuple[float, float]
    r2: float
    residual_by_theta: dict[str, float]
    """θ [°] (문자열 키) → 평균 잔차 [mm]."""
    offset0_mean_mm: float
    """θ = 0 사진의 measured 평균 (없으면 NaN)."""
    offset0_sd_mm: float
    verdict: str

    def to_doc(self) -> dict:
        return asdict(self)


def geom_verdict(
    slope_ci: tuple[float, float], intercept_ci: tuple[float, float]
) -> str:
    """E4 판정. 기울기 구간이 1 을 포함하지 않으면 보정 계수, 포함하는데 절편 구간이 0 을 포함하지 않으면 오프셋."""
    if not (slope_ci[0] <= 1.0 <= slope_ci[1]):
        return VERDICT_SCALE
    if not (intercept_ci[0] <= 0.0 <= intercept_ci[1]):
        return VERDICT_OFFSET
    return VERDICT_ADOPT


def fit_geom(
    predicted_mm: Sequence[float],
    measured_mm: Sequence[float],
    theta_deg: Sequence[float],
    *,
    level: float = 0.95,
) -> GeomFit:
    """``measured ~ a + b·predicted`` 최소제곱. 점은 그대로 쓴다 (회차 평균 안 함).

    오류: 유효한 점이 3개 미만이거나 예측값이 모두 같으면 ValueError.
    """
    from scipy import stats

    p = np.asarray(predicted_mm, float)
    m = np.asarray(measured_mm, float)
    th = np.asarray(theta_deg, float)
    ok = np.isfinite(p) & np.isfinite(m)
    p, m, th = p[ok], m[ok], th[ok]
    n = int(p.size)
    if n < 3 or np.ptp(p) == 0:
        raise ValueError(f"회귀에 쓸 점이 부족하다: n={n}")

    X = np.column_stack([np.ones(n), p])
    coef, *_ = np.linalg.lstsq(X, m, rcond=None)
    a, b = float(coef[0]), float(coef[1])
    resid = m - X @ coef
    dof = n - 2
    s2 = float(resid @ resid) / dof
    cov = s2 * np.linalg.inv(X.T @ X)
    tq = float(stats.t.ppf(0.5 + level / 2, dof))
    se_a, se_b = float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1]))
    sst = float(((m - m.mean()) ** 2).sum())
    r2 = 1.0 - float(resid @ resid) / sst if sst > 0 else float("nan")

    by_theta = {
        f"{t:g}": float(resid[th == t].mean()) for t in sorted(set(th.tolist()))
    }
    zero = m[th == 0]
    off_mean = float(zero.mean()) if zero.size else float("nan")
    off_sd = float(zero.std(ddof=1)) if zero.size > 1 else float("nan")

    slope_ci = (b - tq * se_b, b + tq * se_b)
    intercept_ci = (a - tq * se_a, a + tq * se_a)
    return GeomFit(
        n=n,
        slope=b,
        slope_ci=slope_ci,
        intercept=a,
        intercept_ci=intercept_ci,
        r2=r2,
        residual_by_theta=by_theta,
        offset0_mean_mm=off_mean,
        offset0_sd_mm=off_sd,
        verdict=geom_verdict(slope_ci, intercept_ci),
    )
