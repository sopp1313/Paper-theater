"""실측 대 예측 회귀와 E4 판정.

담당: 정아람 · 판정 규칙은 ``docs/preregistration.md`` E4 「5. 판정 규칙」 을 그대로 옮긴 것이다.
규칙을 바꾸려면 사전등록 변경 기록부터 남긴다.

독립 단위
---------
점은 72장이지만 독립 반복 단위는 **카메라 배치** 다 (``geom_plan`` 의 ``placement``, (회차, θ) 블록 12개).
한 배치 안의 사진은 카메라 각도 오차를 함께 나눠 가지므로, 72점을 독립으로 본 OLS 구간은 실제보다 좁다.
그래서 주 구간은 배치 군집 강건 표준오차 (CR1, 자유도 G − 1) 로 낸다. 점별 OLS 구간과 이분산 강건
(HC3) 구간은 보조로 같이 낸다.

판정
----
계수마다 구간을 실용 범위 (기울기 [1 − ε_b, 1 + ε_b], 절편 [−ε_a, ε_a]) 와 견준다 (:func:`coef_status`).
ε 는 측정 전에 팀이 사전등록에 정한 값이다 (:data:`SLOPE_EPS` · :data:`INTERCEPT_EPS`).
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

__all__ = [
    "INTERCEPT_EPS",
    "SLOPE_EPS",
    "GeomFit",
    "coef_status",
    "fit_geom",
    "geom_verdict",
]

VERDICT_ADOPT = "기하 모델 채택"
VERDICT_SCALE = "보정 계수 필요"
VERDICT_OFFSET = "상수 오프셋 있음"
VERDICT_BOTH = "보정 계수 · 오프셋 모두 필요"
VERDICT_IMPRECISE = "판정 불가 (구간이 실용 범위보다 넓음)"

SLOPE_EPS: float | None = 0.05
"""ε_b — 기울기 실용 범위 반폭. 사전등록 E4 「5」 에 팀이 정한 값 (2026-11-23). None 이면 판정하지 않는다."""
INTERCEPT_EPS: float | None = 0.15
"""ε_a [mm] — 절편 실용 범위 반폭. 위와 같다."""

CoefStatus = Literal["equivalent", "different", "inconclusive"]
"""equivalent 구간이 실용 범위 안 · different 구간이 기준값 (1 · 0) 을 포함하지 않음 (실용 범위 밖으로 걸침)
· inconclusive 구간이 기준값을 포함하지만 실용 범위보다 넓음."""


def coef_status(ci: tuple[float, float], target: float, eps: float) -> CoefStatus:
    lo, hi = ci
    if target - eps <= lo and hi <= target + eps:
        return "equivalent"
    if not (lo <= target <= hi):
        return "different"
    return "inconclusive"


def geom_verdict(slope_status: CoefStatus, intercept_status: CoefStatus) -> str:
    """E4 판정. ``different`` 인 계수가 보정 내용을 정하고, 없으면 둘 다 ``equivalent`` 일 때만 채택."""
    s, a = slope_status == "different", intercept_status == "different"
    if s and a:
        return VERDICT_BOTH
    if s:
        return VERDICT_SCALE
    if a:
        return VERDICT_OFFSET
    if slope_status == intercept_status == "equivalent":
        return VERDICT_ADOPT
    return VERDICT_IMPRECISE


@dataclass(frozen=True)
class GeomFit:
    n: int
    n_clusters: int
    """카메라 배치 수 G (군집을 안 주면 n)."""
    ci_method: str
    """주 구간: ``cluster_cr1`` (군집을 줬을 때) 또는 ``ols``."""
    slope: float
    slope_ci: tuple[float, float]
    intercept: float
    """[mm]"""
    intercept_ci: tuple[float, float]
    slope_ci_ols: tuple[float, float]
    intercept_ci_ols: tuple[float, float]
    slope_ci_hc3: tuple[float, float]
    intercept_ci_hc3: tuple[float, float]
    r2: float
    residual_by_theta: dict[str, float]
    """θ [°] (문자열 키) → 평균 잔차 [mm]."""
    offset0_mean_mm: float
    """θ = 0 사진의 measured 평균 (없으면 NaN)."""
    offset0_sd_mm: float
    slope_eps: float
    intercept_eps: float
    slope_status: CoefStatus
    intercept_status: CoefStatus
    verdict: str

    def to_doc(self) -> dict:
        return asdict(self)


def _sandwich(X: np.ndarray, bread: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """``bread · (Σ sᵀs) · bread`` — ``scores`` 는 행마다 Xᵀu 조각 (점 또는 군집)."""
    meat = scores.T @ scores
    return bread @ meat @ bread


def fit_geom(
    predicted_mm: Sequence[float],
    measured_mm: Sequence[float],
    theta_deg: Sequence[float],
    *,
    cluster: Sequence[Hashable] | None = None,
    slope_eps: float,
    intercept_eps: float,
    level: float = 0.95,
) -> GeomFit:
    """``measured ~ a + b·predicted`` 최소제곱. 점은 그대로 쓴다 (회차 평균 안 함).

    ``cluster``: 점마다 카메라 배치 번호. 주면 주 구간이 군집 강건 (CR1, t 자유도 G − 1) 이다.

    오류: 유효한 점이 3개 미만이거나, 예측값이 모두 같거나, 군집이 3개 미만이면 ValueError.
    """
    from scipy import stats

    p = np.asarray(predicted_mm, float)
    m = np.asarray(measured_mm, float)
    th = np.asarray(theta_deg, float)
    cl = None if cluster is None else np.asarray(list(cluster), object)
    ok = np.isfinite(p) & np.isfinite(m)
    p, m, th = p[ok], m[ok], th[ok]
    cl = None if cl is None else cl[ok]
    n = int(p.size)
    if n < 3 or np.ptp(p) == 0:
        raise ValueError(f"회귀에 쓸 점이 부족하다: n={n}")

    X = np.column_stack([np.ones(n), p])
    coef, *_ = np.linalg.lstsq(X, m, rcond=None)
    a, b = float(coef[0]), float(coef[1])
    resid = m - X @ coef
    dof = n - 2
    bread = np.linalg.inv(X.T @ X)

    def ci(cov: np.ndarray, df: int) -> tuple[tuple[float, float], tuple[float, float]]:
        tq = float(stats.t.ppf(0.5 + level / 2, df))
        se_a, se_b = float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1]))
        return (b - tq * se_b, b + tq * se_b), (a - tq * se_a, a + tq * se_a)

    s2 = float(resid @ resid) / dof
    slope_ols, int_ols = ci(s2 * bread, dof)
    h = np.einsum("ij,jk,ik->i", X, bread, X)
    cov_hc3 = _sandwich(X, bread, X * (resid / (1 - h))[:, None])
    slope_hc3, int_hc3 = ci(cov_hc3, dof)

    if cl is None:
        n_cl, method = n, "ols"
        slope_ci, intercept_ci = slope_ols, int_ols
    else:
        groups = sorted(set(cl.tolist()), key=str)
        n_cl, method = len(groups), "cluster_cr1"
        if n_cl < 3:
            raise ValueError(f"군집이 부족하다: G={n_cl}")
        scores = np.array(
            [(X[cl == g] * resid[cl == g, None]).sum(axis=0) for g in groups]
        )
        corr = n_cl / (n_cl - 1) * (n - 1) / (n - 2)
        slope_ci, intercept_ci = ci(corr * _sandwich(X, bread, scores), n_cl - 1)

    sst = float(((m - m.mean()) ** 2).sum())
    r2 = 1.0 - float(resid @ resid) / sst if sst > 0 else float("nan")
    by_theta = {
        f"{t:g}": float(resid[th == t].mean()) for t in sorted(set(th.tolist()))
    }
    zero = m[th == 0]
    off_mean = float(zero.mean()) if zero.size else float("nan")
    off_sd = float(zero.std(ddof=1)) if zero.size > 1 else float("nan")

    s_status = coef_status(slope_ci, 1.0, slope_eps)
    a_status = coef_status(intercept_ci, 0.0, intercept_eps)
    return GeomFit(
        n=n,
        n_clusters=n_cl,
        ci_method=method,
        slope=b,
        slope_ci=slope_ci,
        intercept=a,
        intercept_ci=intercept_ci,
        slope_ci_ols=slope_ols,
        intercept_ci_ols=int_ols,
        slope_ci_hc3=slope_hc3,
        intercept_ci_hc3=int_hc3,
        r2=r2,
        residual_by_theta=by_theta,
        offset0_mean_mm=off_mean,
        offset0_sd_mm=off_sd,
        slope_eps=float(slope_eps),
        intercept_eps=float(intercept_eps),
        slope_status=s_status,
        intercept_status=a_status,
        verdict=geom_verdict(s_status, a_status),
    )
