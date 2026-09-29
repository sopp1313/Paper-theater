"""시트 z 배치 — 볼록 최적화 (제안서 3.3).

담당: 정아람 · 작업 항목: J2-5 ~ J2-8 (Y1-5 와 함께)

정식화
------
시트 0..K-1 을 앞(관람자 쪽)부터 뒤로 놓는다. 간격 ``g_k = z_{k+1} - z_k``.

    maximize    Σ_k log g_k
    subject to  g_k ≥ g_min                       (탭·슬롯 두께)
                z_b − z_a ≤ g*_ab   (a < b)       (쌍별 노출 상한)
                Σ_k g_k ≤ T_mm                    (상자 두께)

``z_0 = 0`` 으로 평행이동 자유도를 없앤다. ``z_b − z_a`` 는 a..b-1 간격의 합이다.

log 목적은 간격이 0 으로 붕괴하지 않게 하는 장벽이기도 하다. ``g_min = 0`` 을
줘도 해는 양수 간격이다.

g*_ab 는 원래 허용 노출 E 에서 이분 탐색으로 정한다 (``CFG.placement.
allowed_exposure_mm2``, 3주차 TBD). 지금은 호출하는 쪽이 임의 상수를 넣는다 (J2-7).

불가능 판정 (J2-8)
-----------------
솔버를 부르기 전에 두 가지를 먼저 본다. 둘 다 g_k = g_min 으로 두어도 안 되는
경우라, 솔버의 "infeasible" 보다 원인을 정확히 말할 수 있다.

- ``(K-1)·g_min > T_mm``          — 시트가 상자에 안 들어간다
- ``(b-a)·g_min > g*_ab``         — 그 쌍은 최소 간격만으로도 상한을 넘는다
- ``g*_ab ≤ 0``                   — g_min = 0 일 때 위 식이 놓치는 경우. 간격 0 을 강제한다

위를 통과하면 양수 간격의 실현 가능해가 있으므로, 남은 실패는 수치 문제다.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from paper_theater.config import CFG

__all__ = [
    "Placement",
    "PlacementInfeasible",
    "place_sheets",
    "sheet_pairs",
]

# 솔버 해의 g_min 하한 위반을 이 이하면 수치 오차로 보고 g_min 으로 자른다 [mm]
_TOL_MM = 1e-6


class PlacementInfeasible(ValueError):
    """제약을 동시에 만족하는 배치가 없다. ``reason`` 에 원인을 담는다."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Placement:
    z_mm: np.ndarray
    """시트별 z [mm], shape (K,). z[0] = 0."""

    gaps_mm: np.ndarray
    """g_k = z[k+1] - z[k] [mm], shape (K-1,)."""

    objective: float
    """Σ log g_k. K = 1 이면 0."""

    status: str
    """cvxpy 상태 문자열. K = 1 이면 "trivial"."""

    @property
    def K(self) -> int:
        return int(self.z_mm.size)


def sheet_pairs(
    assign: Mapping[int, int],
    edges: Iterable[tuple[int, int]],
    gstar: float | Mapping[tuple[int, int], float],
) -> dict[tuple[int, int], float]:
    """영역 간선을 시트 쌍 제약으로 모은다.

    ``assign``  region_id → 시트 번호 (0 이 맨 앞)
    ``edges``   (u, v): u 가 v 를 가린다
    ``gstar``   상수 하나, 또는 간선별 g*

    같은 시트 쌍에 간선이 여럿이면 가장 작은 g* 가 남는다. 같은 시트에 놓인
    간선은 제약이 없다. u 가 v 보다 뒤 시트면 가림 순서 위반이라 ValueError.
    """
    out: dict[tuple[int, int], float] = {}
    for u, v in edges:
        a, b = assign[u], assign[v]
        if a == b:
            continue
        if a > b:
            raise ValueError(
                f"edge ({u}, {v}) violates order: sheet {a} is behind sheet {b}"
            )
        g = gstar if isinstance(gstar, (int, float)) else gstar[(u, v)]
        out[(a, b)] = min(g, out.get((a, b), np.inf))
    return out


def _check_feasible(
    K: int, pairs: Mapping[tuple[int, int], float], g_min: float, T_mm: float
) -> None:
    if (K - 1) * g_min > T_mm:
        raise PlacementInfeasible(
            f"(K-1)*g_min = {(K - 1) * g_min:g} > T_mm = {T_mm:g}: "
            f"{K} sheets do not fit"
        )
    for (a, b), g in pairs.items():
        # g_min = 0 이면 아래 식이 g* = 0 을 통과시킨다. 그 쌍은 간격 0 을
        # 강제해 log 목적이 -inf 가 되므로 여기서 거른다
        if g <= 0:
            raise PlacementInfeasible(f"sheets {a}->{b}: g* = {g:g} must be > 0")
        if (b - a) * g_min > g:
            raise PlacementInfeasible(
                f"sheets {a}->{b}: (b-a)*g_min = {(b - a) * g_min:g} > g* = {g:g}"
            )


def place_sheets(
    K: int,
    pairs: Mapping[tuple[int, int], float] | None = None,
    *,
    g_min: float | None = None,
    T_mm: float | None = None,
) -> Placement:
    """K 장의 z 를 정한다. ``pairs`` 는 {(a, b): g*_ab}, a < b 인 시트 번호 쌍.

    ``g_min``, ``T_mm`` 을 생략하면 ``CFG.output`` 값을 쓴다.
    불가능하면 :class:`PlacementInfeasible`.
    """
    import cvxpy as cp

    g_min = CFG.output.g_min_mm if g_min is None else g_min
    T_mm = CFG.output.T_mm if T_mm is None else T_mm
    pairs = dict(pairs or {})

    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")
    if g_min < 0 or T_mm <= 0:
        raise ValueError(f"need g_min >= 0 and T_mm > 0, got {g_min}, {T_mm}")
    for a, b in pairs:
        if not 0 <= a < b < K:
            raise ValueError(f"pair ({a}, {b}) must satisfy 0 <= a < b < K={K}")

    _check_feasible(K, pairs, g_min, T_mm)

    if K == 1:
        return Placement(np.zeros(1), np.zeros(0), 0.0, "trivial")

    g = cp.Variable(K - 1)
    cons = [g >= g_min, cp.sum(g) <= T_mm]
    cons += [cp.sum(g[a:b]) <= gs for (a, b), gs in sorted(pairs.items())]
    prob = cp.Problem(cp.Maximize(cp.sum(cp.log(g))), cons)
    prob.solve()

    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        # 사전 검사를 통과했으면 g = g_min 이 실현 가능해다. 여기 오면 수치 문제
        raise PlacementInfeasible(f"solver status {prob.status}")

    gaps = np.asarray(g.value, dtype=float)
    if (gaps < g_min - _TOL_MM).any():
        raise PlacementInfeasible(
            f"solver returned gap {gaps.min():g} < g_min {g_min:g}"
        )
    gaps = np.maximum(gaps, g_min)
    # 클램프가 간격을 키웠으니 상한 쪽 제약을 다시 본다
    if gaps.sum() > T_mm + _TOL_MM:
        raise PlacementInfeasible(
            f"after clamping, sum of gaps {gaps.sum():g} > T_mm {T_mm:g}"
        )
    for (a, b), gs in pairs.items():
        if gaps[a:b].sum() > gs + _TOL_MM:
            raise PlacementInfeasible(
                f"after clamping, sheets {a}->{b} span {gaps[a:b].sum():g} > g* {gs:g}"
            )
    z = np.concatenate([[0.0], np.cumsum(gaps)])
    return Placement(z, gaps, float(prob.value), prob.status)
