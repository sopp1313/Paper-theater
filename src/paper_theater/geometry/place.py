"""시트 z 배치 — 볼록 최적화 (제안서 3.3).

담당: 정아람 · 작업 항목: J2-5 ~ J2-8 (Y1-5 와 함께)

정식화
------
시트 0..K-1 을 앞(관람자 쪽)부터 뒤로 놓는다. 간격 ``g_k = z_{k+1} - z_k``.

    maximize    Σ_k log g_k
    subject to  g_k ≥ g_min                       (탭·슬롯 두께)
                z_b − z_a ≤ g*_ab   (a < b)       (쌍별 노출 상한 — 인접 가림 간선이 있는 쌍만)
                g_k ≤ g*            (빈 간격)     (위 쌍이 하나도 걸치지 않는 간격)
                Σ_k g_k ≤ T_mm                    (상자 두께)

``z_0 = 0`` 으로 평행이동 자유도를 없앤다. ``z_b − z_a`` 는 a..b-1 간격의 합이다.

빈 간격 상한은 ``place`` 가 ``cap_free_gaps`` 로 건다. 없으면 ``Σ log g`` 가 남은 상자
두께를 그 간격에 전부 몰아준다 — p035 (v3 배정) 의 시트 2→3 이 50 mm 까지 갔다
(docs/pipeline-interfaces.md 3-8). ``place_sheets`` 는 받은 쌍만 지킨다.

log 목적은 간격이 0 으로 붕괴하지 않게 하는 장벽이기도 하다. ``g_min = 0`` 을
줘도 해는 양수 간격이다.

g*_ab 는 원래 허용 노출 E 에서 이분 탐색으로 정한다 (``CFG.placement.
allowed_exposure_mm2``, 아직 TBD). 그 전까지는 4주차 실측 전역 상수
``CFG.placement.gstar_mm`` (7 mm) 를 모든 쌍에 쓴다.

불가능 판정 (J2-8)
-----------------
솔버를 부르기 전에 두 가지를 먼저 본다. 둘 다 g_k = g_min 으로 두어도 안 되는
경우라, 솔버의 "infeasible" 보다 원인을 정확히 말할 수 있다.

- ``(K-1)·g_min > T_mm``          — 시트가 상자에 안 들어간다
- ``(b-a)·g_min > g*_ab``         — 그 쌍은 최소 간격만으로도 상한을 넘는다
- ``g*_ab ≤ 0``                   — g_min = 0 일 때 위 식이 놓치는 경우. 간격 0 을 강제한다

위를 통과하면 양수 간격의 실현 가능해가 있으므로, 남은 실패는 수치 문제다.

인터페이스 (C-2)
----------------
팀원이 부르는 입구는 ``place(assignment, graph, consts) -> {sheet: z_mm}`` 이다.
지금은 **잠정 구현**이다 — g* 가 전역 상수라 쌍별 상한이 모두 같다. 쌍별 g*_ij 가
와도 시그니처와 오류 조건은 유지한다.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from paper_theater.config import CFG, Config
from paper_theater.graph.cycles import EdgeScope, scope_graph
from paper_theater.graph.structures import RegionGraph

__all__ = [
    "Placement",
    "PlacementInfeasible",
    "place",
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


def cap_free_gaps(
    K: int, pairs: Mapping[tuple[int, int], float], gstar: float
) -> dict[tuple[int, int], float]:
    """어느 쌍 (a, b) 도 걸치지 않는 간격 k → k+1 에 ``(k, k+1): gstar`` 를 더한다.

    쌍 (a, b) 는 a ≤ k < b 인 간격 k 를 걸친다. 걸친 간격은 이미 그 쌍의 g* 로
    묶여 있으므로 건드리지 않는다. 입력은 바뀌지 않는다.
    """
    out = dict(pairs)
    for k in range(K - 1):
        if not any(a <= k < b for a, b in pairs):
            out[(k, k + 1)] = gstar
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


def place(
    assignment: Mapping[int, int],
    graph: RegionGraph,
    consts: Config | None = None,
    *,
    scope: EdgeScope = "all",
) -> dict[int, float]:
    """시트별 z [mm]. 인접 가림 간선이 있는 시트 쌍마다 간격 상한 g* 를 건다.

    비인접 간선은 공유 경계가 없어 노출 띠가 생기지 않으므로 g* 를 걸지 않고 순서만 검사한다
    (``docs/assign-cost.md`` 「제약」, 배정 쪽 ``assign_ilp.gap_limits`` 와 같은 규칙).
    그런 쌍이 하나도 걸치지 않는 간격에도 같은 g* 를 건다 (``cap_free_gaps``).

    입력
        assignment: region_id → 시트 번호. 0 이 맨 앞. ``assign`` 의 출력 그대로.
        graph: 배정에 쓴 영역 그래프. 살아 있는 간선 u → v ("u 가 앞") 이
            시트 쌍 제약이 된다. 삭제 간선과 방향 미정 쌍은 쓰지 않는다.
        consts: ``output.T_mm``, ``output.g_min_mm``, ``placement.gstar_mm`` 을
            읽는다. 생략하면 ``CFG``.
        scope: 제약으로 쓸 간선 범위 (``cycles.scope_graph``). 배정을 낸 scope 와
            같아야 한다. ``"adj"`` 배정은 비인접 간선을 지키지 않으므로 ``"all"``
            로 부르면 그 간선에서 순서 위반 ValueError 가 난다.

    출력
        시트 번호 → z [mm]. 키는 ``0..K-1`` 전부 (K = 가장 큰 시트 번호 + 1,
        영역이 없는 시트도 포함). ``z[0] = 0``. 웹 ``place.json`` 의 ``sheetZ`` 와 같다.

    보장
        - 이웃 시트 간격 ≥ ``g_min_mm``, ``z[K-1] ≤ T_mm``.
        - 인접 간선 u → v 가 있는 시트 쌍 a < b 마다 ``z[b] − z[a] ≤ gstar_mm``. 비인접 간선 쌍에는 상한이 없다.
        - 그런 쌍이 하나도 걸치지 않는 간격 k 는 ``z[k+1] − z[k] ≤ gstar_mm``.
        - 입력은 바뀌지 않는다.

    오류
        PlacementInfeasible: 시트가 상자에 안 들어가거나 (``(K-1)·g_min > T_mm``),
            인접 가림 간선이 시트를 건너뛰어 ``(b−a)·g_min > gstar_mm`` 일 때.
        ValueError: 배정이 비었거나, 시트 번호가 음수이거나, 그래프 정점이
            배정에 없거나, 간선 u → v 가 ``sheet[u] > sheet[v]`` 일 때.
    """
    consts = CFG if consts is None else consts
    if not assignment:
        raise ValueError("assignment is empty")
    if min(assignment.values()) < 0:
        raise ValueError(f"sheet numbers must be >= 0, got {min(assignment.values())}")
    missing = [v.region_id for v in graph.vertices if v.region_id not in assignment]
    if missing:
        raise ValueError(f"regions {missing} have no sheet")

    gstar = float(consts.placement.gstar_mm)
    live = list(scope_graph(graph, scope).edges)
    sheet_pairs(assignment, live, gstar)  # 순서 검사 — 비인접 간선 포함 scope 전부
    adj = [(u, v) for u, v in live if graph.nx.edges[u, v]["edge"].type == "adj"]
    K = max(assignment.values()) + 1
    pairs = cap_free_gaps(K, sheet_pairs(assignment, adj, gstar), gstar)
    p = place_sheets(K, pairs, g_min=consts.output.g_min_mm, T_mm=consts.output.T_mm)
    return {k: float(z) for k, z in enumerate(p.z_mm)}
