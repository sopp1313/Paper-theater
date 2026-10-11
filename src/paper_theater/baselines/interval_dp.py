"""깊이 구간 제약 동적 계획법 배정 — 비교군 (J5-4, 제안서 3.2).

담당: 정아람 · 작업 항목: J5-4 · 받는 쪽: 이예은 (Y6-4 비교표)

시트를 **깊이 축의 연속 구간**으로 본다. 영역을 대표 깊이(``Vertex.depth_repr``)
오름차순으로 줄 세우고, 그 줄을 K 개 이하의 연속 구간으로 자른다. 앞 구간이 앞
시트다 (깊이는 클수록 멀다 — ``pixel/depth.py``, 시트 0 이 맨 앞). 구간 분할 중
전역 최적을 동적 계획법으로 구한다 — 제안서의 「깊이 구간 제약 하에서 도달 가능한
전역 최적」이다. 이를 이기지 못하면 구간 제약을 걷어낸 의미가 없다.

구간 비용 (``cost``)
-------------------
- ``"depth_var"`` (기본) — 면적 가중 구간 내 깊이 분산
  ``Σ_시트 Σ_{v ∈ 시트} area_v · (d_v − 시트의 면적 가중 평균 깊이)²``.
  정점의 깊이 · 면적만 읽고 간선은 보지 않는다 (그래프 · 순환 처리와 독립).
  1D k-means 비교군과 목적이 같고, 이쪽은 전역 최적이 보장된다.
- ``"violated_w"`` — ``greedy_assign`` 의 ``violated_w`` 와 같은 양. 범위 안의
  살아 있는 간선 u → v 중 ``sheet[u] ≥ sheet[v]`` 인 것의 w 합 [px]. 정수계획 배정
  (``graph/assign_ilp.py``) 과 같은 목적을 구간 분할 위에서 최적화한 것이라, 둘의
  차이가 곧 「구간 제약의 대가」다. 깊이 순서와 거꾸로 된 간선(뒤 영역이 더 가까움)
  은 어떤 구간 분할로도 지킬 수 없어 상수로 들어간다. 순환이 있어도 된다.

어느 쪽을 비교표의 기준으로 쓸지는 아직 정하지 않았다 (예은과 협의).

풀이
----
정점 n, 시트 상한 K 에서 구간 비용 C(i, j) 를 n×n 표로 만들고 (분산은 누적합,
간선 비용은 2 차원 누적합), ``D_k[j] = min_{i<j} D_{k−1}[i] + C(i, j)`` 를 k = 1..K
로 채운다. O(K · n²). 비용이 같은 해가 여럿이면 시트 수가 적은 것, 그다음 자르는
자리가 앞선 것을 고른다. 깊이가 같은 정점은 region_id 순으로 줄 세운다. 그래서 같은
입력은 늘 같은 시트 맵이다.

출력
----
``assign`` (graph/assign_ilp.py) 과 같은 ``{region_id: sheet}``. 시트 번호는
``0..n_sheets−1`` 이 모두 쓰이고 깊이에 대해 단조 증가다. 그대로 ``place`` ·
``metrics`` 에 넘긴다.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

from paper_theater.graph.cycles import EdgeScope, scope_graph
from paper_theater.graph.structures import RegionGraph

__all__ = ["IntervalCost", "IntervalDPResult", "interval_cost", "interval_dp", "solve_interval_dp"]

IntervalCost = Literal["depth_var", "violated_w"]
COSTS: tuple[IntervalCost, ...] = ("depth_var", "violated_w")

_TIE_TOL = 1e-12
"""시트 수를 고를 때 동률로 보는 상대 차."""


@dataclass(frozen=True)
class IntervalDPResult:
    sheet: dict[int, int]
    """region_id → 시트 번호. 0 이 맨 앞."""
    n_sheets: int
    cost: float
    """``interval_cost(graph, sheet, scope, cost)`` 와 같은 값."""
    order: tuple[int, ...]
    """깊이 오름차순으로 줄 세운 region_id. 시트는 이 줄의 연속 구간이다."""


def _order(graph: RegionGraph) -> list[int]:
    return [v.region_id for v in sorted(graph.vertices, key=lambda v: (v.depth_repr, v.region_id))]


def _depth_var_table(graph: RegionGraph, order: list[int]) -> np.ndarray:
    """C[i, j] = 줄의 [i, j) 구간의 면적 가중 깊이 제곱 오차 합."""
    vs = {v.region_id: v for v in graph.vertices}
    w = np.array([float(vs[r].area) for r in order])
    d = np.array([float(vs[r].depth_repr) for r in order])
    sw, swd, swd2 = (np.concatenate(([0.0], np.cumsum(x))) for x in (w, w * d, w * d * d))
    W = sw[None, :] - sw[:, None]
    WD = swd[None, :] - swd[:, None]
    WD2 = swd2[None, :] - swd2[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(W > 0, WD2 - WD * WD / W, 0.0)
    # 누적합 차의 반올림으로 음수가 조금 나올 수 있다
    return np.maximum(c, 0.0)


def _violated_w_table(
    graph: RegionGraph, order: list[int], scope: EdgeScope
) -> tuple[np.ndarray, float]:
    """C[i, j] = 줄의 [i, j) 구간 안에 두 끝이 모두 있는 정방향 간선의 w 합, 그리고 역방향 상수."""
    n = len(order)
    pos = {r: i for i, r in enumerate(order)}
    sub = scope_graph(graph, scope)
    m = np.zeros((n, n))
    backward = 0.0
    for u, v in sub.edges:
        w = float(graph.nx.edges[u, v]["edge"].w)
        if pos[u] < pos[v]:
            m[pos[u], pos[v]] += w
        else:
            backward += w
    # S[a, b] = Σ m[p, q] for p ≥ a, q < b. 구간 [i, j) 안의 간선은 p ≥ i, q < j (p < q 는 저절로)
    s = np.zeros((n + 1, n + 1))
    s[:n, 1:] = np.cumsum(np.cumsum(m[::-1], axis=0)[::-1], axis=1)
    return s, backward


def _partition(c: np.ndarray, k_max: int) -> tuple[float, list[int]]:
    """C 표로 [0, n) 을 k_max 개 이하 구간으로 자른다. (비용, 구간 시작 위치들)."""
    n = c.shape[0] - 1
    k_max = min(k_max, n)
    inf = np.inf
    # d[k][j]: 앞 j 개를 정확히 k 개 구간으로 자른 최소 비용, arg[k][j]: 마지막 구간의 시작
    d = np.full((k_max + 1, n + 1), inf)
    arg = np.zeros((k_max + 1, n + 1), dtype=np.int64)
    d[0, 0] = 0.0
    lower = np.tril(np.ones((n + 1, n + 1), dtype=bool))  # i ≥ j 는 빈 구간이라 막는다
    for k in range(1, k_max + 1):
        cand = d[k - 1][:, None] + c
        cand[lower] = inf
        arg[k] = np.argmin(cand, axis=0)  # 동률은 앞선 i
        d[k] = cand[arg[k], np.arange(n + 1)]
    # 동률은 시트 수가 적은 쪽. 같은 비용을 다른 순서로 더한 반올림 차는 동률로 본다
    last = d[1:, n]
    best = float(last.min())
    best_k = int(np.flatnonzero(last <= best + _TIE_TOL * max(1.0, abs(best)))[0]) + 1
    starts, j = [], n
    for k in range(best_k, 0, -1):
        i = int(arg[k, j])
        starts.append(i)
        j = i
    return float(d[best_k, n]), starts[::-1]


def solve_interval_dp(
    graph: RegionGraph,
    K: int,
    scope: EdgeScope = "all",
    *,
    cost: IntervalCost = "depth_var",
) -> IntervalDPResult:
    """깊이 구간 분할의 전역 최적 배정.

    입력
        graph: 영역 그래프. ``depth_var`` 는 정점의 ``depth_repr`` · ``area`` 만,
            ``violated_w`` 는 거기에 ``scope`` 범위의 살아 있는 간선 w 를 읽는다.
            고치지 않는다.
        K: 시트 수 상한. 정점 수보다 크면 정점 수로 줄인다. 제안 방법과 비교할 때는
            같은 K 를 넘긴다.
        scope: ``violated_w`` 에서 쓸 간선 범위. ``depth_var`` 에서는 쓰지 않는다.
        cost: 구간 비용. 모듈 설명 참조.

    오류
        ValueError: 정점이 없을 때, K < 1 일 때, ``cost`` 나 ``scope`` 를 모를 때.
    """
    if cost not in COSTS:
        raise ValueError(f"cost must be one of {COSTS}, got {cost!r}")
    if scope not in ("adj", "all"):
        raise ValueError(f"scope must be 'adj' or 'all', got {scope!r}")
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")
    order = _order(graph)
    if not order:
        raise ValueError("graph has no vertices")

    if cost == "depth_var":
        table, const = _depth_var_table(graph, order), 0.0
    else:
        table, const = _violated_w_table(graph, order, scope)
    total, starts = _partition(table, K)

    sheet: dict[int, int] = {}
    bounds = starts + [len(order)]
    for k in range(len(starts)):
        for r in order[bounds[k] : bounds[k + 1]]:
            sheet[r] = k
    return IntervalDPResult(
        sheet=dict(sorted(sheet.items())),
        n_sheets=len(starts),
        cost=total + const,
        order=tuple(order),
    )


def interval_dp(
    graph: RegionGraph,
    K: int,
    scope: EdgeScope = "all",
    *,
    cost: IntervalCost = "depth_var",
) -> dict[int, int]:
    """:func:`solve_interval_dp` 의 시트 맵만 꺼내는 얇은 래퍼. ``assign`` 과 같은 모양."""
    return solve_interval_dp(graph, K, scope, cost=cost).sheet


def interval_cost(
    graph: RegionGraph,
    sheet: Mapping[int, int],
    scope: EdgeScope = "all",
    cost: IntervalCost = "depth_var",
) -> float:
    """임의의 시트 맵의 비용을 정의대로 잰다. 다른 비교군과 같은 잣대로 비교할 때 쓴다."""
    if cost not in COSTS:
        raise ValueError(f"cost must be one of {COSTS}, got {cost!r}")
    if cost == "violated_w":
        sub = scope_graph(graph, scope)
        return float(
            sum(
                graph.nx.edges[u, v]["edge"].w
                for u, v in sub.edges
                if sheet[u] >= sheet[v]
            )
        )
    groups: dict[int, list[tuple[float, float]]] = {}
    for v in graph.vertices:
        groups.setdefault(sheet[v.region_id], []).append((float(v.area), float(v.depth_repr)))
    total = 0.0
    for members in groups.values():
        w = np.array([a for a, _ in members])
        d = np.array([x for _, x in members])
        mean = float((w * d).sum() / w.sum())
        total += float((w * (d - mean) ** 2).sum())
    return total
