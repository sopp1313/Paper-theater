"""배정 비용 — 영역별 · 시트별 비용표와 시트 수 고르기 (Y5-7, 제안서 3.2).

담당: 이예은 · 작업 항목: Y5-7 · 받는 쪽: 이윤교 (L6-5 Ishikawa, L6-6 비용표)

정의는 docs/assign-cost.md 가 정본이다. 여기는 그 정의를 그대로 옮긴 것이다.

    cost(sheet) = Σ_{u→v, sheet[u] = sheet[v]} w_uv        같은 시트에 놓인 가림 쌍 [px]
                + λ_d · Σ_v area_v · (d_v − c_{sheet[v]})²    깊이 왜곡

    제약  sheet[u] ≤ sheet[v]              (u 가 v 를 가린다)
          sheet[v] − sheet[u] ≤ G_uv      (간격 상한, ``assign_ilp.gap_limits``)

``c_k`` 는 시트 k 의 중심 깊이다. 같은 K 로 깊이 구간 제약 동적 계획법 비교군
(``baselines/interval_dp.py``, ``cost="depth_var"``) 을 풀어 나온 구간마다의 면적 가중 평균
깊이로 둔다. 그래서 그 비교군의 배정에 이 깊이 왜곡을 재면 비교군의 비용과 정확히 같고
(λ_d = 1 일 때), 두 방법을 같은 잣대로 잰 것이 된다.

:func:`assign_cost` 가 돌려주는 네 가지 (``unary`` · ``order`` · ``same_sheet_penalty`` ·
``max_gap``) 는 ``graph/ishikawa.py`` ``solve_ishikawa`` 의 입력과 이름 · 형식이 같다.
``graph/assign_ilp.py`` ``solve_assign`` 에는 ``unary`` · ``max_gap`` 을 그대로 넣는다
(``order`` 와 ``same_sheet_penalty`` 는 거기서 그래프의 간선과 w 로 읽는다).

시트 수
-------
K 는 미리 정하지 않는다. 중심 깊이가 K 에 따라 달라지므로 K 마다 비용표가 다르고,
K = 1 부터 올리며 풀어 총비용이 가장 낮은 K 를 고른다 (:func:`cost_curve` · :func:`best_k`).
연결성과 간격 상한 때문에 실제로 쓸 수 있는 시트가 K 보다 적으면, K 장을 다 쓴다고 보고 놓은
중심과 어긋나 깊이 왜곡이 커진다 — 곡선이 다시 오르는 지점이 「그 그림이 쓸 수 있는 시트 수」다.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from paper_theater.baselines.interval_dp import solve_interval_dp
from paper_theater.config import CFG
from paper_theater.graph.assign_ilp import gap_limits, timed_solve_assign
from paper_theater.graph.connectivity import Connectivity
from paper_theater.graph.cycles import EdgeScope, scope_graph
from paper_theater.graph.structures import RegionGraph

__all__ = [
    "AssignCost",
    "CurveRow",
    "assign_cost",
    "best_k",
    "compact_sheets",
    "cost_curve",
    "depth_unary",
    "sheet_centers",
]


def _weight(weight: float | None) -> float:
    lam = CFG.optimization.depth_distortion_weight if weight is None else weight
    if not lam >= 0:
        raise ValueError(f"weight must be >= 0, got {lam}")
    return float(lam)


def sheet_centers(graph: RegionGraph, K: int) -> list[float]:
    """시트 0..K-1 의 중심 깊이 (길이 K, 오름차순 — 시트 0 이 맨 앞이고 깊이는 클수록 멀다).

    깊이 구간 제약 동적 계획법 (``depth_var``) 이 K 장 이하로 자른 구간마다의 면적 가중 평균
    ``depth_repr`` 이다. 그 풀이가 K 보다 적은 시트를 쓰면 (정점이 K 개보다 적거나, 더 잘라도
    분산이 줄지 않을 때) 남는 뒤쪽 시트는 마지막 중심을 그대로 쓴다.
    """
    result = solve_interval_dp(graph, K, cost="depth_var")
    area = {v.region_id: float(v.area) for v in graph.vertices}
    depth = {v.region_id: float(v.depth_repr) for v in graph.vertices}
    total = [0.0] * result.n_sheets
    moment = [0.0] * result.n_sheets
    for rid in result.order:  # 줄 세운 순서로 더한다 — 같은 입력이면 같은 값
        k = result.sheet[rid]
        total[k] += area[rid]
        moment[k] += area[rid] * depth[rid]
    centers = [m / a for m, a in zip(moment, total, strict=True)]
    return centers + [centers[-1]] * (K - len(centers))


def depth_unary(
    graph: RegionGraph, K: int, *, weight: float | None = None
) -> dict[int, list[float]]:
    """영역별 · 시트별 깊이 왜곡 비용표 ``{region_id: [cost_0, …, cost_{K-1}]}``.

    ``cost_k = λ_d · area · (depth_repr − c_k)²``, ``c_k`` 는 :func:`sheet_centers`.
    ``weight`` (λ_d) 기본값은 ``CFG.optimization.depth_distortion_weight``. 값은 모두 0 이상이다.

    병합 그룹을 축약한 그래프를 넣으면 그룹은 합친 면적과 면적 가중 평균 깊이로 한 영역처럼
    센다. 그룹 안의 깊이 흩어짐은 어느 시트에 놓든 같은 상수라 뺐다.
    """
    lam = _weight(weight)
    centers = sheet_centers(graph, K)
    return {
        v.region_id: [
            lam * float(v.area) * (float(v.depth_repr) - c) ** 2 for c in centers
        ]
        for v in graph.vertices
    }


@dataclass(frozen=True)
class AssignCost:
    """배정 문제 하나의 비용 입력. ``solve_ishikawa`` 의 인자와 이름 · 형식이 같다."""

    K: int
    scope: EdgeScope
    weight: float
    """λ_d."""
    centers: tuple[float, ...]
    """시트별 중심 깊이 (길이 K)."""
    unary: dict[int, list[float]]
    """``{region_id: [K 개]}`` — 깊이 왜곡."""
    order: tuple[tuple[int, int], ...]
    """``(u, v)`` — u 가 앞. ``sheet[u] ≤ sheet[v]``. scope 범위의 살아 있는 간선 전부."""
    same_sheet_penalty: dict[tuple[int, int], float]
    """``{(u, v): w}`` — 그 쌍이 같은 시트에 놓이면 내는 값 [px]. ``order`` 와 같은 쌍."""
    max_gap: dict[tuple[int, int], int]
    """``{(u, v): G}`` — ``sheet[v] − sheet[u] ≤ G``. ``assign_ilp.gap_limits``."""

    def total(self, sheet: dict[int, int]) -> float:
        """배정 ``sheet`` 의 비용을 정의대로 센다 (제약은 보지 않는다)."""
        pair = sum(
            (
                w
                for (u, v), w in self.same_sheet_penalty.items()
                if sheet[u] == sheet[v]
            ),
            0.0,
        )
        return pair + sum((self.unary[v][sheet[v]] for v in sorted(sheet)), 0.0)


def assign_cost(
    graph: RegionGraph,
    K: int,
    scope: EdgeScope = "all",
    *,
    weight: float | None = None,
) -> AssignCost:
    """그래프와 K 에서 배정 비용 입력 한 벌을 만든다.

    ``graph`` 는 풀이에 넘기는 그래프다 (순환을 풀고 병합 그룹을 축약한 뒤). 키가 그 그래프의
    region_id 와 간선이라, 축약 전 그래프로 만들면 풀이와 맞지 않는다.
    """
    lam = _weight(weight)
    sub = scope_graph(graph, scope)
    order = tuple(sorted(sub.edges))
    return AssignCost(
        K=K,
        scope=scope,
        weight=lam,
        centers=tuple(sheet_centers(graph, K)),
        unary=depth_unary(graph, K, weight=lam),
        order=order,
        same_sheet_penalty={
            (u, v): float(graph.nx.edges[u, v]["edge"].w) for u, v in order
        },
        max_gap=gap_limits(graph, scope),
    )


@dataclass(frozen=True)
class CurveRow:
    """시트 수 K 하나에서 정수계획을 푼 결과."""

    K: int
    cost: float
    """총비용. 해를 못 찾았으면 inf."""
    pair_cost: float
    """그중 같은 시트에 놓인 가림 쌍의 w 합 [px]."""
    depth_cost: float
    """그중 깊이 왜곡 (λ_d 를 곱한 값)."""
    n_used: int
    """실제로 쓴 시트 수. 해가 없으면 0."""
    proven: bool
    lower_bound: float
    seconds: float
    sheet: dict[int, int] | None


def cost_curve(
    graph: RegionGraph,
    scope: EdgeScope = "all",
    *,
    ks: Iterable[int] | None = None,
    connectivity: Connectivity | None = None,
    weight: float | None = None,
    time_limit_s: float | None = None,
    max_vertices: int | None = None,
) -> list[CurveRow]:
    """K 마다 비용표를 만들고 정수계획으로 풀어 총비용 곡선을 낸다.

    ``ks`` 기본값은 ``1 .. CFG.max_sheets_by_thickness``. K 마다 :func:`assign_cost` 의
    ``unary`` · ``max_gap`` 과 ``connectivity`` 를 ``timed_solve_assign`` 에 넣는다.
    ``time_limit_s`` 는 K 하나당 제한이다.
    """
    if ks is None:
        ks = range(1, CFG.max_sheets_by_thickness + 1)
    rows = []
    for K in ks:
        cost = assign_cost(graph, K, scope, weight=weight)
        res, t1, t2 = timed_solve_assign(
            graph,
            K,
            scope,
            unary=cost.unary,
            max_gap=cost.max_gap,
            connectivity=connectivity,
            time_limit_s=time_limit_s,
            max_vertices=max_vertices,
        )
        if res.sheet is None:
            pair = depth = float("inf")
            used = 0
        else:
            pair = sum(
                (
                    w
                    for (u, v), w in cost.same_sheet_penalty.items()
                    if res.sheet[u] == res.sheet[v]
                ),
                0.0,
            )
            depth = res.cost - pair
            used = len(set(res.sheet.values()))
        rows.append(
            CurveRow(
                K=K,
                cost=res.cost,
                pair_cost=pair,
                depth_cost=depth,
                n_used=used,
                proven=res.proven,
                lower_bound=res.lower_bound,
                seconds=t1 + t2,
                sheet=res.sheet,
            )
        )
    return rows


def compact_sheets(sheet: Mapping[int, int]) -> dict[int, int]:
    """빈 시트를 지우고 번호를 앞으로 당긴다 (쓴 시트가 ``0..n-1`` 이 되게).

    고른 K 보다 적은 시트를 쓴 배정을 ``geometry.place`` 나 도면 쪽에 넘기기 전에 쓴다.
    영역끼리 같은 시트인지 · 앞뒤인지는 그대로라 순서와 연결성이 유지되고, 시트 차는 줄기만
    하므로 간격 상한도 유지된다. 깊이 왜곡은 번호에 매인 값이라 이 뒤에는 다시 재지 않는다.
    """
    renumber = {k: i for i, k in enumerate(sorted(set(sheet.values())))}
    return {v: renumber[k] for v, k in sorted(sheet.items())}


def best_k(rows: Iterable[CurveRow]) -> CurveRow | None:
    """총비용이 가장 낮은 행. 동률이면 K 가 작은 쪽. 해가 있는 행이 없으면 None.

    증명되지 않은 행 (``proven=False``) 도 후보다 — 그 비용은 찾은 해의 값이라 실제로 얻을 수
    있다. 다만 증명된 최솟값이라고 보고하려면 고른 행과 그보다 비용이 낮을 수 있는 행
    (``lower_bound`` 가 더 작은 행) 이 모두 증명됐는지 따로 봐야 한다.
    """
    solved = [r for r in rows if r.sheet is not None]
    return min(solved, key=lambda r: (r.cost, r.K)) if solved else None
