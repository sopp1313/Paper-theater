"""정수계획 시트 배정 — 연결성 제외 (Y4-6 · Y5 목적 확장, 제안서 3.2).

담당: 이예은 · 작업 항목: Y4-6, Y5-1 (목적 확장)

순환 처리 (``acyclic``) 뒤의 DAG 에서 시트 배정의 정확해를 python-mip + CBC 로 구한다.
시트는 ``0..K-1`` 이고 0 이 맨 앞이다.

정식화
------
- 변수: ``x[v,k]`` (정점 v 가 시트 k), 누적 ``y[v,k] = Σ_{j≤k} x[v,j]`` (v 가 시트 k 이내).
  정점마다 시트 하나.
- 순서: 살아 있는 간선 u → v 마다 모든 k 에 ``y[u,k] ≥ y[v,k]``, 즉 ``sheet[u] ≤ sheet[v]``.
  뒤집힘은 금지하고 같은 시트는 허용한다 (이전 더미의 ``<`` 보장이 ``≤`` 로 바뀌었다).
- 목적: ``min Σ w_uv · (1 − sep_uv)``. ``sep_uv`` 는 이진이고
  ``sep_uv ≤ Σ_k (y[u,k] − y[v,k]) = sheet[v] − sheet[u]`` 라 ``sheet[u] < sheet[v]`` 일 때만
  1 이 될 수 있다. 같은 시트에 놓인 가림 쌍의 w 합이고 ``greedy_assign`` 의 ``violated_w``
  (``metrics.separation`` 이 같은 시트를 못 지킨 것으로 세는 규칙) 와 같은 양이다.
- 삭제된 간선과 방향 미정 쌍은 제약에도 목적에도 넣지 않는다 (``scope_graph`` 가 거른다).
- 단항 비용 (선택, ``unary``): 목적에 ``Σ_v unary[v][sheet[v]]`` 를 더한다. 영역별 · 시트별 비용표이고
  값의 정의 (깊이 왜곡 등) 는 부르는 쪽이 정한다. 0 이상이어야 한다.
- 간격 상한 (선택, ``max_gap``): 살아 있는 간선 u → v 에 ``sheet[v] − sheet[u] ≤ G``.
  ``geometry.place`` 의 ``(b − a)·g_min ≤ g*`` 에 맞춘 값은 :func:`gap_limits` 가 만든다.
- ``unary`` · ``max_gap`` 의 이름과 형식은 ``graph/ishikawa.py`` ``solve_ishikawa`` 와 같다. 같은 사전을
  양쪽에 넣으면 같은 문제다 (거기의 ``same_sheet_penalty`` 가 여기서는 간선의 w 다).
- 연결성 절단면, 최소 폭, 지지 비용, 분절 항은 이번 범위 밖이다.

입력
----
``scope_graph(graph, scope)`` 가 DAG 여야 한다. 병합 그룹이 남은 그래프는
``acyclic.contract_merge_groups`` 로 축약해서 넘기고, 결과 시트 맵은 :func:`expand_sheet`
로 축약 전 그래프의 id 로 펼친다. 축약하지 않고 받으면 그룹 내부 간선의 w 가 cost 에 상수로
들어가는데, 그 비용은 ``resolve_cycles`` 가 ``merge_cost`` 로 따로 센다 (이중 계산).

그리디와 비교 (``metrics.optimality_gap``)
-----------------------------------------
``scope_graph`` 가 DAG 인 그래프에서 같은 ``scope`` 와 ``k_max = K`` 로 ``greedy_assign`` 을
부르면 그리디 해 (``min(level, K-1)`` 접기) 도 ``sheet[u] ≤ sheet[v]`` 를 지켜 이 정수계획의
실행 가능 영역 안에 있다. 그래서 ``C* ≤ c_greedy`` 다. 순환이 남은 그래프를 그리디에 넣으면
뒤집힌 간선 때문에 ``c_greedy < C*`` 가 될 수 있어 비교하지 않는다.

2 단계 풀이와 결정성
------------------
1 단계에서 최소 cost ``C*`` 를 구하고, 증명됐으면 2 단계에서 ``cost ≤ C* + tol`` 로 고정한
뒤 ``Σ_v sheet[v]`` 를 최소화한다. 동률인 해 중 시트 번호가 가장 앞선 것을 고르는 규칙이라
DAG 에서 K 가 충분하면 ``bounds.earliest_levels`` 와 같은 해가 나온다. 정점 · 간선은
id 오름차순으로 모델에 넣고, 스레드 1 · 시드 고정 (``CFG.optimization``) 이라 시간 제한에
걸리지 않는 한 같은 입력은 같은 시트 맵이다. 시간 제한은 두 단계 합이다. 1 단계가 증명하지
못했으면 2 단계는 건너뛴다.
"""

from __future__ import annotations

import itertools
import math
import numbers
import time
from collections.abc import Iterable, Mapping, Sequence

import mip

from paper_theater.config import CFG
from paper_theater.graph.bounds import min_sheets
from paper_theater.graph.cycles import EdgeScope, is_dag, scope_graph
from paper_theater.graph.structures import RegionGraph
from paper_theater.metrics.optimality_gap import ExactSolveResult

__all__ = [
    "assign",
    "expand_sheet",
    "gap_limits",
    "solve_assign",
    "timed_solve_assign",
]

Edges = list[tuple[int, int, float]]
Unary = Mapping[int, Sequence[float]]
Gaps = Mapping[tuple[int, int], int]


def _cost(edges: Edges, sheet: Mapping[int, int], unary: Unary | None = None) -> float:
    """같은 시트에 놓인 간선의 w 합 (+ 단항 비용). 순서가 고정이라 같은 시트 맵이면 같은 값이다."""
    pair = sum((w for u, v, w in edges if sheet[u] == sheet[v]), 0.0)
    if unary is None:
        return pair
    return pair + sum((unary[v][sheet[v]] for v in sorted(sheet)), 0.0)


def _feasible(edges: Edges, gaps: Gaps, sheet: Mapping[int, int]) -> bool:
    """순서 ``sheet[u] ≤ sheet[v]`` 와 간격 상한을 모두 지키는지."""
    return all(sheet[u] <= sheet[v] for u, v, _ in edges) and all(
        sheet[v] - sheet[u] <= g for (u, v), g in gaps.items()
    )


def _check_unary(ids: list[int], unary: Unary, K: int) -> dict[int, list[float]]:
    missing = [v for v in ids if v not in unary]
    if missing:
        raise ValueError(f"unary lacks vertices {missing}")
    unknown = sorted(set(unary) - set(ids))
    if unknown:
        raise ValueError(f"unary has unknown vertices {unknown}")
    out: dict[int, list[float]] = {}
    for v in ids:
        row = [float(c) for c in unary[v]]
        if len(row) != K:
            raise ValueError(f"unary[{v}] has {len(row)} costs, expected K = {K}")
        if not all(math.isfinite(c) and c >= 0.0 for c in row):
            raise ValueError(f"unary[{v}] must be finite and >= 0, got {row}")
        out[v] = row
    return out


def _check_gaps(edges: Edges, max_gap: Gaps) -> dict[tuple[int, int], int]:
    live = {(u, v) for u, v, _ in edges}
    out: dict[tuple[int, int], int] = {}
    for pair in sorted(max_gap):
        g = max_gap[pair]
        if pair not in live:
            raise ValueError(f"max_gap pair {pair} is not a live edge in scope")
        if isinstance(g, bool) or not isinstance(g, numbers.Integral) or g < 0:
            raise ValueError(f"max_gap[{pair}] must be an integer >= 0, got {g!r}")
        out[pair] = int(g)
    return out


def gap_limits(
    graph: RegionGraph,
    scope: EdgeScope = "all",
    *,
    gstar_mm: float | None = None,
    g_min_mm: float | None = None,
) -> dict[tuple[int, int], int]:
    """``geometry.place`` 가 받아들이는 시트 차 상한을 ``max_gap`` 형식으로 만든다.

    ``place`` 는 scope 범위의 살아 있는 간선 **전부** (인접 · 비인접) 에 ``(b − a)·g_min ≤ g*`` 를
    요구한다. 그래서 그 간선마다 ``G = (G·g_min ≤ g* 인 가장 큰 정수)`` 를 준다 (지금 값으로
    7 mm · 3 mm 라 2). ``solve_assign`` 과 ``solve_ishikawa`` 에 같은 사전을 넣는다.

    ``graph`` 는 풀이에 넘기는 그래프 (축약했으면 축약 후) 여야 키가 맞는다. 기본값은
    ``CFG.placement.gstar_mm`` 과 ``CFG.output.g_min_mm`` 이다. ``g_min = 0`` 이면 상한이 없어
    빈 사전이다. g* 가 쌍별로 오면 이 함수를 그 값으로 바꾼다 (``place`` 도 지금은 전역 상수다).
    """
    gstar = CFG.placement.gstar_mm if gstar_mm is None else gstar_mm
    g_min = CFG.output.g_min_mm if g_min_mm is None else g_min_mm
    if not gstar > 0:
        raise ValueError(f"gstar_mm must be > 0, got {gstar}")
    if not g_min >= 0:
        raise ValueError(f"g_min_mm must be >= 0, got {g_min}")
    if g_min == 0:
        return {}
    g = int(gstar // g_min)
    while (g + 1) * g_min <= gstar:  # 나눗셈 오차 보정. place 와 같은 비교식을 쓴다
        g += 1
    while g > 0 and g * g_min > gstar:
        g -= 1
    return {(u, v): g for u, v in sorted(scope_graph(graph, scope).edges)}


def _model(
    ids: list[int],
    edges: Edges,
    k: int,
    *,
    unary: Unary | None,
    gaps: Gaps,
    cap: float | None,
):
    """공통 제약 (정점마다 시트 하나, 순서, 간격 상한, sep) 이 든 모델. cost 식도 함께 돌려준다.

    cap 이 있으면 ``cost ≤ cap`` 을 더한다 (2 단계).
    """
    opt = CFG.optimization
    m = mip.Model(sense=mip.MINIMIZE, solver_name=mip.CBC)
    m.verbose = 0
    m.threads = opt.exact_solve_threads
    m.seed = opt.exact_solve_seed
    m.max_mip_gap = opt.exact_solve_mip_gap

    x = {(v, j): m.add_var(var_type=mip.BINARY) for v in ids for j in range(k)}

    def y(v: int, j: int):
        return mip.xsum(x[v, i] for i in range(j + 1))

    for v in ids:
        m += mip.xsum(x[v, j] for j in range(k)) == 1
    for u, v, _ in edges:
        for j in range(k - 1):  # j = k-1 은 양변이 1 이라 자명하다
            m += y(u, j) >= y(v, j)
    for (u, v), g in gaps.items():
        if g < k - 1:  # 그 이상이면 시트 차가 넘을 수 없다
            # Σ_j (y[u,j] − y[v,j]) = sheet[v] − sheet[u]. j = k-1 항은 0 이라 뺀다
            m += mip.xsum(y(u, j) - y(v, j) for j in range(k - 1)) <= g
    sep = [m.add_var(var_type=mip.BINARY) for _ in edges]
    for s, (u, v, _) in zip(sep, edges):
        m += s <= mip.xsum(y(u, j) - y(v, j) for j in range(k))
    cost = mip.xsum(w - w * s for s, (_, _, w) in zip(sep, edges))
    if unary is not None:
        cost = cost + mip.xsum(unary[v][j] * x[v, j] for v in ids for j in range(k))
    if cap is not None:
        m += cost <= cap
    return m, x, cost


def _read(ids: list[int], x, k: int) -> dict[int, int]:
    return {v: max(range(k), key=lambda j: x[v, j].x) for v in ids}


def _unsolved() -> ExactSolveResult:
    return ExactSolveResult(cost=math.inf, lower_bound=0.0, proven=False, sheet=None)


def timed_solve_assign(
    graph: RegionGraph,
    K: int,
    scope: EdgeScope = "all",
    *,
    unary: Unary | None = None,
    max_gap: Gaps | None = None,
    time_limit_s: float | None = None,
    max_vertices: int | None = None,
) -> tuple[ExactSolveResult, float, float]:
    """:func:`solve_assign` 와 1 단계 · 2 단계 풀이 시간 [s] (``time.perf_counter``).

    2 단계를 하지 않았으면 (증명 실패, 시간 소진, 자명한 입력) 그 시간은 0 이다. 모델을
    만드는 시간은 해당 단계에 들어간다.
    """
    opt = CFG.optimization
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")
    limit = opt.exact_solve_timeout_s if time_limit_s is None else time_limit_s
    if not limit > 0:
        raise ValueError(f"time_limit_s must be > 0, got {limit}")
    cap_n = opt.exact_solve_max_vertices if max_vertices is None else max_vertices

    sub = scope_graph(graph, scope)
    if not is_dag(sub):
        raise ValueError(
            "live edges in scope contain a cycle: resolve_cycles → contract_merge_groups first"
        )
    ids = sorted(sub.nodes)
    edges: Edges = [
        (u, v, graph.nx.edges[u, v]["edge"].w) for u, v in sorted(sub.edges)
    ]
    costs = None if unary is None else _check_unary(ids, unary, K)
    gaps = {} if max_gap is None else _check_gaps(edges, max_gap)
    if len(sub) > cap_n:
        return _unsolved(), 0.0, 0.0
    if not edges and costs is None:  # 제약도 목적도 없다 — 모두 맨 앞 시트
        sheet = {v: 0 for v in ids}
        return ExactSolveResult(0.0, 0.0, True, sheet), 0.0, 0.0

    # K_eff: 최장 경로 + 1 장을 넘는 시트는 cost 를 줄이지 못한다 (DAG 면 그만큼으로 cost 0).
    # 이 축소는 목적이 「같은 시트 w 합」뿐이고 간격 상한이 없을 때만 성립한다. 단항 비용이 있으면
    # 시트를 더 써서 비용을 줄일 수 있고, 간격 상한이 있으면 cost 0 이 보장되지 않으므로 K 를
    # 그대로 쓴다. 연결성 제약이 들어올 때도 K 를 그대로 써야 한다 (docs/constants.md).
    k = K if (costs is not None or gaps) else min(K, min_sheets(sub))

    t0 = time.perf_counter()
    m1, x1, cost1 = _model(ids, edges, k, unary=costs, gaps=gaps, cap=None)
    m1.objective = mip.minimize(cost1)
    status = m1.optimize(max_seconds=limit)
    t1 = time.perf_counter() - t0

    if status == mip.OptimizationStatus.OPTIMAL:
        proven = True
    elif status in (
        mip.OptimizationStatus.FEASIBLE,
        mip.OptimizationStatus.NO_SOLUTION_FOUND,
    ):
        proven = False
    else:
        raise RuntimeError(
            f"CBC returned {status.name} on a problem that is always feasible"
        )
    # 해가 없을 때 CBC 하한은 아주 큰 값이다. 모두 시트 0 에 둔 해 (순서 · 간격 상한을 늘 지킨다)
    # 의 cost 가 늘 실행 가능하니 C* 는 그 이하이고, 하한도 그 이하로 자른다
    all_front = _cost(edges, {v: 0 for v in ids}, costs)
    bound = min(max(0.0, float(m1.objective_bound)), all_front)
    if m1.num_solutions == 0:
        return ExactSolveResult(math.inf, bound, False, None), t1, 0.0

    sheet = _read(ids, x1, k)
    cost = _cost(edges, sheet, costs)

    t2 = 0.0
    remaining = limit - t1
    if proven and remaining > 0:
        t0 = time.perf_counter()
        # 허용 오차가 「한 번 움직여 생기는 가장 작은 비용 변화」의 절반을 넘으면 그 변화를 일으켜도
        # 제약이 지켜져 최적이 아닌 해가 proven 으로 나간다. 변화의 단위는 양수 w (간선 하나를
        # 같은 시트로 당김) 와 한 영역의 단항 비용 사이의 양수 차 (그 영역을 다른 시트로 옮김) 다.
        # 0 은 비용에 영향이 없어 뺀다
        steps = [w for _, _, w in edges if w > 0]
        if costs is not None:
            for row in costs.values():
                levels = sorted(set(row))
                steps.extend(b - a for a, b in itertools.pairwise(levels))
        tol = opt.exact_solve_stage2_tol
        if steps:
            tol = min(tol, min(steps) / 2)
        m2, x2, _ = _model(ids, edges, k, unary=costs, gaps=gaps, cap=cost + tol)
        m2.objective = mip.minimize(
            mip.xsum(j * x2[v, j] for v in ids for j in range(k))
        )
        m2.start = [
            (x2[v, j], 1.0 if sheet[v] == j else 0.0) for v in ids for j in range(k)
        ]
        status2 = m2.optimize(max_seconds=remaining)
        t2 = time.perf_counter() - t0
        if m2.num_solutions > 0 and status2 in (
            mip.OptimizationStatus.OPTIMAL,
            mip.OptimizationStatus.FEASIBLE,
        ):
            sheet2 = _read(ids, x2, k)
            cost2 = _cost(edges, sheet2, costs)
            if _feasible(edges, gaps, sheet2) and cost2 <= cost + tol:
                sheet, cost = sheet2, cost2

    lower = cost if proven else min(bound, cost)
    return ExactSolveResult(cost, lower, proven, sheet), t1, t2


def solve_assign(
    graph: RegionGraph,
    K: int,
    scope: EdgeScope = "all",
    *,
    unary: Unary | None = None,
    max_gap: Gaps | None = None,
    time_limit_s: float | None = None,
    max_vertices: int | None = None,
) -> ExactSolveResult:
    """K 장 안에서 같은 시트에 놓인 가림 쌍의 w 합 (+ 단항 비용) 을 최소화하는 정확해.

    정식화는 모듈 설명.

    입력
        graph: ``scope_graph(graph, scope)`` 가 DAG 인 영역 그래프. 병합 그룹이 남았으면
            ``contract_merge_groups`` 로 축약해서 넘긴다. 삭제 간선과 방향 미정 쌍은 쓰지 않는다.
        K: 쓸 수 있는 시트 수 (>= 1). 필요한 시트 수보다 작아도 해를 낸다.
        scope: 쓸 간선 범위. ``greedy_assign`` 과 비교하려면 같은 값 (과 ``k_max = K``) 을 쓴다.
        unary: ``{region_id: [cost_0, …, cost_{K-1}]}``. 그래프의 모든 정점이 있어야 하고 길이는
            K, 값은 유한하고 0 이상. 없으면 단항 비용 0.
        max_gap: ``{(u, v): G}``. ``sheet[v] − sheet[u] ≤ G``. ``(u, v)`` 는 scope 범위의 살아 있는
            간선이어야 하고 G 는 0 이상의 정수. 없으면 제약 없음. :func:`gap_limits` 참조.
        time_limit_s: 두 단계 합 시간 제한 [s]. 기본은 ``CFG.optimization.exact_solve_timeout_s``.
        max_vertices: 정확해를 시도하는 정점 수 상한. 기본은
            ``CFG.optimization.exact_solve_max_vertices``. 규모 측정에서 넘겨 쓴다.

    출력
        ``ExactSolveResult(cost, lower_bound, proven, sheet)``. ``sheet`` 는 scope 그래프의
        region_id → 시트 번호 (0 이 맨 앞, ``[0, K)`` 안). 시간 초과면 찾은 해와 하한을 그대로
        돌려주고 ``proven=False`` 다. 해를 못 찾았거나 정점 수가 상한을 넘으면 ``cost=inf``,
        ``sheet=None``, ``proven=False``.

    보장
        - 살아 있는 간선 u → v 마다 ``sheet[u] ≤ sheet[v]``, ``max_gap`` 이 있는 쌍은 그 상한 이내.
        - ``cost`` 는 시트 맵에서 다시 합산한 값이다 (같은 시트 w 합 + 단항 비용).
        - 입력 그래프는 바뀌지 않는다.

    오류
        ValueError: K < 1, time_limit_s <= 0, scope 범위의 순환, 맞지 않는 ``unary`` · ``max_gap``
            (빠지거나 모르는 정점, 길이 ≠ K, 음수 · 무한, 간선이 아닌 쌍, 음수 · 비정수 간격).
    """
    return timed_solve_assign(
        graph,
        K,
        scope,
        unary=unary,
        max_gap=max_gap,
        time_limit_s=time_limit_s,
        max_vertices=max_vertices,
    )[0]


def assign(
    graph: RegionGraph,
    K: int,
    scope: EdgeScope = "all",
    *,
    unary: Unary | None = None,
    max_gap: Gaps | None = None,
    time_limit_s: float | None = None,
    max_vertices: int | None = None,
) -> dict[int, int]:
    """:func:`solve_assign` 의 시트 맵만 꺼내는 얇은 래퍼.

    오류
        ValueError: :func:`solve_assign` 의 오류, 또는 해가 없을 때 (정점 수 상한 초과 ·
            시간 제한 안에 해를 못 찾음).
    """
    res = solve_assign(
        graph,
        K,
        scope,
        unary=unary,
        max_gap=max_gap,
        time_limit_s=time_limit_s,
        max_vertices=max_vertices,
    )
    if res.sheet is None:
        raise ValueError(
            "no assignment found: too many vertices or time limit too short"
        )
    return res.sheet


def expand_sheet(
    original: RegionGraph,
    merge_groups: Iterable[Iterable[int]],
    sheet: Mapping[int, int],
) -> dict[int, int]:
    """축약 그래프의 시트 맵을 축약 전 그래프의 모든 region_id 로 펼친다.

    ``contract_merge_groups(original, merge_groups)`` 를 푼 ``sheet`` 를 받는다. 병합 그룹의
    구성원은 그룹 대표 (최솟값 id, 축약이 쓴 id) 의 시트를 함께 갖는다. 그룹에 들지 않은
    정점은 그대로다. 결과는 ``metrics.separation`` 에 원래 그래프와 함께 넣을 수 있다.

    오류
        ValueError: 그룹이 겹치거나 모르는 정점이 있을 때, ``sheet`` 가 축약 후 id 를 덮지
            못할 때.
    """
    rep = {v.region_id: v.region_id for v in original.vertices}
    seen: set[int] = set()
    for group in merge_groups:
        members = sorted(set(group))
        for rid in members:
            if rid not in rep:
                raise ValueError(f"unknown vertex {rid}")
        if seen.intersection(members):
            raise ValueError(
                f"merge groups overlap: {sorted(seen.intersection(members))}"
            )
        seen.update(members)
        for rid in members:
            rep[rid] = members[0]
    missing = sorted({r for r in rep.values() if r not in sheet})
    if missing:
        raise ValueError(f"sheet map lacks contracted ids {missing}")
    return {rid: sheet[r] for rid, r in rep.items()}
