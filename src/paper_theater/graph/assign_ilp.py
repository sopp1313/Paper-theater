"""정수계획 시트 배정 — 연결성 제외 (Y4-6, 제안서 3.2).

담당: 이예은 · 작업 항목: Y4-6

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
- 연결성 절단면 (lazy constraint), 최소 폭, 지지 비용, 깊이 왜곡 · 분절 항은 이번 범위 밖이다.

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

import math
import time
from collections.abc import Iterable, Mapping

import mip

from paper_theater.config import CFG
from paper_theater.graph.bounds import min_sheets
from paper_theater.graph.cycles import EdgeScope, is_dag, scope_graph
from paper_theater.graph.structures import RegionGraph
from paper_theater.metrics.optimality_gap import ExactSolveResult

__all__ = ["assign", "expand_sheet", "solve_assign", "timed_solve_assign"]

Edges = list[tuple[int, int, float]]


def _cost(edges: Edges, sheet: Mapping[int, int]) -> float:
    """같은 시트에 놓인 간선의 w 합. 간선 순서가 고정이라 같은 시트 맵이면 같은 값이다."""
    return sum((w for u, v, w in edges if sheet[u] == sheet[v]), 0.0)


def _order_kept(edges: Edges, sheet: Mapping[int, int]) -> bool:
    return all(sheet[u] <= sheet[v] for u, v, _ in edges)


def _model(ids: list[int], edges: Edges, k: int, *, cap: float | None):
    """공통 제약 (정점마다 시트 하나, 순서, sep) 이 든 모델. cost 식도 함께 돌려준다.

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
    sep = [m.add_var(var_type=mip.BINARY) for _ in edges]
    for s, (u, v, _) in zip(sep, edges):
        m += s <= mip.xsum(y(u, j) - y(v, j) for j in range(k))
    cost = mip.xsum(w - w * s for s, (_, _, w) in zip(sep, edges))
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
    if len(sub) > cap_n:
        return _unsolved(), 0.0, 0.0

    ids = sorted(sub.nodes)
    edges: Edges = [
        (u, v, graph.nx.edges[u, v]["edge"].w) for u, v in sorted(sub.edges)
    ]
    if not edges:  # 제약도 목적도 없다 — 모두 맨 앞 시트
        sheet = {v: 0 for v in ids}
        return ExactSolveResult(0.0, 0.0, True, sheet), 0.0, 0.0

    # K_eff: 최장 경로 + 1 장을 넘는 시트는 cost 를 줄이지 못한다 (DAG 면 그만큼으로 cost 0).
    # 이 축소는 목적이 「같은 시트 w 합」뿐일 때만 성립한다. 깊이 왜곡 항이나 연결성 제약이
    # 들어오면 시트를 더 써서 이득을 볼 수 있으므로 반드시 다시 따져야 한다 (docs/constants.md).
    k = min(K, min_sheets(sub))

    t0 = time.perf_counter()
    m1, x1, cost1 = _model(ids, edges, k, cap=None)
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
    # 해가 없을 때 CBC 하한은 아주 큰 값이다. 모두 한 시트에 둔 해의 cost Σw 가 늘 실행 가능하니
    # C* 는 그 이하이고, 하한도 그 이하로 자른다
    total_w = sum((w for _, _, w in edges), 0.0)
    bound = min(max(0.0, float(m1.objective_bound)), total_w)
    if m1.num_solutions == 0:
        return ExactSolveResult(math.inf, bound, False, None), t1, 0.0

    sheet = _read(ids, x1, k)
    cost = _cost(edges, sheet)

    t2 = 0.0
    remaining = limit - t1
    if proven and remaining > 0:
        t0 = time.perf_counter()
        # 허용 오차가 양수 w 의 최솟값 절반을 넘으면 w 가 작은 간선을 같은 시트로 당겨도
        # 제약이 지켜져 최적이 아닌 해가 proven 으로 나간다. w = 0 은 비용에 영향이 없어 뺀다
        positive = [w for _, _, w in edges if w > 0]
        tol = opt.exact_solve_stage2_tol
        if positive:
            tol = min(tol, min(positive) / 2)
        m2, x2, _ = _model(ids, edges, k, cap=cost + tol)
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
            cost2 = _cost(edges, sheet2)
            if _order_kept(edges, sheet2) and cost2 <= cost + tol:
                sheet, cost = sheet2, cost2

    lower = cost if proven else min(bound, cost)
    return ExactSolveResult(cost, lower, proven, sheet), t1, t2


def solve_assign(
    graph: RegionGraph,
    K: int,
    scope: EdgeScope = "all",
    *,
    time_limit_s: float | None = None,
    max_vertices: int | None = None,
) -> ExactSolveResult:
    """K 장 안에서 같은 시트에 놓인 가림 쌍의 w 합을 최소화하는 정확해 (정식화는 모듈 설명).

    입력
        graph: ``scope_graph(graph, scope)`` 가 DAG 인 영역 그래프. 병합 그룹이 남았으면
            ``contract_merge_groups`` 로 축약해서 넘긴다. 삭제 간선과 방향 미정 쌍은 쓰지 않는다.
        K: 쓸 수 있는 시트 수 (>= 1). 필요한 시트 수보다 작아도 해를 낸다.
        scope: 쓸 간선 범위. ``greedy_assign`` 과 비교하려면 같은 값 (과 ``k_max = K``) 을 쓴다.
        time_limit_s: 두 단계 합 시간 제한 [s]. 기본은 ``CFG.optimization.exact_solve_timeout_s``.
        max_vertices: 정확해를 시도하는 정점 수 상한. 기본은
            ``CFG.optimization.exact_solve_max_vertices``. 규모 측정에서 넘겨 쓴다.

    출력
        ``ExactSolveResult(cost, lower_bound, proven, sheet)``. ``sheet`` 는 scope 그래프의
        region_id → 시트 번호 (0 이 맨 앞, ``[0, K)`` 안). 시간 초과면 찾은 해와 하한을 그대로
        돌려주고 ``proven=False`` 다. 해를 못 찾았거나 정점 수가 상한을 넘으면 ``cost=inf``,
        ``sheet=None``, ``proven=False``.

    보장
        - 살아 있는 간선 u → v 마다 ``sheet[u] ≤ sheet[v]``.
        - 입력 그래프는 바뀌지 않는다.

    오류
        ValueError: K < 1, time_limit_s <= 0, scope 범위의 순환.
    """
    return timed_solve_assign(
        graph, K, scope, time_limit_s=time_limit_s, max_vertices=max_vertices
    )[0]


def assign(
    graph: RegionGraph,
    K: int,
    scope: EdgeScope = "all",
    *,
    time_limit_s: float | None = None,
    max_vertices: int | None = None,
) -> dict[int, int]:
    """:func:`solve_assign` 의 시트 맵만 꺼내는 얇은 래퍼.

    오류
        ValueError: :func:`solve_assign` 의 오류, 또는 해가 없을 때 (정점 수 상한 초과 ·
            시간 제한 안에 해를 못 찾음).
    """
    res = solve_assign(
        graph, K, scope, time_limit_s=time_limit_s, max_vertices=max_vertices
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
