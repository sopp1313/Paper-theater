"""순환 해소의 정확해 — 성분마다 「간선 삭제」와 「병합」 중 최적을 정수계획으로 고른다.

담당: 이예은

그리디 :func:`acyclic.resolve_cycles` 와 같은 문제를 푼다. 다른 것은 삭제 쪽 비용뿐이다.

- 삭제: 성분을 비순환으로 만드는 간선 집합 중 w 합이 **가장 작은 것** (최소 가중 되먹임 간선
  집합). 그리디는 w 가 낮은 간선부터 지우므로 이보다 비싸거나 같다.
- 병합: 그리디와 같다. ``λ · 내부 깊이 범위 × 내부 adj 경계 길이``. 정수계획이 필요 없다.
- 고르는 규칙도 그리디와 같다. 병합 비용이 삭제 비용보다 **작을 때만** 병합하고 (동률은 삭제),
  내부 adj 경계 합이 0 인 성분은 병합 후보에서 빠진다 (forced_delete).

반환 형식은 그리디와 똑같다 — ``(RegionGraph, CycleResolution)``. 그래서 ``contract_merge_groups`` ·
``assign_ilp`` · 스키마를 고치지 않고 바꿔 끼울 수 있다 (:func:`resolve_cycles_with`).

정식화 (성분 C 하나)
-------------------
성분끼리 잇는 간선은 순환을 이루지 않으므로 성분마다 따로 풀어도 전체 최적과 같다.

- 변수: ``o[a,b]`` (a < b, a 가 b 보다 앞이면 1). 정점 쌍마다 하나.
- 제약: 삼각 부등식 ``o[a,b] + o[b,c] − o[a,c] ≤ 1``, ``o[a,c] − o[a,b] − o[b,c] ≤ 0``
  (a < b < c). 이 둘이면 ``o`` 가 전순서다.
- 목적: ``Σ_{u→v} w_uv · (1 − before(u,v))``. ``before(u,v)`` 는 u < v 면 ``o[u,v]``, 아니면
  ``1 − o[v,u]``. 순서를 거스르는 간선이 지울 간선이다. 남은 간선은 그 순서를 지키므로 비순환이다.

변수 ``n(n−1)/2`` 개, 제약 ``n(n−1)(n−2)/3`` 개다. 판정 표본 10장에서 가장 큰 성분이 51 정점
(제약 약 4 만 개) 이고 2 초 안에 풀렸다 (docs/constants.md).

2 단계 풀이와 결정성
------------------
1 단계에서 최소 비용 ``F*`` 를 구하고, 증명됐으면 2 단계에서 ``비용 ≤ F* + tol`` 로 고정한 뒤
**지우는 간선 수**를 최소화한다. 허용 오차는 ``assign_ilp`` 와 같은 규칙
(``min(CFG 값, 양수 w 최솟값 / 2)``) 이다. 마지막으로 그리디와 같은 복원
(``acyclic._restore_harmless``) 을 한 번 더 거친다 — 비용은 늘지 않는다. 정점 쌍은 id 오름차순,
스레드 1 · 시드 고정 (``CFG.optimization.exact_solve_*``) 이라 시간 제한에 걸리지 않으면 같은
입력은 같은 결과다.

시간 제한과 크기 상한
--------------------
``time_limit_s`` (기본 ``CFG.optimization.exact_solve_timeout_s``) 는 호출 전체 (모든 성분 합)
의 한도다. 성분을 차례로 풀다가 시간이 모자라면 그 성분은 찾은 해와 그리디 해 중 싼 쪽을 쓰고
``proven=False`` 로 둔다. 하한은 CBC 의 최선 하한 (못 풀었으면 0) 이다.

한도는 CBC 풀이 (``optimize``) 에만 걸리고 **모델 구축에는 걸리지 않는다.** 제약이 정점 수의
세제곱으로 늘어 정점 190 개 성분은 구축만으로 한도 120 s 를 크게 넘었다 (2026-11-05
``run_cycle_gap.py``, 2234 s). 크기 상한은 아직 두지 않는다 — 80장 측정의 정점 수 대비 시간으로
정한다 (``docs/preregistration.md`` E0). 2 단계 모델은 남은 시간이 1 단계 모델 구축 시간보다
짧으면 만들지 않는다.

분할
----
``split=`` 을 주면 성분마다 영역 분할도 견준다 (``graph/acyclic_split.py``). 분할 비용은
「λ_s · 절단선 길이 + 자른 뒤 남은 순환의 최소 삭제 비용」 이고 그 삭제도 여기의 정확해로 푼다.
시간 한도는 분할 후보까지 합친 호출 전체의 것이다.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import mip
import networkx as nx

from paper_theater.config import CFG
from paper_theater.graph.acyclic import (
    ComponentResolution,
    CycleResolution,
    _assemble,
    _delete_min_w,
    _depth_range,
    _internal_boundary_len,
    _restore_harmless,
    _undecided_boundary_len,
    resolve_cycles,
)
from paper_theater.graph.acyclic_split import DeleteResult, SplitInput, with_splits
from paper_theater.graph.cycles import EdgeScope, cyclic_components, scope_graph
from paper_theater.graph.structures import RegionGraph

__all__ = [
    "CycleMethod",
    "exact_delete",
    "resolve_cycles_ilp",
    "resolve_cycles_with",
]

CycleMethod = Literal["greedy", "ilp"]

_Edge = tuple[int, int]


@dataclass(frozen=True)
class _DeleteSolution:
    deleted: tuple[_Edge, ...]
    cost: float
    lower_bound: float
    proven: bool


def _cost(deleted, w: Mapping[_Edge, float]) -> float:
    return sum((w[e] for e in deleted), 0.0)


def _greedy_delete(inside: nx.DiGraph, w: Mapping[_Edge, float]) -> list[_Edge]:
    """그리디 삭제 (``acyclic._resolve_component`` 의 삭제 쪽과 같다)."""
    work = nx.DiGraph(inside)
    removed = _delete_min_w(work, w)
    return _restore_harmless(work, removed, w)


def _finish(inside: nx.DiGraph, deleted, w: Mapping[_Edge, float]) -> list[_Edge]:
    """지운 간선 중 되돌려도 순환이 생기지 않는 것을 복원하고, 남은 그래프가 비순환인지 확인한다."""
    work = nx.DiGraph(inside)
    work.remove_edges_from(deleted)
    if not nx.is_directed_acyclic_graph(work):
        raise RuntimeError("ILP solution leaves a cycle: the ordering model is wrong")
    return _restore_harmless(work, list(deleted), w)


def _model(members: list[int], edges: list[_Edge], w: Mapping[_Edge, float]):
    """순서 변수 · 삼각 부등식 모델과 (지울 간선 비용 식, 지울 간선 수 식, 변수)."""
    opt = CFG.optimization
    m = mip.Model(sense=mip.MINIMIZE, solver_name=mip.CBC)
    m.verbose = 0
    m.threads = opt.exact_solve_threads
    m.seed = opt.exact_solve_seed
    m.max_mip_gap = opt.exact_solve_mip_gap

    o = {
        (a, b): m.add_var(var_type=mip.BINARY)
        for a, b in itertools.combinations(members, 2)
    }
    for a, b, c in itertools.combinations(members, 3):
        m += o[a, b] + o[b, c] - o[a, c] <= 1
        m += o[a, c] - o[a, b] - o[b, c] <= 0

    def back(u: int, v: int):
        """간선 u → v 가 순서를 거스르면 1 (= 지울 간선)."""
        return 1 - o[u, v] if u < v else o[v, u]

    cost = mip.xsum(w[u, v] * back(u, v) for u, v in edges)
    count = mip.xsum(back(u, v) for u, v in edges)
    return m, o, cost, count


def _read(o, edges: list[_Edge]) -> list[_Edge]:
    def before(u: int, v: int) -> bool:
        return o[u, v].x > 0.5 if u < v else o[v, u].x < 0.5

    return [(u, v) for u, v in edges if not before(u, v)]


def _kept(edges: list[_Edge], deleted) -> list[_Edge]:
    gone = set(deleted)
    return [e for e in edges if e not in gone]


def _start(o, members: list[int], order: Sequence[_Edge]) -> list:
    """남길 간선들을 순서 변수의 초기해로 바꾼다 (남은 그래프의 위상 순서)."""
    rest = nx.DiGraph()
    rest.add_nodes_from(members)
    rest.add_edges_from(order)
    pos = {v: i for i, v in enumerate(nx.lexicographical_topological_sort(rest))}
    return [(var, 1.0 if pos[a] < pos[b] else 0.0) for (a, b), var in o.items()]


def _solve_delete(
    inside: nx.DiGraph, w: Mapping[_Edge, float], seconds: float
) -> _DeleteSolution:
    """성분 하나의 최소 가중 되먹임 간선 집합. 시간이 모자라면 그리디와 싼 쪽, proven=False."""
    members = sorted(inside.nodes)
    edges = sorted(inside.edges)
    greedy = _greedy_delete(inside, w)
    greedy_cost = _cost(greedy, w)
    if seconds <= 0:
        return _DeleteSolution(tuple(greedy), greedy_cost, 0.0, False)

    t0 = time.perf_counter()
    m1, o1, cost1, _ = _model(members, edges, w)
    build_s = time.perf_counter() - t0
    m1.objective = mip.minimize(cost1)
    # 그리디 해에서 출발한다 — 시간 초과여도 그보다 나쁘지 않다
    m1.start = _start(o1, members, _kept(edges, greedy))
    status = m1.optimize(max_seconds=seconds)
    proven = status == mip.OptimizationStatus.OPTIMAL
    bound = max(0.0, float(m1.objective_bound)) if m1.num_solutions else 0.0

    if m1.num_solutions == 0:
        return _DeleteSolution(
            tuple(greedy), greedy_cost, min(bound, greedy_cost), False
        )
    found = _read(o1, edges)
    found_cost = _cost(found, w)
    if not proven and greedy_cost < found_cost:
        found, found_cost = greedy, greedy_cost

    remaining = seconds - (time.perf_counter() - t0)
    # 2 단계 모델 구축도 한도 밖이므로, 1 단계 구축만큼의 시간도 남지 않았으면 만들지 않는다
    if proven and remaining > build_s and found:
        # 2 단계 — 같은 비용 안에서 지우는 간선 수를 최소화
        steps = [x for x in w.values() if x > 0]
        tol = CFG.optimization.exact_solve_stage2_tol
        if steps:
            tol = min(tol, min(steps) / 2)
        m2, o2, cost2, count2 = _model(members, edges, w)
        m2 += cost2 <= found_cost + tol
        m2.objective = mip.minimize(count2)
        m2.start = _start(o2, members, _kept(edges, found))
        status2 = m2.optimize(max_seconds=remaining)
        if m2.num_solutions and status2 in (
            mip.OptimizationStatus.OPTIMAL,
            mip.OptimizationStatus.FEASIBLE,
        ):
            second = _read(o2, edges)
            if _cost(second, w) <= found_cost + tol and len(second) <= len(found):
                found = second

    deleted = _finish(inside, found, w)
    cost = _cost(deleted, w)
    lower = cost if proven else min(bound, cost)
    return _DeleteSolution(tuple(deleted), cost, lower, proven)


def exact_delete(
    inside: nx.DiGraph, w: Mapping[_Edge, float], seconds: float
) -> DeleteResult:
    """정확해 삭제를 ``acyclic_split`` 의 삭제 풀이 형식으로 (분할 뒤 순환 · 마무리 삭제에 쓴다)."""
    sol = _solve_delete(inside, w, seconds)
    return DeleteResult(sol.deleted, sol.cost, sol.lower_bound, sol.proven)


def _choose(
    g: RegionGraph,
    sub: nx.DiGraph,
    members: list[int],
    lam: float,
    seconds: float,
) -> ComponentResolution:
    """성분 하나에서 삭제 (정확해) 와 병합 중 고른다. 분할 선택지가 들어갈 자리다."""
    inside = sub.subgraph(members)
    w = {(u, v): g.nx.edges[u, v]["edge"].w for u, v in inside.edges}
    dele = _solve_delete(inside, w, seconds)

    depth_range = _depth_range(g, members)
    boundary = _internal_boundary_len(g, members)
    merge_cost = lam * depth_range * boundary
    forced = boundary == 0
    choice: Literal["delete", "merge"] = (
        "merge" if not forced and merge_cost < dele.cost else "delete"
    )
    # 성분의 최적 비용은 min(병합, 최소 삭제) 이다. 병합 비용은 정확하므로 하한은 min(병합, 삭제 하한)
    lower = dele.lower_bound if forced else min(merge_cost, dele.lower_bound)
    proven = dele.proven or (choice == "merge" and merge_cost <= dele.lower_bound)
    return ComponentResolution(
        members=tuple(members),
        choice=choice,
        deleted=dele.deleted if choice == "delete" else (),
        delete_cost=dele.cost,
        merge_cost=merge_cost,
        depth_range=depth_range,
        boundary_len=boundary,
        undecided_boundary_len=_undecided_boundary_len(g, members),
        forced_delete=forced,
        proven=proven,
        lower_bound=lower,
    )


def resolve_cycles_ilp(
    g: RegionGraph,
    scope: EdgeScope = "all",
    *,
    scale: float | None = None,
    time_limit_s: float | None = None,
    split: SplitInput | None = None,
) -> tuple[RegionGraph, CycleResolution]:
    """순환 성분마다 「최소 삭제」와 「병합」 (과 「분할」) 중 비용이 낮은 쪽을 고른다 (정확해).

    입력 · 출력 · 보장은 :func:`acyclic.resolve_cycles` 와 같다. 다른 점만 적는다.

    입력
        time_limit_s: 모든 성분을 합친 시간 한도 [s]. 기본은
            ``CFG.optimization.exact_solve_timeout_s``.
        split: 분할 선택지의 입력 (``acyclic_split.SplitInput``). 없으면 분할을 보지 않는다.

    출력
        ``CycleResolution.method == "ilp"``. 성분마다 ``proven`` (최적 증명) 과 ``lower_bound``
        (그 성분 최적 비용의 하한) 가 채워진다. 시간 초과인 성분은 찾은 해와 그리디 해 중 싼 쪽이다.

    보장 (그리디에 더해)
        - 각 성분의 고른 비용은 그리디가 같은 성분에서 고른 비용보다 크지 않다.
        - 증명된 성분의 비용은 그 성분의 최적값이다.
    """
    lam = CFG.optimization.merge_loss_scale if scale is None else scale
    limit = (
        CFG.optimization.exact_solve_timeout_s if time_limit_s is None else time_limit_s
    )
    if not limit > 0:
        raise ValueError(f"time_limit_s must be > 0, got {limit}")

    sub = scope_graph(g, scope)
    t0 = time.perf_counter()
    comps = []
    for members in cyclic_components(sub):
        remaining = limit - (time.perf_counter() - t0)
        comps.append(_choose(g, sub, members, lam, remaining))
    if split is not None:
        return with_splits(
            g,
            scope,
            lam,
            comps,
            split,
            exact_delete,
            "ilp",
            remaining=lambda: limit - (time.perf_counter() - t0),
        )
    return _assemble(g, scope, lam, tuple(comps), "ilp")


def resolve_cycles_with(
    method: CycleMethod,
    g: RegionGraph,
    scope: EdgeScope = "all",
    *,
    scale: float | None = None,
    split: SplitInput | None = None,
) -> tuple[RegionGraph, CycleResolution]:
    """``method`` 로 순환을 해소한다. 파이프라인 (``scripts/run_assign.py``) 이 쓴다."""
    if method == "greedy":
        return resolve_cycles(g, scope, scale=scale, split=split)
    if method == "ilp":
        return resolve_cycles_ilp(g, scope, scale=scale, split=split)
    raise ValueError(f"method must be 'greedy' or 'ilp', got {method!r}")
