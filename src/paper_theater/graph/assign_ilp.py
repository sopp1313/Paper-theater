"""정수계획 시트 배정 (Y4-6 · Y5-1, 제안서 3.2).

담당: 이예은 · 작업 항목: Y4-6, Y5-1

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
- 간격 상한 (선택, ``max_gap``): 주어진 간선 u → v 에 ``sheet[v] − sheet[u] ≤ G``.
  ``geometry.place`` 의 ``(b − a)·g_min ≤ g*`` 에 맞춘 값은 :func:`gap_limits` 가 만든다 — **인접 간선만**
  (비인접 쌍은 경계가 없어 노출 띠가 없으므로 순서만 지킨다. ``docs/assign-cost.md`` 「제약」).
- 분절 비용 (선택, ``seam``): ``{(a, b): p}`` 쌍이 **다른** 시트에 놓이면 p 를 더한다
  (``assign_cost.seam_pairs`` 에 λ_s 를 곱한 ``AssignCost.seam_penalty``). 순서 제약은 없다. 쌍마다
  이진 ``d_ab`` 를 두고 모든 k 에 ``d_ab ≥ x[a,k] − x[b,k]`` 를 건다 — 시트가 다르면 a 의 시트 k 에서
  우변이 1 이라 ``d_ab = 1`` 이 강제되고, 같으면 최소화가 0 으로 내린다.
- ``unary`` · ``max_gap`` 의 이름과 형식은 ``graph/ishikawa.py`` ``solve_ishikawa`` 와 같다. 같은 사전을
  양쪽에 넣으면 같은 문제다 (거기의 ``same_sheet_penalty`` 가 여기서는 간선의 w 다). ``seam`` 은
  Ishikawa 에 없다.
- 연결성 (선택, ``connectivity``): 시트마다 영역들이 프레임에 고정된 영역까지 이어져야 한다
  (지지 없이 연결되는 배정만 허용하는 제한 문제, 제안서 3.2 「정확해」). 아래 「연결성 절단면」.
- 최소 폭, 지지 비용은 범위 밖이다.

연결성 절단면
------------
연결성은 한 번에 쓰지 않고 어긴 것만 더한다. 연결성 없이 풀고, 해에서 프레임에 이어지지 않는
성분 S (``connectivity.find_unanchored``) 를 찾아 S 의 영역 u 와 모든 시트 k 에

    x[u,k] ≤ Σ_{v ∈ N(S)} x[v,k]

를 더한 뒤 다시 푼다. 어긴 성분이 없을 때까지 되풀이한다. S 에 고정 영역이 없다는 것은 시트와
무관하므로 모든 k 에 한꺼번에 넣는다. 매번 푸는 문제는 원래 문제의 완화라서 그 최적값은 하한이고,
어긴 성분이 없는 최적해는 원래 문제의 최적해다. python-mip 의 lazy 콜백 대신 이 되풀이를 쓰는 것은
결과가 결정적이고 2 단계에도 같은 절단면을 그대로 쓸 수 있어서다 (docs/constants.md).

풀기 전에 문제를 줄인다. 어떤 연결된 배정에서도 같은 시트에 놓일 수밖에 없는 영역들을 변수
하나로 합친다. 두 단계다.

1. 덩어리 — 관문 뒤에 있는 영역을 관문과 묶는다 (``connectivity.forced_groups``). 맞닿은 영역들로
   이어진 덩어리라 연결성 판정도 덩어리 단위로 접는다.
2. 같은 시트 묶음 — 덩어리끼리 순서 제약이 순환을 이루면 (a ≤ b ≤ a) 모두 같은 시트라 변수를
   하나로 합친다. 다만 이 덩어리들은 서로 **맞닿아 있지 않을 수 있어** 연결성 판정은 덩어리
   단위 그대로 둔다 (접으면 떨어진 조각이 이어진 것으로 잘못 판정된다).

합친 영역 안의 간선은 늘 같은 시트라 그 w 는 상수로 빼 두었다가 되돌리고, 단항 비용은 더하고,
간격 상한은 작은 쪽을 남긴다. 최적값이 바뀌지 않는 축소이고, ``max_vertices`` 는 줄인 뒤의
변수 묶음 수에 건다. 결과의 시트 맵과 cost 는 원래 정점 기준이다.

모든 영역을 시트 0 에 두면 순서 · 간격 상한 · 연결성을 다 지키므로 해는 늘 있다. 다만 전체 인접
그래프에서 고정 영역에 닿을 수 없는 영역이 있으면 문제 자체가 불가능해 ValueError 다.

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
import networkx as nx

from paper_theater.config import CFG
from paper_theater.graph.bounds import min_sheets
from paper_theater.graph.connectivity import (
    Connectivity,
    contract_connectivity,
    find_unanchored,
    forced_groups,
    separator,
    unreachable,
)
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
Seams = Mapping[tuple[int, int], float]
Cut = tuple[tuple[int, ...], tuple[int, ...]]
"""(S, C) — 고정 영역이 없는 영역 집합과, S 를 고정 영역과 갈라놓는 바깥 영역들."""


def _cost(
    edges: Edges,
    sheet: Mapping[int, int],
    unary: Unary | None = None,
    seam: Seams | None = None,
) -> float:
    """같은 시트에 놓인 간선의 w 합 (+ 단항 비용 + 다른 시트에 놓인 분절 쌍).

    순서가 고정이라 같은 시트 맵이면 같은 값이다."""
    pair = sum((w for u, v, w in edges if sheet[u] == sheet[v]), 0.0)
    if seam:
        pair += sum((p for (a, b), p in seam.items() if sheet[a] != sheet[b]), 0.0)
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


def _check_seam(ids: list[int], seam: Seams) -> dict[tuple[int, int], float]:
    """``(a, b)`` 를 ``(min, max)`` 로 맞추고 같은 쌍은 더한다. 0 인 쌍은 뺀다."""
    known = set(ids)
    out: dict[tuple[int, int], float] = {}
    for (a, b), p in seam.items():
        a, b = int(a), int(b)
        if a == b:
            raise ValueError(f"seam pair ({a}, {b}) is a self pair")
        if a not in known or b not in known:
            raise ValueError(f"seam pair ({a}, {b}) has a vertex not in scope graph")
        p = float(p)
        if not (math.isfinite(p) and p >= 0):
            raise ValueError(f"seam[{a}, {b}] must be finite and >= 0, got {p}")
        if p > 0:
            key = (min(a, b), max(a, b))
            out[key] = out.get(key, 0.0) + p
    return dict(sorted(out.items()))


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


def _check_connectivity(ids: list[int], conn: Connectivity) -> Connectivity:
    if conn.vertices != frozenset(ids):
        raise ValueError(
            "connectivity and graph have different vertices: "
            "contract_connectivity with the same merge groups as the graph"
        )
    stuck = unreachable(conn)
    if stuck:
        raise ValueError(f"regions {stuck} cannot reach any anchored region")
    return conn


def gap_limits(
    graph: RegionGraph,
    *,
    gstar_mm: float | None = None,
    g_min_mm: float | None = None,
) -> dict[tuple[int, int], int]:
    """``geometry.place`` 가 받아들이는 시트 차 상한을 ``max_gap`` 형식으로 만든다.

    ``place`` 는 살아 있는 **인접** 간선에만 ``(b − a)·g_min ≤ g*`` 를 요구한다 (비인접 간선은
    순서만). 그래서 인접 간선마다 ``G = (G·g_min ≤ g* 인 가장 큰 정수)`` 를 준다 (지금 값으로
    7 mm · 3 mm 라 2). 배정 scope 와 상관없이 같다 — scope 는 순서 제약의 범위만 정한다.
    ``solve_assign`` 과 ``solve_ishikawa`` 에 같은 사전을 넣는다. 병합 축약으로 합쳐진 간선은
    인접 간선이 하나라도 섞였으면 인접이다 (``acyclic._merge_edges``).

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
    return {(u, v): g for u, v in sorted(scope_graph(graph, "adj").edges)}


def _model(
    ids: list[int],
    edges: Edges,
    k: int,
    *,
    unary: Unary | None,
    gaps: Gaps,
    seam: Seams | None = None,
    cuts: Sequence[Cut] = (),
    compact: bool = False,
    cap: float | None,
):
    """공통 제약 (정점마다 시트 하나, 순서, 간격 상한, 절단면, sep) 이 든 모델. cost 식도 함께 돌려준다.

    cap 이 있으면 ``cost ≤ cap`` 을 더한다 (2 단계). compact 면 쓰는 시트를 앞에서부터 빈틈없이
    채우게 한다 (시트 j+1 을 쓰면 시트 j 도 쓴다).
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
    for component, outside in cuts:
        for j in range(k):
            reach = mip.xsum(x[v, j] for v in outside)
            for u in component:
                m += x[u, j] <= reach
    if compact and k > 1:
        used = [m.add_var(var_type=mip.BINARY) for _ in range(k)]
        for j in range(k):
            for v in ids:
                m += x[v, j] <= used[j]
            m += used[j] <= mip.xsum(x[v, j] for v in ids)
        for j in range(k - 1):
            m += used[j + 1] <= used[j]
    sep = [m.add_var(var_type=mip.BINARY) for _ in edges]
    for s, (u, v, _) in zip(sep, edges):
        m += s <= mip.xsum(y(u, j) - y(v, j) for j in range(k))
    cost = mip.xsum(w - w * s for s, (_, _, w) in zip(sep, edges))
    if seam:
        apart = {pair: m.add_var(var_type=mip.BINARY) for pair in seam}
        for (a, b), d in apart.items():
            for j in range(k):
                m += d >= x[a, j] - x[b, j]
        cost = cost + mip.xsum(p * apart[pair] for pair, p in seam.items())
    if unary is not None:
        cost = cost + mip.xsum(unary[v][j] * x[v, j] for v in ids for j in range(k))
    if cap is not None:
        m += cost <= cap
    return m, x, cost


def _read(ids: list[int], x, k: int) -> dict[int, int]:
    return {v: max(range(k), key=lambda j: x[v, j].x) for v in ids}


def _unsolved(n_vertices: int) -> ExactSolveResult:
    return ExactSolveResult(
        cost=math.inf, lower_bound=0.0, proven=False, sheet=None, n_vertices=n_vertices
    )


def timed_solve_assign(
    graph: RegionGraph,
    K: int,
    scope: EdgeScope = "all",
    *,
    unary: Unary | None = None,
    max_gap: Gaps | None = None,
    seam: Seams | None = None,
    connectivity: Connectivity | None = None,
    time_limit_s: float | None = None,
    max_vertices: int | None = None,
) -> tuple[ExactSolveResult, float, float]:
    """:func:`solve_assign` 와 1 단계 · 2 단계 풀이 시간 [s] (``time.perf_counter``).

    2 단계를 하지 않았으면 (증명 실패, 시간 소진, 자명한 입력) 그 시간은 0 이다. 모델을
    만드는 시간과 절단면을 더해 다시 푸는 시간은 해당 단계에 들어간다.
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
    seams = {} if seam is None else _check_seam(ids, seam)
    conn = None if connectivity is None else _check_connectivity(ids, connectivity)

    # 연결성이 있으면 같은 시트에 놓일 수밖에 없는 영역을 합쳐 문제를 줄인다 (모듈 설명).
    # 아래는 줄인 문제 (ids · edges · costs · gaps · conn) 를 풀고, 끝에서 원래 정점으로 되돌린다
    full_ids, full_edges, full_costs, full_conn = ids, edges, costs, conn
    full_seams = seams
    rep = {v: v for v in ids}  # 영역 → 같은 시트 묶음의 대표 (변수 하나)
    tied = {v: v for v in ids}  # 덩어리 → 같은 시트 묶음의 대표
    offset = 0.0  # 합친 영역 안의 간선 w 합 — 어떤 배정에서도 내는 비용
    if conn is not None:
        # 1. 덩어리: 관문 뒤 영역을 관문과 묶는다. 이어진 덩어리라 연결성도 함께 접는다
        blocks = forced_groups(conn)
        block = {v: v for v in ids}
        for members in blocks:
            for v in members:
                block[v] = members[0]
        conn = contract_connectivity(conn, blocks)
        # 2. 같은 시트 묶음: 덩어리끼리 순서가 순환을 이루면 변수만 합친다 (연결성은 덩어리 단위)
        ahead = nx.DiGraph()
        ahead.add_nodes_from(conn.vertices)
        ahead.add_edges_from(
            (block[u], block[v]) for u, v, _ in edges if block[u] != block[v]
        )
        tied = {b: b for b in conn.vertices}
        for component in nx.strongly_connected_components(ahead):
            for b in component:
                tied[b] = min(component)
        rep = {v: tied[block[v]] for v in ids}
    if len(set(rep.values())) < len(full_ids):
        ids = sorted(set(rep.values()))
        merged: dict[tuple[int, int], float] = {}
        for u, v, w in full_edges:
            pair = (rep[u], rep[v])
            if pair[0] == pair[1]:
                offset += w
            else:
                merged[pair] = merged.get(pair, 0.0) + w
        edges = [(u, v, w) for (u, v), w in sorted(merged.items())]
        if full_costs is not None:
            costs = {r: [0.0] * K for r in ids}
            for v in full_ids:
                for j in range(K):
                    costs[rep[v]][j] += full_costs[v][j]
        folded: dict[tuple[int, int], int] = {}
        for (u, v), g in gaps.items():
            pair = (rep[u], rep[v])
            if pair[0] != pair[1]:
                folded[pair] = min(g, folded.get(pair, g))
        gaps = dict(sorted(folded.items()))
        # 분절 쌍: 같은 묶음 안이면 늘 같은 시트라 0 — 뺀다. 같은 쌍이 된 것은 더한다
        joined: dict[tuple[int, int], float] = {}
        for (a, b), p in full_seams.items():
            ra, rb = rep[a], rep[b]
            if ra != rb:
                key = (min(ra, rb), max(ra, rb))
                joined[key] = joined.get(key, 0.0) + p
        seams = dict(sorted(joined.items()))
    size = dict.fromkeys(ids, 0)
    for v in full_ids:
        size[rep[v]] += 1

    def restore(reduced: Mapping[int, int]) -> dict[int, int]:
        return {v: reduced[rep[v]] for v in full_ids}

    n = len(ids)
    if n > cap_n:
        return _unsolved(n), 0.0, 0.0
    if not edges and costs is None:
        # 제약도 목적도 없다 — 모두 맨 앞 시트 (연결성도 지킨다). 합친 영역 안의 w 만 남는다.
        # 분절 쌍이 있어도 모두 같은 시트라 0 이 최적이다
        sheet = {v: 0 for v in full_ids}
        return ExactSolveResult(offset, offset, True, sheet, n_vertices=n), 0.0, 0.0

    # K_eff: 최장 경로 + 1 장을 넘는 시트는 cost 를 줄이지 못한다 (DAG 면 그만큼으로 cost 0).
    # 이 축소는 목적이 「같은 시트 w 합」뿐이고 다른 제약이 없을 때만 성립한다. 단항 비용이 있으면
    # 시트를 더 써서 비용을 줄일 수 있고, 간격 상한이나 연결성이 있으면 cost 0 이 보장되지 않아
    # 시트를 더 나눠 이득을 볼 수 있으므로 K 를 그대로 쓴다 (docs/constants.md). 분절 항이 있어도
    # 「최장 경로 + 1 장으로 충분하다」 는 증명이 없으므로 K 를 그대로 쓴다.
    extended = costs is not None or bool(gaps) or bool(seams) or conn is not None
    k = K if extended else min(K, min_sheets(sub))

    # 처음부터 넣는 절단면: 고정이 아닌 영역은 혼자서는 프레임에 이어질 수 없으니, 그 영역이 있는
    # 시트에는 이웃 가운데 하나가 반드시 함께 있어야 한다 (S 가 영역 하나인 절단면). 풀이 횟수를
    # 크게 줄인다. n_cuts 에는 풀다가 더한 것만 센다
    # 절단면은 덩어리 집합 S 에서 찾고, 부등식은 변수 (같은 시트 묶음) 로 쓴다
    cuts: list[Cut] = []
    known: set[tuple[int, ...]] = set()

    def add_cut(component: tuple[int, ...]) -> None:
        known.add(component)
        inside = tuple(sorted({tied[b] for b in component}))
        outside = tuple(sorted({tied[b] for b in separator(component, conn)}))
        # 바깥 덩어리가 S 와 같은 묶음이면 늘 같은 시트라 부등식이 저절로 성립한다 — 넣지 않는다
        if not set(inside) & set(outside):
            cuts.append((inside, outside))

    if conn is not None:
        for b in sorted(conn.vertices):
            if b not in conn.anchored:
                add_cut((b,))
    n_static = len(cuts)
    # 단항 비용이 없으면 cost 는 영역끼리 같은 시트인지 · 앞뒤인지에만 달려 있어 (분절 항도 그렇다), 빈 시트를 지우고
    # 번호를 당겨도 cost · 순서 · 간격 상한 · 연결성이 그대로다. 그래서 「앞에서부터 빈틈없이 쓴다」
    # 를 걸어도 최적값이 같고, 번호만 다른 같은 해들을 한꺼번에 잘라낸다 (연결성이 있을 때만 켠다)
    compact = conn is not None and costs is None

    def separate(candidate: Mapping[int, int]) -> int:
        """candidate 에서 프레임에 이어지지 않는 성분 수. 새 성분은 cuts 에 절단면으로 더한다."""
        if conn is None:
            return 0
        placed = {b: candidate[tied[b]] for b in conn.vertices}
        found = find_unanchored(placed, conn)
        for component in found:
            if component not in known:
                add_cut(component)
        return len(found)

    # 해가 없을 때 CBC 하한은 아주 큰 값이다. 모두 시트 0 에 둔 해 (순서 · 간격 상한 · 연결성을 늘
    # 지킨다) 의 cost 가 늘 실행 가능하니 C* 는 그 이하이고, 하한도 그 이하로 자른다
    all_front = _cost(edges, {v: 0 for v in ids}, costs, seams) + offset
    solved = (
        mip.OptimizationStatus.OPTIMAL,
        mip.OptimizationStatus.FEASIBLE,
        mip.OptimizationStatus.NO_SOLUTION_FOUND,
    )

    # 1 단계 — cost 최소화. 연결성을 어기면 절단면을 더해 다시 푼다
    t0 = time.perf_counter()
    sheet: dict[int, int] | None = None
    proven = False
    bound = 0.0
    rounds = 0
    while True:
        remaining = limit - (time.perf_counter() - t0)
        if remaining <= 0:
            break
        n_known = len(cuts)
        m1, x1, cost1 = _model(
            ids,
            edges,
            k,
            unary=costs,
            gaps=gaps,
            seam=seams,
            cuts=cuts,
            compact=compact,
            cap=None,
        )
        m1.objective = mip.minimize(cost1)
        status = m1.optimize(max_seconds=remaining)
        rounds += 1
        if status not in solved:
            raise RuntimeError(
                f"CBC returned {status.name} on a problem that is always feasible"
            )
        # 절단면은 모두 유효 부등식이라 매 회의 하한이 원래 문제의 하한이다. 가장 큰 것을 남긴다
        bound = max(bound, min(max(0.0, float(m1.objective_bound) + offset), all_front))
        if m1.num_solutions == 0:
            break
        candidate = _read(ids, x1, k)
        if separate(candidate) == 0:
            sheet = candidate
            proven = status == mip.OptimizationStatus.OPTIMAL
            break
        if status != mip.OptimizationStatus.OPTIMAL:
            break  # 시간이 다 됐고 후보는 연결성을 어긴다 — 해 없음으로 돌려준다
        if len(cuts) == n_known:
            raise RuntimeError(
                "CBC returned a solution that violates connectivity cuts already added"
            )
    t1 = time.perf_counter() - t0
    if sheet is None:
        res = ExactSolveResult(
            math.inf,
            bound,
            False,
            None,
            n_cuts=len(cuts) - n_static,
            n_rounds=rounds,
            n_vertices=n,
        )
        return res, t1, 0.0

    cost = _cost(edges, sheet, costs, seams)

    t2 = 0.0
    if proven and limit - t1 > 0:
        t0 = time.perf_counter()
        # 허용 오차가 「한 번 움직여 생기는 가장 작은 비용 변화」의 절반을 넘으면 그 변화를 일으켜도
        # 제약이 지켜져 최적이 아닌 해가 proven 으로 나간다. 변화의 단위는 양수 w (간선 하나를
        # 같은 시트로 당김), 분절 쌍의 값 (그 쌍을 갈라놓음) 과 한 영역의 단항 비용 사이의 양수 차
        # (그 영역을 다른 시트로 옮김) 다. 0 은 비용에 영향이 없어 뺀다
        steps = [w for _, _, w in edges if w > 0]
        steps.extend(p for p in seams.values() if p > 0)
        if costs is not None:
            for row in costs.values():
                levels = sorted(set(row))
                steps.extend(b - a for a, b in itertools.pairwise(levels))
        tol = opt.exact_solve_stage2_tol
        if steps:
            tol = min(tol, min(steps) / 2)
        # 2 단계 — 동률 정리. 1 단계의 절단면을 그대로 쓰고, 여기서 어긴 성분도 더해 다시 푼다.
        # 끝까지 연결된 해를 얻지 못하면 1 단계 해를 그대로 둔다
        while True:
            remaining = limit - t1 - (time.perf_counter() - t0)
            if remaining <= 0:
                break
            n_known = len(cuts)
            m2, x2, _ = _model(
                ids,
                edges,
                k,
                unary=costs,
                gaps=gaps,
                seam=seams,
                cuts=cuts,
                compact=compact,
                cap=cost + tol,
            )
            m2.objective = mip.minimize(
                # 원래 정점 기준의 Σ sheet — 합친 영역은 구성원 수만큼 센다
                mip.xsum(size[v] * j * x2[v, j] for v in ids for j in range(k))
            )
            m2.start = [
                (x2[v, j], 1.0 if sheet[v] == j else 0.0) for v in ids for j in range(k)
            ]
            status2 = m2.optimize(max_seconds=remaining)
            if m2.num_solutions == 0 or status2 not in (
                mip.OptimizationStatus.OPTIMAL,
                mip.OptimizationStatus.FEASIBLE,
            ):
                break
            sheet2 = _read(ids, x2, k)
            cost2 = _cost(edges, sheet2, costs, seams)
            if not (_feasible(edges, gaps, sheet2) and cost2 <= cost + tol):
                break
            if separate(sheet2) == 0:
                sheet, cost = sheet2, cost2
                break
            if status2 != mip.OptimizationStatus.OPTIMAL or len(cuts) == n_known:
                break
        t2 = time.perf_counter() - t0

    full_sheet = restore(sheet)
    # 줄인 문제의 해를 원래 영역 · 원래 연결성으로 다시 검사한다. 축소나 절단면이 틀렸다면 여기서 걸린다
    if full_conn is not None and find_unanchored(full_sheet, full_conn):
        raise RuntimeError(
            "solution violates connectivity on the original regions: reduction is wrong"
        )
    full_cost = _cost(full_edges, full_sheet, full_costs, full_seams)
    lower = full_cost if proven else min(bound, full_cost)
    res = ExactSolveResult(
        full_cost,
        lower,
        proven,
        full_sheet,
        n_cuts=len(cuts) - n_static,
        n_rounds=rounds,
        n_vertices=n,
    )
    return res, t1, t2


def solve_assign(
    graph: RegionGraph,
    K: int,
    scope: EdgeScope = "all",
    *,
    unary: Unary | None = None,
    max_gap: Gaps | None = None,
    seam: Seams | None = None,
    connectivity: Connectivity | None = None,
    time_limit_s: float | None = None,
    max_vertices: int | None = None,
) -> ExactSolveResult:
    """K 장 안에서 같은 시트에 놓인 가림 쌍의 w 합 (+ 단항 비용 + 분절 비용) 을 최소화하는 정확해.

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
        seam: ``{(a, b): p}``. a · b 가 다른 시트면 p 를 더한다. 두 정점은 scope 그래프에 있어야
            하고 p 는 유한한 0 이상. 순서는 상관없고 같은 쌍은 더한다. 없으면 분절 비용 0.
            ``assign_cost.AssignCost.seam_penalty`` 를 그대로 넣는다.
        connectivity: 영역 인접 관계와 프레임에 고정된 영역 (``graph/connectivity.py``). 주면
            시트마다 모든 영역이 고정 영역까지 이어지는 배정만 허용한다. 정점이 그래프와 같아야
            하므로 축약한 그래프에는 ``contract_connectivity`` 로 접은 것을 넘긴다. 없으면 연결성을
            보지 않는다.
        time_limit_s: 두 단계 합 시간 제한 [s]. 기본은 ``CFG.optimization.exact_solve_timeout_s``.
        max_vertices: 정확해를 시도하는 정점 수 상한. 기본은
            ``CFG.optimization.exact_solve_max_vertices``. 규모 측정에서 넘겨 쓴다.

    출력
        ``ExactSolveResult(cost, lower_bound, proven, sheet)``. ``sheet`` 는 scope 그래프의
        region_id → 시트 번호 (0 이 맨 앞, ``[0, K)`` 안). 시간 초과면 찾은 해와 하한을 그대로
        돌려주고 ``proven=False`` 다. 해를 못 찾았거나 정점 수가 상한을 넘으면 ``cost=inf``,
        ``sheet=None``, ``proven=False``. ``connectivity`` 가 있으면 시간 안에 연결된 해에 이르지
        못한 경우도 해 없음이다 (연결성을 어긴 중간 해는 돌려주지 않는다). 이때도 ``lower_bound``
        는 유효하다. ``n_cuts`` 는 절단면을 건 성분 수, ``n_rounds`` 는 1 단계를 푼 횟수.

    보장
        - 살아 있는 간선 u → v 마다 ``sheet[u] ≤ sheet[v]``, ``max_gap`` 이 있는 쌍은 그 상한 이내.
        - ``connectivity`` 가 있으면 ``find_unanchored(sheet, connectivity)`` 가 비어 있다.
        - ``cost`` 는 시트 맵에서 다시 합산한 값이다 (같은 시트 w 합 + 단항 비용 + 분절 비용).
        - 입력 그래프는 바뀌지 않는다.

    오류
        ValueError: K < 1, time_limit_s <= 0, scope 범위의 순환, 맞지 않는 ``unary`` · ``max_gap`` · ``seam``
            (빠지거나 모르는 정점, 길이 ≠ K, 음수 · 무한, 간선이 아닌 쌍, 음수 · 비정수 간격),
            그래프와 정점이 다르거나 고정 영역에 닿을 수 없는 영역이 있는 ``connectivity``.
    """
    return timed_solve_assign(
        graph,
        K,
        scope,
        unary=unary,
        max_gap=max_gap,
        seam=seam,
        connectivity=connectivity,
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
    seam: Seams | None = None,
    connectivity: Connectivity | None = None,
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
        seam=seam,
        connectivity=connectivity,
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
