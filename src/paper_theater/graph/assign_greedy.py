"""간이 그리디 시트 배정 (Y2-8).

담당: 이예은 · 작업 항목: Y2-8

정수계획 배정(3.2)의 기준선이자 **풀이 시간 측정용**이다. 병합 전·후 그래프에서
t₀ / t₁ 을 재서 merge_sweep.csv 에 넣는다 (graph/cycle_stats.py).

알고리즘
-------
1. 범위 안의 살아 있는 간선을 w 내림차순(동률은 (u, v) 오름차순)으로 하나씩 넣는다.
   넣으면 순환이 생기는 간선(v 에서 u 로 이미 갈 수 있다)은 버린다 — 탐욕적 피드백
   간선 집합이다.
2. 남은 DAG 의 가장 앞 수준(``bounds.earliest_levels``)을 시트 번호로 쓴다. 0 이 맨 앞.
   시트 수는 남은 DAG 의 최장 경로 + 1 이라 Mirsky 상한을 저절로 지킨다.
3. 시트 수가 ``k_max`` (기본: 두께 상한 ``CFG.max_sheets_by_thickness``) 를 넘으면
   뒤쪽 시트를 ``k_max − 1`` 로 접는다.

u → v 는 "u 가 앞" 이므로 ``sheet[u] < sheet[v]`` 여야 지킨 것이다. 1 에서 버린 간선은
항상 어기고, 3 에서 접힌 간선도 어길 수 있다. 어긴 간선의 w 합이 위반 비용이다.

w 는 순환 해소 비용이다 (2026-09-30 확정, graph/from_relation.py ``edge_weight``).
인접 ``boundary_len × confidence``, 비인접과 confidence 없는 인접 ``ε × |Δd|`` (ε = 1e-3).
단위 px, 상한 없음 — 위반 비용 ``violated_w`` 도 px 단위다. 방향 미정 쌍은 순서 제약이
아니라 쓰지 않는다.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import networkx as nx

from paper_theater.graph.bounds import earliest_levels
from paper_theater.graph.cycles import EdgeScope, scope_graph
from paper_theater.graph.structures import RegionGraph

__all__ = ["GreedyAssignment", "greedy_assign", "timed_greedy_assign"]


@dataclass(frozen=True)
class GreedyAssignment:
    sheet: dict[int, int]
    """region_id → 시트 번호. 0 이 맨 앞."""
    n_sheets: int
    dropped: tuple[tuple[int, int], ...]
    """순환을 끊으려고 버린 간선 (u, v). 넣으려던 순서대로."""
    violated: tuple[tuple[int, int], ...]
    """``sheet[u] < sheet[v]`` 를 어긴 간선 전부 (dropped 포함). (u, v) 순."""
    violated_w: float
    """어긴 간선의 w 합."""
    dag: nx.DiGraph = field(compare=False, repr=False)
    """1 에서 남은 DAG (접기 전). 자유도(``bounds.freedom``)는 이 위에서 계산한다 —
    순환이 있는 원 그래프에서는 위상 정렬이 없어 계산할 수 없다."""


def greedy_assign(
    g: RegionGraph, scope: EdgeScope = "all", k_max: int | None = None
) -> GreedyAssignment:
    """그리디 시트 배정. ``scope`` 는 쓸 간선 범위, ``k_max`` 는 시트 수 상한."""
    if k_max is None:
        from paper_theater.config import CFG

        k_max = CFG.max_sheets_by_thickness
    if k_max < 1:
        raise ValueError(f"k_max must be >= 1, got {k_max}")

    sub = scope_graph(g, scope)
    # w 정의는 모듈 설명 참조
    w = {(u, v): g.nx.edges[u, v]["edge"].w for u, v in sub.edges}
    order = sorted(w, key=lambda e: (-w[e], e))

    dag = nx.DiGraph()
    dag.add_nodes_from(sub.nodes)
    dropped = []
    for u, v in order:
        if nx.has_path(dag, v, u):
            dropped.append((u, v))
        else:
            dag.add_edge(u, v)

    sheet = {rid: min(level, k_max - 1) for rid, level in earliest_levels(dag).items()}
    violated = tuple(sorted(e for e in w if sheet[e[0]] >= sheet[e[1]]))
    return GreedyAssignment(
        sheet=sheet,
        n_sheets=max(sheet.values(), default=-1) + 1,
        dropped=tuple(dropped),
        violated=violated,
        violated_w=sum((w[e] for e in violated), 0.0),
        dag=dag,
    )


def timed_greedy_assign(
    g: RegionGraph, scope: EdgeScope = "all", k_max: int | None = None
) -> tuple[GreedyAssignment, float]:
    """greedy_assign 과 벽시계 풀이 시간 [s] (``time.perf_counter``)."""
    t = time.perf_counter()
    res = greedy_assign(g, scope, k_max)
    return res, time.perf_counter() - t
