from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import networkx as nx

if TYPE_CHECKING:
    from paper_theater.graph.structures import RegionGraph

EdgeScope = Literal["adj", "all"]
"""순환을 셀 간선 범위. adj 는 인접 간선만 (G1 판정값), all 은 비인접까지 (참고값)."""


def is_dag(g: nx.DiGraph) -> bool:
    """g 가 DAG 인지 (self-loop 는 순환으로 본다)."""
    return nx.is_directed_acyclic_graph(g)


def strongly_connected_components(g: nx.DiGraph) -> list[list[int]]:
    """SCC 목록. 성분 내부는 오름차순, 성분끼리는 최솟값 오름차순."""
    # 성분끼리 서로소라 리스트 사전순 정렬이 곧 최솟값 순이다
    return sorted(sorted(c) for c in nx.strongly_connected_components(g))


def cyclic_components(g: nx.DiGraph) -> list[list[int]]:
    """크기 2 이상이거나 self-loop 가 있는 SCC."""
    return [
        c
        for c in strongly_connected_components(g)
        if len(c) > 1 or g.has_edge(c[0], c[0])
    ]


def topological_order(g: nx.DiGraph) -> list[int]:
    """동률을 노드 번호 순으로 푼 위상 정렬. DAG 가 아니면 ValueError."""
    try:
        return list(nx.lexicographical_topological_sort(g))
    except nx.NetworkXUnfeasible as e:
        raise ValueError("graph has a cycle") from e


def scope_graph(g: RegionGraph, scope: EdgeScope) -> nx.DiGraph:
    """범위 안의 살아 있는 간선만 남긴 그래프. 정점은 전부 넣는다.

    web/src/lib/scc.ts 의 ``inScope`` 와 같은 규칙이다. deleted 간선과 방향 미정
    쌍은 ``g.nx`` 에 애초에 없으므로 저절로 빠진다.
    """
    if scope not in ("adj", "all"):
        raise ValueError(f"scope must be 'adj' or 'all', got {scope!r}")
    sub = nx.DiGraph()
    sub.add_nodes_from(g.nx.nodes)
    sub.add_edges_from(
        (u, v)
        for u, v, d in g.nx.edges(data=True)
        if scope == "all" or d["edge"].type == "adj"
    )
    return sub


def scc_ids(g: RegionGraph, scope: EdgeScope) -> dict[int, int]:
    """region_id → 순환 성분 번호. 번호는 cyclic_components 순서 (JSON scc_id_*)."""
    return {
        rid: i for i, c in enumerate(cyclic_components(scope_graph(g, scope))) for rid in c
    }
