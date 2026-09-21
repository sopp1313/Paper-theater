from __future__ import annotations

import networkx as nx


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
