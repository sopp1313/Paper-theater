from __future__ import annotations

import networkx as nx

from paper_theater.graph.cycles import topological_order


def earliest_levels(g: nx.DiGraph) -> dict[int, int]:
    """노드별 가장 앞 시트 수준 (들어오는 간선 없으면 0). DAG 가 아니면 ValueError."""
    level: dict[int, int] = {}
    for v in topological_order(g):
        level[v] = max((level[u] + 1 for u in g.predecessors(v)), default=0)
    return {v: level[v] for v in sorted(level)}


def longest_path_length(g: nx.DiGraph) -> int:
    """간선 수 기준 최장 경로 길이. 빈 그래프면 0."""
    return max(earliest_levels(g).values(), default=0)


def min_sheets(g: nx.DiGraph) -> int:
    """순서를 지키는 데 필요한 최소 시트 수. 빈 그래프면 0."""
    return longest_path_length(g) + 1 if g.number_of_nodes() else 0


def condensed_levels(g: nx.DiGraph) -> dict[int, int]:
    """순환을 SCC 하나로 축약한 뒤의 earliest_levels. 같은 SCC 는 같은 수준이다.

    순환 안에서는 앞뒤를 정할 수 없으므로 한 시트에 둘 수밖에 없다. DAG 면
    earliest_levels 와 같다.
    """
    c = nx.condensation(g)
    level = earliest_levels(c)
    return {v: level[c.graph["mapping"][v]] for v in sorted(g.nodes)}


def condensed_min_sheets(g: nx.DiGraph) -> int:
    """SCC 축약 후 필요한 최소 시트 수 (최장 경로 + 1). 빈 그래프면 0."""
    return max(condensed_levels(g).values(), default=-1) + 1


def latest_levels(g: nx.DiGraph, k: int) -> dict[int, int]:
    """k 장 중 노드별 가장 뒤 시트 수준. k < min_sheets 면 ValueError."""
    need = min_sheets(g)
    if k < need:
        raise ValueError(f"k={k} is below min_sheets={need}")
    down: dict[int, int] = {}
    for v in reversed(topological_order(g)):
        down[v] = max((down[w] + 1 for w in g.successors(v)), default=0)
    return {v: k - 1 - down[v] for v in sorted(down)}


def freedom(g: nx.DiGraph, k: int) -> dict[int, int]:
    """노드별 배치 가능한 시트 수준 개수 (latest - earliest + 1)."""
    lo, hi = earliest_levels(g), latest_levels(g, k)
    return {v: hi[v] - lo[v] + 1 for v in lo}


def condensed_freedom(g: nx.DiGraph, k: int) -> dict[int, int]:
    """SCC 축약 그래프 위의 freedom. 같은 SCC 는 같은 값. 순환이 있어도 된다.

    참고값이다 — 자유도 판정값은 그리디 배정 DAG (``GreedyAssignment.dag``) 위의
    :func:`freedom` 이다. 축약은 순환 안 정점을 한 시트에 묶어 두므로 개별 정점의
    자유도를 표현하지 못한다. k < condensed_min_sheets 면 ValueError.
    """
    c = nx.condensation(g)
    f = freedom(c, k)
    return {v: f[c.graph["mapping"][v]] for v in sorted(g.nodes)}


def freedom_curve(
    g: nx.DiGraph, k_max: int, *, condensed: bool = False
) -> list[dict[str, float | int]]:
    """k = 최소 시트 수부터 k_max 까지 k 마다 자유도 요약.

    한 줄은 ``{"k", "mean_freedom", "n_fixed"}`` — 정점 평균 freedom 과, freedom 이
    1 (배치할 시트가 하나뿐) 인 정점 수. ``condensed`` 면 :func:`condensed_freedom`
    (순환 허용), 아니면 :func:`freedom` (DAG 필요). 최소 시트 수가 k_max 보다 크거나
    빈 그래프면 빈 목록.
    """
    if condensed:
        k_min, f_at = condensed_min_sheets(g), condensed_freedom
    else:
        k_min, f_at = min_sheets(g), freedom
    rows: list[dict[str, float | int]] = []
    for k in range(max(k_min, 1), k_max + 1) if g.number_of_nodes() else ():
        f = f_at(g, k)
        rows.append(
            {
                "k": k,
                "mean_freedom": sum(f.values()) / len(f),
                "n_fixed": sum(1 for x in f.values() if x == 1),
            }
        )
    return rows
