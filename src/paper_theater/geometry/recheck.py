"""배치 후 비인접 간선 재검사 (#171).

담당: 이예은 · 정의: ``docs/assign-cost.md`` 「비인접 간선」

비인접 간선은 보수적 반경 ``T_mm·tanθ/s`` 안의 쌍으로 뽑는다 (``CFG.nonadjacent_radius_px``,
``pixel.relation.nonadjacent_edges``). 시트 간격의 총합 상한을 쓴 값이라, 실제 배치에서는 겹쳐 보일 수
없는 쌍도 들어 있다. z 가 정해지면 실제 간격으로 다시 본다.

- 시차로 두 시트가 서로 밀리는 최대 거리는 ``|z[b] − z[a]|·tanθ/s`` [px] 다 (:func:`parallax_reach_px`).
- 비인접 간선 u → v 의 영역 간 최단 거리 ``distance_px`` 가 그보다 크면 어느 시점에서도 겹쳐 보이지
  않는다 — **불필요 간선** (:func:`redundant_nonadj`). 같은 시트면 밀림이 0 이라 늘 불필요다.
- ``distance_px`` 를 모르는 간선 (예전 relation, 병합 축약으로 합쳐진 간선) 은 판단하지 않고 남긴다.
- 불필요 간선을 빼고 (:func:`without_edges`) 한 번 다시 배정 · 배치한 뒤, 뺀 간선이 새 배치에서
  순서가 뒤집혔고 실제 반경 안이면 **재위반**이다 (:func:`reviolated`). 고치지 않고 보고만 한다.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from paper_theater.config import CFG, Config
from paper_theater.graph.structures import RegionGraph

__all__ = [
    "parallax_reach_px",
    "redundant_nonadj",
    "reviolated",
    "without_edges",
]

_Pair = tuple[int, int]


def parallax_reach_px(dz_mm: float, consts: Config | None = None) -> float:
    """간격 ``dz_mm`` 인 두 시트가 시야각 θ 에서 서로 밀리는 최대 거리 [px]."""
    c = CFG if consts is None else consts
    return abs(dz_mm) * c.viewing.tan_theta / c.s_mm_per_px


def redundant_nonadj(
    sheet: Mapping[int, int],
    graph: RegionGraph,
    z: Mapping[int, float],
    groups: Iterable[Iterable[int]] = (),
    consts: Config | None = None,
) -> list[_Pair]:
    """살아 있는 비인접 간선 중 이 배치에서 겹쳐 보일 수 없는 것. ``(u, v)`` 오름차순.

    입력
        sheet: region_id → 시트 (축약 전 id, ``expand_sheet`` 결과). graph 의 모든 정점이 있어야 한다.
        graph: 배치에 쓴 그래프 (축약 전, 순환 처리 후).
        z: 시트 → z [mm] (``geometry.place.place``).
        groups: 병합 그룹. 같은 그룹 안의 간선은 축약으로 이미 사라지므로 보지 않는다.
    """
    member = {rid: i for i, grp in enumerate(groups) for rid in grp}
    out: list[_Pair] = []
    for u, v in sorted(graph.nx.edges):
        e = graph.nx.edges[u, v]["edge"]
        if e.type != "nonadj" or e.distance_px is None:
            continue
        if u in member and member.get(v) == member[u]:
            continue
        if e.distance_px > parallax_reach_px(z[sheet[v]] - z[sheet[u]], consts):
            out.append((u, v))
    return out


def without_edges(graph: RegionGraph, drop: Iterable[_Pair]) -> RegionGraph:
    """``drop`` 의 살아 있는 간선을 뺀 새 그래프. 정점 · 지운 간선 · 미정 쌍은 그대로다."""
    drop = set(drop)
    live = set(graph.nx.edges)
    missing = sorted(drop - live)
    if missing:
        raise ValueError(f"not live edges: {missing[:5]}")
    out = RegionGraph(graph.width, graph.height, graph.image_id)
    for v in graph.vertices:
        out.add_vertex(v)
    for e in graph.edges:
        if not e.deleted and (e.u, e.v) in drop:
            continue
        out.add_edge(e)
    for p in graph.undecided:
        out.add_undecided(p)
    return out


def reviolated(
    sheet: Mapping[int, int],
    graph: RegionGraph,
    z: Mapping[int, float],
    dropped: Iterable[_Pair],
    consts: Config | None = None,
) -> list[_Pair]:
    """뺐던 간선 중 새 배치에서 순서가 뒤집혔고 실제 반경 안이라 겹쳐 보일 수 있는 것.

    ``graph`` 는 간선을 빼기 **전** 그래프다 (뺀 간선의 ``distance_px`` 를 거기서 읽는다).
    """
    out: list[_Pair] = []
    for u, v in sorted(dropped):
        e = graph.nx.edges[u, v]["edge"]
        if sheet[u] <= sheet[v]:
            continue
        if e.distance_px <= parallax_reach_px(z[sheet[v]] - z[sheet[u]], consts):
            out.append((u, v))
    return out
