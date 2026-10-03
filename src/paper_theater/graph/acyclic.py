"""순환 해소 인터페이스 스텁 .
지금은 **더미**다. 실물 순환 해소가 오기 전에 팀원이 호출할 수 있게 시그니처만
고정해 둔 것이고, 실물이 와도 ``resolve_cycles(graph) -> RegionGraph`` 시그니처와
"입력은 고치지 않고 DAG 를 새로 돌려준다" 는 보장은 유지한다.

더미 동작
--------
살아 있는 간선 전부(adj + nonadj)로 잡은 순환 성분(``cycles.cyclic_components``)을
정점 하나로 병합한다. 간선을 지우는 대신 정점을 합치므로 결과는 항상 DAG 다.
"""

from __future__ import annotations

from dataclasses import replace

from paper_theater.graph.cycles import cyclic_components
from paper_theater.graph.structures import Edge, RegionGraph, Vertex

__all__ = ["resolve_cycles"]


def _merge_vertices(vs: list[Vertex], rid: int) -> Vertex:
    area = sum(v.area for v in vs)
    lo = min(v.depth_min for v in vs)
    hi = max(v.depth_max for v in vs)
    repr_ = sum(v.depth_repr * v.area for v in vs) / area
    return Vertex(
        region_id=rid,
        # 부동소수 오차로 범위를 벗어나지 않게 자른다
        depth_repr=min(max(repr_, lo), hi),
        area=area,
        depth_min=lo,
        depth_max=hi,
        touches_frame=any(v.touches_frame for v in vs),
    )


def _merge_edges(es: list[Edge], u: int, v: int) -> Edge:
    if len(es) == 1:
        # 합칠 것이 없으면 id 만 옮긴다 (순환 없는 그래프는 간선이 그대로 나온다)
        return replace(es[0], u=u, v=v)
    adj = [e for e in es if e.type == "adj"]
    w = sum(e.w for e in es)
    if not adj:
        return Edge(u, v, w, "nonadj", None)
    boundary_len = sum(e.boundary_len for e in adj)
    measured = [e for e in adj if e.confidence is not None]
    confidence = None
    if measured:
        c = sum(e.confidence * e.boundary_len for e in measured) / sum(
            e.boundary_len for e in measured
        )
        # 가중 평균이 부동소수 오차로 [0, 1] 을 벗어나지 않게 자른다
        lo = min(e.confidence for e in measured)
        hi = max(e.confidence for e in measured)
        confidence = min(max(c, lo), hi)
    return Edge(u, v, w, "adj", boundary_len, confidence=confidence)


def resolve_cycles(graph: RegionGraph) -> RegionGraph:
    """순환을 없앤 새 영역 그래프. 지금은 더미 — 순환 성분을 정점 하나로 병합한다.

    입력
        graph: 순환이 있어도 되는 영역 그래프. 고치지 않는다.

    출력
        새 RegionGraph (width / height / image_id 는 입력과 같다).

        - 정점: 순환 성분마다 하나로 병합한다. region_id 는 성분의 최솟값, area 는
          합, depth_min / depth_max 는 최소 / 최대, depth_repr 은 면적 가중 평균,
          touches_frame 은 하나라도 True 면 True, split_from 은 None.
          성분에 들지 않은 정점은 그대로 옮긴다.
        - 살아 있는 간선: 끝점을 병합 후 id 로 옮기고, 같은 (u, v) 가 된 간선들은
          하나로 합친다. w 는 합, adj 가 하나라도 있으면 type="adj" 이고
          boundary_len 은 adj 간선의 합, confidence 는 confidence 가 있는 adj 간선의
          boundary_len 가중 평균 (없으면 None). 하나뿐이면 id 만 바꾼다.
          성분 내부 간선은 없앤다.
        - 삭제된 간선 · 방향 미정 쌍: 병합 후 id 로 옮긴다. 성분 내부가 된 것과
          RegionGraph 제약 (같은 쌍에 살아 있는 간선, 삭제 간선과 미정 쌍의 공존,
          중복) 에 걸리는 것은 버린다. 삭제 간선을 미정 쌍보다 먼저 넣는다.

    보장
        - 결과의 ``nx`` 는 DAG 다.
        - 순환이 없는 입력이면 정점 · 간선 · 미정 쌍이 입력과 같은 값이다.
        - 입력 그래프는 바뀌지 않는다.

    오류
        없음. 입력이 RegionGraph 의 불변식을 지키면 항상 성공한다.
    """
    comps = cyclic_components(graph.nx)
    to_new = {rid: rid for rid in graph.nx.nodes}
    for c in comps:
        for rid in c:
            to_new[rid] = c[0]  # 성분 내부는 오름차순이라 c[0] 이 최솟값

    out = RegionGraph(graph.width, graph.height, graph.image_id)

    members: dict[int, list[Vertex]] = {}
    for v in graph.vertices:
        members.setdefault(to_new[v.region_id], []).append(v)
    for rid, vs in members.items():
        out.add_vertex(vs[0] if len(vs) == 1 else _merge_vertices(vs, rid))

    live: dict[tuple[int, int], list[Edge]] = {}
    deleted: list[Edge] = []
    for e in graph.edges:
        if e.deleted:
            deleted.append(e)
            continue
        u, v = to_new[e.u], to_new[e.v]
        if u != v:
            live.setdefault((u, v), []).append(e)
    # 성분을 축약한 그래프는 DAG 라 (u, v) 와 (v, u) 가 함께 생기지 않는다
    for (u, v), es in sorted(live.items()):
        out.add_edge(_merge_edges(es, u, v))

    def has_live(a: int, b: int) -> bool:
        return out.nx.has_edge(a, b) or out.nx.has_edge(b, a)

    kept_deleted: set[tuple[int, int]] = set()
    for e in deleted:
        u, v = to_new[e.u], to_new[e.v]
        if u == v or has_live(u, v) or (u, v) in kept_deleted:
            continue
        out.add_edge(replace(e, u=u, v=v))
        kept_deleted.add((u, v))

    kept_undecided: set[tuple[int, int]] = set()
    for p in graph.undecided:
        a, b = sorted((to_new[p.a], to_new[p.b]))
        if (
            a == b
            or has_live(a, b)
            or (a, b) in kept_deleted
            or (b, a) in kept_deleted
            or (a, b) in kept_undecided
        ):
            continue
        out.add_undecided(replace(p, a=a, b=b))
        kept_undecided.add((a, b))

    return out
