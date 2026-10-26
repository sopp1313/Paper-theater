"""분할 뒤 그래프 갱신 — 영역 하나를 자른 라벨맵에 맞춰 그래프를 고친다.

담당: 이윤교 · 순환 처리의 분할 선택지 (Y6-5) 가 부른다.

왜 따로 있는가
--------------
``pixel.split.split_region`` 은 라벨맵만 고친다. 순환 처리 쪽이 「이 영역을 자르면 순환
비용이 얼마가 되는가」를 보려면 자른 뒤의 그래프가 필요하다. ``graph_from_labels`` 로 처음부터
다시 만들면 두 가지가 문제다.

- 느리다. 비인접 쌍 거리 계산이 영역마다 거리 변환을 해서 판정 표본 한 장에 1~7 초다.
  분할 후보마다 부르면 후보 수만큼 곱해진다. 여기서는 조각에만 거리 변환을 한다.
- 순환 처리가 이미 내린 결정 (지운 간선) 이 사라진다. 여기서는 자른 영역에 걸린 것만 바꾼다.

규칙
----
- **조각**: ``region_id`` 와, ``new_labels`` 에 있지만 ``g`` 에는 없는 라벨들. ``split_region`` 이
  가까운 쪽 큰 조각에 ``region_id`` 를 물려주고 나머지에 N, N+1, ... 을 주는 것과 맞는다.
- **조각 정점**은 ``new_labels`` 로 다시 잰다 (:func:`from_relation.vertices_from_labels` 와 같은 값).
  ``split_from`` 은 원래 영역 번호다. 이미 분할로 생긴 영역을 다시 자르면 맨 처음 원본
  (``g`` 의 ``split_from``) 을 이어받는다. 조각끼리 ``split_from`` 이 같아서 Y3-6 분절 가시
  길이 (``metrics.seam_length``) 가 절단선을 센다.
- **조각이 낀 쌍** (조각–이웃, 조각–조각) 의 간선 · 방향 미정 쌍은 ``graph_from_labels`` 와 같은
  방법으로 새로 만든다 — ``pixel.relation`` 의 ``adjacent_edges`` · ``nonadjacent_edges`` 와
  ``from_relation`` 의 w. 새로 만든 간선은 지운 간선이 아니다.
- ``region_id`` 가 끼었던 옛 간선 · 미정 쌍은 버린다 (지운 간선 기록 포함). 나머지 정점 · 간선 ·
  미정 쌍은 ``deleted`` 표시까지 그대로 옮긴다.

보장
----
``g`` 가 ``graph_from_labels(labels, depth)`` 이고 ``new_labels`` 가 ``labels`` 에서 ``region_id``
화소만 바꾼 것이면, 결과는 ``graph_from_labels(new_labels, depth)`` 에서 조각의 ``split_from`` 만
채운 것과 같다 (정점 · 간선 · w · 미정 쌍 전부).

부르는 쪽 몫
------------
- 결과에 새 순환이 생길 수 있다. 순환 처리를 다시 하는 것은 부르는 쪽이다. 분할 선택지의
  비용은 「``cut_visible_len`` + 자른 뒤 그 성분의 최소 삭제 비용」이다 (``acyclic_ilp`` 의
  ``split_options`` 자리).
- ``region_id`` 가 병합 그룹 (``CycleResolution.merge_groups``) 에 들어 있었다면 그 그룹도
  부르는 쪽이 다시 정한다. 이 함수는 ``g`` 의 정점 · 간선만 본다. 그래서 ``g`` 는 병합 그룹을
  축약하기 **전** 그래프여야 한다 (라벨맵의 영역 번호와 정점이 일대일).
"""

from __future__ import annotations

import dataclasses

import numpy as np

from paper_theater.graph.adjacency import boundary_by_key
from paper_theater.graph.from_relation import add_relation_edges, vertices_from_labels
from paper_theater.graph.structures import RegionGraph, Vertex
from paper_theater.pixel.relation import adjacent_edges, nonadjacent_edges

__all__ = ["graph_after_split"]

_DEPTH_TOL = 1e-4
"""영역이 그대로인지 볼 때 깊이 통계 허용 오차. 면적은 정확히 맞춰 본다."""


def _key_ids(key: str) -> tuple[int, int]:
    a, b = key.split("-")
    return int(a), int(b)


def _same_region(old: Vertex, new: Vertex | None) -> bool:
    """같은 화소의 영역인지. 깊이 통계는 다른 경로로 저장 · 반올림됐을 수 있어 허용 오차를 둔다."""
    if new is None or new.area != old.area or new.touches_frame != old.touches_frame:
        return False
    pairs = [
        (old.depth_repr, new.depth_repr),
        (old.depth_min, new.depth_min),
        (old.depth_max, new.depth_max),
    ]
    return all(abs(a - b) <= _DEPTH_TOL for a, b in pairs)


def graph_after_split(
    g: RegionGraph,
    new_labels: np.ndarray,
    depth: np.ndarray,
    region_id: int,
    *,
    nonadjacent: bool = True,
) -> RegionGraph:
    """``region_id`` 를 자른 라벨맵 ``new_labels`` 에 맞춘 새 그래프. ``g`` 는 바꾸지 않는다.

    입력
        g: 자르기 전 그래프. 병합 그룹을 축약하기 전 것 (정점 = 라벨맵의 영역).
            순환 처리로 지운 간선이 있어도 된다.
        new_labels: ``split_region`` 이 돌려준 라벨맵. ``region_id`` 화소만 바뀌어 있어야 한다.
        depth: 깊이맵 (H×W, [0, 1], 클수록 멀다). ``g`` 를 만들 때 쓴 것.
        region_id: 자른 영역.
        nonadjacent: 조각의 비인접 간선도 만들지. ``graph_from_labels`` 와 같은 기본값 (True).
            ``g`` 를 비인접 없이 만들었다면 False 로 맞춘다.

    출력
        새 RegionGraph. 정점 순서 · 간선 규칙은 모듈 설명 「규칙」.

    오류
        ValueError: 크기가 ``g`` 와 다를 때, ``region_id`` 가 ``g`` 나 ``new_labels`` 에 없을 때,
            새 라벨이 없을 때 (자르지 않았다), ``g`` 의 다른 영역이 ``new_labels`` 에서 사라졌거나
            면적 · 깊이 통계가 달라졌을 때 (``region_id`` 밖의 화소가 바뀌었다 = 다른 라벨맵).
    """
    labels = np.asarray(new_labels)
    depth = np.asarray(depth)
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(
            f"new_labels 는 2 차원 정수 배열이어야 한다: shape={labels.shape}, dtype={labels.dtype}"
        )
    if labels.shape != (g.height, g.width):
        raise ValueError(f"라벨맵 {labels.shape} 이 그래프 크기 {(g.height, g.width)} 와 다르다")
    if depth.shape != labels.shape:
        raise ValueError(f"라벨맵 {labels.shape} 과 깊이맵 {depth.shape} 크기가 다르다")
    region_id = int(region_id)
    if region_id not in g.nx:
        raise ValueError(f"region_id {region_id} 가 그래프에 없다")

    measured = {v.region_id: v for v in vertices_from_labels(labels, depth)}
    if region_id not in measured:
        raise ValueError(f"region_id {region_id} 가 new_labels 에 없다")
    added = sorted(rid for rid in measured if rid not in g.nx)
    if not added:
        raise ValueError(f"new_labels 에 새 라벨이 없다 — 영역 {region_id} 를 자르지 않았다")
    for v in g.vertices:
        if v.region_id != region_id and not _same_region(v, measured.get(v.region_id)):
            raise ValueError(
                f"영역 {v.region_id} 가 g 와 다르다 — new_labels 는 region_id 화소만 바꾼 것이어야 한다"
            )

    pieces = [region_id, *added]
    piece_set = set(pieces)
    origin = g.nx.nodes[region_id]["vertex"].split_from
    root = region_id if origin is None else origin

    out = RegionGraph(g.width, g.height, g.image_id)
    for v in g.vertices:
        if v.region_id != region_id:
            out.add_vertex(v)
    for rid in pieces:
        out.add_vertex(dataclasses.replace(measured[rid], split_from=root))
    for e in g.edges:
        if region_id not in (e.u, e.v):
            out.add_edge(e)
    for p in g.undecided:
        if region_id not in (p.a, p.b):
            out.add_undecided(p)

    boundary = boundary_by_key(labels)
    touched = {k: pts for k, pts in boundary.items() if piece_set & set(_key_ids(k))}
    relation = adjacent_edges(labels, depth, touched)
    if nonadjacent:
        relation += nonadjacent_edges(labels, depth, set(boundary), only=pieces)
    add_relation_edges(out, relation)
    return out
