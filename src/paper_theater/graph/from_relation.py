"""관계 추출 출력 (pixel/relation.py, L2-8 / L2-10) → RegionGraph.

relation 간선 하나는 ``a, b, direction, kind, confidence, band_median_a/b,
features.boundary_len_px`` 를 가진다. 이렇게 옮긴다.

- ``direction`` +1 → ``Edge(a, b)``, −1 → ``Edge(b, a)``, 0 → ``Undecided(min, max)``.
  **±1 은 입력 (a, b) 순서 그대로 해석하고, 0 은 (min(a,b), max(a,b)) 로
  정규화한다.** relation 출력은 a < b 지만 이 함수는 그것에 기대지 않는다.
- ``kind`` "adjacent" → "adj", "nonadjacent" → "nonadj"
- ``boundary_len`` adj 는 ``features.boundary_len_px``, nonadj 는 None
- ``confidence`` 는 원값 그대로 ``Edge.confidence`` / ``Undecided.confidence``
- ``w`` 는 :func:`edge_weight` 로 계산한다 (아래)

간선 가중치 w (2026-09-30 확정)
------------------------------
w 는 간선을 어겼을 때(삭제·역전)의 기대 피해이고, 순환 해소는 w 합을 최소화한다.
단위 px, ``w >= 0``, 상한 없음.

- 인접: ``w = boundary_len × confidence`` — 틀린 가림이 보이는 경계 길이 × 관계가 맞을
  확률. confidence 임시식(L2-11, ``x = |Δd|·L``)에 이미 L 이 들어 있어 경계 길이가 두 번
  반영되는데, **의도한 것이다** (긴 경계일수록 확신도 크고 피해도 크다).
- 인접인데 confidence 가 None: ``w = ε × |Δd|``, |Δd| 는 두 정점의 ``depth_repr`` 차.
  relation 의 band_median 은 경계 밴드 값이라 대표 깊이가 아니므로 쓰지 않는다.
  from_relation 호출마다 개수를 경고 로그로 남긴다.
- 비인접: ``w = ε × |Δd|``, |Δd| 는 ``band_median_a/b`` 차. 비인접 간선의 band_median 은
  영역 전체 중앙값이라 (pixel/relation.py ``nonadjacent_edges``) ``depth_repr`` 과 같다.
  없으면 ``depth_repr`` 로 계산한다.

ε 는 ``CFG.optimization.edge_weight_eps`` (1e-3). 인접보다 먼저 끊되 깊이 차가 큰
관계는 더 보존한다. from_relation 과 graph_from_labels 둘 다 이 함수 하나를 거친다.

깊이 규약
---------
relation.py 와 graph 쪽은 같은 규약을 따른다 — depth.npz 는 [0,1] 에서
**클수록 멀다** (pixel/depth.py). relation 의 ``direction_from_medians`` 는 이
규약대로 "작은 값이 앞" 이고, graph 쪽은 ``structures.is_in_front`` 로 같은 것을
적어 둔다. 모델 원출력 방향은 depth.py 가 ``config.depth_raw_larger_is_near`` 로
이미 맞춰 저장하므로, 둘 다 뒤집을 일이 없다.

그래도 방향이 정해진 간선마다 ``band_median_a/b`` 로 is_in_front 를 다시 불러
relation 의 방향과 대조한다. 규약이 한쪽에서만 바뀌거나 깨진 relation.json 이
들어오면 :class:`DepthConventionError` 로 멈춘다. (assert 는 ``-O`` 에서 꺼지므로
쓰지 않는다.)
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

from paper_theater.config import CFG
from paper_theater.graph import structures
from paper_theater.graph.structures import Edge, RegionGraph, Undecided, Vertex

if TYPE_CHECKING:
    import numpy as np

_KIND = {"adjacent": "adj", "nonadjacent": "nonadj"}

log = logging.getLogger(__name__)


class DepthConventionError(ValueError):
    """relation 의 direction 이 structures.is_in_front 규약과 반대다."""


def _check_depth_convention(edge: dict) -> None:
    ma, mb = edge.get("band_median_a"), edge.get("band_median_b")
    if ma is None or mb is None:
        raise ValueError(
            f"edge {edge['a']}-{edge['b']}: direction {edge['direction']} "
            "but band medians are missing"
        )
    # 모듈 속성으로 부른다 (테스트가 규약 상수를 바꿔 볼 수 있게)
    if edge["direction"] == 1:
        ok = structures.is_in_front(ma, mb)
    else:
        ok = structures.is_in_front(mb, ma)
    if not ok:
        raise DepthConventionError(
            f"edge {edge['a']}-{edge['b']}: relation direction {edge['direction']} "
            f"(median a={ma}, b={mb}) disagrees with structures.is_in_front "
            f"(DEPTH_LARGER_IS_FARTHER={structures.DEPTH_LARGER_IS_FARTHER}). "
            "depth.npz contract is 'larger is farther' (pixel/depth.py); "
            "check which side changed the convention or whether relation.json is corrupt."
        )


def _boundary_len(edge: dict, kind: str) -> int | None:
    if kind == "nonadj":
        return None
    length = int(edge["features"]["boundary_len_px"])
    if length <= 0:
        raise ValueError(
            f"adjacent edge {edge['a']}-{edge['b']} has boundary_len_px={length}"
        )
    return length


def edge_weight(
    edge: dict,
    kind: str,
    boundary_len: int | None,
    depth_repr: Mapping[int, float],
    eps: float | None = None,
) -> float:
    """relation 간선 하나의 w (모듈 설명 「간선 가중치 w」). ``depth_repr`` 은 region_id → 대표 깊이."""
    eps = CFG.optimization.edge_weight_eps if eps is None else eps
    a, b = int(edge["a"]), int(edge["b"])
    conf = edge.get("confidence")
    if kind == "adj":
        if conf is not None:
            return float(boundary_len * conf)
        # band_median 은 경계 밴드 값이라 쓰지 않는다
        return float(eps * abs(depth_repr[a] - depth_repr[b]))
    ma, mb = edge.get("band_median_a"), edge.get("band_median_b")
    if ma is None or mb is None:
        ma, mb = depth_repr[a], depth_repr[b]
    return float(eps * abs(ma - mb))


def vertices_from_labels(labels: np.ndarray, depth: np.ndarray) -> list[Vertex]:
    """라벨맵과 깊이맵으로 정점을 만든다. from_relation 에 그대로 넘긴다.

    깊이 통계는 ``segment.region_meta`` 와 같은 값이다 (depth.json "regions" 와 일치).

    - ``depth_repr`` 중앙값
    - ``depth_min`` / ``depth_max`` **p10 / p90** — 극값이 아니다. 그래서
      ``depth_max - depth_min`` 이 merge.py 의 τ 와 같은 정의의 내부 깊이 범위다
      (순환 원인 분류 Y2-5 가 이 값을 τ 와 비교한다).
    """
    from paper_theater.pixel.segment import region_meta

    return [
        Vertex(
            region_id=r["id"],
            depth_repr=r["depth_median"],
            area=r["area_px"],
            depth_min=r["depth_p10"],
            depth_max=r["depth_p90"],
            touches_frame=r["touches_image_border"],
        )
        for r in region_meta(labels, depth=depth)
    ]


def from_relation(
    edges: Iterable[dict],
    vertices: Iterable[Vertex],
    *,
    image_id: str,
    width: int,
    height: int,
) -> RegionGraph:
    """relation 간선 목록과 정점으로 RegionGraph 를 만든다.

    정점은 relation 출력에 없어서 따로 받는다. 같은 쌍이 두 번 나오거나
    (예: adjacent 와 nonadjacent 로 한 번씩) 역방향이 겹치면 RegionGraph 가
    ValueError 를 낸다.
    """
    g = RegionGraph(width, height, image_id)
    for v in vertices:
        g.add_vertex(v)
    add_relation_edges(g, edges)
    return g


def add_relation_edges(g: RegionGraph, edges: Iterable[dict]) -> None:
    """relation 간선들을 이미 정점이 있는 ``g`` 에 넣는다 (:func:`from_relation` 의 간선 쪽).

    w 의 ``depth_repr`` 은 ``g`` 의 정점에서 읽는다. ``graph.split_graph`` 도 이 함수로
    조각에 걸린 간선만 새로 넣는다.
    """
    depth_repr = {v.region_id: v.depth_repr for v in g.vertices}
    n_adj_no_conf = 0

    for edge in edges:
        a, b, direction = int(edge["a"]), int(edge["b"]), edge["direction"]
        if edge["kind"] not in _KIND:
            raise ValueError(f"edge {a}-{b}: unknown kind {edge['kind']!r}")
        kind = _KIND[edge["kind"]]
        length = _boundary_len(edge, kind)
        conf = edge.get("confidence")

        if direction == 0:
            g.add_undecided(Undecided(min(a, b), max(a, b), kind, length, conf))
            continue
        if direction not in (1, -1):
            raise ValueError(f"edge {a}-{b}: direction must be -1, 0 or 1, got {direction!r}")
        _check_depth_convention(edge)
        u, v = (a, b) if direction == 1 else (b, a)
        w = edge_weight(edge, kind, length, depth_repr)
        if kind == "adj" and conf is None:
            n_adj_no_conf += 1
        dist = edge.get("distance_px") if kind == "nonadj" else None
        g.add_edge(
            Edge(
                u, v, w, kind, length, confidence=conf,
                distance_px=None if dist is None else float(dist),
            )
        )
    if n_adj_no_conf:
        log.warning(
            "%s: confidence 가 없는 인접 간선 %d개 — w = ε·|Δd| (depth_repr) 로 계산",
            g.image_id,
            n_adj_no_conf,
        )


def graph_from_labels(
    labels: np.ndarray,
    depth: np.ndarray,
    *,
    image_id: str,
    boundary: dict[str, np.ndarray] | None = None,
    relation_edges: Iterable[dict] | None = None,
    nonadjacent: bool = True,
) -> RegionGraph:
    """라벨맵·깊이맵 → RegionGraph. 계측기(scripts/gates)가 쓰는 한 줄짜리 입구.

    ``relation_edges`` 를 주면 (relation.json 의 ``edges``) 그대로 쓰고, 없으면
    ``pixel.relation`` 으로 인접 (+ 비인접) 간선을 새로 만든다. ``boundary`` 가
    없으면 라벨맵에서 센다 (``adjacency.boundary_by_key``).
    """
    if relation_edges is None:
        from paper_theater.graph.adjacency import boundary_by_key
        from paper_theater.pixel.relation import adjacent_edges, nonadjacent_edges

        if boundary is None:
            boundary = boundary_by_key(labels)
        relation_edges = list(adjacent_edges(labels, depth, boundary))
        if nonadjacent:
            # 인접 쌍 키를 넘겨야 비인접 검사가 인접 쌍을 다시 만들지 않는다 (L2-10)
            relation_edges += nonadjacent_edges(labels, depth, set(boundary))
    height, width = labels.shape
    return from_relation(
        relation_edges,
        vertices_from_labels(labels, depth),
        image_id=image_id,
        width=width,
        height=height,
    )
