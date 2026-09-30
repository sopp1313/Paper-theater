"""관계 추출 출력 (pixel/relation.py, L2-8 / L2-10) → RegionGraph.

relation 간선 하나는 ``a, b, direction, kind, confidence, band_median_a/b,
features.boundary_len_px`` 를 가진다. 이렇게 옮긴다.

- ``direction`` +1 → ``Edge(a, b)``, −1 → ``Edge(b, a)``, 0 → ``Undecided(min, max)``.
  **±1 은 입력 (a, b) 순서 그대로 해석하고, 0 은 (min(a,b), max(a,b)) 로
  정규화한다.** relation 출력은 a < b 지만 이 함수는 그것에 기대지 않는다.
- ``kind`` "adjacent" → "adj", "nonadjacent" → "nonadj"
- ``boundary_len`` adj 는 ``features.boundary_len_px``, nonadj 는 None
- ``confidence`` 는 원값 그대로 ``Edge.confidence`` / ``Undecided.confidence``

**w 정의 미확정 (팀 확인 필요).** 지금은 임시로 ``w = confidence`` 이고,
confidence 가 None 이면 ``missing_w`` (기본 0.0) 를 쓴다. nonadj 는 confidence 가
항상 None 이라 w = 0.0 이 된다 — 순환을 끊을 때 보수적 간선이 먼저 잘린다.
w 가 솔버 가중치로 확정되면 여기만 고친다.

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

from collections.abc import Iterable

from paper_theater.graph import structures
from paper_theater.graph.structures import Edge, RegionGraph, Undecided, Vertex

_KIND = {"adjacent": "adj", "nonadjacent": "nonadj"}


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


def from_relation(
    edges: Iterable[dict],
    vertices: Iterable[Vertex],
    *,
    image_id: str,
    width: int,
    height: int,
    missing_w: float = 0.0,
) -> RegionGraph:
    """relation 간선 목록과 정점으로 RegionGraph 를 만든다.

    정점은 relation 출력에 없어서 따로 받는다. 같은 쌍이 두 번 나오거나
    (예: adjacent 와 nonadjacent 로 한 번씩) 역방향이 겹치면 RegionGraph 가
    ValueError 를 낸다.
    """
    g = RegionGraph(width, height, image_id)
    for v in vertices:
        g.add_vertex(v)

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
        w = conf if conf is not None else missing_w
        g.add_edge(Edge(u, v, w, kind, length, confidence=conf))
    return g
