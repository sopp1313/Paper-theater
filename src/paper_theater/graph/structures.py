from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import networkx as nx

SCHEMA_VERSION = "1.1"

# depth.npz 의 규약 ([0,1], 클수록 멀다 — pixel/depth.py) 을 적어 둔 것이다. 스위치가 아니다.
# 모델이 disparity 를 내면 config.depth_raw_larger_is_near 로 depth.py 가 저장 전에 뒤집는다.
# 여기까지 뒤집으면 두 번 뒤집혀 앞뒤가 반대가 된다. pixel/relation.py 도 같은 규약을 따른다.
DEPTH_LARGER_IS_FARTHER = True


def is_in_front(a: float, b: float) -> bool:
    """깊이 a 가 b 보다 카메라에 가까운지."""
    return a < b if DEPTH_LARGER_IS_FARTHER else a > b


def _check_boundary_len(kind: str, boundary_len: int | None) -> None:
    if kind == "adj":
        if boundary_len is None or boundary_len <= 0:
            raise ValueError("adj edge needs boundary_len > 0")
    elif kind == "nonadj":
        if boundary_len is not None:
            raise ValueError("nonadj edge must have boundary_len=None")
    else:
        raise ValueError(f"type must be 'adj' or 'nonadj', got {kind!r}")


def _check_confidence(confidence: float | None) -> None:
    if confidence is not None and not 0.0 <= confidence <= 1.0:
        raise ValueError(f"confidence must be in [0, 1] or None, got {confidence}")


@dataclass(frozen=True)
class Vertex:
    region_id: int
    depth_repr: float
    area: int
    depth_min: float
    depth_max: float
    touches_frame: bool
    split_from: int | None = None  # 분할로 생긴 정점이면 원본 region_id

    def __post_init__(self) -> None:
        if self.region_id < 0:
            raise ValueError(f"region_id must be >= 0, got {self.region_id}")
        if self.area <= 0:
            raise ValueError(f"area must be > 0, got {self.area}")
        if self.depth_min > self.depth_max:
            raise ValueError(
                f"depth_min {self.depth_min} > depth_max {self.depth_max}"
            )
        if not self.depth_min <= self.depth_repr <= self.depth_max:
            raise ValueError(
                f"depth_repr {self.depth_repr} outside "
                f"[{self.depth_min}, {self.depth_max}]"
            )
        if self.split_from is not None and self.split_from < 0:
            raise ValueError(f"split_from must be >= 0, got {self.split_from}")


@dataclass(frozen=True)
class Edge:
    """u 가 v 보다 앞이라는 뜻의 방향 간선.

    w 는 순환 해소 비용 (px 단위 기대 피해, >= 0, 상한 없음 — 정의는
    graph/from_relation.py ``edge_weight``), confidence 는 관계 추출이 낸 원래
    신뢰도다 (None 은 측정하지 못함). deleted 는 순환 해소 과정에서 지운 간선이다.
    distance_px 는 비인접 간선의 두 영역 사이 최단 거리 [px] (``pixel.relation.nonadjacent_edges``)
    로, 배치 후 재검사 (``geometry.recheck``) 가 쓴다. 인접 간선과 모르는 경우는 None.
    """

    u: int
    v: int
    w: float
    type: Literal["adj", "nonadj"] = "adj"
    boundary_len: int | None = None
    deleted: bool = False
    confidence: float | None = None
    distance_px: float | None = None

    def __post_init__(self) -> None:
        if self.u == self.v:
            raise ValueError(f"self-loop not allowed: {self.u}")
        if not self.w >= 0.0:  # nan 도 거부한다
            raise ValueError(f"w must be >= 0, got {self.w}")
        _check_boundary_len(self.type, self.boundary_len)
        _check_confidence(self.confidence)
        if self.distance_px is not None:
            if self.type != "nonadj":
                raise ValueError(f"distance_px is for nonadj edges, got type {self.type!r}")
            if not self.distance_px >= 0.0:  # nan 도 거부한다
                raise ValueError(f"distance_px must be >= 0, got {self.distance_px}")


@dataclass(frozen=True)
class Undecided:
    """방향을 정하지 못한 쌍 (a < b). 순서 제약이 없어 그래프에는 넣지 않는다."""

    a: int
    b: int
    kind: Literal["adj", "nonadj"] = "adj"
    boundary_len: int | None = None
    confidence: float | None = None

    def __post_init__(self) -> None:
        if self.a >= self.b:
            raise ValueError(f"undecided pair needs a < b, got ({self.a}, {self.b})")
        _check_boundary_len(self.kind, self.boundary_len)
        _check_confidence(self.confidence)


class RegionGraph:
    """영역 그래프. nx 에는 살아 있는 간선만 들어간다.

    삭제된 간선과 방향 미정 쌍은 따로 보관한다. bounds / cycles 가 nx 를 그대로
    받으므로, 둘 다 순서 제약으로 읽히면 안 된다.
    """

    def __init__(self, width: int, height: int, image_id: str | None = None) -> None:
        self.width = width
        self.height = height
        self.image_id = image_id
        self._g = nx.DiGraph()
        self._ids: list[int] = []
        self._index: dict[int, int] = {}
        self._deleted: dict[tuple[int, int], Edge] = {}
        self._undecided: dict[tuple[int, int], Undecided] = {}

    def add_vertex(self, v: Vertex) -> None:
        if v.region_id in self._g:
            raise ValueError(f"duplicate region_id {v.region_id}")
        self._g.add_node(v.region_id, vertex=v)
        self._ids = sorted(self._g.nodes)
        self._index = {rid: i for i, rid in enumerate(self._ids)}

    def _check_vertices(self, *rids: int) -> None:
        for rid in rids:
            if rid not in self._g:
                raise ValueError(f"unknown vertex {rid}")

    def add_edge(self, e: Edge) -> None:
        self._check_vertices(e.u, e.v)
        if self._g.has_edge(e.u, e.v) or (e.u, e.v) in self._deleted:
            raise ValueError(f"duplicate edge ({e.u}, {e.v})")
        # 미정 쌍에는 간선이 없어야 한다. 지운 간선도 "방향을 정했다가 지웠다" 는
        # 기록이라 미정과 함께 있을 수 없다
        if (min(e.u, e.v), max(e.u, e.v)) in self._undecided:
            raise ValueError(f"pair ({e.u}, {e.v}) is already undecided")
        if e.deleted:
            # 지운 간선은 순서 제약이 아니라 기록이라 역방향 검사에서 빠진다
            self._deleted[(e.u, e.v)] = e
            return
        if self._g.has_edge(e.v, e.u):
            raise ValueError(
                f"reverse edge ({e.v}, {e.u}) already exists: "
                "a pair can have only one live direction"
            )
        self._g.add_edge(e.u, e.v, edge=e)

    def add_undecided(self, p: Undecided) -> None:
        self._check_vertices(p.a, p.b)
        if (p.a, p.b) in self._undecided:
            raise ValueError(f"duplicate undecided pair ({p.a}, {p.b})")
        if self._g.has_edge(p.a, p.b) or self._g.has_edge(p.b, p.a):
            raise ValueError(f"pair ({p.a}, {p.b}) already has a live edge")
        if (p.a, p.b) in self._deleted or (p.b, p.a) in self._deleted:
            raise ValueError(f"pair ({p.a}, {p.b}) already has a deleted edge")
        self._undecided[(p.a, p.b)] = p

    @property
    def vertices(self) -> list[Vertex]:
        return [self._g.nodes[rid]["vertex"] for rid in self._ids]

    @property
    def edges(self) -> list[Edge]:
        """살아 있는 간선과 삭제된 간선 전부. (u, v) 순."""
        live = [d["edge"] for _, _, d in self._g.edges(data=True)]
        return sorted(live + list(self._deleted.values()), key=lambda e: (e.u, e.v))

    @property
    def undecided(self) -> list[Undecided]:
        return [self._undecided[k] for k in sorted(self._undecided)]

    def to_index(self, region_id: int) -> int:
        return self._index[region_id]

    def from_index(self, i: int) -> int:
        return self._ids[i]

    @property
    def nx(self) -> nx.DiGraph:
        return self._g

    def __len__(self) -> int:
        return len(self._ids)
