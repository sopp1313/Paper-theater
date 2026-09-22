from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import networkx as nx

SCHEMA_VERSION = "1.0"

# 받는 모델이 disparity(클수록 가까움)를 내면 이 상수만 뒤집는다.
DEPTH_LARGER_IS_FARTHER = True


def is_in_front(a: float, b: float) -> bool:
    """깊이 a 가 b 보다 카메라에 가까운지."""
    return a < b if DEPTH_LARGER_IS_FARTHER else a > b


@dataclass(frozen=True)
class Vertex:
    region_id: int
    depth_repr: float
    area: int
    depth_min: float
    depth_max: float
    touches_frame: bool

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


@dataclass(frozen=True)
class Edge:
    """u 가 v 보다 앞이라는 뜻의 방향 간선."""

    u: int
    v: int
    w: float
    type: Literal["adj", "nonadj"] = "adj"
    boundary_len: int | None = None

    def __post_init__(self) -> None:
        if self.u == self.v:
            raise ValueError(f"self-loop not allowed: {self.u}")
        if not 0.0 <= self.w <= 1.0:
            raise ValueError(f"w must be in [0, 1], got {self.w}")
        if self.type == "adj":
            if self.boundary_len is None or self.boundary_len <= 0:
                raise ValueError("adj edge needs boundary_len > 0")
        elif self.boundary_len is not None:
            raise ValueError("nonadj edge must have boundary_len=None")


class RegionGraph:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._g = nx.DiGraph()
        self._ids: list[int] = []
        self._index: dict[int, int] = {}

    def add_vertex(self, v: Vertex) -> None:
        if v.region_id in self._g:
            raise ValueError(f"duplicate region_id {v.region_id}")
        self._g.add_node(v.region_id, vertex=v)
        self._ids = sorted(self._g.nodes)
        self._index = {rid: i for i, rid in enumerate(self._ids)}

    def add_edge(self, e: Edge) -> None:
        for rid in (e.u, e.v):
            if rid not in self._g:
                raise ValueError(f"unknown vertex {rid}")
        if self._g.has_edge(e.u, e.v):
            raise ValueError(f"duplicate edge ({e.u}, {e.v})")
        self._g.add_edge(e.u, e.v, edge=e)

    @property
    def vertices(self) -> list[Vertex]:
        return [self._g.nodes[rid]["vertex"] for rid in self._ids]

    @property
    def edges(self) -> list[Edge]:
        return [d["edge"] for _, _, d in sorted(self._g.edges(data=True), key=lambda t: (t[0], t[1]))]

    def to_index(self, region_id: int) -> int:
        return self._index[region_id]

    def from_index(self, i: int) -> int:
        return self._ids[i]

    @property
    def nx(self) -> nx.DiGraph:
        return self._g

    def __len__(self) -> int:
        return len(self._ids)
