from __future__ import annotations

import copy
import json
from pathlib import Path

import jsonschema
import networkx as nx

from paper_theater.graph.cycles import cyclic_components
from paper_theater.graph.structures import (
    SCHEMA_VERSION,
    Edge,
    RegionGraph,
    Undecided,
    Vertex,
)

_INT_OR_NULL = {"type": ["integer", "null"]}
_BOOL = {"type": "boolean"}
_CONFIDENCE = {"type": ["number", "null"], "minimum": 0, "maximum": 1}

GRAPH_SCHEMA_V10: dict = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["schema_version", "image", "vertices", "edges"],
    "additionalProperties": False,
    "properties": {
        "schema_version": {"const": "1.0"},
        "image": {
            "type": "object",
            "required": ["width", "height"],
            "additionalProperties": False,
            "properties": {
                "width": {"type": "integer", "minimum": 1},
                "height": {"type": "integer", "minimum": 1},
            },
        },
        "vertices": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "region_id",
                    "depth_repr",
                    "area",
                    "depth_min",
                    "depth_max",
                    "touches_frame",
                ],
                "additionalProperties": False,
                "properties": {
                    "region_id": {"type": "integer", "minimum": 0},
                    "depth_repr": {"type": "number"},
                    "area": {"type": "integer", "minimum": 1},
                    "depth_min": {"type": "number"},
                    "depth_max": {"type": "number"},
                    "touches_frame": {"type": "boolean"},
                },
            },
        },
        "edges": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["u", "v", "w", "type", "boundary_len"],
                "additionalProperties": False,
                "properties": {
                    "u": {"type": "integer", "minimum": 0},
                    "v": {"type": "integer", "minimum": 0},
                    "w": {"type": "number", "minimum": 0, "maximum": 1},
                    "type": {"enum": ["adj", "nonadj"]},
                    "boundary_len": _INT_OR_NULL,
                },
            },
        },
    },
}


def _build_v11() -> dict:
    # additionalProperties: False 는 V10 에서 상속한다. 새 필드는 properties 에만 추가한다 (선택 필드)
    s = copy.deepcopy(GRAPH_SCHEMA_V10)
    s["required"] = ["schema_version", "image_id", "image", "vertices", "edges"]
    props = s["properties"]
    props["schema_version"] = {"const": "1.1"}
    props["image_id"] = {"type": "string", "minLength": 1}
    # 1.1 에서 추가된 필드는 전부 선택이다. scc_id_* / in_cycle_* 는 to_dict 가
    # 계산해 넣는 파생값이라 from_dict 는 타입만 보고 버린다.
    props["vertices"]["items"]["properties"].update(
        split_from={"type": ["integer", "null"], "minimum": 0},
        scc_id_adj=_INT_OR_NULL,
        scc_id_all=_INT_OR_NULL,
    )
    props["edges"]["items"]["properties"].update(
        deleted=_BOOL,
        in_cycle_adj=_BOOL,
        in_cycle_all=_BOOL,
        confidence=_CONFIDENCE,
    )
    props["undecided"] = {
        "type": "array",
        "items": {
            "type": "object",
            "required": ["a", "b", "kind", "boundary_len", "confidence"],
            "additionalProperties": False,
            "properties": {
                "a": {"type": "integer", "minimum": 0},
                "b": {"type": "integer", "minimum": 0},
                "kind": {"enum": ["adj", "nonadj"]},
                "boundary_len": _INT_OR_NULL,
                "confidence": _CONFIDENCE,
            },
        },
    }
    return s


GRAPH_SCHEMA: dict = _build_v11()

_SCHEMAS = {"1.0": GRAPH_SCHEMA_V10, SCHEMA_VERSION: GRAPH_SCHEMA}


def validate(data: dict) -> None:
    """schema_version 에 맞는 스키마로 검증. 실패 시 jsonschema.ValidationError.

    모르는 버전이면 ValueError.
    """
    version = data.get("schema_version") if isinstance(data, dict) else None
    if version not in _SCHEMAS:
        raise ValueError(
            f"schema_version {version!r} not supported (expected one of {sorted(_SCHEMAS)})"
        )
    jsonschema.validate(data, _SCHEMAS[version], cls=jsonschema.Draft202012Validator)


def _scc_ids(g: RegionGraph, scope: str) -> dict[int, int]:
    """region_id → 순환 성분 번호. 삭제된 간선은 g.nx 에 없어서 저절로 빠진다."""
    sub = nx.DiGraph()
    sub.add_nodes_from(g.nx.nodes)
    sub.add_edges_from(
        (u, v)
        for u, v, d in g.nx.edges(data=True)
        if scope == "all" or d["edge"].type == "adj"
    )
    return {rid: i for i, c in enumerate(cyclic_components(sub)) for rid in c}


def _in_cycle(e: Edge, scc: dict[int, int], scope: str) -> bool:
    if e.deleted or (scope == "adj" and e.type != "adj"):
        return False
    return e.u in scc and scc[e.u] == scc.get(e.v)


def to_dict(g: RegionGraph) -> dict:
    """항상 1.1 로 쓴다. scc_id_* / in_cycle_* 는 여기서 계산한다."""
    if not g.image_id:
        raise ValueError("RegionGraph.image_id is required to write schema 1.1")
    scc_adj, scc_all = _scc_ids(g, "adj"), _scc_ids(g, "all")
    return {
        "schema_version": SCHEMA_VERSION,
        "image_id": g.image_id,
        "image": {"width": g.width, "height": g.height},
        "vertices": [
            {
                "region_id": v.region_id,
                "depth_repr": v.depth_repr,
                "area": v.area,
                "depth_min": v.depth_min,
                "depth_max": v.depth_max,
                "touches_frame": v.touches_frame,
                "split_from": v.split_from,
                "scc_id_adj": scc_adj.get(v.region_id),
                "scc_id_all": scc_all.get(v.region_id),
            }
            for v in g.vertices
        ],
        "edges": [
            {
                "u": e.u,
                "v": e.v,
                "w": e.w,
                "type": e.type,
                "boundary_len": e.boundary_len,
                "deleted": e.deleted,
                "in_cycle_adj": _in_cycle(e, scc_adj, "adj"),
                "in_cycle_all": _in_cycle(e, scc_all, "all"),
                "confidence": e.confidence,
            }
            for e in g.edges
        ],
        "undecided": [
            {
                "a": p.a,
                "b": p.b,
                "kind": p.kind,
                "boundary_len": p.boundary_len,
                "confidence": p.confidence,
            }
            for p in g.undecided
        ],
    }


_DERIVED_VERTEX = ("scc_id_adj", "scc_id_all")
# 저장하지 않고 to_dict 에서 계산하는 파생 필드. deleted / confidence 는 원본값이라 여기 없다
_DERIVED_EDGE = ("in_cycle_adj", "in_cycle_all")


def from_dict(data: dict, *, image_id: str | None = None) -> RegionGraph:
    """1.0 / 1.1 을 읽는다. 1.0 에는 image_id 가 없어서 인자로 받아야 한다."""
    validate(data)
    if data["schema_version"] == "1.0":
        if not image_id:
            raise ValueError(
                "schema 1.0 file has no image_id: pass from_dict(..., image_id=...)"
            )
    else:
        if image_id is not None and image_id != data["image_id"]:
            raise ValueError(
                f"image_id argument {image_id!r} != file image_id {data['image_id']!r}"
            )
        image_id = data["image_id"]

    g = RegionGraph(data["image"]["width"], data["image"]["height"], image_id)
    for v in data["vertices"]:
        g.add_vertex(Vertex(**{k: x for k, x in v.items() if k not in _DERIVED_VERTEX}))
    for e in data["edges"]:
        g.add_edge(Edge(**{k: x for k, x in e.items() if k not in _DERIVED_EDGE}))
    for p in data.get("undecided", []):
        g.add_undecided(Undecided(**p))
    return g


def load(path: str | Path, *, image_id: str | None = None) -> RegionGraph:
    with open(path, encoding="utf-8") as f:
        return from_dict(json.load(f), image_id=image_id)


def dump(g: RegionGraph, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_dict(g), f, ensure_ascii=False, indent=2)
