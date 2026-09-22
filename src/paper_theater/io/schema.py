from __future__ import annotations

import json
from pathlib import Path

import jsonschema

from paper_theater.graph.structures import SCHEMA_VERSION, Edge, RegionGraph, Vertex

GRAPH_SCHEMA: dict = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["schema_version", "image", "vertices", "edges"],
    "additionalProperties": False,
    "properties": {
        "schema_version": {"type": "string"},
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
                    "boundary_len": {"type": ["integer", "null"]},
                },
            },
        },
    },
}


def validate(data: dict) -> None:
    """GRAPH_SCHEMA 검증. 실패 시 jsonschema.ValidationError."""
    jsonschema.validate(data, GRAPH_SCHEMA, cls=jsonschema.Draft202012Validator)


def to_dict(g: RegionGraph) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "image": {"width": g.width, "height": g.height},
        "vertices": [
            {
                "region_id": v.region_id,
                "depth_repr": v.depth_repr,
                "area": v.area,
                "depth_min": v.depth_min,
                "depth_max": v.depth_max,
                "touches_frame": v.touches_frame,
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
            }
            for e in g.edges
        ],
    }


def from_dict(data: dict) -> RegionGraph:
    validate(data)
    if data["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"schema_version {data['schema_version']!r} != {SCHEMA_VERSION!r}"
        )
    g = RegionGraph(data["image"]["width"], data["image"]["height"])
    for v in data["vertices"]:
        g.add_vertex(Vertex(**v))
    for e in data["edges"]:
        g.add_edge(Edge(**e))
    return g


def load(path: str | Path) -> RegionGraph:
    with open(path, encoding="utf-8") as f:
        return from_dict(json.load(f))


def dump(g: RegionGraph, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_dict(g), f, ensure_ascii=False, indent=2)
