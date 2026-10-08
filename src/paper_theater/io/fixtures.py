"""tests/fixtures/v1 읽기 (C-1) — 정수계획 배정이 오기 전 3.3 의 입력.

만드는 쪽은 ``scripts/build_fixtures_v1.py``. 배정은 최장 경로 레벨링
(``acyclic.merge_all_sccs``) 이고 scope 마다 따로 있다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from paper_theater.graph.cycles import EdgeScope
from paper_theater.graph.structures import RegionGraph
from paper_theater.io import schema

__all__ = ["FIXTURE_V1_DIR", "FixtureV1", "load_fixture_v1"]

FIXTURE_V1_DIR = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "v1"


@dataclass(frozen=True)
class FixtureV1:
    image_id: str
    scope: EdgeScope
    graph: RegionGraph
    labels: np.ndarray
    """int32 라벨맵. 값이 region_id."""
    sheet: dict[int, int]
    """region_id → 시트 번호 (0 이 맨 앞)."""
    method: str

    @property
    def n_sheets(self) -> int:
        return max(self.sheet.values()) + 1


def load_fixture_v1(
    image_id: str, scope: EdgeScope, root: str | Path = FIXTURE_V1_DIR
) -> FixtureV1:
    """한 장의 그래프 · 라벨맵 · scope 배정."""
    d = Path(root) / image_id
    doc = json.loads((d / "assignment.json").read_text(encoding="utf-8"))
    if doc["imageId"] != image_id:
        raise ValueError(
            f"{d / 'assignment.json'}: imageId {doc['imageId']} ≠ {image_id}"
        )
    if scope not in doc["scopes"]:
        raise ValueError(
            f"{image_id}: scope {scope!r} 배정이 없다 ({list(doc['scopes'])})"
        )
    entry = doc["scopes"][scope]
    with np.load(d / "labels.npz") as z:
        labels = z["labels"]
    return FixtureV1(
        image_id=image_id,
        scope=scope,
        graph=schema.load(d / "graph.json"),
        labels=labels,
        sheet={int(k): int(s) for k, s in entry["regionToSheet"].items()},
        method=entry["method"],
    )
