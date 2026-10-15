"""tests/fixtures 읽기.

- v1 (C-1) — 정수계획 배정이 오기 전 3.3 의 입력. 만드는 쪽은 ``scripts/build_fixtures_v1.py``.
  배정은 최장 경로 레벨링 (``acyclic.merge_all_sccs``) 이고 scope 마다 따로 있다.
- v3 (#132) — 순환 처리를 거친 최종 배정. 만드는 쪽은 ``scripts/build_fixtures_v3.py`` 이고
  **커밋하지 않는다** — 각자 돌려 ``data/out/fixtures_v3/`` 에 만든다. 그래프 · 라벨맵은 v1 을
  그대로 쓰고, 순환 처리를 마친 그래프와 처리 기록을 함께 싣는다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from paper_theater.config import CFG
from paper_theater.graph.cycles import EdgeScope
from paper_theater.graph.structures import RegionGraph
from paper_theater.io import schema

__all__ = [
    "FIXTURE_V1_DIR",
    "FIXTURE_V3_DIR",
    "FixtureV1",
    "FixtureV3",
    "load_fixture_v1",
    "load_fixture_v3",
]

FIXTURE_V1_DIR = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "v1"
FIXTURE_V3_DIR = CFG.data_out_dir / "fixtures_v3"
"""v3 는 커밋하지 않는 산출물이라 data/out 아래에 있다."""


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


@dataclass(frozen=True)
class FixtureV3:
    image_id: str
    scope: EdgeScope
    graph: RegionGraph
    """v1 의 graph.json (순환 처리 전)."""
    resolved: RegionGraph
    """순환 처리를 마친 그래프 (graph_resolved.json). 지운 간선은 ``deleted``, 병합 그룹은 순환으로 남는다."""
    labels: np.ndarray
    """v1 의 int32 라벨맵. 값이 region_id."""
    sheet: dict[int, int]
    """region_id (축약 전) → 시트 번호. 0 이 맨 앞이고 빈 시트가 없다. 병합 그룹은 같은 시트."""
    method: str
    """배정 방법."""
    cycle_method: str
    """순환 처리 방법 (greedy · ilp)."""
    merge_groups: tuple[tuple[int, ...], ...]
    deleted: tuple[tuple[int, int], ...]
    cycles: dict
    """cycles.json 전체 (성분별 선택 · 비용)."""

    @property
    def n_sheets(self) -> int:
        return max(self.sheet.values()) + 1


def load_fixture_v3(
    image_id: str,
    root: str | Path | None = None,
    v1_root: str | Path = FIXTURE_V1_DIR,
) -> FixtureV3:
    """한 장의 최종 배정 · 순환 처리 기록과 v1 그래프 · 라벨맵. ``root`` 기본값은 ``FIXTURE_V3_DIR``.

    ``place(fx.sheet, fx.resolved, scope=fx.scope)`` 로 바로 배치할 수 있다.
    """
    d = Path(FIXTURE_V3_DIR if root is None else root) / image_id
    if not (d / "assignment.json").exists():
        raise FileNotFoundError(
            f"{d} 가 없다. 먼저 `python scripts/build_fixtures_v3.py` 를 돌린다."
        )
    doc = json.loads((d / "assignment.json").read_text(encoding="utf-8"))
    cyc = json.loads((d / "cycles.json").read_text(encoding="utf-8"))
    for name, got in (
        ("assignment.json", doc["imageId"]),
        ("cycles.json", cyc["image_id"]),
    ):
        if got != image_id:
            raise ValueError(f"{d / name}: imageId {got} ≠ {image_id}")
    if len(doc["scopes"]) != 1:
        raise ValueError(f"{d / 'assignment.json'}: scope 가 하나여야 한다")
    ((scope, entry),) = doc["scopes"].items()
    if cyc["scope"] != scope:
        raise ValueError(f"{d}: 배정 scope {scope} ≠ 순환 처리 scope {cyc['scope']}")
    base = load_fixture_v1(image_id, scope, v1_root)
    return FixtureV3(
        image_id=image_id,
        scope=scope,
        graph=base.graph,
        resolved=schema.load(d / "graph_resolved.json"),
        labels=base.labels,
        sheet={int(k): int(s) for k, s in entry["regionToSheet"].items()},
        method=entry["method"],
        cycle_method=cyc["method"],
        merge_groups=tuple(tuple(g) for g in cyc["merge_groups"]),
        deleted=tuple((u, v) for u, v in cyc["deleted"]),
        cycles=cyc,
    )
