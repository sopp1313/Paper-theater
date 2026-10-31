"""배정 결과 읽기 (Y5-6 · Y5-7) — ``scripts/run_assign.py`` 가 ``data/out/assign/`` 에 쓴 것.

결과는 커밋하지 않는다. 쓰려면 먼저 스크립트를 돌린다:

    python scripts/run_assign.py [image_id ...]

그래프와 라벨맵은 ``tests/fixtures/v1`` 것을 그대로 쓴다. 분할 선택지를 켜고 만든 결과
(``run_assign.py --split``, 배정 파일의 ``split: true``) 는 그 장 폴더의 ``labels_split.npz`` ·
``graph_split.json`` 을 쓴다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from paper_theater.config import CFG
from paper_theater.graph.cycles import EdgeScope
from paper_theater.graph.structures import RegionGraph
from paper_theater.io import schema
from paper_theater.io.fixtures import FIXTURE_V1_DIR, load_fixture_v1

if TYPE_CHECKING:
    from paper_theater.graph.assign_cost import AssignCost

__all__ = ["ASSIGN_OUT_DIR", "AssignOutput", "load_assign", "load_assign_cost"]

ASSIGN_OUT_DIR = CFG.data_out_dir / "assign"


def _root(root: str | Path | None) -> Path:
    return ASSIGN_OUT_DIR if root is None else Path(root)


def _read(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} 가 없다. 먼저 `python scripts/run_assign.py` 를 돌린다."
        )
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class AssignOutput:
    image_id: str
    scope: EdgeScope
    graph: RegionGraph
    """v1 의 graph.json (순환을 풀기 전, 축약 전). ``split`` 이면 자르고 순환을 푼 그래프
    (``graph_split.json`` — 지운 간선은 deleted, 병합 그룹은 순환으로 남는다)."""
    labels: np.ndarray
    """v1 의 라벨맵. ``split`` 이면 자른 라벨맵 (``labels_split.npz``)."""
    sheet: dict[int, int]
    """region_id (축약 전) → 시트 번호. 0 이 맨 앞이고 빈 시트가 없다."""
    method: str
    K: int
    """비용표의 열 수. 쓴 시트 수 (``n_sheets``) 보다 클 수 있다."""
    cost_columns: tuple[int, ...]
    """시트 k 가 비용표의 몇 번째 열인지."""
    cycle_method: str = "greedy"
    """순환 해소 방법 (``run_assign.py --cycles``). 이 기록이 없던 파일은 그리디로 만든 것이다."""
    split: bool = False
    """분할 선택지를 켜고 만든 결과인지 (``run_assign.py --split``). 기록이 없던 파일은 False."""

    @property
    def n_sheets(self) -> int:
        return max(self.sheet.values()) + 1


def load_assign(
    image_id: str,
    *,
    exact: bool = False,
    root: str | Path | None = None,
    v1_root: str | Path = FIXTURE_V1_DIR,
) -> AssignOutput:
    """한 장의 배정과 v1 그래프 · 라벨맵. ``root`` 기본값은 ``ASSIGN_OUT_DIR``.

    기본은 만들 배정 (``assignment.json``, 국소 탐색) 이고, ``exact=True`` 면 비교용 정수계획
    배정 (``assignment_exact.json``) 이다.
    ``place(fx.sheet, resolve_cycles_with(fx.cycle_method, fx.graph, fx.scope)[0], scope=fx.scope)``
    로 바로 배치할 수 있다 (``graph.acyclic_ilp.resolve_cycles_with``).
    """
    path = (
        _root(root)
        / image_id
        / ("assignment_exact.json" if exact else "assignment.json")
    )
    doc = _read(path)
    if doc["imageId"] != image_id:
        raise ValueError(f"{path}: imageId {doc['imageId']} ≠ {image_id}")
    if len(doc["scopes"]) != 1:
        raise ValueError(f"{path}: scope 가 하나여야 한다 ({list(doc['scopes'])})")
    ((scope, entry),) = doc["scopes"].items()
    split = bool(entry.get("split", False))
    if split:
        folder = path.parent
        graph = schema.load(folder / "graph_split.json", image_id=image_id)
        with np.load(folder / "labels_split.npz") as z:
            labels = z["labels"]
    else:
        base = load_fixture_v1(image_id, scope, v1_root)
        graph, labels = base.graph, base.labels
    return AssignOutput(
        image_id=image_id,
        scope=scope,
        graph=graph,
        labels=labels,
        sheet={int(k): int(s) for k, s in entry["regionToSheet"].items()},
        method=entry["method"],
        K=int(entry["K"]),
        cost_columns=tuple(int(c) for c in entry["costColumns"]),
        cycle_method=entry.get("cycleMethod", "greedy"),
        split=split,
    )


def load_assign_cost(
    image_id: str, root: str | Path | None = None
) -> tuple[AssignCost, tuple[tuple[int, ...], ...]]:
    """한 장의 배정 비용 입력 (``assign_cost.json``) 과 병합 그룹.

    돌려주는 ``AssignCost`` 의 id 는 **축약 후** 다 (병합 그룹의 대표 = 최솟값 id). ``unary`` ·
    ``order`` · ``same_sheet_penalty`` · ``max_gap`` 을 ``solve_ishikawa`` 에 그대로 넣는다.
    분절 항 (``seamWeight`` · ``seam_penalty``) 이 없는 옛 파일은 λ_s = 0 으로 읽는다.
    """
    from paper_theater.graph.assign_cost import AssignCost

    path = _root(root) / image_id / "assign_cost.json"
    doc = _read(path)
    if doc["imageId"] != image_id:
        raise ValueError(f"{path}: imageId {doc['imageId']} ≠ {image_id}")
    cost = AssignCost(
        K=int(doc["K"]),
        scope=doc["scope"],
        weight=float(doc["depthDistortionWeight"]),
        centers=tuple(float(c) for c in doc["centers"]),
        unary={int(v): [float(c) for c in row] for v, row in doc["unary"].items()},
        order=tuple((int(u), int(v)) for u, v in doc["order"]),
        same_sheet_penalty={
            (int(u), int(v)): float(w) for u, v, w in doc["same_sheet_penalty"]
        },
        max_gap={(int(u), int(v)): int(g) for u, v, g in doc["max_gap"]},
        seam_weight=float(doc.get("seamWeight", 0.0)),
        seam_penalty={
            (int(a), int(b)): float(p) for a, b, p in doc.get("seam_penalty", [])
        },
    )
    return cost, tuple(tuple(int(r) for r in g) for g in doc["mergeGroups"])
