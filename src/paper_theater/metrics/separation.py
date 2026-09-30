"""Y3-5 가림 분리율 (docs/metrics.md).

담당: 이예은 · 작업 항목: Y3-5

    분자  Σ L  over 인접 간선 u→v (살아 있는 것 + deleted), sheet[u] < sheet[v]
    분모  Σ L  over 인접 간선 u→v (살아 있는 것 + deleted)

L 은 ``boundary_len`` (= shared_boundary_px). 같은 시트는 지키지 못한 것으로 센다.
방향 미정 쌍과 비인접 간선은 넣지 않는다. 배정은 ``sheet`` 맵으로 받는다 — 그리디
(``GreedyAssignment.sheet``)와 정수계획 결과를 똑같이 잰다.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from paper_theater.graph.structures import RegionGraph
from paper_theater.metrics._pool import Pooled, pool, ratio, sheet_of

__all__ = ["SeparationResult", "aggregate_separation", "separation"]


@dataclass(frozen=True)
class SeparationResult:
    image_id: str | None
    kept_px: int
    """방향을 지킨 인접 간선의 ΣL. 분자."""
    total_px: int
    """방향이 있는 인접 간선(deleted 포함)의 ΣL. 분모."""
    same_sheet_px: int
    """같은 시트에 놓여 어긴 ΣL. 참고."""
    reversed_px: int
    """역순으로 놓여 어긴 ΣL. 참고."""

    @property
    def ratio(self) -> float | None:
        return ratio(self.kept_px, self.total_px)


def separation(g: RegionGraph, sheet: Mapping[int, int]) -> SeparationResult:
    kept = same = rev = 0
    for e in g.edges:  # 살아 있는 간선 + deleted
        if e.type != "adj":
            continue
        su, sv = sheet_of(sheet, e.u), sheet_of(sheet, e.v)
        if su < sv:
            kept += e.boundary_len
        elif su == sv:
            same += e.boundary_len
        else:
            rev += e.boundary_len
    return SeparationResult(g.image_id, kept, kept + same + rev, same, rev)


def aggregate_separation(results: Iterable[SeparationResult]) -> Pooled:
    """주 값은 표본 합산, 이미지 평균은 참고."""
    return pool((r.kept_px, r.total_px) for r in results)
