"""Y3-6 분절 가시 길이 (docs/metrics.md).

담당: 이예은 · 작업 항목: Y3-6

가림이 아닌데 시트 경계가 생겨 절단선이 보이는 길이.

    P = { 방향 미정 인접 쌍 } ∪ { split_from 이 같은 두 정점의 인접 쌍 }   (쌍 단위 합집합)
    분자 = Σ L over (a, b) ∈ P, sheet[a] ≠ sheet[b]
    주 값 = 분자 / D_all          참고 = 분자 × s [mm]

D_all 은 ``graph/supports.py`` ``boundary_lengths_px`` 와 같다 (G3 절단 가시성의 분모).
관람각에서 실제로 보이는지는 따지지 않는다 — z 배치(3.3) 이후의 일이다.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from paper_theater.graph.structures import RegionGraph
from paper_theater.graph.supports import boundary_lengths_px
from paper_theater.metrics._pool import Pooled, pool, ratio, sheet_of

__all__ = ["SeamResult", "aggregate_seam", "seam_length"]


@dataclass(frozen=True)
class SeamResult:
    image_id: str | None
    seam_px: int
    """분자. 겹친 쌍은 한 번만 들어 있다."""
    d_all_px: int
    undecided_px: int
    """분자 중 방향 미정 쌍 몫. 참고."""
    split_px: int
    """분자 중 분할 형제 쌍 몫. 참고. 두 조건에 모두 해당하면 양쪽에 다 들어가므로
    undecided_px + split_px ≥ seam_px 다."""
    mm_per_px: float

    @property
    def ratio(self) -> float | None:
        return ratio(self.seam_px, self.d_all_px)

    @property
    def seam_mm(self) -> float:
        return self.seam_px * self.mm_per_px


def _adjacent_pairs(g: RegionGraph) -> dict[tuple[int, int], tuple[int, bool]]:
    """인접 쌍 (a<b) → (L, 방향 미정 여부). 간선(살아 있는 것, deleted)과 미정 쌍 전부."""
    out: dict[tuple[int, int], tuple[int, bool]] = {}
    for e in g.edges:
        if e.type == "adj":
            out[(min(e.u, e.v), max(e.u, e.v))] = (e.boundary_len, False)
    for p in g.undecided:
        if p.kind == "adj":
            out[(p.a, p.b)] = (p.boundary_len, True)
    return out


def seam_length(
    g: RegionGraph, sheet: Mapping[int, int], mm_per_px: float | None = None
) -> SeamResult:
    if mm_per_px is None:
        from paper_theater.config import CFG

        mm_per_px = CFG.s_mm_per_px
    origin = {v.region_id: v.split_from for v in g.vertices}

    seam = und = spl = 0
    for (a, b), (length, undecided) in _adjacent_pairs(g).items():
        siblings = origin[a] is not None and origin[a] == origin[b]
        if not (undecided or siblings):
            continue
        if sheet_of(sheet, a) == sheet_of(sheet, b):
            continue
        seam += length
        und += length if undecided else 0
        spl += length if siblings else 0
    d_all, _ = boundary_lengths_px(g)
    return SeamResult(g.image_id, seam, d_all, und, spl, mm_per_px)


def aggregate_seam(results: Iterable[SeamResult]) -> Pooled:
    """주 값은 표본 합산 ΣL / ΣD_all, 이미지 평균은 참고. mm 합은 ``num × s`` 로 본다."""
    return pool((r.seam_px, r.d_all_px) for r in results)
