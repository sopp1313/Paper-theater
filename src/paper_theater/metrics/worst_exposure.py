"""J3-13 최악 노출 결함 면적 (제안서 3.3 · 4절).

담당: 정아람 · 작업 항목: J3-13 (J4-4)

z 가 정해지면 가림 쌍 (앞 a, 뒤 b) 마다 실제 간격 ``g = z[sheet b] − z[sheet a]``
가 생긴다. 관람자가 θ 만큼 벗어나면 a 뒤에 숨어 있던 b 의 그림이 ``g·tanθ`` mm
드러나고, 그 자리는 인페인팅으로 채운 화소다. 채움을 못 믿는 만큼이 결함이다.

    band_ab   = { p ∈ a : 가장 가까운 경계의 건너편 = b,  d(p) ≤ g·tanθ/s }
    노출 면적 = |band_ab| · s²                           [mm²]
    결함 면적 = Σ_{p ∈ band_ab} (1 − c(p)) · s²           [mm²]

d 와 "건너편" 은 ``inpaint.compute_boundary_distance`` 다 (경계 화소 = 4-인접 이웃에
다른 라벨이 있는 화소, 거리 0). 윤교의 쌍별 요약 ``inpaint.summarize_pair_confidence``
(c_pairs.json) 와 같은 화소를 센다.

"가장 가까운 경계" 로 화소를 한 쌍에만 준다. L3-7 ``compute_exposure_band`` 는
a-b 경계에서 띠 폭 안이면 a-c 경계가 더 가까워도 넣어서, 쌍을 더하면 같은 화소가
두 번 세진다 (p021 에서 띠 화소의 23%). 또 c(p) 자체가 가장 가까운 경계 기준
(거리 d, 건너편 영역의 질감 H) 이라 다른 쌍의 화소를 넣으면 다른 쌍의 신뢰도가
섞인다.

"최악" 은 관람 방향에 대한 최악이다. 거리가 등방이라 반각 θ 안의 어느 방향에서든
드러날 수 있는 범위를 덮는다 (``pixel/band.py`` 머리말).

c 는 윤교의 채움 신뢰도 맵 (L4-5, ``inpaint.fill_confidence``, 1 = 믿을 만함).
**지금은 c ≡ 1 더미**다 (``c_map=None``). 더미에서 결함 면적은 0 이므로 노출 면적을
함께 낸다 — 노출 면적은 c ≡ 0 일 때의 결함 면적, 곧 결함의 상한이다. c_map 의 NaN
(최대 띠 바깥) 은 0 으로 본다. 실제 간격의 띠는 최대 띠 안이라 원래는 나오지 않는다.

쌍은 살아 있는 **인접** 간선이다. 비인접 쌍은 공유 경계가 없어 띠가 없다. 같은
시트에 놓인 쌍은 간격이 0 이라 드러나지 않는다.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from paper_theater.graph.structures import RegionGraph
from paper_theater.metrics._pool import sheet_of

__all__ = ["PairExposure", "WorstExposure", "worst_exposure"]


@dataclass(frozen=True)
class PairExposure:
    front: int
    back: int
    gap_mm: float
    band_px: float
    """띠 폭 g·tanθ/s [px]."""
    exposed_px: int
    exposed_mm2: float
    defect_mm2: float


@dataclass(frozen=True)
class WorstExposure:
    pairs: tuple[PairExposure, ...]
    """띠가 생기는 쌍 (시트가 다른 인접 가림 쌍). 간선 순서."""
    c_is_dummy: bool
    """c ≡ 1 더미로 냈으면 True. 이때 defect 는 전부 0 이다."""

    @property
    def exposed_mm2(self) -> float:
        return sum(p.exposed_mm2 for p in self.pairs)

    @property
    def defect_mm2(self) -> float:
        return sum(p.defect_mm2 for p in self.pairs)

    @property
    def worst_pair(self) -> PairExposure | None:
        """결함이 가장 큰 쌍. 같으면 노출이 큰 쪽. 쌍이 없으면 None."""
        return max(
            self.pairs, key=lambda p: (p.defect_mm2, p.exposed_mm2), default=None
        )


def worst_exposure(
    labels: np.ndarray,
    graph: RegionGraph,
    sheet: Mapping[int, int],
    z_mm: Mapping[int, float],
    *,
    c_map: np.ndarray | None = None,
    mm_per_px: float | None = None,
    tan_theta: float | None = None,
) -> WorstExposure:
    """쌍별 · 합계 노출 면적과 결함 면적.

    입력
        labels: int 라벨맵 (H×W). 값이 region_id.
        graph: 배정에 쓴 영역 그래프. 살아 있는 adj 간선 u → v ("u 가 앞") 만 본다.
        sheet: region_id → 시트 번호.
        z_mm: 시트 번호 → z [mm]. ``place`` 의 출력 그대로.
        c_map: 채움 신뢰도 (H×W, [0, 1], NaN 허용). None 이면 c ≡ 1 더미.
        mm_per_px, tan_theta: 생략하면 ``CFG.s_mm_per_px``, ``CFG.viewing.tan_theta``.

    오류
        ValueError: 라벨맵이 2차원이 아니거나 c_map 모양이 다를 때, 간선 끝점에 시트가
            없을 때, 간선 u → v 가 ``sheet[u] > sheet[v]`` 일 때, 시트의 z 가 없을 때.
    """
    from paper_theater.config import CFG
    from paper_theater.pixel.inpaint import compute_boundary_distance

    labels = np.asarray(labels)
    if labels.ndim != 2:
        raise ValueError(f"labels 는 2차원이어야 한다: {labels.shape}")
    if c_map is not None:
        c_map = np.asarray(c_map, dtype=np.float64)
        if c_map.shape != labels.shape:
            raise ValueError(
                f"c_map {c_map.shape} 와 labels {labels.shape} 모양이 다르다"
            )
        weight = 1.0 - np.nan_to_num(c_map, nan=0.0)
    mm_per_px = CFG.s_mm_per_px if mm_per_px is None else float(mm_per_px)
    tan_theta = CFG.viewing.tan_theta if tan_theta is None else float(tan_theta)
    px_area = mm_per_px * mm_per_px
    dist_px, across = compute_boundary_distance(labels)

    out = []
    for u, v, d in graph.nx.edges(data=True):
        if d["edge"].type != "adj":
            continue
        a, b = sheet_of(sheet, u), sheet_of(sheet, v)
        if a > b:
            raise ValueError(
                f"edge ({u}, {v}) violates order: sheet {a} is behind sheet {b}"
            )
        if a == b:
            continue
        if a not in z_mm or b not in z_mm:
            raise ValueError(f"시트 {a} 또는 {b} 의 z 가 없다")
        gap = float(z_mm[b]) - float(z_mm[a])
        band_px = gap * tan_theta / mm_per_px
        band = (labels == u) & (across == v) & (dist_px <= band_px)
        n = int(np.count_nonzero(band))
        defect = 0.0 if c_map is None else float(weight[band].sum()) * px_area
        out.append(PairExposure(u, v, gap, band_px, n, n * px_area, defect))
    return WorstExposure(tuple(out), c_is_dummy=c_map is None)
