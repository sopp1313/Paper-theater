"""시트별 인쇄 그림 — 영역 + 노출 띠 (인페인팅) + 지지대 + 프레임을 시트마다 한 장의 PNG 로 (제안서 4절, 8주차 「인쇄 내용 단계를 관통에 연결」).

담당: 이윤교 · 부르는 쪽: ``scripts/run_pipeline.py`` (``print`` 단계), ``scripts/run_print.py``.

무엇을 만드는가
---------------
시트 k 의 종이에 인쇄할 그림이다. 세 부분으로 이루어진다.

- **영역**: 시트 k 에 배정된 영역의 화소. 사진 그대로.
- **노출 띠**: 앞 시트의 영역 a 가 시트 k 의 영역 b 와 맞닿아 있으면, 관람자가 θ 만큼 비껴볼 때 a 뒤에서
  b 가 ``g·tanθ`` 만큼 드러난다 (``pixel.band``). 그 자리는 사진에서 a 가 덮고 있어 b 의 그림이 없으므로
  인페인팅으로 지어낸다 (``pixel.inpaint``). 띠 폭은 **두 시트의 실제 간격** z_b − z_a 로 쌍마다 정한다
  (``band.compute_band_width_px``) — 배치가 끝난 뒤라야 만들 수 있는 이유다.
- **지지대**: 떠 있는 조각을 프레임 쪽에 잇는 지지 경로 (:func:`support_paths`) 에 폭을 준 자리. 기본은
  최소 신장 트리 직선 (``graph.assign_local.SupportLength.segments``), ``route="occluded"`` 면 앞 시트에
  가려지는 쪽으로 돌아가는 최단 경로 (#197, 아래 「가림 경로」). 시트 k 의 빈 곳을 가로지르므로 **그 자리의 사진 그림** 을 칠한다 — 정면에서는 지지대 뒤
  (또는 앞) 에 실제로 보이는 그림과 같아서 눈에 덜 띈다. 앞 시트 영역 밑을 지나는 부분도 사진 그대로라,
  비껴보면 앞 물체 색의 가는 줄이 보일 수 있다 (띠처럼 지어내지 않는다 — 지지대는 영역이 아니라서).
- **프레임**: 테두리 띠 (``geometry.drawing.frame_band``, w_f). 모든 시트에 들어가므로 사진 그대로 인쇄한다.

앞뒤는 그래프 방향이 아니라 **배정과 z** 로 본다. 종이에서 실제로 앞에 놓이는 쪽이 앞이다. 같은 시트의
두 영역 사이에는 띠가 없다 (한 장이라 간격이 없다). 순환 처리에서 지운 간선 · 방향 미정 쌍도 시트가
다르면 띠가 생긴다 — 종이는 그래프를 모른다.

좌표
----
작업 해상도 (장변 ``CFG.output.long_side_px``) 그대로다. 왼쪽 위가 SVG 원점이고 화소 (r, c) 가
x ∈ [c·s, (c+1)·s] mm 를 덮으므로 (``geometry.drawing`` 「좌표와 인쇄용 PNG 정렬」), ``print_dpi()``
(25.4 / s) 로 저장해 왼쪽 위를 맞추면 절단 SVG 와 겹친다. 탭 (아래 5 mm) 은 그림 밖이다.

라벨맵은 **도면과 같은 것** (매팅한 라벨맵, ``SheetDrawings.labels``) 을 써야 절단선과 그림 경계가 맞는다.

띠가 겹치면
-----------
시트 k 의 영역 b1 · b2 가 같은 앞 영역 a 에 맞닿으면 a 안쪽의 띠가 겹칠 수 있다. 화소마다 **자기 영역
경계가 더 가까운 쪽** 의 그림을 쓴다 (``cv2.distanceTransform``). 띠는 영역의 그림을 바깥으로 잇는 것이라
가까운 영역의 것이 맞다.

재료 모양과의 관계
------------------
``SheetPrint.mask`` 는 그림이 있는 자리 (영역 ∪ 띠 ∪ 지지대 ∪ 프레임) 다. 절단 SVG (``geometry.drawing``) 의 시트
마스크는 지금 영역 ∪ 프레임이라 **띠가 없어서** 띠 그림이 잘려 나간다. 도면 시트 마스크에 띠를 더하기로
했다 (정아람과 합의). 도면 쪽은 :func:`band_masks` (그림 없이 시트별 띠 모양만) 를 매팅한 라벨맵으로 불러
합집합한다. ``mode="plain"`` 은 띠 없이 영역 ∪ 프레임만 그린 것이라 (보정 전) 지금 절단 모양과 같고,
사용자 평가의 보정 전 · 후 비교쌍이 ``plain`` · ``inpaint`` 다.

지지대도 같다. 도면은 :func:`support_masks` (시트별 지지대 모양) 를 같은 라벨맵 · 같은 폭 · 같은 경로 방식으로
불러 합집합하면 절단 모양과 인쇄 그림이 맞는다. 지지대는 ``plain`` 에도 들어간다 — 띠와 달리 보정이 아니라
조각이 떨어지지 않게 하는 구조라서다.

가림 경로 (``route="occluded"``, #197 · 사전등록 E7)
-----------------------------------------------------
시트를 앞에서부터 차례로 본다. 시트 k 의 종이 = 영역 ∪ 노출 띠 ∪ 프레임이고, 그 4-연결 덩어리 중 프레임에
닿지 않은 것이 떠 있는 조각이다. 화소 비용은 **앞 시트에 가려진 화소 α** (``CFG.drawing.support_hidden_cost``),
**보이는 화소 β = 1** 이다. 「가려졌다」 는 어느 앞 시트 j 의 재료 (영역 ∪ 띠 ∪ 이미 정한 지지대 ∪ 프레임)
안쪽으로 ``(z_k − z_j)·tanθ + 지지 폭/2`` 보다 깊이 있다는 뜻이다 — θ 로 비껴봐도, 띠 가장자리까지 숨는다
(``metrics.support_visibility`` 와 같은 규칙). 시트 k 자신의 종이 위도 α 다 (새 종이가 아니라서).

프레임에 붙은 종이에서 출발하는 다중 출발 Dijkstra (``skimage.graph.MCP_Geometric``) 로 각 조각까지의
최소 비용을 구하고, 가장 싸게 닿는 조각을 그 경로로 붙인다. 붙은 조각 · 경로도 출발점이 되어 다시 푼다
(그리디 프림). 조각 테두리 어디로든 닿을 수 있어 끝점이 정해져 있지 않다. 경로는 0.5 px 오차로 꺾은선으로
줄여 선분 목록으로 낸다 — 직선과 같은 래스터화를 쓴다.

직선과 다른 점: 떠 있는 조각을 종이 연결 (띠 포함) 로 다시 찾는다. 직선은 배정 단계 연결성
(``label_connectivity``) 을 쓴다. 배정 비용의 지지 항 (``SupportLength``) 은 그대로 직선 길이다.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from paper_theater.config import CFG
from paper_theater.pixel.inpaint import Inpainter, build_region_layers

__all__ = [
    "BandRecord",
    "SheetPrint",
    "SheetPrints",
    "band_masks",
    "band_widths_from_z",
    "compose_sheet_prints",
    "save_sheet_prints",
    "support_masks",
    "support_paths",
    "support_segments",
    "telea_inpainter",
]

Mode = Literal["inpaint", "plain"]
SupportRoute = Literal["straight", "occluded"]


@dataclass(frozen=True)
class BandRecord:
    front_id: int
    back_id: int
    front_sheet: int
    back_sheet: int
    gap_mm: float
    width_px: float
    n_px: int
    """실제로 시트 그림에 들어간 띠 화소 수 (겹침을 가까운 쪽에 준 뒤)."""


@dataclass(frozen=True)
class SheetPrint:
    sheet: int
    rgba: np.ndarray
    """H×W×4 uint8. 알파는 ``mask`` 에서 255, 밖에서 0."""
    mask: np.ndarray
    """H×W bool — 그림이 있는 자리 (영역 ∪ 띠 ∪ 프레임)."""
    region_ids: tuple[int, ...]
    n_region_px: int
    n_band_px: int
    n_frame_px: int
    bands: tuple[BandRecord, ...] = ()
    n_support_px: int = 0
    """실제로 시트 그림에 새로 들어간 지지대 화소 수 (영역 · 띠 · 프레임과 겹치지 않는 부분)."""
    supports: tuple[tuple[tuple[float, float], tuple[float, float]], ...] = ()
    """지지 선분 ``((r0, c0), (r1, c1))`` 화소 좌표 — :func:`support_paths` 그대로 (가림 경로면 꺾은선 조각)."""


@dataclass(frozen=True)
class SheetPrints:
    mode: Mode
    mm_per_px: float
    dpi: float
    width_mm: float
    height_mm: float
    sheets: tuple[SheetPrint, ...]
    z_mm: dict[int, float] = field(default_factory=dict)

    def to_doc(self) -> dict:
        return {
            "mode": self.mode,
            "mm_per_px": self.mm_per_px,
            "dpi": self.dpi,
            "size_mm": [self.width_mm, self.height_mm],
            "z_mm": {str(k): v for k, v in sorted(self.z_mm.items())},
            "sheets": [
                {
                    "sheet": s.sheet,
                    "file": f"print_{s.sheet:02d}.png",
                    "regions": list(s.region_ids),
                    "n_region_px": s.n_region_px,
                    "n_band_px": s.n_band_px,
                    "n_frame_px": s.n_frame_px,
                    "n_support_px": s.n_support_px,
                    "supports": [
                        [round(r0, 2), round(c0, 2), round(r1, 2), round(c1, 2)]
                        for (r0, c0), (r1, c1) in s.supports
                    ],
                    "bands": [
                        {
                            "front": b.front_id,
                            "back": b.back_id,
                            "front_sheet": b.front_sheet,
                            "gap_mm": round(b.gap_mm, 4),
                            "width_px": round(b.width_px, 3),
                            "n_px": b.n_px,
                        }
                        for b in s.bands
                    ],
                }
                for s in self.sheets
            ],
        }


def _check(
    labels: np.ndarray, sheet: Mapping[int, int], z_mm: Mapping[int, float]
) -> None:
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(
            f"labels 는 2 차원 정수 배열이어야 한다: shape={labels.shape}, dtype={labels.dtype}"
        )
    ids = [int(i) for i in np.unique(labels)]
    missing = [i for i in ids if i not in sheet]
    if missing:
        raise ValueError(f"시트가 배정되지 않은 영역: {missing[:10]}")
    sheets = sorted({int(sheet[i]) for i in ids})
    if sheets != list(range(len(sheets))):
        raise ValueError(f"시트 번호가 0..n-1 연속이 아니다: {sheets}")
    if {int(k) for k in z_mm} != set(sheets):
        raise ValueError(f"z 의 시트 {sorted(z_mm)} ≠ 배정의 시트 {sheets}")


def band_widths_from_z(
    labels: np.ndarray, sheet: Mapping[int, int], z_mm: Mapping[int, float]
) -> dict[tuple[int, int], tuple[int, int, float, float]]:
    """맞닿은 두 영역이 다른 시트면 (앞, 뒤) → (앞 시트, 뒤 시트, 간격 mm, 띠 폭 px).

    앞은 z 가 작은 시트 (``geometry.place`` 와 같다 — 0 이 맨 앞). 같은 시트면 띠가 없다.
    """
    from paper_theater.graph.adjacency import build_adjacency
    from paper_theater.pixel.band import compute_band_width_px

    labels = np.asarray(labels)
    _check(labels, sheet, z_mm)
    out: dict[tuple[int, int], tuple[int, int, float, float]] = {}
    for (a, b), n in build_adjacency(labels).pairs.items():
        if n <= 0:
            continue
        sa, sb = int(sheet[a]), int(sheet[b])
        if sa == sb:
            continue
        za, zb = float(z_mm[sa]), float(z_mm[sb])
        if za == zb:
            raise ValueError(
                f"시트 {sa} 와 {sb} 의 z 가 같다 ({za} mm) — 앞뒤를 정할 수 없다"
            )
        front, back = (a, b) if za < zb else (b, a)
        gap = abs(zb - za)
        out[(int(front), int(back))] = (
            sheet[front],
            sheet[back],
            gap,
            compute_band_width_px(gap),
        )
    return out


def band_masks(
    labels: np.ndarray, sheet: Mapping[int, int], z_mm: Mapping[int, float]
) -> dict[int, np.ndarray]:
    """시트 번호 → 그 시트가 더 가져야 하는 노출 띠 (H×W bool). 그림 없이 모양만.

    도면 쪽 (``geometry.drawing``) 이 시트 마스크에 합집합으로 더하라고 내놓는 것이다. 사진 ·
    인페인터가 필요 없고, :func:`compose_sheet_prints` 의 ``SheetPrint.mask`` 에서 영역 · 프레임을
    뺀 띠와 같은 화소다 (같은 ``band.compute_exposure_band`` · 같은 쌍별 폭). 라벨맵은 도면과 같은
    (매팅한) 것을 넘긴다. 띠가 없는 시트 (맨 앞 등) 는 빈 마스크다.
    """
    from paper_theater.pixel.band import compute_exposure_band

    labels = np.asarray(labels)
    widths = band_widths_from_z(labels, sheet, z_mm)
    out = {
        int(k): np.zeros(labels.shape, bool)
        for k in sorted({int(v) for v in sheet.values()})
    }
    for (front, back), (_fs, bs, _gap, wpx) in widths.items():
        out[int(bs)] |= compute_exposure_band(labels, front, back, band_px=wpx)
    return out


def telea_inpainter(radius_px: int = 5) -> Inpainter:
    """OpenCV Telea 인페인팅. LaMa 가 없는 상자에서 모양 · 정렬만 볼 때 쓴다 (그림 품질은 낮다)."""
    import cv2

    def _fill(image: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
        return cv2.inpaint(
            np.ascontiguousarray(image), mask_u8, radius_px, cv2.INPAINT_TELEA
        )

    return _fill


def support_segments(
    labels: np.ndarray, sheet: Mapping[int, int]
) -> dict[int, list[tuple[tuple[float, float], tuple[float, float]]]]:
    """시트 → 지지 선분 목록. 떠 있는 조각이 없는 시트는 빈 목록.

    도면과 같은 기준으로 잰다: 라벨맵에서 다시 잰 연결성 (``geometry.drawing.label_connectivity``) 과
    ``graph.assign_local.SupportLength.segments_by_sheet`` (#162). 라벨맵은 도면과 같은 (매팅한) 것을 넘긴다.
    """
    from paper_theater.geometry.drawing import label_connectivity
    from paper_theater.graph.assign_local import SupportLength

    labels = np.asarray(labels)
    ids = [int(i) for i in np.unique(labels)]
    missing = [i for i in ids if i not in sheet]
    if missing:
        raise ValueError(f"시트가 배정되지 않은 영역: {missing[:10]}")
    own = {i: int(sheet[i]) for i in ids}
    return SupportLength(labels, label_connectivity(labels)).segments_by_sheet(own)


Segment = tuple[tuple[float, float], tuple[float, float]]


def support_paths(
    labels: np.ndarray,
    sheet: Mapping[int, int],
    z_mm: Mapping[int, float] | None = None,
    *,
    route: SupportRoute | None = None,
    support_px: float | None = None,
    theta_deg: float | None = None,
    hidden_cost: float | None = None,
) -> dict[int, list[Segment]]:
    """시트 → 지지 선분 목록. ``route`` 기본 ``CFG.drawing.support_route``.

    ``straight`` 는 :func:`support_segments` 그대로. ``occluded`` 는 머리말 「가림 경로」 — ``z_mm`` 이 필요하고,
    θ 기본 ``CFG.viewing.theta_deg``, α 기본 ``CFG.drawing.support_hidden_cost``. 꺾은선은 이어진 선분들로 낸다.
    """
    route = CFG.drawing.support_route if route is None else route
    if route == "straight":
        return support_segments(labels, sheet)
    if route != "occluded":
        raise ValueError(f"route 는 straight 또는 occluded: {route!r}")
    if z_mm is None:
        raise ValueError("route='occluded' 에는 z_mm 이 필요하다")
    return _occluded_paths(
        np.asarray(labels),
        sheet,
        z_mm,
        width=CFG.w_min_px if support_px is None else float(support_px),
        theta_deg=CFG.viewing.theta_deg if theta_deg is None else float(theta_deg),
        hidden_cost=(
            CFG.drawing.support_hidden_cost if hidden_cost is None else hidden_cost
        ),
    )


def _occluded_paths(
    labels: np.ndarray,
    sheet: Mapping[int, int],
    z_mm: Mapping[int, float],
    *,
    width: float,
    theta_deg: float,
    hidden_cost: float,
) -> dict[int, list[Segment]]:
    import math
    from itertools import pairwise

    import cv2
    from scipy import ndimage
    from skimage.graph import MCP_Geometric

    from paper_theater.geometry.drawing import frame_band

    s = CFG.s_mm_per_px
    tan = math.tan(math.radians(theta_deg))
    ids = [int(i) for i in np.unique(labels)]
    sheets = sorted({int(sheet[i]) for i in ids}, key=lambda k: (z_mm[k], k))
    region = {k: np.zeros(labels.shape, bool) for k in sheets}
    for rid in ids:
        region[int(sheet[rid])] |= labels == rid
    band = band_masks(labels, sheet, z_mm)
    frame = frame_band(labels.shape)
    four = ndimage.generate_binary_structure(2, 1)

    inside: dict[int, np.ndarray] = {}  # 앞 시트 재료 안쪽 깊이 [px]
    out: dict[int, list[Segment]] = {}
    for i, k in enumerate(sheets):
        paper = region[k] | band[k] | frame
        margin = np.full(labels.shape, -np.inf)
        for j in sheets[:i]:
            r = (float(z_mm[k]) - float(z_mm[j])) * tan / s
            margin = np.maximum(margin, inside[j] - r)
        cost = np.where((margin > width / 2) | paper, hidden_cost, 1.0)
        comp, n = ndimage.label(paper, structure=four)
        anchored = set(np.unique(comp[frame]).tolist()) - {0}
        todo = set(range(1, n + 1)) - anchored
        attached = np.isin(comp, list(anchored))
        segs: list[Segment] = []
        while todo:
            # 붙은 종이의 테두리에서 출발 — 가장 싸게 닿는 조각을 그 경로로 붙인다
            ring = attached & ~ndimage.binary_erosion(attached, structure=four)
            mcp = MCP_Geometric(cost, fully_connected=True)
            cum, _ = mcp.find_costs(np.argwhere(ring))
            order = sorted(todo)
            pos = ndimage.minimum_position(cum, comp, order)
            best = int(np.argmin([cum[q] for q in pos]))
            path = np.asarray(mcp.traceback(pos[best]))
            on_path = set(np.unique(comp[path[:, 0], path[:, 1]]).tolist())
            touched = (on_path & todo) | {order[best]}
            for t in touched:
                attached |= comp == t
            attached[path[:, 0], path[:, 1]] = True
            todo -= touched
            poly = cv2.approxPolyDP(
                path[:, ::-1].astype(np.int32).reshape(-1, 1, 2), 0.5, False
            ).reshape(-1, 2)
            if len(poly) == 1:
                poly = np.vstack([poly, poly])
            segs += [
                ((float(a[1]), float(a[0])), (float(b[1]), float(b[0])))
                for a, b in pairwise(poly)
            ]
        out[k] = segs
        material = paper | _rasterize_supports(labels.shape, segs, width)
        inside[k] = ndimage.distance_transform_edt(material)
    return out


def _rasterize_supports(
    shape: tuple[int, int],
    segments,
    width_px: float,
) -> np.ndarray:
    """선분마다 폭 ``width_px`` 의 띠를 그린 bool 마스크. 사진 밖 끝점은 잘린다."""
    import cv2

    out = np.zeros(shape, np.uint8)
    thickness = max(1, round(float(width_px)))
    for (r0, c0), (r1, c1) in segments:
        cv2.line(
            out,
            (round(float(c0)), round(float(r0))),
            (round(float(c1)), round(float(r1))),
            1,
            thickness,
            cv2.LINE_8,
        )
    return out.astype(bool)


def support_masks(
    labels: np.ndarray,
    sheet: Mapping[int, int],
    *,
    support_px: float | None = None,
    z_mm: Mapping[int, float] | None = None,
    route: SupportRoute | None = None,
) -> dict[int, np.ndarray]:
    """시트 → 지지대 모양 (H×W bool). 그림 없이 모양만 — 도면 시트 마스크에 합집합할 때 쓴다.

    경로는 :func:`support_paths` (``route`` · ``z_mm``). 인쇄 그림과 같은 ``route`` 로 불러야 한다.

    인쇄 그림 (:func:`compose_sheet_prints`) 과 같은 선분 · 같은 래스터화라서, 도면이 같은 ``support_px`` 로
    부르면 절단 모양의 지지대가 인쇄 그림 안에 들어간다. 폭 기본은 ``CFG.w_min_px`` (오릴 수 있는 최소 폭),
    0 이면 지지대 없음.
    """
    labels = np.asarray(labels)
    width = CFG.w_min_px if support_px is None else float(support_px)
    out = {
        k: np.zeros(labels.shape, bool)
        for k in sorted({int(sheet[int(i)]) for i in np.unique(labels)})
    }
    if width <= 0:
        return out
    for k, segs in support_paths(
        labels, sheet, z_mm, route=route, support_px=width
    ).items():
        out[int(k)] = _rasterize_supports(labels.shape, segs, width)
    return out


def compose_sheet_prints(
    image: np.ndarray,
    labels: np.ndarray,
    sheet: Mapping[int, int],
    z_mm: Mapping[int, float],
    *,
    mode: Mode = "inpaint",
    inpainter: Inpainter | None = None,
    frame_px: float | None = None,
    context_px: float | None = None,
    mm_per_px: float | None = None,
    support_px: float | None = None,
    support_route: SupportRoute | None = None,
) -> SheetPrints:
    """시트마다 인쇄 그림 (RGBA) 을 만든다.

    입력
        image: 작업 해상도 사진 (uint8 H×W×3, RGB). 고치지 않는다.
        labels: 도면과 같은 라벨맵 (매팅한 것). sheet: region_id → 시트. z_mm: 시트 → z [mm].
        mode: ``"inpaint"`` 는 띠를 인페인팅으로 채운다 (``inpainter`` 필요). ``"plain"`` 은 띠 없이
            영역 ∪ 프레임만 — 보정 전 비교군이고 지금 절단 모양과 같다.
        inpainter: ``pixel.inpaint.Inpainter``. 실제로는 ``load_lama_inpainter()``, 모양만 볼 때는
            ``telea_inpainter()``.
        frame_px: 프레임 띠 폭 [px]. 기본 ``CFG.w_f_px``. 0 이면 프레임 없이.
        context_px: 인페인팅에 넘길 둘레 폭. ``fill_region_band`` 와 같다.
        mm_per_px: 기본 ``CFG.s_mm_per_px``.
        support_px: 지지대 폭 [px]. 기본 ``CFG.w_min_px``. 0 이면 지지대 없이 (#167 이전과 같다).
        support_route: 지지 경로 방식 (:func:`support_paths`). 기본 ``CFG.drawing.support_route``.

    오류
        ValueError: 사진 · 라벨맵 크기가 다를 때, 배정 · z 가 라벨맵과 안 맞을 때, ``mode="inpaint"`` 인데
            ``inpainter`` 가 없을 때.
    """
    import cv2

    from paper_theater.geometry.drawing import frame_band, print_dpi

    labels = np.asarray(labels)
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(
            f"image 는 uint8 H×W×3 이어야 한다: shape={image.shape}, dtype={image.dtype}"
        )
    if image.shape[:2] != labels.shape:
        raise ValueError(
            f"사진 {image.shape[:2]} 과 라벨맵 {labels.shape} 크기가 다르다"
        )
    if mode not in ("inpaint", "plain"):
        raise ValueError(f"mode 는 inpaint 또는 plain: {mode!r}")
    if mode == "inpaint" and inpainter is None:
        raise ValueError(
            "mode='inpaint' 에는 inpainter 가 필요하다 (load_lama_inpainter 또는 telea_inpainter)"
        )
    _check(labels, sheet, z_mm)
    s = CFG.s_mm_per_px if mm_per_px is None else float(mm_per_px)
    h, w = labels.shape
    frame = frame_band(labels.shape, frame_px)

    widths = band_widths_from_z(labels, sheet, z_mm)
    layers: dict[int, np.ndarray] = {}
    if mode == "inpaint" and widths:
        layers = build_region_layers(
            image,
            labels,
            list(widths),
            inpainter=inpainter,
            band_px={k: v[3] for k, v in widths.items()},
            context_px=context_px,
        )

    sheets_sorted = sorted({int(v) for v in sheet.values()})
    by_sheet: dict[int, list[int]] = {k: [] for k in sheets_sorted}
    for rid in (int(i) for i in np.unique(labels)):
        by_sheet[int(sheet[rid])].append(rid)

    support_width = CFG.w_min_px if support_px is None else float(support_px)
    segs_by_sheet = (
        support_paths(
            labels, sheet, z_mm, route=support_route, support_px=support_width
        )
        if support_width > 0
        else {}
    )

    prints: list[SheetPrint] = []
    for k in sheets_sorted:
        rids = by_sheet[k]
        region_mask = np.isin(labels, rids)
        rgba = np.zeros((h, w, 4), np.uint8)
        rgba[region_mask, :3] = image[region_mask]
        rgba[region_mask, 3] = 255

        # 띠 — 겹치면 자기 영역 경계가 가까운 쪽
        band_total = np.zeros((h, w), bool)
        best_dist = np.full((h, w), np.inf, np.float32)
        owner = np.full((h, w), -1, np.int64)  # 띠 화소마다 그림을 준 영역
        if layers:
            for rid in rids:
                layer = layers[rid]
                band = (layer[:, :, 3] > 0) & (labels != rid)
                if not band.any():
                    continue
                dist = cv2.distanceTransform(
                    (labels != rid).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
                )
                take = band & (dist < best_dist) & ~region_mask
                rgba[take, :3] = layer[take, :3]
                rgba[take, 3] = 255
                best_dist[take] = dist[take]
                owner[take] = rid
                band_total |= take
        band_px_by_pair = {
            (front, back): int(((owner == back) & (labels == front)).sum())
            for (front, back) in widths
        }
        # 지지대 — 시트의 빈 곳을 가로지르는 자리에 사진 그림 (그 자리에 실제로 보이는 것)
        segs = segs_by_sheet.get(k, [])
        support = (
            _rasterize_supports(labels.shape, segs, support_width)
            if segs
            else np.zeros((h, w), bool)
        )
        support_take = support & ~region_mask & ~band_total & ~frame
        rgba[support_take, :3] = image[support_take]
        rgba[support_take, 3] = 255
        # 프레임 — 영역 · 띠가 아닌 자리에 사진
        frame_take = frame & ~region_mask & ~band_total
        rgba[frame_take, :3] = image[frame_take]
        rgba[frame_take, 3] = 255

        mask = region_mask | band_total | support | frame
        records = tuple(
            BandRecord(
                front, back, fs, bs, gap, wpx, band_px_by_pair.get((front, back), 0)
            )
            for (front, back), (fs, bs, gap, wpx) in sorted(widths.items())
            if bs == k and layers
        )
        prints.append(
            SheetPrint(
                sheet=k,
                rgba=rgba,
                mask=mask,
                region_ids=tuple(rids),
                n_region_px=int(region_mask.sum()),
                n_band_px=int(band_total.sum()),
                n_frame_px=int(frame_take.sum()),
                bands=records,
                n_support_px=int(support_take.sum()),
                supports=tuple(
                    ((float(r0), float(c0)), (float(r1), float(c1)))
                    for (r0, c0), (r1, c1) in segs
                ),
            )
        )
    return SheetPrints(
        mode=mode,
        mm_per_px=s,
        dpi=print_dpi(s),
        width_mm=w * s,
        height_mm=h * s,
        sheets=tuple(prints),
        z_mm={int(k): float(v) for k, v in z_mm.items()},
    )


def save_sheet_prints(
    prints: SheetPrints, out_dir: str | Path, *, flat: bool = True
) -> list[Path]:
    """``print_NN.png`` (RGBA, dpi 기록) 과 ``print_NN_flat.png`` (흰 바탕 RGB) 를 쓴다. 쓴 파일 목록."""
    from PIL import Image

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dpi = (prints.dpi, prints.dpi)
    written: list[Path] = []
    for s in prints.sheets:
        p = out_dir / f"print_{s.sheet:02d}.png"
        Image.fromarray(s.rgba, "RGBA").save(p, dpi=dpi)
        written.append(p)
        if flat:
            rgb = s.rgba[:, :, :3].copy()
            rgb[~s.mask] = 255
            q = out_dir / f"print_{s.sheet:02d}_flat.png"
            Image.fromarray(rgb, "RGB").save(q, dpi=dpi)
            written.append(q)
    return written
